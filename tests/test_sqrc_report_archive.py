from __future__ import annotations

import asyncio
import sqlite3
from dataclasses import dataclass
from types import SimpleNamespace

from apps.sqrc_quant_bot.report_archive import (
    ReportArchiveStore, make_report_id, private_archive_channel_allowed, publish_report,
)


class FakeChannel:
    def __init__(self, messages=(), fail_send=False):
        self.messages = list(messages)
        self.fail_send = fail_send
        self.sent = []
    async def history(self, limit):
        for message in self.messages:
            yield message
    async def send(self, **kwargs):
        if self.fail_send:
            raise RuntimeError("simulated delivery failure")
        self.sent.append(kwargs)
        self.messages.append(SimpleNamespace(content=kwargs.get("content", ""), embeds=[],
                                             author=SimpleNamespace(id=99)))


def test_report_id_is_stable_and_versioned():
    first = make_report_id("TSLA", "2026-12-18", "v1", "只读报告")
    assert first == make_report_id("TSLA", "2026-12-18", "v1", "只读报告")
    assert first != make_report_id("TSLA", "2026-12-18", "v2", "只读报告")
    assert first != make_report_id("TSLA", "2026-12-19", "v1", "只读报告")


def test_store_claim_prevents_duplicate_after_restart(tmp_path):
    path = tmp_path / "runtime" / "reports.sqlite3"
    store = ReportArchiveStore(path)
    report_id = make_report_id("MU", "2026-12-18", "v1", "报告")
    assert store.claim(report_id, "MU", "2026-12-18")
    store.delivered(report_id)
    restarted = ReportArchiveStore(path)
    assert not restarted.claim(report_id, "MU", "2026-12-18")
    assert restarted.state(report_id) == "delivered"
    db = sqlite3.connect(path)
    try:
        names = {row[1] for row in db.execute("PRAGMA table_info(reports)")}
    finally:
        db.close()
    assert names == {"report_id", "ticker", "as_of", "state", "updated_at"}


def test_publish_report_retries_failed_send_and_is_idempotent(tmp_path):
    now = [1000.0]
    store = ReportArchiveStore(tmp_path / "reports.sqlite3", clock=lambda: now[0])
    report_id = make_report_id("TSLA", "2026-12-18", "v1", "研究报告")
    channel = FakeChannel(fail_send=True)
    result = asyncio.run(publish_report(channel, store, report_id, ticker="TSLA", as_of="2026-12-18",
                                         content=f"SQRC_REPORT_ID:{report_id}", embed=object(),
                                         files=[], allowed_mentions=None, bot_user_id=99))
    assert result == "failed" and store.state(report_id) == "pending"
    channel.fail_send = False
    result = asyncio.run(publish_report(channel, store, report_id, ticker="TSLA", as_of="2026-12-18",
                                         content=f"SQRC_REPORT_ID:{report_id}", embed=object(),
                                         files=[], allowed_mentions=None, bot_user_id=99))
    assert result == "sent" and len(channel.sent) == 1
    result = asyncio.run(publish_report(channel, store, report_id, ticker="TSLA", as_of="2026-12-18",
                                         content=f"SQRC_REPORT_ID:{report_id}", embed=object(),
                                         files=[], allowed_mentions=None, bot_user_id=99))
    assert result == "duplicate" and len(channel.sent) == 1


def test_publish_reports_in_flight_and_does_not_trust_user_forged_marker(tmp_path):
    store = ReportArchiveStore(tmp_path / "reports.sqlite3")
    report_id = make_report_id("MU", "2026-12-18", "v1", "报告")
    marker = f"SQRC_REPORT_ID:{report_id}"
    channel = FakeChannel(messages=[SimpleNamespace(
        content=marker, embeds=[], author=SimpleNamespace(id=123),
    )])
    assert store.claim(report_id, "MU", "2026-12-18")
    result = asyncio.run(publish_report(
        channel, store, report_id, ticker="MU", as_of="2026-12-18", content=marker,
        embed=object(), files=[], allowed_mentions=None, bot_user_id=99,
    ))
    assert result == "in_flight"
    # After a stale lease, a marker posted by a normal user must not count as delivery.
    now = [1000.0]
    store = ReportArchiveStore(tmp_path / "reports2.sqlite3", clock=lambda: now[0])
    channel = FakeChannel(messages=[SimpleNamespace(
        content=marker, embeds=[], author=SimpleNamespace(id=123),
    )])
    assert store.claim(report_id, "MU", "2026-12-18")
    now[0] += 601
    result = asyncio.run(publish_report(
        channel, store, report_id, ticker="MU", as_of="2026-12-18", content=marker,
        embed=object(), files=[], allowed_mentions=None, bot_user_id=99,
    ))
    assert result == "sent" and len(channel.sent) == 1


def test_publish_recovers_send_before_local_ack(tmp_path):
    now = [1000.0]
    store = ReportArchiveStore(tmp_path / "reports.sqlite3", clock=lambda: now[0])
    report_id = make_report_id("MU", "2026-12-18", "v1", "报告")
    assert store.claim(report_id, "MU", "2026-12-18")
    marker = f"SQRC_REPORT_ID:{report_id}"
    channel = FakeChannel(messages=[SimpleNamespace(content=marker, embeds=[],
                                                    author=SimpleNamespace(id=99))])
    now[0] += 601
    result = asyncio.run(publish_report(channel, store, report_id, ticker="MU", as_of="2026-12-18",
                                         content=marker, embed=object(), files=[], allowed_mentions=None, bot_user_id=99))
    assert result == "duplicate" and not channel.sent
    assert store.state(report_id) == "delivered"


@dataclass(frozen=True)
class Target:
    id: int
    roles: tuple = ()


def _perms(view=False, send=False, attach=False, embed=False, history=False):
    return SimpleNamespace(view_channel=view, send_messages=send, attach_files=attach,
                           embed_links=embed, read_message_history=history)


def test_private_archive_channel_fails_closed_on_visibility_or_guild_mismatch():
    everyone = Target(1)
    bot_role = Target(2)
    user_role = Target(3)
    approved = Target(10)
    bot = Target(99, (bot_role,))
    guild = SimpleNamespace(id=7, default_role=everyone, roles=[everyone, bot_role, user_role],
                            get_member=lambda uid: bot if uid == 99 else approved if uid == 10 else None)
    permissions = {
        1: _perms(view=False),
        2: _perms(view=False),
        3: _perms(view=False),
        10: _perms(view=True),
        99: _perms(view=True, send=True, attach=True, embed=True, history=True),
    }
    channel = SimpleNamespace(guild=guild, overwrites={everyone: SimpleNamespace(view_channel=False),
                                                       bot_role: SimpleNamespace(view_channel=False),
                                                       approved: SimpleNamespace(view_channel=True)},
                              permissions_for=lambda target: permissions[target.id])
    assert private_archive_channel_allowed(channel, guild_id=7, authorized_user_ids={10}, bot_user_id=99)
    channel.guild = SimpleNamespace(id=8, default_role=everyone, roles=[everyone], get_member=lambda uid: bot)
    assert not private_archive_channel_allowed(channel, guild_id=7, authorized_user_ids={10}, bot_user_id=99)
    channel.guild = guild
    permissions[3] = _perms(view=True)
    assert not private_archive_channel_allowed(channel, guild_id=7, authorized_user_ids={10}, bot_user_id=99)
