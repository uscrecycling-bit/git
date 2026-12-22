"""Regression tests for durable Discord report archiving, ChatGPT PR #150 P1 fixes:
1. Default detailed /analyze and unified Chinese free-chat archive flow
2. Immutable snapshot content hash (close=400 vs 405, fresh vs stale) + PNG quality check
3. Reader vs executor permission separation, honest admin/owner caveat, and per-source license gate
"""
import asyncio
from dataclasses import dataclass
from pathlib import Path
import sqlite3
import struct
from types import SimpleNamespace
import zlib

from apps.sqrc_quant_bot.analysis import compute_snapshot_hash
from apps.sqrc_quant_bot.charting import validate_chart_png
from apps.sqrc_quant_bot.conversation import may_handle_message, parse_intent
from apps.sqrc_quant_bot.discord_adapter import (
    _allowed,
    archive_report_payload,
    format_quote,
    report_render_matches,
)
from apps.sqrc_quant_bot.report_archive import (
    ReportArchiveStore,
    archive_permission_disclosure,
    make_report_id,
    private_archive_channel_allowed,
    publish_report,
    sanitize_report_for_archive,
)


def _write_valid_png(path: Path, width: int = 200, height: int = 120) -> Path:
    """Create a real, valid PNG file (>512 bytes) using stdlib only."""
    sig = b"\x89PNG\r\n\x1a\n"

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    rows = []
    for y in range(height):
        rows.append(b"\x00" + bytes(((x + y) % 256) for x in range(width * 3)))
    idat = zlib.compress(b"".join(rows), level=1)
    payload = sig + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")
    path.write_bytes(payload)
    return path


class FakeChannel:
    def __init__(self, messages=(), fail_send=False, guild=None, overwrites=None, permissions_for=None, members=None):
        self.messages = list(messages)
        self.fail_send = fail_send
        self.sent = []
        self.guild = guild
        self.overwrites = overwrites if overwrites is not None else {}
        if permissions_for is not None:
            self.permissions_for = permissions_for
        if members is not None:
            self.members = members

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
    # Snapshot hash and chart digests change report ID even when text matches
    with_snap_a = make_report_id("TSLA", "2026-12-18", "v1", "只读报告", snapshot_hash="aaa", chart_digests=["c1", "c2", "c3"])
    with_snap_b = make_report_id("TSLA", "2026-12-18", "v1", "只读报告", snapshot_hash="bbb", chart_digests=["c1", "c2", "c3"])
    with_chart_b = make_report_id("TSLA", "2026-12-18", "v1", "只读报告", snapshot_hash="aaa", chart_digests=["c1", "c2", "c4"])
    assert len({first, with_snap_a, with_snap_b, with_chart_b}) == 4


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
    guild_permissions: object = None


def _perms(view=False, send=False, attach=False, embed=False, history=False, administrator=False):
    return SimpleNamespace(view_channel=view, send_messages=send, attach_files=attach,
                           embed_links=embed, read_message_history=history, administrator=administrator)


def test_private_archive_channel_fails_closed_on_visibility_or_guild_mismatch():
    everyone = Target(1)
    bot_role = Target(2)
    user_role = Target(3)
    approved = Target(10)
    bot = Target(99, (bot_role,))
    guild = SimpleNamespace(id=7, owner_id=999, default_role=everyone, roles=[everyone, bot_role, user_role],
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
    channel.guild = SimpleNamespace(id=8, owner_id=999, default_role=everyone, roles=[everyone], get_member=lambda uid: bot)
    assert not private_archive_channel_allowed(channel, guild_id=7, authorized_user_ids={10}, bot_user_id=99)
    channel.guild = guild
    permissions[3] = _perms(view=True)
    assert not private_archive_channel_allowed(channel, guild_id=7, authorized_user_ids={10}, bot_user_id=99)


def test_p1_snapshot_hash_rejects_same_date_different_close_or_quality_and_bad_png(tmp_path):
    """Exact regression for ChatGPT PR #150 P1 #2: same ticker/date/source but close=400 vs 405 or fresh vs stale."""
    base_card = {
        "ticker": "TSLA",
        "result_status": "snapshot",
        "as_of": "2026-12-18",
        "data_source": "data/kline/TSLA.csv",
        "data_quality": "fresh",
        "close": 400.0,
        "indicators": {"SMA20": 390.0},
    }
    base_card["snapshot_hash"] = compute_snapshot_hash(base_card)

    changed_close = {**base_card, "close": 405.0}
    changed_close["snapshot_hash"] = compute_snapshot_hash(changed_close)
    assert not report_render_matches(base_card, {"card": changed_close})

    stale_card = {**base_card, "data_quality": "stale"}
    stale_card["snapshot_hash"] = compute_snapshot_hash(stale_card)
    assert not report_render_matches(base_card, {"card": stale_card})

    # Even if a caller omits snapshot_hash on both dicts, compute_snapshot_hash still catches close drift
    assert not report_render_matches(
        {"ticker": "TSLA", "result_status": "snapshot", "as_of": "2026-12-18",
         "data_source": "data/kline/TSLA.csv", "data_quality": "fresh", "close": 400.0},
        {"card": {"ticker": "TSLA", "result_status": "snapshot", "as_of": "2026-12-18",
                  "data_source": "data/kline/TSLA.csv", "data_quality": "fresh", "close": 405.0}},
    )

    # PNG quality verification rejects fake/corrupt chart files and accepts real PNGs
    fake_charts = [tmp_path / f"fake-{i}.png" for i in range(3)]
    for p in fake_charts:
        p.write_bytes(b"png")
    assert not report_render_matches(base_card, {"card": dict(base_card), "charts": fake_charts}, verify_png=True)
    ok, reason = validate_chart_png(fake_charts[0])
    assert not ok and reason == "chart_too_small"

    real_charts = [_write_valid_png(tmp_path / f"real-{i}.png") for i in range(3)]
    assert report_render_matches(base_card, {"card": dict(base_card), "charts": real_charts}, verify_png=True)


def test_p1_reader_executor_separation_auth_change_and_honest_admin_disclosure():
    """Regression for ChatGPT PR #150 P1 #3: two authorized readers, read-only cannot execute, revocation fails closed."""
    everyone = Target(1)
    exec_user = Target(10)
    readonly_reader = Target(20)
    admin_owner = Target(50, guild_permissions=SimpleNamespace(administrator=True))
    unauth_member = Target(77)
    bot = Target(99)
    members_map = {10: exec_user, 20: readonly_reader, 50: admin_owner, 77: unauth_member, 99: bot}
    guild = SimpleNamespace(
        id=7,
        owner_id=50,
        default_role=everyone,
        roles=[everyone],
        get_member=lambda uid: members_map.get(uid),
    )
    permissions = {
        1: _perms(view=False),
        10: _perms(view=True),
        20: _perms(view=True),
        50: _perms(view=True, administrator=True),
        77: _perms(view=False),
        99: _perms(view=True, send=True, attach=True, embed=True, history=True),
    }
    channel = SimpleNamespace(
        guild=guild,
        overwrites={
            everyone: SimpleNamespace(view_channel=False),
            exec_user: SimpleNamespace(view_channel=True),
            readonly_reader: SimpleNamespace(view_channel=True),
        },
        members=[exec_user, readonly_reader, admin_owner, bot],
        permissions_for=lambda target: permissions[target.id],
    )

    # 1) Both executor (10) and read-only reader (20) are allowed to view the archive channel
    assert private_archive_channel_allowed(
        channel, guild_id=7, executor_user_ids={10}, reader_user_ids={20}, bot_user_id=99,
    )

    # 2) Read-only reader (20) CANNOT execute slash commands or Chinese free chat
    interaction_exec = SimpleNamespace(user=SimpleNamespace(id=10), channel_id=100)
    interaction_ro = SimpleNamespace(user=SimpleNamespace(id=20), channel_id=100)
    assert _allowed(interaction_exec, {10}, {100})
    assert not _allowed(interaction_ro, {10}, {100})
    assert not may_handle_message(
        user_id=20, channel_id=100, guild_id=7, is_bot=False,
        private_channel=True, addressed_to_bot=True, users={10}, channels={100},
    )

    # 3) Authorization revocation: removing reader 20 while 20 still has overwrite MUST fail closed
    assert not private_archive_channel_allowed(
        channel, guild_id=7, executor_user_ids={10}, reader_user_ids=set(), bot_user_id=99,
    )

    # 4) Unauthorized non-admin member gaining view access in channel.members MUST fail closed
    permissions[77] = _perms(view=True)
    channel.members.append(unauth_member)
    assert not private_archive_channel_allowed(
        channel, guild_id=7, executor_user_ids={10}, reader_user_ids={20}, bot_user_id=99,
    )

    # 5) Honest disclosure states server owners & Administrators inherently bypass channel overwrites
    note = archive_permission_disclosure(executor_count=1, reader_count=1)
    assert "Administrator" in note and "无法屏蔽管理员" in note and "只读读者不能执行机器人命令" in note


def test_p1_license_gate_and_unified_archive_payload_flow(tmp_path):
    """Regression for ChatGPT PR #150 P1 #1/#2/#3 end-to-end: license gate, redaction, and archive flow."""
    everyone = Target(1)
    exec_user = Target(10)
    readonly_reader = Target(20)
    bot = Target(99)
    guild = SimpleNamespace(
        id=7,
        owner_id=50,
        default_role=everyone,
        roles=[everyone],
        get_member=lambda uid: {10: exec_user, 20: readonly_reader, 99: bot}.get(uid),
    )
    permissions = {
        1: _perms(view=False),
        10: _perms(view=True),
        20: _perms(view=True),
        99: _perms(view=True, send=True, attach=True, embed=True, history=True),
    }
    channel = FakeChannel(
        guild=guild,
        overwrites={
            everyone: SimpleNamespace(view_channel=False),
            exec_user: SimpleNamespace(view_channel=True),
            readonly_reader: SimpleNamespace(view_channel=True),
        },
        permissions_for=lambda target: permissions[target.id],
        members=[exec_user, readonly_reader, bot],
    )
    charts = [_write_valid_png(tmp_path / f"c-{i}.png") for i in range(4)]
    card = {
        "ticker": "TSLA",
        "result_status": "snapshot",
        "as_of": "2026-12-18",
        "data_source": "data/kline/TSLA.csv",
        "data_quality": "fresh",
        "data_quality_detail": "ok",
        "close": 420.0,
        "indicators": {"SMA20": 400.0},
        "flow": {"status": "fresh", "source": "data/flow/TSLA.csv", "as_of": "2026-12-18", "values": {"大单净买": 12000000}},
        "sentiment": {"status": "fresh", "source": "data/fear_greed/latest.csv", "as_of": "2026-12-18", "score": 55.0, "label": "中性"},
        "valuation": {"status": "snapshot", "source": "data/cashflow_flags.csv", "as_of": "2026-12-18", "cashflow_status": "正常", "f_score": 7, "f_items": 9},
        "options_unusual": {"status": "fresh", "source": "data/options_unusual/2026-12-18.csv", "as_of": "2026-12-18", "count": 0, "top_contracts": []},
    }
    card["snapshot_hash"] = compute_snapshot_hash(card)
    rendered = {"card": dict(card), "charts": [str(p) for p in charts], "snapshot_hash": card["snapshot_hash"]}
    store = ReportArchiveStore(tmp_path / "archive.sqlite3")

    # 1) Licensed repo sources succeed and include snapshot hash + chart digests
    outcome, meta = asyncio.run(archive_report_payload(
        enabled=True, store=store, channel=channel, guild=guild, bot_user_id=99,
        executor_user_ids={10}, reader_user_ids={20}, ticker="TSLA", card=card,
        rendered=rendered, report="完整四维分析报告", model_version="v1.2",
    ))
    assert outcome == "sent" and len(channel.sent) == 1
    assert len(meta["chart_digests"]) == 4

    # 2) Unknown / unlicensed primary data source is rejected fail-closed
    unlicensed_primary = {**card, "data_source": "vendor_private/unlicensed_tsla.csv"}
    unlicensed_primary["snapshot_hash"] = compute_snapshot_hash(unlicensed_primary)
    outcome_bad, _ = asyncio.run(archive_report_payload(
        enabled=True, store=store, channel=channel, guild=guild, bot_user_id=99,
        executor_user_ids={10}, reader_user_ids={20}, ticker="TSLA", card=unlicensed_primary,
        rendered={"card": dict(unlicensed_primary), "charts": [str(p) for p in charts], "snapshot_hash": unlicensed_primary["snapshot_hash"]},
        report="完整四维分析报告", model_version="v1.2",
    ))
    assert outcome_bad == "license_blocked"

    # 3) Unknown secondary source is redacted instead of blindly shared
    unlicensed_flow_card = {
        **card,
        "flow": {"status": "fresh", "source": "private_vendor/secret_flow.csv", "as_of": "2026-12-18", "values": {"大单净买": 999999}},
    }
    allowed, safe_card, safe_report, audit = sanitize_report_for_archive(unlicensed_flow_card, "原始报告")
    assert allowed and "flow" in audit["denied_sections"]
    assert safe_card["flow"]["status"] == "redacted_unlicensed"
    assert "数据源许可未核验，已从共享归档中剔除" in safe_report
    assert "999,999" not in safe_report


def test_p1_default_detailed_analyze_quote_short_card_and_chinese_chat_archive_wiring():
    """Verify /analyze defaults to detail=True, /quote stays compact, and handle_free_chat invokes archive."""
    source = Path("apps/sqrc_quant_bot/discord_adapter.py").read_text(encoding="utf-8")
    assert "async def analyze_cmd(interaction: discord.Interaction, ticker: str, detail: bool = True):" in source
    assert "archive_detailed_report(message.guild, norm_ticker, card, rendered, response)" in source
    assert parse_intent("分析特斯拉").detail is True
    assert parse_intent("给我 TSLA 详细报告").detail is True
    assert parse_intent("TSLA 报价").tool == "quote"
    quote = format_quote({"result_status": "snapshot", "close": 410.5, "change_pct": 0.015,
                          "as_of": "2026-12-18", "data_source": "data/kline/TSLA.csv", "data_quality": "fresh"}, "TSLA")
    assert "410.50" in quote and "不是实时报价" in quote
