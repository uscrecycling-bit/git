"""Private Discord report archive with durable idempotency, reader/executor separation,
per-source license gating, and honest Discord permission disclosure."""
from __future__ import annotations

import hashlib
import re
import sqlite3
from contextlib import contextmanager
import time
from pathlib import Path
from typing import Any, Iterable

from .data import DEFAULT_ARCHIVE_ALLOWED_SOURCE_PREFIXES, source_allowed_for_archive


def make_report_id(
    ticker: str,
    as_of: str,
    model_version: str,
    report: str,
    *,
    snapshot_hash: str = "",
    chart_digests: Iterable[str] = (),
) -> str:
    """Stable identifier binding report text, snapshot content hash, and chart artifact digests.

    Contains no user/session IDs. Backward-compatible when snapshot_hash/chart_digests are empty.
    """
    symbol = str(ticker).upper()
    session = str(as_of)
    version = str(model_version)
    if (not re.fullmatch(r"[A-Z][A-Z0-9-]{0,9}", symbol)
            or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", session)
            or not version or len(version) > 128):
        raise ValueError("report_metadata_invalid")
    parts = [symbol, session, version, str(report)]
    if snapshot_hash:
        parts.append(f"snap:{snapshot_hash}")
    digests = [str(d) for d in chart_digests if d]
    if digests:
        parts.append("charts:" + ",".join(digests))
    payload = "\0".join(parts).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class ReportArchiveStore:
    """Local durable outbox state; only report ID, ticker, date, state, and timestamps are stored."""

    def __init__(self, path: str | Path, *, clock=time.time):
        self.path = Path(path)
        self.clock = clock
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()
        try:
            if self.path.exists():
                self.path.chmod(0o600)
        except OSError:
            pass

    @contextmanager
    def _connect(self):
        connection = sqlite3.connect(self.path, timeout=10)
        try:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA synchronous=FULL")
            with connection:
                yield connection
        finally:
            connection.close()

    def _initialize(self):
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS reports (
                report_id TEXT PRIMARY KEY,
                ticker TEXT NOT NULL,
                as_of TEXT NOT NULL,
                state TEXT NOT NULL CHECK(state IN ('sending','pending','delivered')),
                updated_at REAL NOT NULL
            )""")

    def claim(self, report_id: str, ticker: str, as_of: str, *, lease_seconds: int = 600) -> bool:
        now = float(self.clock())
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT state, updated_at FROM reports WHERE report_id=?", (report_id,)).fetchone()
            if row and row[0] == "delivered":
                return False
            if row and row[0] == "sending" and now - float(row[1]) < lease_seconds:
                return False
            if row:
                db.execute("UPDATE reports SET state='sending',updated_at=? WHERE report_id=?", (now, report_id))
            else:
                db.execute("INSERT INTO reports(report_id,ticker,as_of,state,updated_at) VALUES(?,?,?,'sending',?)",
                           (report_id, ticker, as_of, now))
            return True

    def delivered(self, report_id: str) -> None:
        with self._connect() as db:
            db.execute("UPDATE reports SET state='delivered',updated_at=? WHERE report_id=?",
                       (float(self.clock()), report_id))

    def failed(self, report_id: str) -> None:
        with self._connect() as db:
            db.execute("UPDATE reports SET state='pending',updated_at=? WHERE report_id=?",
                       (float(self.clock()), report_id))

    def state(self, report_id: str) -> str | None:
        with self._connect() as db:
            row = db.execute("SELECT state FROM reports WHERE report_id=?", (report_id,)).fetchone()
        return str(row[0]) if row else None


def resolve_archive_viewers(
    *,
    authorized_user_ids: set[int] | None = None,
    executor_user_ids: set[int] | None = None,
    reader_user_ids: set[int] | None = None,
) -> set[int]:
    """Combine separated executor and read-only archive reader scopes (fail-closed if empty)."""
    viewers: set[int] = set()
    if authorized_user_ids:
        viewers |= {int(uid) for uid in authorized_user_ids}
    if executor_user_ids:
        viewers |= {int(uid) for uid in executor_user_ids}
    if reader_user_ids:
        viewers |= {int(uid) for uid in reader_user_ids}
    return viewers


def _is_guild_owner_or_admin(member: Any, guild: Any, perms: Any) -> bool:
    owner_id = getattr(guild, "owner_id", None)
    member_id = getattr(member, "id", None)
    if owner_id is not None and member_id is not None and int(owner_id) == int(member_id):
        return True
    if getattr(perms, "administrator", False) is True:
        return True
    guild_perms = getattr(member, "guild_permissions", None)
    if guild_perms is not None and getattr(guild_perms, "administrator", False) is True:
        return True
    return False


def private_archive_channel_allowed(
    channel: Any,
    *,
    guild_id: int,
    authorized_user_ids: set[int] | None = None,
    executor_user_ids: set[int] | None = None,
    reader_user_ids: set[int] | None = None,
    bot_user_id: int,
) -> bool:
    """Fail-closed archive channel check supporting separate executor and read-only reader lists.

    Note on Discord platform semantics: Discord server owners and members with the guild-wide
    Administrator permission inherently bypass channel overwrites; callers must disclose this
    limitation honestly via `archive_permission_disclosure`.
    """
    allowed_viewers = resolve_archive_viewers(
        authorized_user_ids=authorized_user_ids,
        executor_user_ids=executor_user_ids,
        reader_user_ids=reader_user_ids,
    )
    if not allowed_viewers:
        return False
    guild = getattr(channel, "guild", None)
    if guild is None or getattr(guild, "id", None) != guild_id:
        return False
    default_role = getattr(guild, "default_role", None)
    if default_role is None:
        return False
    try:
        if channel.permissions_for(default_role).view_channel is not False:
            return False
    except (AttributeError, TypeError):
        return False
    bot_member = guild.get_member(bot_user_id) if hasattr(guild, "get_member") else None
    if bot_member is None:
        return False
    try:
        permissions = channel.permissions_for(bot_member)
        if not all((permissions.view_channel, permissions.send_messages,
                    permissions.attach_files, permissions.embed_links,
                    permissions.read_message_history)):
            return False
    except (AttributeError, TypeError):
        return False
    role_ids = {int(getattr(role, "id", -1)) for role in getattr(guild, "roles", ())}
    for role in getattr(guild, "roles", ()):
        role_id = int(getattr(role, "id", -1))
        if role_id == int(default_role.id):
            continue
        try:
            role_perms = channel.permissions_for(role)
            if role_perms.view_channel:
                return False
        except (AttributeError, TypeError):
            return False
    for user_id in allowed_viewers:
        member = guild.get_member(int(user_id)) if hasattr(guild, "get_member") else None
        if member is not None:
            try:
                if not channel.permissions_for(member).view_channel:
                    return False
            except (AttributeError, TypeError):
                return False
    overwrites = getattr(channel, "overwrites", {})
    if not hasattr(overwrites, "items"):
        return False
    for target, overwrite in overwrites.items():
        if getattr(overwrite, "view_channel", None) is not True:
            continue
        target_id = int(getattr(target, "id", -1))
        if target_id in role_ids:
            return False
        if target_id not in allowed_viewers and target_id != bot_user_id:
            return False
    # Verify actual channel member list when exposed by discord.py:
    # reject any unauthorized non-admin/non-owner member with view access.
    members = getattr(channel, "members", None)
    if members is not None:
        for member in members:
            member_id = getattr(member, "id", None)
            if member_id is None:
                continue
            mid = int(member_id)
            if mid in allowed_viewers or mid == int(bot_user_id):
                continue
            try:
                m_perms = channel.permissions_for(member)
            except (AttributeError, TypeError):
                return False
            if getattr(m_perms, "view_channel", False) and not _is_guild_owner_or_admin(member, guild, m_perms):
                return False
    return True


def archive_permission_disclosure(
    *,
    executor_count: int,
    reader_count: int,
) -> str:
    """Honest Discord privacy caveat: channel overwrites cannot block server owners/admins."""
    return (
        f"权限说明：已核验授权执行者 {executor_count} 人、授权只读读者 {reader_count} 人"
        "（只读读者不能执行机器人命令）。"
        "按 Discord 平台机制，服务器所有者与拥有 Administrator 权限的管理员天然可查看所有私密频道，"
        "本频道覆盖权限无法屏蔽管理员。"
    )


def evaluate_archive_licenses(
    card: dict[str, Any],
    *,
    allowed_source_prefixes: tuple[str, ...] | set[str] | None = DEFAULT_ARCHIVE_ALLOWED_SOURCE_PREFIXES,
) -> dict[str, Any]:
    """Per-source default-deny license audit before sharing a report into Discord archive.

    Primary price snapshot (`data_source`) MUST be explicitly licensed; unknown/unapproved
    secondary dimensions (`flow`, `sentiment`, `valuation`, `options_unusual`) are marked
    `denied` so they are excluded/redacted rather than blindly shared.
    """
    prefixes = tuple(allowed_source_prefixes) if allowed_source_prefixes is not None else ()
    primary_source = card.get("data_source")
    primary_allowed = source_allowed_for_archive(primary_source, allowed_prefixes=prefixes)
    section_sources = {
        "flow": (card.get("flow") or {}).get("source") if isinstance(card.get("flow"), dict) else None,
        "sentiment": (card.get("sentiment") or {}).get("source") if isinstance(card.get("sentiment"), dict) else None,
        "valuation": (card.get("valuation") or {}).get("source") if isinstance(card.get("valuation"), dict) else None,
        "options_unusual": (card.get("options_unusual") or {}).get("source") if isinstance(card.get("options_unusual"), dict) else None,
    }
    allowed_sections: list[str] = []
    denied_sections: dict[str, str] = {}
    for section, src in section_sources.items():
        if src is None:
            # Dimension absent / no external data claimed
            continue
        sec_obj = card.get(section)
        status = sec_obj.get("status") if isinstance(sec_obj, dict) else None
        if status == "missing":
            continue
        if source_allowed_for_archive(src, allowed_prefixes=prefixes):
            allowed_sections.append(section)
        else:
            denied_sections[section] = str(src)
    return {
        "primary_allowed": primary_allowed,
        "primary_source": primary_source,
        "allowed_sections": allowed_sections,
        "denied_sections": denied_sections,
    }


def sanitize_report_for_archive(
    card: dict[str, Any],
    report: str,
    *,
    allowed_source_prefixes: tuple[str, ...] | set[str] | None = DEFAULT_ARCHIVE_ALLOWED_SOURCE_PREFIXES,
) -> tuple[bool, dict[str, Any] | None, str | None, dict[str, Any]]:
    """Apply per-source license gate before sharing; redact unapproved secondary sections.

    Returns `(allowed, sanitized_card, sanitized_report, audit)`.
    """
    audit = evaluate_archive_licenses(card, allowed_source_prefixes=allowed_source_prefixes)
    if not audit["primary_allowed"]:
        return False, None, None, audit
    if not audit["denied_sections"]:
        return True, card, report, audit
    sanitized_card = dict(card)
    for section, src in audit["denied_sections"].items():
        sanitized_card[section] = {
            "status": "redacted_unlicensed",
            "source": src,
            "as_of": None,
            "detail": "数据源许可未核验，已从共享归档中剔除",
        }
    from .conversation import detailed_report
    rebuilt = detailed_report(sanitized_card)
    redacted_list = "、".join(f"{k}({v})" for k, v in audit["denied_sections"].items())
    banner = f"[许可门禁提示] 以下数据源许可未核验，已从共享归档中剔除：{redacted_list}\n\n"
    return True, sanitized_card, banner + rebuilt, audit


async def publish_report(channel: Any, store: ReportArchiveStore, report_id: str, *,
                         ticker: str, as_of: str, content: str, embed: Any,
                         files: list[Any], allowed_mentions: Any, bot_user_id: int) -> str:
    """Send one persistent report, recovering a crash-after-send via the visible id marker."""
    report = store.claim(report_id, ticker, as_of)
    if not report:
        state = store.state(report_id)
        if state == "delivered":
            return "duplicate"
        if state == "sending":
            return "in_flight"
        return "duplicate"
    marker = f"SQRC_REPORT_ID:{report_id}"
    try:
        async for message in channel.history(limit=50):
            author_id = getattr(getattr(message, "author", None), "id", None)
            if author_id != bot_user_id:
                continue
            if marker in str(getattr(message, "content", "")):
                store.delivered(report_id)
                return "duplicate"
            for item in getattr(message, "embeds", ()):
                footer_text = str(getattr(getattr(item, "footer", None), "text", ""))
                if marker in footer_text:
                    store.delivered(report_id)
                    return "duplicate"
    except Exception:
        store.failed(report_id)
        return "failed"
    try:
        await channel.send(content=content, embed=embed, files=files,
                           allowed_mentions=allowed_mentions)
    except Exception:
        store.failed(report_id)
        return "failed"
    store.delivered(report_id)
    return "sent"
