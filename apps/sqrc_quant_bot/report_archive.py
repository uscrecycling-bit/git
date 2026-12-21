"""Private Discord report archive with durable idempotency and fail-closed channel checks."""
from __future__ import annotations

import hashlib
import re
import sqlite3
from contextlib import contextmanager
import time
from pathlib import Path
from typing import Any


def make_report_id(ticker: str, as_of: str, model_version: str, report: str) -> str:
    """Stable identifier for a specific generated report version; contains no user/session IDs."""
    symbol = str(ticker).upper()
    session = str(as_of)
    version = str(model_version)
    if (not re.fullmatch(r"[A-Z][A-Z0-9-]{0,9}", symbol)
            or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", session)
            or not version or len(version) > 128):
        raise ValueError("report_metadata_invalid")
    payload = "\0".join((symbol, session, version, str(report))).encode("utf-8")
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


def private_archive_channel_allowed(channel: Any, *, guild_id: int,
                                    authorized_user_ids: set[int], bot_user_id: int) -> bool:
    """Reject public channels and any role/member overwrite that exposes the archive to others."""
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
            if channel.permissions_for(role).view_channel:
                return False
        except (AttributeError, TypeError):
            return False
    for user_id in authorized_user_ids:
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
        if target_id not in authorized_user_ids and target_id != bot_user_id:
            return False
    return True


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
        return "failed"
    marker = f"SQRC_REPORT_ID:{report_id}"
    expected_author = int(bot_user_id)
    try:
        async for message in channel.history(limit=500):
            author = getattr(message, "author", None)
            if int(getattr(author, "id", -1)) != expected_author:
                continue
            if marker in str(getattr(message, "content", "")).splitlines():
                store.delivered(report_id)
                return "duplicate"
            for old_embed in getattr(message, "embeds", ()):
                footer = getattr(old_embed, "footer", None)
                if str(getattr(footer, "text", "")) == marker:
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
