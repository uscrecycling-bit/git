"""Discord slash commands, gateway health/reconnect handling, local Chinese chat routing,
4D deep reporting, unified private report archiving, and P2 real-data anomaly queries."""
from __future__ import annotations

import asyncio
import io
import json
import os
import re
import sqlite3
import tempfile
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .alerts import AlertEngine, render_alert
from .analysis import AnalysisService, compute_snapshot_hash, render_text
from .block_alerts import render_block_anomaly_report, scan_eod_block_anomalies
from .charting import file_sha256, render_card, validate_chart_png
from .trend_card import build_trend_card, format_trend_card
from .conversation import (
    ConversationStore,
    current_full_report,
    detailed_report,
    format_valuation_summary,
    may_handle_message,
    parse_intent,
    validate_intent,
    with_current_snapshot_context,
)
from .data import DEFAULT_ARCHIVE_ALLOWED_SOURCE_PREFIXES, RepositoryReader, normalize_symbol
from quant_lab.unified_model import expected_completed_session, format_formal_sqm, format_shared_analysis
from .report_archive import (
    ReportArchiveStore,
    archive_permission_disclosure,
    make_report_id,
    private_archive_channel_allowed,
    publish_report,
    resolve_archive_viewers,
    sanitize_report_for_archive,
)
from .stream import AlpacaWebSocket

SYMBOL_PATTERN = re.compile(r"(?<![A-Z0-9])[A-Z]{1,5}(?:[.-][A-Z0-9]{1,4})?(?![A-Z0-9])")
NON_SYMBOLS = {"S1", "S2", "RSI", "MACD", "SMA", "ATR", "ADX", "RVOL", "OBV", "AI"}


def _write_gateway_health(path: Path, state: str) -> None:
    """Persist a credential-free gateway heartbeat for a local service check."""
    payload = {"state": state, "updated_at": datetime.now(timezone.utc).isoformat(), "mode": "query_only"}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_suffix(path.suffix + ".tmp")
        temp_path.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(temp_path, path)
    except OSError as exc:
        print(f"sqrc_discord_health_write_failed={type(exc).__name__}", flush=True)


def report_snapshot_ready(card: dict, chart_paths) -> bool:
    """A report passes only with a fresh dated snapshot and at least three existing chart files."""
    try:
        paths = list(chart_paths)
        return (card.get("result_status") == "snapshot"
                and card.get("data_quality") == "fresh"
                and bool(card.get("as_of"))
                and len(paths) >= 3
                and all(Path(path).is_file() for path in paths))
    except (OSError, TypeError, ValueError):
        return False


def report_render_matches(card: dict, rendered: dict, *, verify_png: bool = False) -> bool:
    """Verify rendered charts came from the exact same immutable snapshot content & quality.

    Rejects mismatches in ticker, as_of, data_source, data_quality, close/indicators/4D content
    (via snapshot_hash), and optionally verifies every rendered chart is a valid non-empty PNG.
    """
    rendered_card = rendered.get("card") if isinstance(rendered, dict) else None
    if not isinstance(rendered_card, dict) or not isinstance(card, dict):
        return False
    if (str(rendered_card.get("ticker", "")).upper() != str(card.get("ticker", "")).upper()
            or rendered_card.get("as_of") != card.get("as_of")
            or rendered_card.get("data_source") != card.get("data_source")
            or rendered_card.get("data_quality") != card.get("data_quality")
            or rendered_card.get("result_status") != "snapshot"
            or card.get("result_status") != "snapshot"):
        return False
    expected_hash = card.get("snapshot_hash") or compute_snapshot_hash(card)
    actual_hash = rendered.get("snapshot_hash") or rendered_card.get("snapshot_hash") or compute_snapshot_hash(rendered_card)
    if expected_hash != actual_hash:
        return False
    if compute_snapshot_hash(card) != compute_snapshot_hash(rendered_card):
        return False
    if verify_png:
        charts = list(rendered.get("charts") or [])
        if len(charts) < 3:
            return False
        if not all(validate_chart_png(path)[0] for path in charts):
            return False
    return True


def format_quote(card: dict, ticker: str) -> str:
    """Use the actual close value and source, not the generic analysis heading."""
    if card.get("result_status") != "snapshot":
        return render_text(card)
    close, change = card.get("close"), card.get("change_pct")
    if close is None:
        return f"{ticker} 收盘价数据不足；截至 {card.get('as_of') or '未知'}，不是实时报价。"
    change_text = f"；日变化 {change:+.2%}" if change is not None else "；变化率数据不足"
    return (f"{ticker} 最近仓库日线收盘 {close:.2f}，截至 {card.get('as_of') or '未知'}"
            f"{change_text}。来源 {card.get('data_source') or '未知'}；"
            f"质量 {card.get('data_quality') or '未知'}。不是实时报价。")


def append_sqm_result(text: str, root: Path, ticker: str) -> str:
    """Attach the canonical SQM decision and V3 domain bundle to a Discord stock response."""
    session = expected_completed_session()
    output = text
    if "SQM 正式结论：" not in output:
        output = output.rstrip() + "\n\n" + format_formal_sqm(root, ticker, session)
    if "V3 十域观察（零票；非正式权重）" not in output:
        output = output.rstrip() + "\n\n" + format_shared_analysis(root, ticker, session)
    return output

def parse_chinese_query(query: str, default_ticker: str = "") -> tuple[str, str]:
    """Compatibility wrapper for the local Chinese tool router."""
    intent = validate_intent(parse_intent(query, default_ticker))
    return intent.tool, intent.ticker


def message_content_opted_in(env=None) -> bool:
    """Privileged Discord message content is opt-in; slash commands do not need it."""
    values = os.environ if env is None else env
    return str(values.get("SQRC_DISCORD_MESSAGE_CONTENT_ENABLED", "")).strip().lower() in {"1", "true", "yes"}


def parse_archive_allowed_sources(env=None) -> tuple[str, ...]:
    """Parse explicit archive source allowlist; empty override denies all sharing (fail-closed)."""
    values = os.environ if env is None else env
    if "SQRC_ARCHIVE_ALLOWED_SOURCES" not in values:
        return DEFAULT_ARCHIVE_ALLOWED_SOURCE_PREFIXES
    raw = str(values.get("SQRC_ARCHIVE_ALLOWED_SOURCES", "")).strip()
    if not raw:
        return ()
    return tuple(item.strip() for item in raw.split(",") if item.strip())


def public_replies_enabled(values=None) -> bool:
    """SQRC_DISCORD_PUBLIC_REPLIES=true → 查询结果公开发在频道里（群友可见）；默认私密。"""
    values = os.environ if values is None else values
    return str(values.get("SQRC_DISCORD_PUBLIC_REPLIES", "")).strip().lower() in {"1", "true", "yes"}


async def send_private_reply(user, *, content=None, file=None, allowed_mentions=None):
    """Only DM the addressed user; never fall back to a public channel reply."""
    kwargs = {"allowed_mentions": allowed_mentions}
    if content is not None:
        kwargs["content"] = content
    if file is not None:
        kwargs["file"] = file
    return await user.send(**kwargs)


def _ids(name: str, env=None) -> set[int]:
    values = os.environ if env is None else env
    return {int(value.strip()) for value in str(values.get(name, "")).split(",") if value.strip().isdigit()}


def _allowed(interaction, users: set[int], channels: set[int]) -> bool:
    user_ok = interaction.user.id in users if users else None
    channel_ok = interaction.channel_id in channels if channels else None
    if user_ok is not None and channel_ok is not None:
        return user_ok and channel_ok
    return bool(user_ok if user_ok is not None else channel_ok)


def authorization_failure_message(interaction, users: set[int], channels: set[int]) -> str:
    """Give a private, non-enumerating reason without echoing IDs or names."""
    user_matches = interaction.user.id in users
    channel_matches = interaction.channel_id in channels
    if user_matches and not channel_matches:
        return "未授权：用户 ID 匹配，频道 ID 不匹配。请在授权频道使用。"
    if channel_matches and not user_matches:
        return "未授权：频道 ID 匹配，用户 ID 不匹配。请使用获授权的账号。"
    return "未授权：当前账号与频道均未通过白名单验证。"


async def archive_report_payload(
    *,
    enabled: bool,
    store: ReportArchiveStore | None,
    channel: Any,
    guild: Any,
    bot_user_id: int,
    executor_user_ids: set[int],
    reader_user_ids: set[int],
    ticker: str,
    card: dict,
    rendered: dict,
    report: str,
    model_version: str = "未单独标记",
    allowed_source_prefixes: tuple[str, ...] = DEFAULT_ARCHIVE_ALLOWED_SOURCE_PREFIXES,
    allowed_channel_types: set[Any] | None = None,
    embed_factory=None,
    file_factory=None,
    allowed_mentions: Any = None,
) -> tuple[str, dict[str, Any]]:
    """Unified, testable archive flow shared by slash commands and Chinese free chat."""
    if not enabled or store is None:
        return "disabled", {}
    if guild is None or channel is None or getattr(channel, "guild", None) is None or not bot_user_id:
        return "blocked", {"reason": "missing_guild_or_channel"}
    if allowed_channel_types is not None and getattr(channel, "type", None) not in allowed_channel_types:
        return "blocked", {"reason": "invalid_channel_type"}
    if not report_render_matches(card, rendered, verify_png=True):
        return "blocked", {"reason": "snapshot_or_chart_mismatch"}
    if not private_archive_channel_allowed(
        channel,
        guild_id=int(guild.id),
        executor_user_ids=executor_user_ids,
        reader_user_ids=reader_user_ids,
        bot_user_id=int(bot_user_id),
    ):
        return "blocked", {"reason": "channel_permissions_denied"}

    licensed, safe_card, safe_report, license_audit = sanitize_report_for_archive(
        card, report, allowed_source_prefixes=allowed_source_prefixes,
    )
    if not licensed or safe_card is None or safe_report is None:
        return "license_blocked", {"reason": "primary_source_unlicensed", "audit": license_audit}

    chart_paths = [str(p) for p in rendered.get("charts") or []]
    chart_digests = [file_sha256(p) for p in chart_paths]
    snapshot_hash = safe_card.get("snapshot_hash") or compute_snapshot_hash(safe_card)
    report_id = make_report_id(
        ticker,
        str(safe_card.get("as_of") or ""),
        model_version,
        safe_report,
        snapshot_hash=snapshot_hash,
        chart_digests=chart_digests,
    )
    readonly_readers = resolve_archive_viewers(reader_user_ids=reader_user_ids) - set(executor_user_ids)
    disclosure = archive_permission_disclosure(
        executor_count=len(executor_user_ids),
        reader_count=len(readonly_readers),
    )
    archived_text = (
        f"报告编号：{report_id}\n标的：{ticker}\n"
        f"行情日期：{safe_card.get('as_of') or '未知'}\n"
        f"快照哈希：{snapshot_hash[:16]}\n"
        f"数据来源：{safe_card.get('data_source') or '未知'}\n"
        f"数据质量：{safe_card.get('data_quality') or safe_card.get('result_status') or '未知'}\n"
        f"模型版本：{model_version}\n"
        f"{disclosure}\n\n{safe_report}"
    )

    if embed_factory is not None:
        embed = embed_factory(ticker, safe_card, archived_text, model_version, report_id)
    else:
        embed = {
            "title": f"{ticker} 四维量化分析报告 · {safe_card.get('as_of') or '日期未知'}",
            "description": archived_text[:3800],
            "footer": f"SQRC_REPORT_ID:{report_id}",
        }

    files: list[Any] = []
    if file_factory is not None:
        files.append(file_factory(io.BytesIO(archived_text.encode("utf-8")),
                                  f"{ticker}-{safe_card.get('as_of') or 'unknown'}-{report_id[:8]}.md"))
        for path in chart_paths:
            files.append(file_factory(path, None))
    else:
        files = [f"{ticker}-{safe_card.get('as_of') or 'unknown'}-{report_id[:8]}.md", *chart_paths]

    try:
        outcome = await publish_report(
            channel,
            store,
            report_id,
            ticker=ticker,
            as_of=str(safe_card.get("as_of") or ""),
            content=f"SQRC_REPORT_ID:{report_id}",
            embed=embed,
            files=files,
            allowed_mentions=allowed_mentions,
            bot_user_id=int(bot_user_id),
        )
    finally:
        for item in files:
            close = getattr(item, "close", None)
            if close:
                close()
    return outcome, {
        "report_id": report_id,
        "snapshot_hash": snapshot_hash,
        "chart_digests": chart_digests,
        "license_audit": license_audit,
        "disclosure": disclosure,
    }


def _archive_status_notice(archive_state: str) -> str:
    if archive_state == "sent":
        return "四维详细报告与图表已保存到预配置私人分析记录。"
    if archive_state == "duplicate":
        return "这份相同快照版本的报告已归档；未重复发送。"
    if archive_state == "in_flight":
        return "这份报告的归档仍在处理中，尚未确认成功；稍后请查私人分析记录。"
    if archive_state == "license_blocked":
        return "报告已在本次私密回复显示，但因主数据源许可未核验，已拒绝写入共享归档。"
    if archive_state in {"blocked", "failed"}:
        return "报告已在本次私密回复显示，但未保存到私人分析记录；请检查归档频道配置、权限或快照一致性。"
    return "私人报告归档未启用；本次内容只保留在临时私密回复中。"


def run_discord_bot(root: Path | None = None, *, live_alerts: bool = False,
                    duration_minutes: int = 0) -> None:
    """Run private read-only commands; no LLM or broker-order client is loaded."""
    if live_alerts:
        raise RuntimeError("实时行情流与主动预警尚未通过审核；本版本只允许只读查询。")
    import discord
    from discord import app_commands

    root = Path(root or RepositoryReader().root)
    token = os.getenv("SQRC_DISCORD_BOT_TOKEN", "").strip()
    users = _ids("SQRC_DISCORD_USER_IDS")
    channels = _ids("SQRC_DISCORD_CHANNEL_IDS")
    archive_readers = _ids("SQRC_REPORT_ARCHIVE_READER_IDS")
    PRIV = not public_replies_enabled()  # 公开模式：查询结果发在频道里，群友可见

    async def reply_out(message, *, content=None, file=None, allowed_mentions=None):
        """自由对话回复：公开模式回到原频道，否则私信提问者。"""
        if PRIV:
            return await send_private_reply(message.author, content=content, file=file, allowed_mentions=allowed_mentions)
        kwargs = {"allowed_mentions": allowed_mentions or discord.AllowedMentions.none()}
        if content is not None:
            kwargs["content"] = content
        if file is not None:
            kwargs["file"] = file
        return await message.channel.send(**kwargs)
    if not token:
        raise RuntimeError("缺少 SQRC_DISCORD_BOT_TOKEN；请在 Secret 环境变量设置。")
    if not users and not channels:
        raise RuntimeError("请配置用户或频道白名单。")
    query_only = True
    if not users or not channels:
        raise RuntimeError("只读联机测试要求同时配置 SQRC_DISCORD_USER_IDS 与 SQRC_DISCORD_CHANNEL_IDS。")

    archive_flag = os.getenv("SQRC_REPORT_ARCHIVE_ENABLED", "").strip().lower() in {"1", "true", "yes"}
    raw_archive_channel = os.getenv("SQRC_REPORT_ARCHIVE_CHANNEL_ID", "").strip()
    report_archive_channel_id = int(raw_archive_channel) if raw_archive_channel.isdigit() else 0
    report_archive_enabled = bool(archive_flag and report_archive_channel_id > 0)
    archive_allowed_sources = parse_archive_allowed_sources()
    archive_db_path = Path(os.getenv(
        "SQRC_REPORT_ARCHIVE_DB",
        str(root / ".sqrc_bot_runtime" / "report_archive.sqlite3"),
    ))
    report_archive_store = ReportArchiveStore(archive_db_path) if report_archive_enabled else None

    reader = RepositoryReader(root)
    service = AnalysisService(reader)
    watch = sorted(set(reader.watchlist()) | {"MU", "SPCX", "TSLA", "VST"})
    feed = os.getenv("SQRC_ALPACA_FEED", "sip").strip().lower()
    runtime = tempfile.TemporaryDirectory(prefix="sqrc-query-only-")
    runtime_root = Path(runtime.name)
    health_path = Path(os.getenv("SQRC_BOT_HEALTH_FILE", str(root / ".sqrc_bot_runtime" / "discord-gateway.json")))
    _write_gateway_health(health_path, "starting")
    alert_engine = AlertEngine(service, runtime_root, watch, feed=feed, channels=[])
    stream = AlpacaWebSocket(watch, alert_engine.on_event, feed=feed)
    worker = threading.Thread(target=stream.run, name="sqrc-alpaca-stream", daemon=True)
    intents = discord.Intents.none()
    intents.guilds = True
    message_content_enabled = message_content_opted_in()
    intents.messages = message_content_enabled
    intents.message_content = message_content_enabled
    loop_ref = {"loop": None}
    conversations = ConversationStore()

    def interaction_key(interaction):
        return (int(interaction.guild_id or 0), int(interaction.channel_id or 0), int(interaction.user.id))

    class SQRCClient(discord.Client):
        async def setup_hook(self):
            print("sqrc_discord_login=authenticated mode=query_only", flush=True)

        async def on_disconnect(self):
            _write_gateway_health(health_path, "reconnecting")
            print("sqrc_discord_gateway_reconnecting=true", flush=True)

        async def on_resumed(self):
            _write_gateway_health(health_path, "connected")
            print("sqrc_discord_gateway_resumed=true", flush=True)

    client = SQRCClient(intents=intents)
    tree = app_commands.CommandTree(client)

    async def gateway_health_worker():
        while not client.is_closed():
            _write_gateway_health(health_path, "connected" if client.is_ready() else "reconnecting")
            await asyncio.sleep(10)

    def audit_interaction(interaction, allowed: bool, phase: str):
        command_name = str((interaction.data or {}).get("name", "unknown"))
        if not allowed:
            audit = {"event": "denied_command_count"}
        elif phase == "connectivity_ok" and command_name == "status":
            audit = {"event": "acceptance_case", "case": "status", "result": "connectivity_ok"}
        elif command_name in {"analyze", "wave", "turtle", "quote", "report"} and phase in {
                "analysis_ok", "analysis_degraded", "quote_ok", "quote_degraded"}:
            options = (interaction.data or {}).get("options", [])
            ticker_value = next((item.get("value") for item in options
                                 if isinstance(item, dict) and item.get("name") == "ticker"), None)
            try:
                pair = (command_name, normalize_symbol(ticker_value)) if ticker_value else None
            except ValueError:
                pair = None
            accepted = {("analyze", "SPCX"), ("wave", "MU"), ("turtle", "TSLA"),
                        ("quote", "TSLA"), ("report", "MU")}
            if pair in accepted:
                audit = {"event": "acceptance_case", "case": f"{pair[0]}:{pair[1]}",
                         "result": phase}
                if phase in {"analysis_degraded", "quote_degraded"}:
                    audit["data_quality"] = "not_fresh_or_unavailable"
            else:
                audit = {"event": "other_command_count"}
        else:
            audit = {"event": "other_command_count"}
        print("sqrc_discord_audit=" + json.dumps(audit, ensure_ascii=False), flush=True)
        audit_path = os.getenv("SQRC_BOT_AUDIT_FILE", "").strip()
        if audit_path:
            with open(audit_path, "a", encoding="utf-8") as audit_file:
                audit_file.write(json.dumps(audit, ensure_ascii=False) + "\n")

    async def reject(interaction, message: str):
        if not interaction.response.is_done():
            await interaction.response.send_message(message, ephemeral=True)

    async def require_access(interaction) -> bool:
        allowed = _allowed(interaction, users, channels)
        audit_interaction(interaction, allowed, "authorized" if allowed else "denied")
        if allowed:
            return True
        await reject(interaction, authorization_failure_message(interaction, users, channels))
        return False

    async def archive_detailed_report(guild, ticker: str, card: dict, rendered: dict, report: str) -> str:
        """Persist a validated report only to the explicitly configured private channel."""
        if not report_archive_enabled or report_archive_store is None:
            return "disabled"
        try:
            channel = client.get_channel(report_archive_channel_id)
            if channel is None:
                channel = await client.fetch_channel(report_archive_channel_id)
            bot_uid = int(client.user.id) if getattr(client, "user", None) is not None else 0
            model_version = str(card.get("model_version") or os.getenv("SQRC_REPORT_MODEL_VERSION", "未单独标记"))

            def _make_embed(sym, safe_card, archived_text, mver, rid):
                emb = discord.Embed(
                    title=f"{sym} 四维量化分析报告 · {safe_card.get('as_of') or '日期未知'}",
                    description=archived_text[:3800],
                )
                emb.add_field(name="数据来源", value=str(safe_card.get("data_source") or "未知")[:1024], inline=True)
                emb.add_field(name="数据质量", value=str(safe_card.get("data_quality") or "未知")[:1024], inline=True)
                emb.add_field(name="模型版本", value=mver[:1024], inline=True)
                emb.set_footer(text=f"SQRC_REPORT_ID:{rid}")
                return emb

            def _make_file(src, filename):
                return discord.File(src, filename=filename) if filename else discord.File(src)

            outcome, _meta = await archive_report_payload(
                enabled=report_archive_enabled,
                store=report_archive_store,
                channel=channel,
                guild=guild,
                bot_user_id=bot_uid,
                executor_user_ids=users,
                reader_user_ids=archive_readers,
                ticker=ticker,
                card=card,
                rendered=rendered,
                report=report,
                model_version=model_version,
                allowed_source_prefixes=archive_allowed_sources,
                allowed_channel_types={discord.ChannelType.text, discord.ChannelType.news},
                embed_factory=_make_embed,
                file_factory=_make_file,
                allowed_mentions=discord.AllowedMentions.none(),
            )
            return outcome
        except (OSError, ValueError, TypeError, KeyError, AttributeError, sqlite3.Error, discord.DiscordException):
            return "failed"

    async def analyze_response(interaction, ticker: str, chart_kind: str | None = None):
        if not await require_access(interaction):
            return
        ticker = normalize_symbol(ticker)
        conversations.remember(interaction_key(interaction), "", "", ticker)
        await interaction.response.defer(ephemeral=PRIV, thinking=True)
        card, history = await asyncio.to_thread(service.analyze_with_history, ticker)
        await interaction.followup.send(append_sqm_result(render_text(card), root, ticker), ephemeral=PRIV)
        if card.get("result_status") != "snapshot" or card.get("data_quality") != "fresh" or not card.get("as_of"):
            audit_interaction(interaction, True, "analysis_degraded")
            return
        try:
            with tempfile.TemporaryDirectory(prefix="sqrc-bot-") as temp:
                rendered = await asyncio.to_thread(
                    render_card, service, ticker, Path(temp), card=card, history=history, include_4d_chart=False,
                )
                if not report_render_matches(card, rendered, verify_png=True):
                    audit_interaction(interaction, True, "analysis_degraded")
                    return
                paths = rendered["charts"]
                selected = paths if chart_kind is None else [paths[1 if chart_kind == "wave" else 2]]
                if len(selected) != (3 if chart_kind is None else 1):
                    audit_interaction(interaction, True, "analysis_degraded")
                    return
                for image in selected:
                    with discord.File(image) as upload:
                        await interaction.followup.send(file=upload, ephemeral=PRIV)
        except (OSError, ValueError, KeyError, discord.DiscordException):
            audit_interaction(interaction, True, "analysis_degraded")
            return
        audit_interaction(interaction, True, "analysis_ok")

    async def report_response(interaction: discord.Interaction, ticker: str):
        if not await require_access(interaction):
            return
        ticker = normalize_symbol(ticker)
        conversations.remember(interaction_key(interaction), "", "", ticker)
        await interaction.response.defer(ephemeral=PRIV, thinking=True)
        card, history = await asyncio.to_thread(service.analyze_with_history, ticker)
        report = with_current_snapshot_context(
            current_full_report(root, ticker, card.get("as_of")) or detailed_report(card), card,
        )
        report = append_sqm_result(report, root, ticker)
        for start in range(0, len(report), 1800):
            await interaction.followup.send(report[start:start + 1800], ephemeral=PRIV)
        if card.get("result_status") != "snapshot" or card.get("data_quality") != "fresh" or not card.get("as_of"):
            if report_archive_enabled:
                await interaction.followup.send("报告数据缺失或过期，因此未写入归档。", ephemeral=PRIV)
            audit_interaction(interaction, True, "analysis_degraded")
            return
        try:
            with tempfile.TemporaryDirectory(prefix="sqrc-report-") as temp:
                rendered = await asyncio.to_thread(
                    render_card, service, ticker, Path(temp), card=card, history=history, include_4d_chart=True,
                )
                charts = list(rendered.get("charts", []))
                if not report_snapshot_ready(card, charts) or not report_render_matches(card, rendered, verify_png=True):
                    audit_interaction(interaction, True, "analysis_degraded")
                    return
                for chart in charts:
                    with discord.File(chart) as attachment:
                        await interaction.followup.send(file=attachment, ephemeral=PRIV)
                archive_state = await archive_detailed_report(interaction.guild, ticker, card, rendered, report)
        except (OSError, ValueError, KeyError, discord.DiscordException):
            audit_interaction(interaction, True, "analysis_degraded")
            return
        if report_archive_enabled or archive_state != "disabled":
            await interaction.followup.send(_archive_status_notice(archive_state), ephemeral=PRIV)
        audit_interaction(interaction, True, "analysis_ok")

    async def analyze_cmd(interaction: discord.Interaction, ticker: str, detail: bool = True):
        if detail:
            await report_response(interaction, ticker)
        else:
            await analyze_response(interaction, ticker)

    async def report_cmd(interaction: discord.Interaction, ticker: str):
        await report_response(interaction, ticker)

    async def wave_cmd(interaction: discord.Interaction, ticker: str):
        await analyze_response(interaction, ticker, "wave")

    async def turtle_cmd(interaction: discord.Interaction, ticker: str):
        if not await require_access(interaction):
            return
        ticker = normalize_symbol(ticker)
        conversations.remember(interaction_key(interaction), "", "", ticker)
        await interaction.response.defer(ephemeral=PRIV, thinking=True)
        card, history = await asyncio.to_thread(service.analyze_with_history, ticker)
        states = card.get("turtle", {})
        lines = [render_text(card), f"{ticker} 海龟历史状态截至 {card.get('as_of')}（不是实际持仓）"]
        for name in ("S1", "S2"):
            state = states.get(name, {})
            lines.append(f"{name}：{state.get('event') or '无新事件'}；Units={state.get('units')}；N={state.get('N')}；止损={state.get('stop')}")
        lines.append("仅观察，不下单。")
        await interaction.followup.send("\n".join(lines), ephemeral=PRIV)
        if card.get("result_status") == "snapshot":
            with tempfile.TemporaryDirectory(prefix="sqrc-turtle-") as temp:
                rendered = await asyncio.to_thread(
                    render_card, service, ticker, Path(temp), card=card, history=history, include_4d_chart=False,
                )
                chart = Path(rendered["charts"][2]) if len(rendered.get("charts", [])) >= 3 else None
                if (chart is not None and report_render_matches(card, rendered, verify_png=True)
                        and card.get("data_quality") == "fresh" and card.get("as_of")):
                    with discord.File(chart) as upload:
                        await interaction.followup.send(file=upload, ephemeral=PRIV)
                    audit_interaction(interaction, True, "analysis_ok")
                else:
                    audit_interaction(interaction, True, "analysis_degraded")
        else:
            audit_interaction(interaction, True, "analysis_degraded")

    async def flow_cmd(interaction: discord.Interaction, ticker: str):
        if not await require_access(interaction):
            return
        ticker = normalize_symbol(ticker)
        conversations.remember(interaction_key(interaction), "", "", ticker)
        await interaction.response.defer(ephemeral=PRIV, thinking=True)
        card = await asyncio.to_thread(service.analyze, ticker)
        historical, sentiment = card.get("flow", {}), card.get("sentiment", {})
        provisional = alert_engine.flows[ticker].snapshot() if ticker in alert_engine.flows else {"status": "not_monitored"}
        values = historical.get("values", {})
        value_text = "；".join(f"{key}={value:,.0f}" for key, value in values.items() if value is not None) or "数值缺失"
        windows = historical.get("windows") or {}
        win_text = "；".join(
            f"{w}:大单{(d.get('大单净买') or 0) / 1e6:+.2f}M$/主动{(d.get('主动净流入') or 0) / 1e6:+.2f}M$"
            for w, d in windows.items() if isinstance(d, dict)
        ) or "无多周期累计"
        score = sentiment.get("score")
        live_turnover = provisional.get("turnover")
        live_active = provisional.get("active_tick_estimate")
        live_large = provisional.get("large_trade_tick_estimate")
        message = (f"{ticker} 资金与情绪监控\n"
                   f"日线资金：{historical.get('status')} · {historical.get('as_of') or '无日期'} · {value_text}"
                   f"（{historical.get('detail', '')}）\n"
                   f"多周期累计：{win_text}\n"
                   f"盘中 tick-rule 估算：{provisional.get('status')} · "
                   f"成交额={live_turnover if live_turnover is not None else '暂无'} · "
                   f"主动净额估算={live_active if live_active is not None else '暂无'} · "
                   f"大额逐笔估算={live_large if live_large is not None else '暂无'} · "
                   f"feed={provisional.get('feed') or '暂无'} · 事件 {provisional.get('last_event_at') or '暂无'} · "
                   f"接收 {provisional.get('last_received_at') or '暂无'}\n"
                   f"个股恐惧贪婪：{score if score is not None else '数据不足'} ({sentiment.get('label', '未知')}) · "
                   f"{sentiment.get('status')} · {sentiment.get('as_of') or '无日期'}\n"
                   "盘中方向不是机构净买卖，仅为未验证 tick-rule 观察；日线资金不是实时值。")
        await interaction.followup.send(message, ephemeral=PRIV)

    async def valuation_cmd(interaction: discord.Interaction, ticker: str):
        if not await require_access(interaction):
            return
        ticker = normalize_symbol(ticker)
        conversations.remember(interaction_key(interaction), "", "", ticker)
        await interaction.response.defer(ephemeral=PRIV, thinking=True)
        card = await asyncio.to_thread(service.analyze, ticker)
        await interaction.followup.send(format_valuation_summary(card), ephemeral=PRIV)

    async def anomalies_cmd(interaction: discord.Interaction, ticker: str):
        if not await require_access(interaction):
            return
        ticker = normalize_symbol(ticker)
        conversations.remember(interaction_key(interaction), "", "", ticker)
        await interaction.response.defer(ephemeral=PRIV, thinking=True)
        scan = await asyncio.to_thread(scan_eod_block_anomalies, reader, ticker)
        await interaction.followup.send(render_block_anomaly_report(scan), ephemeral=PRIV)

    async def quote_cmd(interaction: discord.Interaction, ticker: str):
        if not await require_access(interaction):
            return
        await interaction.response.defer(ephemeral=PRIV, thinking=True)
        card = await asyncio.to_thread(service.analyze, normalize_symbol(ticker))
        message = format_quote(card, ticker.upper())
        await interaction.followup.send(message, ephemeral=PRIV)
        fresh = card.get("result_status") == "snapshot" and card.get("data_quality") == "fresh" and bool(card.get("as_of"))
        audit_interaction(interaction, True, "quote_ok" if fresh else "quote_degraded")

    async def trend_cmd(interaction: discord.Interaction, ticker: str):
        if not await require_access(interaction):
            return
        await interaction.response.defer(ephemeral=PRIV, thinking=True)
        sym = normalize_symbol(ticker)
        c = await asyncio.to_thread(build_trend_card, root, sym)
        await interaction.followup.send(format_trend_card(c, sym), ephemeral=PRIV)
        audit_interaction(interaction, True, "trend_ok" if c else "trend_degraded")

    async def market_cmd(interaction: discord.Interaction):
        if not await require_access(interaction):
            return
        await analyze_response(interaction, "SPY")

    async def status_cmd(interaction: discord.Interaction):
        if not await require_access(interaction):
            return
        state = stream.snapshot()
        delivery = alert_engine.delivery_status()
        await interaction.response.send_message(
            f"行情流：{state['state']} · feed={state['actual_feed']} · 认证={state['authenticated']} · "
            f"订阅确认={state['subscription_acknowledged']} · 数据过期={state['data_delayed']} · "
            f"gap={state['gap_status']} · 事件时间={state['last_event_at'] or '暂无'} · 接收时间={state['last_received_at'] or '暂无'}\n"
            f"队列={state['event_queue_depth']} · 丢弃={state['events_dropped']} · 最大处理延迟={state['max_processing_lag_seconds']:.2f}s\n"
            f"Discord告警待投递={delivery['pending']} · 失败={delivery['failed']}\n"
            f"报告归档={'已启用' if report_archive_enabled else '未启用'}；"
            f"运行模式={'只读查询（未启动行情流/告警）' if query_only else '实时观察'}；"
            f"自选标的：{', '.join(watch[:40])}；没有可验证事件时不发方向预警。", ephemeral=True)
        audit_interaction(interaction, True, "connectivity_ok")

    async def ask_cmd(interaction: discord.Interaction, question: str):
        if not await require_access(interaction):
            return
        key = interaction_key(interaction)
        default = conversations.last_ticker(key)
        mode, ticker = parse_chinese_query(question, default)
        if mode == "clear":
            conversations.clear(key)
            return await interaction.response.send_message("本账号在当前频道的临时上下文已清除。", ephemeral=True)
        if mode == "clarify":
            return await interaction.response.send_message("检测到多个股票代码，请一次指定一个标的再查询。", ephemeral=True)
        if ticker:
            conversations.remember(key, question, "", ticker)
        if mode == "help":
            return await interaction.response.send_message(
                "可问：分析MU、MU现在处于第几浪、看TSLA海龟、看MU主力资金和情绪、MU估值、TSLA期权大单异常、MU报价、查看连接状态。"
                "这是本地规则路由，不是有上下文的 AI 对话。", ephemeral=True)
        if mode == "status":
            return await status_cmd(interaction)
        if mode == "market":
            return await market_cmd(interaction)
        if not ticker:
            return await interaction.response.send_message("请提供股票代码。当前不会用其他用户的股票上下文。", ephemeral=True)
        if mode == "flow":
            return await flow_cmd(interaction, ticker)
        if mode == "valuation":
            return await valuation_cmd(interaction, ticker)
        if mode == "anomaly":
            return await anomalies_cmd(interaction, ticker)
        if mode == "report":
            return await report_response(interaction, ticker)
        if mode == "quote":
            return await quote_cmd(interaction, ticker)
        if mode == "wave":
            return await wave_cmd(interaction, ticker)
        if mode == "turtle":
            return await turtle_cmd(interaction, ticker)
        return await analyze_cmd(interaction, ticker)

    async def handle_free_chat(message):
        """Only authorized explicit mentions/replies in a private allowlisted channel."""
        if not message_content_enabled or message.author.bot or message.webhook_id or message.guild is None:
            return
        uid, cid, gid = int(message.author.id), int(message.channel.id), int(message.guild.id)
        try:
            private_channel = message.channel.permissions_for(message.guild.default_role).view_channel is False
        except (AttributeError, TypeError):
            return
        if not private_channel or uid not in users or cid not in channels:
            return
        bot_id = int(client.user.id) if client.user else 0
        content = str(message.content or "")
        mentioned = bool(bot_id and re.search(rf"<@!?{bot_id}>", content))
        replied = False
        reference = getattr(message, "reference", None)
        if reference and getattr(reference, "message_id", None):
            referenced = getattr(reference, "resolved", None)
            if referenced is None:
                try:
                    referenced = await message.channel.fetch_message(reference.message_id)
                except (discord.DiscordException, OSError):
                    referenced = None
            replied = bool(referenced and getattr(getattr(referenced, "author", None), "id", None) == bot_id)
        if not may_handle_message(user_id=uid, channel_id=cid, guild_id=gid,
                                  is_bot=message.author.bot, private_channel=private_channel,
                                  addressed_to_bot=(mentioned or replied), users=users, channels=channels):
            return
        if mentioned:
            content = re.sub(rf"<@!?{bot_id}>", " ", content).strip()
        content = (content or "请分析")[:800]
        key = (gid, cid, uid)
        try:
            intent = validate_intent(parse_intent(content, conversations.last_ticker(key)))
        except ValueError:
            return
        if intent.tool == "clear":
            conversations.clear(key)
            await reply_out(message, content="本频道本账号的临时对话上下文已清除。", allowed_mentions=discord.AllowedMentions.none())
            return
        if intent.tool == "clarify":
            await reply_out(message, content="检测到多个股票代码，请一次指定一个标的再查询。", allowed_mentions=discord.AllowedMentions.none())
            return
        if not conversations.allow_request(key):
            return
        if intent.tool == "help":
            response = "可以直接问：分析特斯拉、它现在第几浪、有没有大单买入、估值怎么样、期权大单异动、给我详细报告。结果来自现有只读模块；缺失数据会标明不可用。"
            await reply_out(message, content=response, allowed_mentions=discord.AllowedMentions.none())
            conversations.remember(key, content, response)
            return
        ticker = intent.ticker
        if intent.tool in {"analyze", "report", "trend", "wave", "turtle", "flow", "valuation", "anomaly", "quote"} and not ticker:
            response = "请先说股票代码或名称，例如“分析特斯拉”。我不会跨账号或频道猜测标的。"
            await reply_out(message, content=response, allowed_mentions=discord.AllowedMentions.none())
            conversations.remember(key, content, response)
            return
        attachments = []
        archive_notice = ""
        try:
            if intent.tool == "status":
                response = "SQRC 机器人当前只提供仓库日线快照查询；此聊天未启动实时行情流或预警。"
            elif intent.tool == "market":
                card = await asyncio.to_thread(service.analyze, "SPY")
                response = render_text(card)
            elif intent.tool == "trend":
                sym = normalize_symbol(ticker)
                response = format_trend_card(await asyncio.to_thread(build_trend_card, root, sym), sym)
            elif intent.tool == "anomaly":
                scan = await asyncio.to_thread(scan_eod_block_anomalies, reader, normalize_symbol(ticker))
                response = render_block_anomaly_report(scan)
            else:
                norm_ticker = normalize_symbol(ticker)
                card, history = await asyncio.to_thread(service.analyze_with_history, norm_ticker)
                is_detailed_flow = intent.tool in {"report", "analyze"}
                if is_detailed_flow:
                    response = with_current_snapshot_context(
                        current_full_report(root, norm_ticker, card.get("as_of")) or detailed_report(card), card,
                    )
                elif intent.tool == "valuation":
                    response = format_valuation_summary(card)
                elif intent.tool == "wave":
                    wave = card.get("elliott", {})
                    response = f"{norm_ticker} 波浪：{wave.get('label') or '数据不足'}；方向 {wave.get('direction') or '不足'}；暂定={wave.get('provisional', '未知')}。截至 {card.get('as_of') or '未知'}，仓库日线快照，非实时。"
                elif intent.tool == "turtle":
                    states = card.get("turtle", {})
                    response = f"{norm_ticker} 海龟 S1/S2（历史模型状态，非持仓）：" + "；".join(f"{name} 事件={states.get(name, {}).get('event') or '无新事件'}，止损={states.get(name, {}).get('stop') or '数据不足'}" for name in ("S1", "S2")) + f"。截至 {card.get('as_of') or '未知'}。"
                elif intent.tool == "flow":
                    flow, sentiment = card.get("flow", {}), card.get("sentiment", {})
                    values = flow.get("values", {})
                    detail = "；".join(f"{name}={value:,.0f}" for name, value in values.items() if value is not None) or "日线资金字段不足"
                    response = (f"{norm_ticker} 资金/情绪：日线资金 {flow.get('status')}，截至 {flow.get('as_of') or '未知'}；{detail}。"
                                f"情绪 {sentiment.get('score') if sentiment.get('score') is not None else '数据不足'} ({sentiment.get('label', '未知')})，截至 {sentiment.get('as_of') or '未知'}。"
                                "盘中逐笔大单未在此查询，不能判断实时大单买入。")
                elif intent.tool == "quote":
                    response = format_quote(card, norm_ticker)
                else:
                    response = render_text(card)
                response = append_sqm_result(response, root, norm_ticker)
                if card.get("result_status") == "snapshot" and intent.tool in {"report", "wave", "turtle", "analyze"}:
                    with tempfile.TemporaryDirectory(prefix="sqrc-chat-") as temp:
                        rendered = await asyncio.to_thread(
                            render_card, service, norm_ticker, Path(temp),
                            card=card, history=history, include_4d_chart=is_detailed_flow,
                        )
                        charts = list(rendered.get("charts", []))
                        if is_detailed_flow:
                            indices = list(range(len(charts)))
                        elif intent.tool == "wave":
                            indices = [1] if len(charts) > 1 else []
                        else:
                            indices = [2] if len(charts) > 2 else []
                        import shutil
                        for index in indices:
                            target = runtime_root / f"chat-{gid}-{cid}-{uid}-{uuid.uuid4().hex}-{index}.png"
                            shutil.copyfile(charts[index], target)
                            attachments.append(target)
                        if is_detailed_flow:
                            if card.get("data_quality") == "fresh" and card.get("as_of") and report_render_matches(card, rendered, verify_png=True):
                                state = await archive_detailed_report(message.guild, norm_ticker, card, rendered, response)
                                if report_archive_enabled or state != "disabled":
                                    archive_notice = _archive_status_notice(state)
                            elif report_archive_enabled:
                                archive_notice = "报告数据缺失或过期，因此未写入归档。"
            for start in range(0, len(response), 1800):
                await reply_out(message, content=response[start:start + 1800], allowed_mentions=discord.AllowedMentions.none())
            for image in attachments:
                if Path(image).is_file():
                    with discord.File(image) as upload:
                        await reply_out(message, file=upload, allowed_mentions=discord.AllowedMentions.none())
                    Path(image).unlink(missing_ok=True)
            if archive_notice:
                await reply_out(message, content=archive_notice, allowed_mentions=discord.AllowedMentions.none())
            conversations.remember(key, content, response, ticker)
        except (discord.DiscordException, OSError, ValueError, KeyError) as exc:
            for image in attachments:
                Path(image).unlink(missing_ok=True)
            print("sqrc_discord_chat_error=" + type(exc).__name__, flush=True)

    @client.event
    async def on_message(message):
        await handle_free_chat(message)

    commands = [
        app_commands.Command(name="analyze", description="默认输出四维详细报告与图表（可设 detail=False 返回简卡）", callback=analyze_cmd),
        app_commands.Command(name="report", description="显示只读四维深度报告、图表并执行授权归档", callback=report_cmd),
        app_commands.Command(name="wave", description="显示艾略特标签与确认拐点图", callback=wave_cmd),
        app_commands.Command(name="turtle", description="显示海龟 S1/S2 状态与图", callback=turtle_cmd),
        app_commands.Command(name="flow", description="查看多周期主力资金快照和情绪", callback=flow_cmd),
        app_commands.Command(name="valuation", description="查看 SEC PIT 财报质量与价值因子快照", callback=valuation_cmd),
        app_commands.Command(name="anomalies", description="查看股票大单、期权异动与价量异常观察（标明实时状态）", callback=anomalies_cmd),
        app_commands.Command(name="quote", description="查看最近仓库日线收盘（短卡，非实时报价）", callback=quote_cmd),
        app_commands.Command(name="trend", description="趋势卡：价格、Bullish/Bearish Trend、EWT、20/60/200DMA", callback=trend_cmd),
        app_commands.Command(name="market", description="查看 SPY 和大盘日线分析", callback=market_cmd),
        app_commands.Command(name="status", description="查看 feed、时延、归档与断线状态", callback=status_cmd),
        app_commands.Command(name="ask", description="本地中文规则路由查询，不调用 AI", callback=ask_cmd),
    ]
    for command in commands:
        tree.add_command(command)

    delivery_lock = asyncio.Lock()

    async def deliver_pending():
        async with delivery_lock:
            for key, channel_key, alert, _attempts in alert_engine.pending_deliveries():
                try:
                    channel = client.get_channel(int(channel_key))
                    if channel is None:
                        channel = await client.fetch_channel(int(channel_key))
                    await channel.send(render_alert(alert))
                except (discord.DiscordException, OSError, ValueError) as exc:
                    alert_engine.acknowledge_delivery(key, channel_key, type(exc).__name__)
                else:
                    alert_engine.acknowledge_delivery(key, channel_key)

    async def delivery_worker():
        while not client.is_closed():
            await deliver_pending()
            await asyncio.sleep(10)

    def on_ready_start():
        loop_ref["loop"] = asyncio.get_running_loop()

    @client.event
    async def on_ready():
        on_ready_start()
        if query_only and not getattr(client, "_query_commands_synced", False):
            try:
                guild_ids = set()
                accessible_channels = 0
                for channel_id in sorted(channels):
                    channel = await client.fetch_channel(channel_id)
                    guild = getattr(channel, "guild", None)
                    if guild is not None:
                        guild_ids.add(guild.id)
                        accessible_channels += 1
                if not guild_ids or accessible_channels != len(channels):
                    raise RuntimeError("机器人未能读取全部白名单频道。")
                for guild_id in sorted(guild_ids):
                    guild = discord.Object(id=guild_id)
                    tree.copy_global_to(guild=guild)
                    synced = await tree.sync(guild=guild)
                    print(f"sqrc_discord_commands_registered guild_commands={len(synced)}", flush=True)
                client._query_commands_synced = True
                print(f"sqrc_discord_ready=true mode=query_only guilds={len(guild_ids)} channels_verified={accessible_channels}", flush=True)
                print(f"sqrc_discord_identity_verified={client.user is not None}", flush=True)
            except Exception as exc:
                print(f"sqrc_discord_ready=false mode=query_only error={type(exc).__name__}", flush=True)
                await client.close()
                return
        _write_gateway_health(health_path, "connected")
        print("sqrc_discord_gateway_connected=true mode=query_only", flush=True)
        if not getattr(client, "_gateway_health_task_started", False):
            client._gateway_health_task_started = True
            asyncio.create_task(gateway_health_worker())
        if duration_minutes > 0 and not getattr(client, "_shutdown_scheduled", False):
            client._shutdown_scheduled = True
            asyncio.get_running_loop().call_later(duration_minutes * 60, lambda: asyncio.create_task(client.close()))

    def route_event(event: dict):
        alerts = alert_engine.on_event(event)
        if alerts:
            loop = loop_ref.get("loop")
            if loop and not loop.is_closed():
                loop.call_soon_threadsafe(lambda: asyncio.create_task(deliver_pending()))

    alert_engine.service = service
    stream.on_event = route_event
    try:
        client.run(token, log_handler=None)
    finally:
        _write_gateway_health(health_path, "stopped")
        if worker.is_alive():
            worker.join(timeout=5)
        runtime.cleanup()
