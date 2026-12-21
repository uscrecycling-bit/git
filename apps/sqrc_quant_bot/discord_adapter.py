"""Discord slash-command adapter. Requires explicit user/channel allowlists."""
from __future__ import annotations

import asyncio
import os
import tempfile
import threading
from pathlib import Path

from .alerts import AlertEngine, render_alert
from .analysis import AnalysisService, render_text
from .charting import render_card
from .data import RepositoryReader
from .stream import AlpacaWebSocket


def parse_chinese_query(query: str, default_ticker: str = "") -> tuple[str, str]:
    """Map a narrow command vocabulary to read-only tools; never accepts code/URLs."""
    text = query.strip()
    words = text.upper().replace("。", " ").replace("，", " ").split()
    ticker = next((w.replace(".", "-") for w in words if 1 <= len(w) <= 10 and w.isascii()
                   and w[0].isalpha() and all(c.isalnum() or c in "-." for c in w)), default_ticker)
    if any(w in text for w in ("波浪", "浪形", "浪图")):
        return "wave", ticker
    if any(w in text for w in ("海龟", "S1", "S2", "止损", "突破")):
        return "turtle", ticker
    if any(w in text for w in ("状态", "数据源", "连接", "延迟")):
        return "status", ""
    if any(w in text for w in ("资金", "主力", "恐惧贪婪", "情绪")):
        return "flow", ticker
    if any(w in text for w in ("大盘", "市场")):
        return "market", ""
    return ("analyze", ticker) if ticker else ("help", "")


def _ids(name: str) -> set[int]:
    out = set()
    for value in os.getenv(name, "").split(","):
        value = value.strip()
        if value.isdigit():
            out.add(int(value))
    return out


def run_discord_bot(root: Path | None = None) -> None:
    """Run a persistent private bot; no LLM or broker/order client is loaded."""
    import discord
    from discord import app_commands

    root = Path(root or RepositoryReader().root)
    token = os.getenv("SQRC_DISCORD_BOT_TOKEN", "").strip()
    users, channels = _ids("SQRC_DISCORD_USER_IDS"), _ids("SQRC_DISCORD_CHANNEL_IDS")
    if not token:
        raise RuntimeError("缺少 SQRC_DISCORD_BOT_TOKEN；请在本机 Secret 环境变量设置。")
    if not users and not channels:
        raise RuntimeError("请至少配置 SQRC_DISCORD_USER_IDS 或 SQRC_DISCORD_CHANNEL_IDS 白名单。")
    reader = RepositoryReader(root)
    service = AnalysisService(reader)
    watch = sorted(set(reader.watchlist()) | {"MU", "SPCX", "TSLA", "VST"})
    intents = discord.Intents.none()
    class SQRCClient(discord.Client):
        async def setup_hook(self):
            await tree.sync()

    client = SQRCClient(intents=intents)
    tree = app_commands.CommandTree(client)
    output_dir = Path(os.getenv("SQRC_BOT_OUTPUT", str(root / ".sqrc_bot_runtime")))
    allow_alert_channels = channels

    def allowed(interaction) -> bool:
        return (interaction.user.id in users if users else False) or (interaction.channel_id in channels if channels else False)

    async def reject(interaction):
        if not interaction.response.is_done():
            await interaction.response.send_message("此命令未获授权。", ephemeral=True)

    async def reply_card(interaction, ticker: str, mode: str):
        card = service.analyze(ticker)
        await interaction.response.send_message(render_text(card), ephemeral=True)
        if card.get("result_status") != "snapshot":
            return
        with tempfile.TemporaryDirectory(prefix="sqrc-bot-") as temp:
            rendered = render_card(service, ticker, Path(temp))
            for image in rendered["charts"]:
                await interaction.followup.send(file=discord.File(image), ephemeral=True)

    async def analyze_cmd(interaction: discord.Interaction, ticker: str):
        if not allowed(interaction):
            return await reject(interaction)
        await reply_card(interaction, ticker, "analyze")

    async def wave_cmd(interaction: discord.Interaction, ticker: str):
        if not allowed(interaction):
            return await reject(interaction)
        card = service.analyze(ticker)
        await interaction.response.send_message(render_text(card), ephemeral=True)
        if card.get("result_status") == "snapshot":
            with tempfile.TemporaryDirectory(prefix="sqrc-wave-") as temp:
                rendered = render_card(service, ticker, Path(temp))
                await interaction.followup.send(file=discord.File(rendered["charts"][1]), ephemeral=True)

    async def turtle_cmd(interaction: discord.Interaction, ticker: str):
        if not allowed(interaction):
            return await reject(interaction)
        card = service.analyze(ticker)
        if card.get("result_status") != "snapshot":
            return await interaction.response.send_message(render_text(card), ephemeral=True)
        states = card["turtle"]
        lines = [f"{ticker.upper()} 海龟历史快照 {card['as_of']}（模型状态，不是实际持仓）"]
        for name in ("S1", "S2"):
            s = states.get(name, {})
            lines.append(f"{name}：{s.get('event') or '无新事件'}；Units={s.get('units')}；N={s.get('N')}；止损={s.get('stop')}")
        lines.append("只作观察，不下单。")
        await interaction.response.send_message("\n".join(lines), ephemeral=True)
        with tempfile.TemporaryDirectory(prefix="sqrc-turtle-") as temp:
            rendered = render_card(service, ticker, Path(temp))
            await interaction.followup.send(file=discord.File(rendered["charts"][1]), ephemeral=True)

    async def flow_cmd(interaction: discord.Interaction, ticker: str):
        if not allowed(interaction):
            return await reject(interaction)
        ticker = ticker.upper().replace(".", "-")
        card = service.analyze(ticker)
        historical = card.get("flow", {})
        sentiment = card.get("sentiment", {})
        live = alert_engine.flows.get(ticker)
        provisional = live.snapshot() if live else {"status": "not_monitored", "last_event_at": None}
        values = historical.get("values", {})
        value_text = "；".join(f"{k}={v:,.0f}" for k, v in values.items() if v is not None) or "数值缺失"
        score = sentiment.get("score")
        message = (f"{ticker} 资金与情绪监控\n"
                   f"日线资金：{historical.get('status')} · {historical.get('as_of') or '无日期'} · "
                   f"{value_text}（{historical.get('detail', '')}）\n"
                   f"盘中资金估算：{provisional.get('status')} · 成交额={provisional.get('turnover', 0):,.0f} · "
                   f"tick-rule 主动净额={provisional.get('active_tick_net', 0):,.0f} · "
                   f"大单估算={provisional.get('large_order_net', 0):,.0f} · "
                   f"截至 {provisional.get('last_event_at') or '暂无'}\n"
                   f"个股恐惧贪婪：{score if score is not None else '数据不足'} "
                   f"({sentiment.get('label', '未知')}) · {sentiment.get('status')} · {sentiment.get('as_of') or '无日期'}\n"
                   "盘中方向是未验证的 tick-rule 观察值；每日汇总不是实时资金。以上不构成交易信号。")
        await interaction.response.send_message(message, ephemeral=True)

    async def market_cmd(interaction: discord.Interaction):
        if not allowed(interaction):
            return await reject(interaction)
        card = service.analyze("SPY")
        await interaction.response.send_message(render_text(card), ephemeral=True)

    async def status_cmd(interaction: discord.Interaction):
        if not allowed(interaction):
            return await reject(interaction)
        state = stream.snapshot()
        await interaction.response.send_message(
            f"行情流：{state['state']} · feed={state['feed']} · 授权={state['authorized']} · 最近事件={state['last_event_at'] or '暂无'} · 重连={state['reconnects']}\n"
            f"自选标的：{', '.join(watch[:40])}；超出只显示前 40 个。\n"
            f"数据快照来自仓库文件；没有实时授权时不会标为实时。", ephemeral=True)

    async def ask_cmd(interaction: discord.Interaction, question: str):
        if not allowed(interaction):
            return await reject(interaction)
        mode, ticker = parse_chinese_query(question)
        if mode == "help":
            return await interaction.response.send_message("可问：分析 MU、看 MU 波浪、看 TSLA 海龟、查看大盘、连接状态。当前按固定规则解析，不调用外部 AI。", ephemeral=True)
        if mode == "status":
            return await status_cmd(interaction)
        if mode == "market":
            return await market_cmd(interaction)
        if mode == "flow":
            return await flow_cmd(interaction, ticker)
        if not ticker:
            return await interaction.response.send_message("请在问题中提供股票代码。", ephemeral=True)
        if mode == "wave":
            return await wave_cmd(interaction, ticker)
        if mode == "turtle":
            return await turtle_cmd(interaction, ticker)
        return await analyze_cmd(interaction, ticker)

    tree.add_command(app_commands.Command(name="analyze", description="显示技术、资金、情绪和模型快照", callback=analyze_cmd))
    tree.add_command(app_commands.Command(name="wave", description="显示艾略特波浪编码和实际图", callback=wave_cmd))
    tree.add_command(app_commands.Command(name="turtle", description="显示海龟 S1/S2 状态与图", callback=turtle_cmd))
    tree.add_command(app_commands.Command(name="flow", description="查看主力资金和恐惧贪婪监控", callback=flow_cmd))
    tree.add_command(app_commands.Command(name="market", description="显示大盘和恐惧贪婪快照", callback=market_cmd))
    tree.add_command(app_commands.Command(name="status", description="查看行情授权、延迟和服务状态", callback=status_cmd))
    tree.add_command(app_commands.Command(name="ask", description="用中文查询股票和模型状态", callback=ask_cmd))

    loop_ref = {"loop": None}
    alert_engine = AlertEngine(service, root, watch)

    async def send_alert(alert: dict):
        if loop_ref["loop"] is None:
            return
        for channel_id in allow_alert_channels:
            channel = client.get_channel(channel_id)
            if channel is not None:
                try:
                    await channel.send(render_alert(alert))
                except (discord.DiscordException, OSError):
                    pass

    def on_event(event: dict):
        alerts = alert_engine.on_event(event)
        if loop_ref["loop"] is not None:
            for alert in alerts:
                loop_ref["loop"].call_soon_threadsafe(asyncio.create_task, send_alert(alert))

    feed = os.getenv("SQRC_ALPACA_FEED", "sip").strip().lower()
    stream = AlpacaWebSocket(watch, on_event, feed=feed)
    worker = threading.Thread(target=stream.run, name="sqrc-alpaca-stream", daemon=True)

    @client.event
    async def on_ready():
        loop_ref["loop"] = asyncio.get_running_loop()
        if not worker.is_alive():
            worker.start()
        print("SQRC Bot ready; data authorization and stream state remain reported separately.")

    try:
        client.run(token, log_handler=None)
    finally:
        stream.stop()
        if worker.is_alive():
            worker.join(timeout=5)

