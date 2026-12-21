"""SQRC AI Quant Bot CLI and optional Discord gateway service."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from apps.sqrc_quant_bot.analysis import AnalysisService, render_text
from apps.sqrc_quant_bot.charting import build_dashboard, render_card
from apps.sqrc_quant_bot.data import RepositoryReader, normalize_symbol
from apps.sqrc_quant_bot.stream import FEEDS, AlpacaWebSocket
from apps.sqrc_quant_bot.replay import replay_turtle_states


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only SQRC quantitative research bot")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("analyze", "wave", "turtle"):
        cmd = sub.add_parser(name)
        cmd.add_argument("ticker")
        cmd.add_argument("--chart", action="store_true")
    replay = sub.add_parser("replay", help="offline historical Turtle state replay; no fills/orders")
    replay.add_argument("ticker")
    replay.add_argument("--system", choices=("S1", "S2"), default="S1")
    dash = sub.add_parser("dashboard")
    dash.add_argument("--symbols", nargs="+", default=[])
    dash.add_argument("--out", default=os.getenv("SQRC_BOT_OUTPUT", str(ROOT / ".sqrc_bot_runtime")))
    sub.add_parser("status")
    probe = sub.add_parser("check-feeds", help="read-only WS authorization probe; does not subscribe to symbols")
    probe.add_argument("--feeds", nargs="+", choices=sorted(FEEDS), default=["sip", "boats", "overnight"])
    discord = sub.add_parser("discord")
    discord.add_argument("--root", default=str(ROOT))
    discord.add_argument("--enable-live-alerts", action="store_true",
                         help="explicitly enable Alpaca stream and alert delivery; default is read-only query mode")
    discord.add_argument("--duration-minutes", type=int, default=0,
                         help="stop after N minutes (0 means run until stopped)")
    args = parser.parse_args(argv)
    reader = RepositoryReader(ROOT)
    service = AnalysisService(reader)
    if args.command in {"analyze", "wave", "turtle"}:
        ticker = normalize_symbol(args.ticker)
        card = service.analyze(ticker)
        print(render_text(card))
        if args.chart and card.get("result_status") == "snapshot":
            result = render_card(service, ticker, ROOT / ".sqrc_bot_runtime" / "cards")
            print("图表：" + ", ".join(result["charts"]))
        return 0 if card.get("result_status") == "snapshot" else 2
    if args.command == "replay":
        ticker = normalize_symbol(args.ticker)
        dataset = reader.history(ticker)
        if dataset.frame is None:
            print(f"{ticker}: {dataset.detail} ({dataset.status})")
            return 2
        events = replay_turtle_states(dataset.frame, args.system)
        print(json.dumps({"ticker": ticker, "system": args.system, "source": dataset.source,
                          "as_of": dataset.as_of, "historical_state_events": events,
                          "fills": [], "orders": [], "status": "offline_observation_only"},
                         ensure_ascii=False, indent=2, default=str))
        return 0
    if args.command == "dashboard":
        symbols = [normalize_symbol(t) for t in args.symbols] or reader.watchlist() or ["MU", "SPCX", "TSLA", "VST"]
        target = build_dashboard(service, symbols, Path(args.out))
        print(target)
        return 0
    if args.command == "status":
        state = {"credential_variables_present": AlpacaWebSocket.credentials_present(),
                 "feed_configured": os.getenv("SQRC_ALPACA_FEED", "sip"),
                 "known_feeds": sorted(FEEDS), "discord_token_present": bool(os.getenv("SQRC_DISCORD_BOT_TOKEN")),
                 "watchlist_count": len(reader.watchlist()), "read_only": True,
                 "latest_repository_snapshot": {t: {"as_of": reader.history(t).as_of,
                                                       "data_quality": reader.history(t).status}
                                                 for t in ("MU", "SPCX", "TSLA", "VST")}}
        print(json.dumps(state, ensure_ascii=False, indent=2))
        return 0
    if args.command == "check-feeds":
        if not AlpacaWebSocket.credentials_present():
            print("无法核验：本环境未配置现有 Alpaca 凭据。未改订阅、未尝试登录。")
            return 2
        from apps.sqrc_quant_bot.stream import probe_feed
        result = {feed: probe_feed(feed) for feed in args.feeds}
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if all(x.get("authorized") for x in result.values()) else 1
    if args.command == "discord":
        from apps.sqrc_quant_bot.discord_adapter import run_discord_bot
        if not 0 <= args.duration_minutes <= 60:
            parser.error("--duration-minutes must be between 0 and 60")
        run_discord_bot(Path(args.root), live_alerts=args.enable_live_alerts,
                        duration_minutes=args.duration_minutes)
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

