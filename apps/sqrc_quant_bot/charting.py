"""K-line, Elliott and Turtle charts rendered from explicit repository snapshots."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .analysis import AnalysisService, render_text
from .data import normalize_symbol


def _draw_ohlc(ax, frame: pd.DataFrame, width: float = 0.62) -> None:
    from matplotlib.patches import Rectangle
    for idx, (_, row) in enumerate(frame.iterrows()):
        up = float(row["Close"]) >= float(row["Open"])
        color = "#16a34a" if up else "#dc2626"
        ax.vlines(idx, row["Low"], row["High"], color=color, linewidth=.7)
        bottom = min(float(row["Open"]), float(row["Close"]))
        height = max(abs(float(row["Close"]) - float(row["Open"])), .00001)
        ax.add_patch(Rectangle((idx - width / 2, bottom), width, height,
                               facecolor=color, edgecolor=color, linewidth=.5))


def render_card(service: AnalysisService, ticker: str, output_dir: Path) -> dict:
    ticker = normalize_symbol(ticker)
    card = service.analyze(ticker)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if card.get("result_status") != "snapshot":
        return {"card": card, "text": render_text(card), "charts": []}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    history = service.reader.history(ticker).frame
    from .analysis import indicators
    d, _ = indicators(history)
    x = d.tail(260).copy()
    source = card.get("data_source", "unknown")
    change = card.get("change_pct")
    change_text = "变化率不足" if change is None else f"{change:+.2%}"
    chart_paths: list[Path] = []

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1]})
    price_ax, volume_ax = axes
    _draw_ohlc(price_ax, x)
    for col, color in (("SMA20", "#2563eb"), ("SMA60", "#f59e0b"), ("SMA200", "#7c3aed")):
        if col in x:
            price_ax.plot(range(len(x)), x[col], label=col, color=color, linewidth=.9)
    price_ax.set_title(f"{ticker} · OHLC K 线 · 收盘 {card['as_of']} · 日变化 {change_text}\n来源 {source} · {card.get('data_quality')}")
    price_ax.legend(loc="upper left", ncol=4, fontsize=8)
    price_ax.grid(alpha=.25)
    volume_ax.bar(range(len(x)), x["Volume"], color="#64748b", width=.65)
    if "VOL20" in x:
        volume_ax.plot(range(len(x)), x["VOL20"], color="#e11d48", linewidth=.9, label="20-session average")
    volume_ax.legend(loc="upper left", fontsize=8)
    step = max(1, len(x) // 8)
    ticks = list(range(0, len(x), step))
    volume_ax.set_xticks(ticks, [x.index[i].strftime("%Y-%m-%d") for i in ticks], rotation=30, ha="right")
    volume_ax.grid(alpha=.2)
    fig.tight_layout()
    price_path = output_dir / f"{ticker}-price.png"
    fig.savefig(price_path, dpi=120)
    plt.close(fig)
    chart_paths.append(price_path)

    fig, ax = plt.subplots(figsize=(12, 5))
    _draw_ohlc(ax, x)
    pivots = card.get("elliott", {}).get("pivots")
    if isinstance(pivots, pd.DataFrame) and not pivots.empty:
        for pivot in pivots.itertuples():
            pos = int(pivot.pos)
            if pos >= len(history):
                continue
            pivot_date = history.index[pos]
            if pivot_date < x.index[0]:
                continue
            x_pos = len(x) - 1 - int((x.index > pivot_date).sum())
            mark, color = ("^", "#dc2626") if pivot.kind == "H" else ("v", "#16a34a")
            ax.scatter([x_pos], [float(pivot.price)], marker=mark, color=color, s=35)
            confirm_pos = int(pivot.confirm)
            if 0 <= confirm_pos < len(history):
                confirm_date = history.index[confirm_pos]
                if confirm_date >= x.index[0]:
                    confirm_x = len(x) - 1 - int((x.index > confirm_date).sum())
                    confirm_close = float(history["Close"].iloc[confirm_pos])
                    ax.plot([x_pos, confirm_x], [float(pivot.price), confirm_close], color=color,
                            linewidth=.65, linestyle="--", alpha=.7)
                    ax.scatter([confirm_x], [confirm_close], marker="x", color=color, s=18)
            confirm_label = (history.index[confirm_pos].strftime("%Y-%m-%d")
                             if 0 <= confirm_pos < len(history) else "unknown")
            ax.annotate(f"{pivot.kind} confirmed {confirm_label}", (x_pos, float(pivot.price)),
                        fontsize=6, xytext=(3, 4), textcoords="offset points")
    wave = card.get("elliott", {})
    ax.set_title(f"{ticker} · Elliott {wave.get('label') or '数据不足'} · provisional={wave.get('provisional')} · weak={wave.get('weak')}\n"
                 "Markers show confirmed ZigZag pivots; alternate count is not produced by the existing module.\n"
                 f"Source {source} · daily close {card['as_of']}")
    ax.set_xticks(range(0, len(x), max(1, len(x) // 8)),
                  [x.index[i].strftime("%Y-%m-%d") for i in range(0, len(x), max(1, len(x) // 8))],
                  rotation=30, ha="right")
    ax.grid(alpha=.25)
    fig.tight_layout()
    wave_path = output_dir / f"{ticker}-elliott.png"
    fig.savefig(wave_path, dpi=120)
    plt.close(fig)
    chart_paths.append(wave_path)

    fig, ax = plt.subplots(figsize=(12, 5))
    _draw_ohlc(ax, x)
    palette = {"S1": "#f59e0b", "S2": "#8b5cf6"}
    for system, color in palette.items():
        state = card.get("turtle", {}).get(system, {})
        for field, label, style in (("entry_high", "entry", ":"), ("exit_low", "exit", "-."), ("stop", "stop", "--")):
            value = state.get(field)
            if value is not None and pd.notna(value):
                ax.axhline(float(value), color=color, linestyle=style, linewidth=1,
                           label=f"{system} {label} ({float(value):.2f})")
    ax.set_title(f"{ticker} · Turtle S1/S2 levels · daily close {card['as_of']}\nSource {source} · state is historical model output, not a live position")
    if ax.lines:
        ax.legend(loc="upper left", ncol=3, fontsize=8)
    ax.set_xticks(range(0, len(x), max(1, len(x) // 8)),
                  [x.index[i].strftime("%Y-%m-%d") for i in range(0, len(x), max(1, len(x) // 8))],
                  rotation=30, ha="right")
    ax.grid(alpha=.25)
    fig.tight_layout()
    turtle_path = output_dir / f"{ticker}-turtle.png"
    fig.savefig(turtle_path, dpi=120)
    plt.close(fig)
    chart_paths.append(turtle_path)

    safe_card = dict(card)
    safe_card["elliott"] = {k: v for k, v in safe_card["elliott"].items() if k != "pivots"}
    json_path = output_dir / f"{ticker}.json"
    json_path.write_text(json.dumps(safe_card, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return {"card": safe_card, "text": render_text(safe_card), "charts": [str(p) for p in chart_paths]}


def build_dashboard(service: AnalysisService, tickers: list[str], output_dir: Path) -> Path:
    output_dir = Path(output_dir)
    cards_dir = output_dir / "cards"
    cards_dir.mkdir(parents=True, exist_ok=True)
    rendered = [render_card(service, ticker, cards_dir) for ticker in tickers]
    sections = []
    for item in rendered:
        card = item["card"]
        ticker = card.get("ticker", "?")
        images = "".join(f'<img alt="{ticker} chart" src="cards/{Path(p).name}">' for p in item["charts"])
        sections.append(f"<article><h2>{ticker} · {card.get('as_of') or '缺数据'}</h2><pre>{item['text']}</pre>{images}</article>")
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SQRC AI Quant Bot</title><style>body{font-family:system-ui;background:#f3f4f6;color:#111827;margin:1rem}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:1rem}article{background:white;border-radius:12px;padding:1rem;box-shadow:0 2px 10px #0001}pre{white-space:pre-wrap;font:inherit}img{width:100%;margin:.4rem 0;border-radius:8px}</style>
<h1>SQRC AI Quant Bot · 研究观察看板</h1><p>仅显示仓库数据快照和授权连接状态。信号为观察，不是交易指令。</p><main>""" + "\n".join(sections) + "</main></html>"
    target = output_dir / "index.html"
    target.write_text(page, encoding="utf-8")
    return target

