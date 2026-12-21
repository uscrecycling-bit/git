"""Charts rendered from repository history and existing model outputs."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .analysis import AnalysisService, render_text
from .data import normalize_symbol


def render_card(service: AnalysisService, ticker: str, output_dir: Path) -> dict:
    ticker = normalize_symbol(ticker)
    card = service.analyze(ticker)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if card.get("result_status") != "snapshot":
        return {"card": card, "text": render_text(card), "charts": []}
    # Matplotlib is already a project dependency; charts use actual CSV prices only.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    history = service.reader.history(ticker).frame
    from .analysis import indicators
    d, _ = indicators(history)
    x = d.tail(260)
    chart_paths = []
    fig, ax = plt.subplots(2, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    ax[0].plot(x.index, x["Close"], label="Close", color="#111827", linewidth=1.3)
    for n, color in ((20, "#2563eb"), (60, "#f59e0b"), (200, "#dc2626")):
        col = f"SMA{n}"
        if col in x:
            ax[0].plot(x.index, x[col], label=col, color=color, linewidth=0.9)
    ax[0].set_title(f"{ticker} · historical snapshot through {card['as_of']} · not live")
    ax[0].legend(loc="upper left", ncol=4, fontsize=8)
    ax[0].grid(alpha=.25)
    ax[1].bar(x.index, x["Volume"], color="#64748b", width=1)
    if "VOL20" in x:
        ax[1].plot(x.index, x["VOL20"], color="#e11d48", linewidth=1, label="20-day volume mean")
        ax[1].legend(loc="upper left", fontsize=8)
    ax[1].xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    for a in ax:
        a.grid(alpha=.2)
    fig.tight_layout()
    price_path = output_dir / f"{ticker}-price.png"
    fig.savefig(price_path, dpi=120)
    plt.close(fig)
    chart_paths.append(price_path)

    # Wave and Turtle use the same repo implementations as the text card.
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(x.index, x["Close"], color="#111827", linewidth=1.2, label="Close")
    pivots = card.get("elliott", {}).get("pivots")
    if isinstance(pivots, pd.DataFrame) and not pivots.empty:
        pivots = pivots.copy()
        pivots["date"] = [history.index[int(pos)] for pos in pivots["pos"]]
        pivots = pivots.loc[pivots["date"] >= x.index[0]]
        for kind, marker, color in (("H", "^", "#dc2626"), ("L", "v", "#16a34a")):
            part = pivots.loc[pivots["kind"].eq(kind)]
            ax.scatter(part["date"], part["price"], marker=marker, color=color, s=28, label=f"{kind} pivot")
    s1, s2 = card.get("turtle", {}).get("S1", {}), card.get("turtle", {}).get("S2", {})
    for state, prefix, color in ((s1, "S1", "#f59e0b"), (s2, "S2", "#8b5cf6")):
        for field, suffix, style in (("stop", "stop", "--"), ("entry_high", "entry", ":"),
                                     ("exit_low", "exit", "-.")):
            level = state.get(field)
            if level is not None and pd.notna(level):
                ax.axhline(float(level), color=color, linestyle=style, linewidth=.9,
                           label=f"{prefix} {suffix}")
    ax.set_title(f"{ticker} · Elliott confirmed pivots and Turtle S1/S2 · as of {card['as_of']}")
    ax.legend(loc="upper left", ncol=4, fontsize=8)
    ax.grid(alpha=.25)
    fig.tight_layout()
    model_path = output_dir / f"{ticker}-wave-turtle.png"
    fig.savefig(model_path, dpi=120)
    plt.close(fig)
    chart_paths.append(model_path)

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

