"""K-line, Elliott, Turtle, and 4D snapshot charts rendered from immutable repository snapshots."""
from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import pandas as pd

from .analysis import AnalysisService, compute_snapshot_hash, render_text
from .data import normalize_symbol

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def validate_chart_png(path: str | Path, *, min_bytes: int = 512,
                       min_width: int = 100, min_height: int = 100) -> tuple[bool, str]:
    """Verify that a rendered chart is a non-empty, valid PNG with readable dimensions."""
    target = Path(path)
    if not target.is_file():
        return False, "chart_missing"
    try:
        size = target.stat().st_size
        if size < min_bytes:
            return False, "chart_too_small"
        with target.open("rb") as fh:
            header = fh.read(24)
    except OSError as exc:
        return False, f"chart_read_error:{type(exc).__name__}"
    if len(header) < 24 or header[:8] != _PNG_MAGIC or header[12:16] != b"IHDR":
        return False, "chart_invalid_png_header"
    width, height = struct.unpack(">II", header[16:24])
    if width < min_width or height < min_height:
        return False, f"chart_dimensions_too_small:{width}x{height}"
    return True, f"ok:{width}x{height}:{size}B"


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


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


def _render_4d_dashboard(card: dict, output_path: Path) -> Path:
    """Render a 4-dimension (Flow / Sentiment / Valuation / Options) read-only dashboard chart."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ticker = card.get("ticker", "?")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle(
        f"{ticker} · 4D Snapshot (Flow / Sentiment / Valuation / Options) · {card.get('as_of') or 'unknown'} (EOD, not live)",
        fontsize=11,
    )

    ax_flow = axes[0, 0]
    flow = card.get("flow") if isinstance(card.get("flow"), dict) else {}
    windows = flow.get("windows") if isinstance(flow.get("windows"), dict) else {}
    labels, large_vals, active_vals = [], [], []
    for win in ("1d", "5d", "20d"):
        item = windows.get(win)
        if isinstance(item, dict):
            lv = item.get("大单净买")
            av = item.get("主动净流入")
            if lv is not None or av is not None:
                labels.append(win.upper())
                large_vals.append((float(lv) / 1e6) if lv is not None else 0.0)
                active_vals.append((float(av) / 1e6) if av is not None else 0.0)
    if labels:
        x_idx = list(range(len(labels)))
        width = 0.35
        ax_flow.bar([i - width / 2 for i in x_idx], large_vals, width=width, label="Large Order Net ($M)", color="#2563eb")
        ax_flow.bar([i + width / 2 for i in x_idx], active_vals, width=width, label="Active Net ($M)", color="#16a34a")
        ax_flow.axhline(0, color="#64748b", linewidth=0.8)
        ax_flow.set_xticks(x_idx, labels)
        ax_flow.legend(fontsize=8)
        ax_flow.set_ylabel("USD Millions")
        ax_flow.set_title(f"Capital Flow ({flow.get('as_of') or 'unknown'})")
    else:
        ax_flow.text(0.5, 0.5, "Flow multi-window data unavailable", ha="center", va="center", transform=ax_flow.transAxes)
        ax_flow.set_title("Capital Flow (Unavailable)")
    ax_flow.grid(alpha=0.25)

    ax_sent = axes[0, 1]
    sent = card.get("sentiment") if isinstance(card.get("sentiment"), dict) else {}
    score = sent.get("score")
    prev5 = sent.get("five_sessions_ago")
    bars, vals, colors = [], [], []
    if score is not None:
        bars.append("Stock F&G")
        vals.append(float(score))
        colors.append("#dc2626" if float(score) >= 70 else "#16a34a" if float(score) <= 30 else "#f59e0b")
    if prev5 is not None:
        bars.append("5D Ago")
        vals.append(float(prev5))
        colors.append("#94a3b8")
    aaii = sent.get("market_aaii") if isinstance(sent.get("market_aaii"), dict) else {}
    if aaii.get("bullish") is not None:
        bars.append("AAII Bull%")
        vals.append(float(aaii["bullish"]))
        colors.append("#2563eb")
    if aaii.get("bearish") is not None:
        bars.append("AAII Bear%")
        vals.append(float(aaii["bearish"]))
        colors.append("#7c3aed")
    if bars:
        ax_sent.barh(bars, vals, color=colors)
        ax_sent.set_xlim(0, 100)
        ax_sent.set_title(f"Sentiment ({sent.get('as_of') or 'unknown'})")
    else:
        ax_sent.text(0.5, 0.5, "Sentiment data unavailable", ha="center", va="center", transform=ax_sent.transAxes)
        ax_sent.set_title("Sentiment (Unavailable)")
    ax_sent.grid(alpha=0.25)

    ax_val = axes[1, 0]
    val = card.get("valuation") if isinstance(card.get("valuation"), dict) else {}
    v_labels, v_vals = [], []
    if val.get("f_score") is not None and val.get("f_items"):
        v_labels.append("F-Score %")
        v_vals.append(100.0 * float(val["f_score"]) / max(float(val["f_items"]), 1.0))
    for key, lbl in (("value_rank", "Value Pct"), ("profitability_rank", "Profit Pct"), ("accrual_rank", "Accrual Pct")):
        if val.get(key) is not None:
            raw_v = float(val[key])
            v_labels.append(lbl)
            v_vals.append(raw_v * 100.0 if raw_v <= 1.0 else raw_v)
    if v_labels:
        ax_val.bar(v_labels, v_vals, color="#0ea5e9")
        ax_val.set_ylim(0, 105)
        ax_val.set_ylabel("Score / Percentile")
        ax_val.set_title(f"Valuation & Quality ({val.get('filing_date') or val.get('as_of') or 'unknown'})")
    else:
        ax_val.text(0.5, 0.5, "Valuation / SEC PIT data unavailable", ha="center", va="center", transform=ax_val.transAxes)
        ax_val.set_title("Valuation & Quality (Unavailable)")
    ax_val.grid(alpha=0.25)

    ax_opt = axes[1, 1]
    opt = card.get("options_unusual") if isinstance(card.get("options_unusual"), dict) else {}
    contracts = opt.get("top_contracts") if isinstance(opt.get("top_contracts"), list) else []
    if contracts:
        c_labels = [f"{c.get('expiry', '?')} {c.get('strike', '?')} ({'C' if '涨' in str(c.get('direction')) else 'P'})" for c in contracts[:5]]
        c_vals = [float(c.get("notional_m") or 0.0) for c in contracts[:5]]
        c_cols = ["#16a34a" if "涨" in str(c.get("direction")) else "#dc2626" for c in contracts[:5]]
        ax_opt.barh(c_labels[::-1], c_vals[::-1], color=c_cols[::-1])
        ax_opt.set_xlabel("Notional ($M)")
        ax_opt.set_title(f"Unusual Options EOD ({opt.get('as_of') or 'unknown'})")
    else:
        ax_opt.text(0.5, 0.5, "No unusual options records in EOD snapshot", ha="center", va="center", transform=ax_opt.transAxes)
        ax_opt.set_title("Unusual Options (None / Unavailable)")
    ax_opt.grid(alpha=0.25)

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
    return output_path


def render_card(
    service: AnalysisService,
    ticker: str,
    output_dir: Path,
    *,
    card: dict | None = None,
    history: pd.DataFrame | None = None,
    include_4d_chart: bool = False,
) -> dict:
    ticker = normalize_symbol(ticker)
    if card is None:
        if hasattr(service, "analyze_with_history"):
            card, fetched_history = service.analyze_with_history(ticker)
            if history is None:
                history = fetched_history
        else:
            card = service.analyze(ticker)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if card.get("result_status") != "snapshot":
        snap_hash = card.get("snapshot_hash") or compute_snapshot_hash(card)
        return {"card": card, "text": render_text(card), "charts": [],
                "snapshot_hash": snap_hash, "chart_digests": [], "charts_valid": False}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if history is None:
        history = service.reader.history(ticker).frame
    if history is None or history.empty:
        snap_hash = card.get("snapshot_hash") or compute_snapshot_hash(card)
        return {"card": card, "text": render_text(card), "charts": [],
                "snapshot_hash": snap_hash, "chart_digests": [], "charts_valid": False}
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
    ax.set_title(f"{ticker} · Turtle S1/S2 historical state · {card['as_of']} (not real holdings)\nSource {source}")
    if ax.get_legend_handles_labels()[0]:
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

    if include_4d_chart:
        chart_paths.append(_render_4d_dashboard(card, output_dir / f"{ticker}-4d.png"))

    safe_card = dict(card)
    safe_card["elliott"] = {k: v for k, v in safe_card.get("elliott", {}).items() if k != "pivots"}
    snap_hash = safe_card.get("snapshot_hash") or compute_snapshot_hash(safe_card)
    safe_card["snapshot_hash"] = snap_hash
    checks = [validate_chart_png(p) for p in chart_paths]
    charts_valid = all(ok for ok, _ in checks)
    chart_digests = [file_sha256(p) for p in chart_paths if p.is_file()]
    json_path = output_dir / f"{ticker}.json"
    json_path.write_text(json.dumps(safe_card, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return {
        "card": safe_card,
        "text": render_text(safe_card),
        "charts": [str(p) for p in chart_paths],
        "snapshot_hash": snap_hash,
        "chart_digests": chart_digests,
        "charts_valid": charts_valid,
        "chart_checks": [msg for _, msg in checks],
    }


def build_dashboard(service: AnalysisService, tickers: list[str], output_dir: Path) -> Path:
    output_dir = Path(output_dir)
    cards_dir = output_dir / "cards"
    cards_dir.mkdir(parents=True, exist_ok=True)
    rendered = [render_card(service, ticker, cards_dir, include_4d_chart=True) for ticker in tickers]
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
