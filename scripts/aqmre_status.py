"""AQMRE 状态页（自动升级闭环的总览，SMC 数学看板最小版）→ shared/研究/AQMRE状态.md。

内容：试验次数与预算（每族已用 / 预算）、晋级资格、走完验证线、待检验假设、因子衰减监测。
衰减监测需要每月 IC 序列（--ic out/monthly_ic.json，由每月 IC 工作流产出）；没给就沿用上次结果
（data/research/decay_latest.json）。出现“警告 / 严重”时发 Discord（有 DISCORD_WEBHOOK_URL 时），只通知，不改权重。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quant_lab import research_protocol as rp  # noqa: E402
from quant_lab.mre.decay import LONG, SHORT, decay_status  # noqa: E402

OUT = ROOT / "shared" / "研究" / "AQMRE状态.md"
DECAY = ROOT / "data" / "research" / "decay_latest.json"
POLICY = ROOT / "data" / "simons" / "auto_upgrade.json"


def watch_list(registry: Path = rp.REGISTRY) -> pd.DataFrame:
    """要盯的因子：取得晋级资格的（含已走完验证线的），带验证期方向。"""
    ok = rp.promotable(registry)
    if ok.empty:
        return pd.DataFrame(columns=["研究族", "因子", "持有期", "方向"])
    ok = ok.assign(方向=np.sign(ok["均值"].astype(float)))
    return ok[["研究族", "因子", "持有期", "方向"]]


def decay_from_ic(ic_json: dict, watch: pd.DataFrame) -> list[dict]:
    rows = []
    pools = ic_json.get("股票池", {})
    for _, w in watch.iterrows():
        label = str(w["研究族"]).split("·", 1)[-1]
        series = pools.get(label, {}).get("每月IC", {}).get(w["因子"])
        if series is None:
            rows.append({"因子": w["因子"], "研究族": w["研究族"], "状态": "无序列"})
            continue
        s = pd.Series(series, dtype=float)
        s.index = pd.to_datetime(s.index)
        rows.append({"因子": w["因子"], "研究族": w["研究族"], **decay_status(s, w["方向"])})
    return rows


def render(decay: dict, registry: Path = rp.REGISTRY, hyp: Path = rp.HYPOTHESES) -> str:
    r = rp.load(registry)
    lines = ["# AQMRE 状态（自动生成）", "",
             f"更新：{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}。闭环：假设 → 预算 → 统一检验 → 晋级资格 → "
             "封存段复核 → 独立复查 + 用户批准 → 衰减监测。研究可以自动，权重变化必须经批准。", "",
             "## 试验次数与预算", ""]
    if r.empty:
        lines.append("登记表为空。")
    else:
        fams = sorted(r["研究族"].unique())
        lines += ["| 研究族 | 已试变体 | 预算 | 登记行数 |", "|---|---|---|---|"]
        total = 0
        for f in fams:
            st = rp.budget_status(f, registry)
            total += st["已用"]
            lines.append(f"| {f} | {st['已用']} | {st['预算'] if st['预算'] is not None else '未登记'} | {int((r['研究族'] == f).sum())} |")
        lines += ["", f"合计试过 **{total}** 个变体；每多试一个，族内过关门槛就更高。"]
    ok, clr = rp.promotable(registry), rp.cleared_for_promotion(registry)
    lines += ["", "## 晋级资格（两段同号、验证期 n ≥ 30、族内 Holm p < 0.01）", ""]
    lines += ["无。"] if ok.empty else [f"- {x['因子']}（{x['研究族']}，{x['持有期']}）：验证期均值 {float(x['均值']):.4f}，"
                                      f"Holm p {float(x['holm_族内']):.2g}" for _, x in ok.iterrows()]
    lines += ["", f"## 走完验证线（再加封存段：三段同号、n ≥ {rp.SEAL_MIN_N}、同向 NW-t ≥ {rp.SEAL_MIN_T}）", ""]
    lines += ["无（封存段复核见 `shared/研究/封存段复核.md`）。"] if clr.empty else [
        f"- {x['因子']}（{x['研究族']}）：可进入 SEE 自动试用评估；正式权重仍需门槛 + 批准" for _, x in clr.iterrows()]
    q = rp.pending_hypotheses(hyp)
    lines += ["", f"## 待检验假设（{len(q)} 条）", ""]
    lines += ["无。"] if q.empty else ["| 来源 | 研究族 | 预算 | 假设 |", "|---|---|---|---|"] + [
        f"| {x['来源']} | {x['研究族']} | {x['预算']} | {str(x['假设'])[:80]} |" for _, x in q.iterrows()]
    lines += ["", f"## 衰减监测（近 {SHORT} 月均值、近 {LONG} 月方向调整 NW-t）", "",
              f"数据截至：{decay.get('as_of', '—')}。规则：近 {SHORT} 月均值不再同向 → 警告；近 {LONG} 月平均已反向 → 严重。只通知，不改权重。", ""]
    rows = decay.get("rows", [])
    if not rows:
        lines.append("还没有结果：要么没有因子取得晋级资格，要么还没有每月 IC 序列（下次每月 IC 工作流运行后填入）。")
    else:
        lines += ["| 因子 | 研究族 | 状态 | 近期均值 | 长窗 t | 月数 |", "|---|---|---|---|---|---|"]
        for x in rows:
            mean = x.get("近期均值", float("nan"))
            t = x.get("长窗t", float("nan"))
            lines.append(f"| {x['因子']} | {x['研究族']} | {x['状态']} | "
                         f"{mean:.4f} | {t:.2f} | {x.get('n', '—')} |" if isinstance(mean, float) and np.isfinite(mean)
                         else f"| {x['因子']} | {x['研究族']} | {x['状态']} | — | — | {x.get('n', '—')} |")
    try:
        legacy = json.loads(POLICY.read_text(encoding="utf-8")).get("历史已验证因子", [])
    except Exception:  # noqa: BLE001
        legacy = []
    if legacy:
        lines += ["", f"历史已验证因子（{'、'.join(legacy)}）不在每月 IC 序列里，衰减监测待接入（12 个月持有期的单独序列）。"]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ic", type=Path, help="每月 IC 工作流的 out/monthly_ic.json")
    args = ap.parse_args()
    decay = json.loads(DECAY.read_text(encoding="utf-8")) if DECAY.exists() else {}
    if args.ic and args.ic.exists():
        ic = json.loads(args.ic.read_text(encoding="utf-8"))
        rows = decay_from_ic(ic, watch_list())
        decay = {"as_of": ic.get("价格末日"), "rows": rows}
        DECAY.parent.mkdir(parents=True, exist_ok=True)
        DECAY.write_text(json.dumps(decay, ensure_ascii=False, indent=2, default=float) + "\n", encoding="utf-8")
        bad = [x for x in rows if x.get("状态") in ("警告", "严重")]
        if bad:
            from quant_lab.notify import send_discord
            text = "AQMRE 衰减监测：" + "；".join(f"{x['因子']} {x['状态']}" for x in bad) + "（只通知，权重未改）"
            send_discord(text, dry_run=not os.environ.get("DISCORD_WEBHOOK_URL"))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(render(decay), encoding="utf-8")
    print(OUT.read_text(encoding="utf-8")[:1500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
