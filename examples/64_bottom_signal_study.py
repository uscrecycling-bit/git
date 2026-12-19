"""Point-in-time event study of archived resonance-board bottom labels."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import sys

import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import bottom_signal_study as study  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def render_rebuilt(events: pd.DataFrame, results: pd.DataFrame, audit: dict,
                   sessions: pd.DatetimeIndex, members: pd.DataFrame, baseline: dict,
                   hashes: dict) -> str:
    lines = ["# 共振榜底部判断逐日重建与回测（任务 31）", "",
             "**新信号状态：观察，0 票。** 本研究从 2016 年起逐日重建，并直接复用 `scripts/resonance_board.py::stage()` 的正式阶段分类；不使用旧信号档案反推。所有结果是历史研究，不构成投资建议。", "",
             "## 冻结规则及数据", "",
             "- 技术规则及输出标签完全复用 `scripts/resonance_board.py::bottom_check`：进入底部区、6 项技术条件、资金/情绪条件、✅/🟡判定；没有调参。历史情绪只从当时及之前的价格按 fear_greed v3 重算，不读取当日之后的 `latest.csv`。资金按生产口径取对应日期前 5 条大单净买/成交额记录；缺失时按生产逻辑留空，不能生成资金确认。",
             "- 以信号日 PIT 标普成分为股票池。成员快照只向前适用到下一快照，最后快照之后不外推；因此本次历史信号重建截止于 PIT 成分缓存最后日期。",
             "- t 日收盘信号，t+1 开盘入场；第 5/20/60 个交易日后开盘退出，买入和卖出各扣 0.10%。超额基准为信号日 PIT 标普成分同期等权、相同开收盘与成本。发现/验证按实际退出日调用 `split_cohorts(sessions=...)`，跨界样本丢弃。Newey–West t 按信号日聚合，持有期作滞后；双侧正态近似 p，显著门槛 p<0.01。",
             f"- Alpaca SIP 面板 SHA-256：`{hashes['prices']}`；PIT 成分快照文件 SHA-256：`{hashes['members']}`；资金数据 SHA-256：`{hashes['flow']}`。价格范围 {sessions.min():%Y-%m-%d}–{sessions.max():%Y-%m-%d}；PIT 成分数据截至 {members.index.max():%Y-%m-%d}。",
             f"- 已检查 {audit['checked_bars']:,} 只股-日；排除 {audit['invalid_price_bars']:,} 个价格无效股-日；20 日冷却后事件 {len(events):,} 条，✅ {int(events.label.eq('✅').sum()) if len(events) else 0:,}，🟡 {int(events.label.eq('🟡').sum()) if len(events) else 0:,}。资金缺失 {audit['missing_flow_bars']:,} 个检查股-日；价格情绪缺失 {audit['missing_sentiment_bars']:,} 个检查股-日。资金流 parquet 从 2025-12-03 才有历史覆盖，故此前不可能有通过资金条件确认的 ✅/🟡；报告保留该限制。", "",
             "## 结果", "",
             "每行样本数为单股事件数；均值/胜率是事件平均，Newey–West t/p 是先按信号日等权聚合后的超额序列，两个统计量单位不同，方向可能相反。信号日数用于衡量同期相关性。样本少于 30 个事件或信号日，按要求标为不足以判断；p≥0.01 不视作统计显著。", "",
             "| 标签 | 持有日 | 阶段 | 事件数 | 信号日数 | 均值收益 | 胜率 | 超额均值 | 超额胜率 | NW-t | p | 判定 |",
             "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for label in ("✅", "🟡"):
        for horizon in study.HORIZONS:
            for phase in ("发现期", "验证期"):
                part = results.loc[(results.label == label) & (results.horizon == horizon) & (results.phase == phase)] if len(results) else pd.DataFrame()
                s = study.summarize(part, sessions) if len(part) else {"n": 0, "days": 0, "mean": np.nan, "win": np.nan, "excess": np.nan, "excess_win": np.nan, "nw_t": np.nan, "p": np.nan}
                enough = s["n"] >= 30 and s["days"] >= 30
                vals = [f"{s['mean']:+.2%}", f"{s['win']:.1%}", f"{s['excess']:+.2%}", f"{s['excess_win']:.1%}", f"{s['nw_t']:.2f}", f"{s['p']:.4g}", "显著" if s['p'] < 0.01 else "不显著"] if enough else ["不足以判断"] * 7
                lines.append(f"| {label} | {horizon} | {phase} | {s['n']} | {s['days']} | " + " | ".join(vals) + " |")
    lines += ["", "## 与 PR #76 大师 + 底部对照", "",
              "PR #76 的大师组合采用其原始月度批次、标的与持有期。其采样与本次逐日底部事件研究不同，不能将两者的绩效差解释为底部信号的增量价值。以下仅作原报告上下文对照：", "",
              "| 大师规则 | 持有(月) | 发现批次 | 发现超额/批 | 发现 p | 验证批次 | 验证超额/批 | 验证 p | 原结论 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for key, d in sorted(baseline.items()):
        discovery, validation = d.get("发现期", {}), d.get("验证期", {})
        lines.append(f"| {d.get('大师', key.split('|')[0])} | {d.get('H')} | {discovery.get('批数', 0)} | {discovery.get('超额每期', float('nan')):+.2%} | {discovery.get('p', float('nan')):.4g} | {validation.get('批数', 0)} | {validation.get('超额每期', float('nan')):+.2%} | {validation.get('p', float('nan')):.4g} | {d.get('结论', '')} |")
    lines += ["", "## 限制及结论", "",
              "- 资金流历史仅从 2025-12-03 起，之前资金条件为缺失，不能将技术面与当时不可得的资金字段伪装成完整六维重建。当前情绪依规则从价格计算，不等同于早期未保存的原始 CNN 指标。",
              f"- 混合成分快照覆盖到 {members.index.max():%Y-%m-%d}；此日后停止生成信号并停止外推。",
              "- 样本和时点覆盖以表格/上述审计为准。任何样本外结果都需 p<0.01，且需要独立复核；无论结果如何，本信号当前仍观察、正式投票为 0。", "",
              "以上为历史统计研究，不构成投资建议。"]
    return "\n".join(lines) + "\n"


def run(prices_path: Path, members_path: Path, flow_path: Path, baseline_path: Path,
        output: Path) -> str:
    members = study.load_members(members_path)
    obj = pd.read_pickle(prices_path)
    meta = obj.get("metadata", {})
    if meta.get("source") != "alpaca" or meta.get("feed") != "SIP":
        raise ValueError("价格输入必须为 Alpaca SIP 单源缓存")
    opens = obj["prices"]["Open"].sort_index()
    sessions_all = pd.DatetimeIndex(opens.index)
    today = pd.Timestamp.now(tz="America/New_York").normalize().tz_localize(None)
    opens = opens.loc[opens.index < today]
    sessions = pd.DatetimeIndex(opens.index)
    flow = pd.read_parquet(flow_path)
    events, audit = study.rebuild_daily_events(obj["prices"], members, flow)
    returns, coverage = study.event_returns(events, opens, members)
    baseline = study.master_bottom_baseline(baseline_path)
    hashes = {"prices": sha256(prices_path), "members": sha256(members_path), "flow": sha256(flow_path)}
    report = render_rebuilt(events, returns, audit, sessions, members, baseline, hashes)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", type=Path, default=Path(os.getenv("PRICE_CACHE", ROOT / "data_cache/prices_alpaca.pkl")))
    parser.add_argument("--members", type=Path, default=ROOT / "data_cache/sp500_members.csv")
    parser.add_argument("--flow", type=Path, default=ROOT / "data_cache/flow_daily.parquet")
    parser.add_argument("--baseline", type=Path, default=ROOT / "data/masters/回测.json")
    parser.add_argument("--output", type=Path, default=ROOT / "backtests/底部判断事件回测.md")
    args = parser.parse_args()
    report = run(args.prices, args.members, args.flow, args.baseline, args.output)
    print(report)


if __name__ == "__main__":
    main()


