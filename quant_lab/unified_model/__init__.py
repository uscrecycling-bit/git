"""西蒙斯量化模型 SQM（原名“统一模型”，2026-12-05 18:52 用户改名；2026-12-05 用户定方向：把大道至简 / 6A、西蒙斯、三合一合成一个模型，三层）。💭 观察，进成绩单“统一模型”。

① 大盘闸门（原 6A）：只用已验证 / 部分验证的大盘信号决定能不能开新仓、总仓位上限。
   - 广度（🟡 广度冲洗部分有效；站上 200 日比例是闸门阈值）：标普 500 站上 200 日线 ≥50% 正常；40–50% 减半；<40% 不开新仓。
   - 恐慌消退（✅，登记 #43“VIX 倒挂结束”）：VIX/VIX3M 近 10 日最高 >1.05 且现在 <0.95。广度 <40% 时，恐慌消退或广度冲洗可以解除“不开新仓”，改为减半。
   - 波动预测（✅，data/forecast/spy_oos.csv 的 20 日预测波动）：波动目标，上限系数 = 长期基准波动 ÷ 预测波动，限制在 0.3–1。
   - 欧奈尔大盘状态（💭 未验证，用户 2026-12-05 要求加入）：上升承压 / 调整中 → 系数 0.5（只减半，不关闭）；确认上升 → 1。
   - 总仓位上限 = 广度系数 × 波动系数 × 欧奈尔系数；数据缺失按减半处理并注明。
② 选股打分（原西蒙斯）：只有统一回测验证过的因子有权重——现在只有 ✅ 价值因子（data/signals/价值因子.csv 最新一期）。
   价值名单内按已有连续指标（盈利收益率等）排序打分；经营现金流为负的陷阱股剔除；单一行业不超过买入名单 30%。
   其他信号（多信号分、大师分、趋势分等）权重 0，继续每天存进 data/signal_matrix/ 观察；
   西蒙斯训练第 3 次（data/simons/ic_v3.json）17 个价格 / 成交量信号全部不显著，等数据中心全量数据测出 p<0.01 再加。
③ 纪律（原大道至简）：顶部 / 派发信号先卖（🔴 离场、🟠 减仓 1/3，优先于买入）；止损 = 支撑下方 1%，最多 8%；
   单只仓位 = min(1% 风险 ÷ 止损距离, 10%, 总仓位上限 ÷ 入选只数)。
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .discipline import MAX_SINGLE, RISK_PER_TRADE, apply_discipline
from .gate import (
    BREADTH_OK, BREADTH_WEAK, PANIC_LOOKBACK, PANIC_NOW, PANIC_PEAK,
    STALE_DAYS, VOL_FLOOR, market_gate, panic_subsiding, vol_factor,
)
from .outputs import MISMATCH, STALE_EXIT_DAYS, current_result, expected_completed_session, formal_sqm_result, format_formal_sqm, latest_exchange_session, load_formal_results, shared_analysis_result, format_shared_analysis, stale_conclusions
from .scoring import (
    SECTOR_CAP, load_cashflow_flags, load_sector_map, load_value_metric, score_candidates,
)


def evaluate(board: pd.DataFrame, picks: set, gate: dict, *, as_of=None, root: Path | None = None) -> pd.DataFrame:
    """Evaluate the official SQM path; optionally exclude rows without an as-of daily bar.

    仓位按全部入选股票分配，再剔除日线没到当天的：缺数据的那份额度空着，不会挪给其他股票。"""
    if "代码" not in board.columns:
        raise ValueError("SQM board requires a 代码 column")
    rows = board.copy()
    fresh = None
    if as_of is not None:
        if "price_as_of" not in rows.columns:
            raise ValueError("SQM as_of evaluation requires price_as_of for every row")
        target = pd.Timestamp(latest_exchange_session(as_of)).date()
        dates = pd.to_datetime(rows["price_as_of"], errors="coerce").dt.date
        fresh = (dates == target).to_numpy()
    rows = rows.set_index("代码")
    root = Path(root) if root is not None else Path(__file__).resolve().parents[2]
    metric, higher = load_value_metric(root)
    scores, reasons = score_candidates(
        rows.index, picks, value_metric=metric, higher_is_better=higher,
        sectors=load_sector_map(root), cashflow_flags=load_cashflow_flags(root),
        sector_cap=SECTOR_CAP, return_reasons=True,
    )
    if reasons:
        trapped = [t for t, why in reasons.items() if why.startswith("现金流陷阱")]
        capped = [t for t, why in reasons.items() if why.startswith("行业上限")]
        if trapped:
            print("SQM 现金流陷阱剔除：" + "、".join(trapped))
        if capped:
            print("SQM 行业上限剔除：" + "、".join(capped))
    result = apply_discipline(rows, scores, gate, reasons=reasons)
    if "price_as_of" in rows.columns:
        result["price_as_of"] = rows["price_as_of"].to_numpy()
    return result if fresh is None else result.loc[fresh].reset_index(drop=True)


class SQM:
    """Public single entry point for official model evaluation."""

    @staticmethod
    def evaluate(board: pd.DataFrame, picks: set, gate: dict, *, as_of=None, root: Path | None = None) -> pd.DataFrame:
        return evaluate(board, picks, gate, as_of=as_of, root=root)


def unified_calls(board: pd.DataFrame, picks: set, gate: dict, *, root: Path | None = None) -> pd.DataFrame:
    """Backward-compatible alias; new consumers should call SQM.evaluate."""
    return SQM.evaluate(board, picks, gate, root=root)


def load_inputs(root: Path) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """读 VIX 期限（data/macro/vol_family.csv）和 SPY 波动预测（data/forecast/spy_oos.csv）。"""
    vf = fc = None
    p = root / "data/macro/vol_family.csv"
    if p.is_file():
        vf = pd.read_csv(p, index_col=0, parse_dates=True).sort_index()
    p = root / "data/forecast/spy_oos.csv"
    if p.is_file():
        fc = pd.read_csv(p, index_col=0, parse_dates=True).sort_index()
    return vf, fc


def headline(gate: dict, calls: pd.DataFrame, n_show: int = 12) -> str:
    """共振榜第一行。"""
    sort_cols = ["选股分", "代码"] if "选股分" in calls.columns else ["代码"]
    ascending = [False, True] if "选股分" in calls.columns else [True]
    buy = calls[calls["统一结论"].str.startswith("✅")].sort_values(sort_cols, ascending=ascending)
    sell = calls[calls["统一结论"].str.match("🔴|🟠")]
    names = lambda d: "、".join(d["代码"].head(n_show)) + (f" 等 {len(d)} 只" if len(d) > n_show else "") if len(d) else "没有"  # noqa: E731
    return (f"**🧭 西蒙斯量化模型（SQM）**（① 大盘闸门 → ② 只用已验证因子打分 → ③ 纪律；💭 观察）：闸门 **{gate['状态']}**，总仓位 ≤{gate['仓位上限']:.0%}"
            f"（{'；'.join(gate['理由'])}）。✅ 买 {names(buy)}"
            + (f"（每只约 {buy['统一仓位'].median():.1%}）" if len(buy) else "")
            + f"；🟠🔴 减仓 / 离场 {names(sell)}。")
