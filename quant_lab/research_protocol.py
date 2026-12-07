"""统一研究协议（SQRC V2.0 任务 41）：封存数据段 + 测试登记表 + 多重检验门槛。

1. 封存段：SEAL_START（2025-07-01）及以后的数据是“最终验证段”。研究、调参、发现期/验证期检验都不得使用；
   只有晋级评审时用 `final_review=True` 跑一次，结果自动登记、标“触碰封存段”。改 SEAL_START 需用户批准。
   注意：每日生产（成绩单、每月 IC 监控、报告）照常用全部数据——封存只约束“研究新候选”。
2. 登记表：data/research/test_registry.csv。每做一次检验追加一行（只追加、不改写），
   多重检验按同一研究族（family）的全部登记次数校正，不能只报告挑出来的那几个。
3. 晋级门槛：两段同号、验证期 n ≥ MIN_N、族内 Holm 校正后 p < ALPHA。
4. 封存段复核（每月自动，`pending_seal_reviews` + `register(phase="封存段")`）：取得晋级资格、还没复核过的，
   在封存段上算一次、登记一次，以后不再重算（同一个键只复核一次）。复核结果只给人看，是否升级由用户决定。
5. 同一个检验（同族、同研究、同因子、同参数、同股票池、同持有期、同阶段、同区间、同 n、同均值）每月重跑
   不再重复登记（skip_duplicate=True）——数据没变就不是新的检验，不该增加多重检验次数；代码或数据一变，结果
   不同就照常登记。
6. 试验预算（AQMRE，2026-12-07）：每个研究族开跑前在 data/research/budgets.csv 登记“最多试几个变体”和假设
   （`set_budget`）。变体 = 不同的（研究, 因子, 参数, 股票池, 持有期）；超预算的新变体 `register` 直接报错
   （BudgetExceeded），提高预算要另登一行、写理由，留痕。所有变体都计入族内 Holm 和 DSR 的试验次数。
   登记表另记：假设、数据快照（SHA-256）、随机种子、失败原因（失败的试验也要登记）。
"""
from __future__ import annotations

import csv
import datetime as dt
import math
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from quant_lab.mre.multitest import bh_fdr, holm

ROOT = Path(__file__).resolve().parents[1]
SEAL_START = pd.Timestamp("2025-07-01")
REGISTRY = ROOT / "data" / "research" / "test_registry.csv"
ALPHA = 0.01
MIN_N = 30
SEAL_MIN_N = 12      # 封存段最少观测（月频约 1 年）
SEAL_MIN_T = 1.0     # 封存段样本短：只要求三段同号且封存段 NW-t ≥ 1（方向一致、不弱），预注册，改动需用户批准
FIELDS = ["时间", "提交", "研究族", "研究", "因子", "参数", "股票池", "持有期", "阶段", "开始", "结束",
          "n", "均值", "nw_t", "p", "触碰封存段", "备注", "假设", "数据快照", "种子", "失败原因"]
BUDGETS = ROOT / "data" / "research" / "budgets.csv"
BUDGET_FIELDS = ["登记时间", "研究族", "预算", "假设", "说明"]
VARIANT = ["研究", "因子", "参数", "股票池", "持有期"]


HYPOTHESES = ROOT / "data" / "research" / "hypotheses.csv"
HYPOTHESIS_FIELDS = ["时间", "来源", "研究族", "假设", "预算", "诊断", "状态"]


class BudgetExceeded(RuntimeError):
    """研究族的试验次数超出预先登记的预算。"""


class SealedDataError(RuntimeError):
    """研究碰到了封存段。"""


def check_window(end, *, final_review: bool = False) -> None:
    """研究用数据的最后一天（含持有期的退出日）必须早于封存段；晋级评审除外。"""
    if final_review:
        return
    if pd.Timestamp(end) >= SEAL_START:
        raise SealedDataError(f"研究数据用到了 {pd.Timestamp(end).date()}，封存段从 {SEAL_START.date()} 开始；"
                              f"只有晋级评审（final_review=True）才能使用")


def truncate(frame, *, date_level=None, final_review: bool = False):
    """把 DataFrame / Series 截到封存段之前（研究用）；晋级评审原样返回。"""
    if final_review:
        return frame
    idx = frame.index if date_level is None else frame.index.get_level_values(date_level)
    return frame[pd.DatetimeIndex(idx) < SEAL_START]


def _commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, timeout=5).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def p_from_t(t: float) -> float:
    """正态近似双侧 p（NW-t 样本较大时）。"""
    return math.erfc(abs(t) / math.sqrt(2)) if np.isfinite(t) else float("nan")


def register(*, family: str, study: str, factor: str, phase: str, start, end, n: int, mean: float,
             nw_t: float, p: float | None = None, params: str = "", universe: str = "", horizon: str = "",
             note: str = "", path: Path = REGISTRY, skip_duplicate: bool = False, hypothesis: str = "",
             data_sha: str = "", seed: int | str = "", failure: str = "",
             budgets: Path | None = None) -> dict | None:
    """追加一行登记；p 不给就按 NW-t 正态近似。skip_duplicate=True 时完全相同的检验已登记过就跳过（返回 None）。
    研究族登记了预算时，新变体超预算会抛 BudgetExceeded；budgets 默认与登记表同目录的 budgets.csv。"""
    p = p_from_t(nw_t) if p is None else p
    if skip_duplicate and _already(path, family, study, factor, params, universe, horizon, phase, start, end, n, mean):
        return None
    budgets = path.parent / "budgets.csv" if budgets is None else budgets
    st = budget_status(family, path, budgets)
    variant = (str(study), str(factor), str(params), str(universe), str(horizon))
    if st["预算"] is not None and variant not in st["_变体"] and st["已用"] >= st["预算"]:
        raise BudgetExceeded(f"研究族“{family}”已试 {st['已用']} 个变体，预算 {st['预算']}；"
                             f"要继续须先用 set_budget 提高预算并写明理由")
    migrate(path)
    row = {"时间": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "提交": _commit(),
           "研究族": family, "研究": study, "因子": factor, "参数": params, "股票池": universe, "持有期": horizon,
           "阶段": phase, "开始": str(pd.Timestamp(start).date()), "结束": str(pd.Timestamp(end).date()),
           "n": int(n), "均值": float(mean), "nw_t": float(nw_t), "p": float(p),
           "触碰封存段": bool(pd.Timestamp(end) >= SEAL_START), "备注": note,
           "假设": hypothesis, "数据快照": data_sha, "种子": seed, "失败原因": failure}
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        if new:
            w.writeheader()
        w.writerow(row)
    return row


KEY = ["研究族", "研究", "因子", "参数", "持有期"]   # 同一因子的不同变体（参数）分开算


def migrate(path: Path = REGISTRY) -> bool:
    """旧登记表补齐新列（原有值原样保留，只加空列）。返回是否改动。"""
    if not path.exists():
        return False
    with path.open(encoding="utf-8") as f:
        header = next(csv.reader(f), [])
    if header == FIELDS:
        return False
    old = pd.read_csv(path, dtype=str, keep_default_na=False)
    for c in FIELDS:
        if c not in old:
            old[c] = ""
    old[FIELDS].to_csv(path, index=False, encoding="utf-8")
    return True


def set_budget(family: str, budget: int, *, hypothesis: str, note: str = "", path: Path = BUDGETS) -> dict:
    """登记 / 提高研究族的试验预算（追加一行，最新的一行生效）。假设必须写。"""
    if not hypothesis.strip():
        raise ValueError("预算登记必须写明假设")
    if int(budget) < 1:
        raise ValueError("budget must be positive")
    row = {"登记时间": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "研究族": family,
           "预算": int(budget), "假设": hypothesis, "说明": note}
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=BUDGET_FIELDS, lineterminator="\n")
        if new:
            w.writeheader()
        w.writerow(row)
    return row


def propose_hypothesis(*, source: str, family: str, claim: str, budget: int, detail: str = "",
                       path: Path = HYPOTHESES, budgets: Path | None = None) -> bool:
    """把一条新假设放进待检验队列（自动升级闭环第 1–2 步），同时登记试验预算。
    同一研究族已在队列里就不重复加（返回 False）。预算已登记过的不改。"""
    budgets = path.parent / "budgets.csv" if budgets is None else budgets
    if path.exists():
        q = pd.read_csv(path, dtype=str)
        if (q["研究族"] == family).any():
            return False
    if budget_status(family, path.parent / "test_registry.csv", budgets)["预算"] is None:
        set_budget(family, budget, hypothesis=claim, note=f"自动登记（来源：{source}）", path=budgets)
    row = {"时间": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "来源": source, "研究族": family,
           "假设": claim, "预算": int(budget), "诊断": detail, "状态": "待检验"}
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=HYPOTHESIS_FIELDS, lineterminator="\n")
        if new:
            w.writeheader()
        w.writerow(row)
    return True


def pending_hypotheses(path: Path = HYPOTHESES) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=HYPOTHESIS_FIELDS)
    q = pd.read_csv(path, dtype=str)
    return q[q["状态"] == "待检验"].reset_index(drop=True)


def budget_status(family: str, path: Path = REGISTRY, budgets: Path | None = None) -> dict:
    """{"预算": int|None, "已用": 不同变体数, "剩余": int|None, "_变体": set}。"""
    budgets = path.parent / "budgets.csv" if budgets is None else budgets
    b = pd.read_csv(budgets, dtype={"预算": int}) if budgets.exists() else pd.DataFrame(columns=BUDGET_FIELDS)
    b = b[b["研究族"] == family]
    cap = int(b["预算"].iloc[-1]) if len(b) else None
    r = load(path)
    r = r[r["研究族"] == family] if not r.empty else r
    used = set() if r.empty else set(map(tuple, r[VARIANT].fillna("").astype(str).values))
    return {"预算": cap, "已用": len(used), "剩余": None if cap is None else cap - len(used), "_变体": used}


def _already(path, family, study, factor, params, universe, horizon, phase, start, end, n, mean) -> bool:
    r = load(path)
    if r.empty:
        return False
    same = ((r["研究族"] == family) & (r["研究"] == study) & (r["因子"] == factor)
            & (r["参数"].fillna("").astype(str) == str(params)) & (r["股票池"].fillna("").astype(str) == str(universe))
            & (r["持有期"].fillna("").astype(str) == str(horizon)) & (r["阶段"] == phase)
            & (r["开始"] == str(pd.Timestamp(start).date())) & (r["结束"] == str(pd.Timestamp(end).date()))
            & (r["n"].astype(int) == int(n)) & np.isclose(r["均值"].astype(float), float(mean), rtol=0, atol=1e-12))
    return bool(same.any())


def load(path: Path = REGISTRY) -> pd.DataFrame:
    text = {c: str for c in ("提交", "参数", "股票池", "持有期", "备注", "假设", "数据快照", "种子", "失败原因")}
    if not path.exists():
        return pd.DataFrame(columns=FIELDS)
    r = pd.read_csv(path, dtype=text)
    for c in text:
        if c in r:
            r[c] = r[c].fillna("")
    return r


def adjusted(path: Path = REGISTRY, phase: str = "验证期") -> pd.DataFrame:
    """按研究族做 Holm（族内）和全库 BH-FDR；同一因子重复登记的都算进检验次数（防止只报好的）。"""
    r = load(path)
    r = r[r["阶段"] == phase].copy()
    if r.empty:
        return r.assign(holm_族内=[], fdr_全库=[])
    r["holm_族内"] = np.nan
    for fam, g in r.groupby("研究族"):
        r.loc[g.index, "holm_族内"] = holm(g["p"].to_numpy())
    r["fdr_全库"] = bh_fdr(r["p"].to_numpy())
    return r


def promotable(path: Path = REGISTRY) -> pd.DataFrame:
    """满足晋级门槛的（研究, 因子, 持有期）：发现期与验证期均值同号、验证期 n ≥ MIN_N、族内 Holm p < ALPHA、未碰封存段。
    这只是进入“晋级评审”的资格；评审时再用 final_review 跑一次封存段。"""
    r = load(path)
    if r.empty:
        return r
    key = KEY
    disc = r[r["阶段"] == "发现期"].drop_duplicates(key, keep="last").set_index(key)["均值"]
    val = adjusted(path)
    val = val[~val["触碰封存段"].astype(bool)].drop_duplicates(key, keep="last").set_index(key)
    val["发现期均值"] = disc.reindex(val.index)
    ok = (np.sign(val["均值"]) == np.sign(val["发现期均值"])) & (val["n"] >= MIN_N) & (val["holm_族内"] < ALPHA)
    return val[ok].reset_index()


def pending_seal_reviews(path: Path = REGISTRY) -> pd.DataFrame:
    """有晋级资格、但还没在封存段复核过的（研究族, 研究, 因子, 持有期）。"""
    ok = promotable(path)
    if ok.empty:
        return ok
    r = load(path)
    done = set(map(tuple, r.loc[r["阶段"] == "封存段", KEY].astype(str).values))
    return ok[[tuple(map(str, row)) not in done for row in ok[KEY].values]].reset_index(drop=True)


def seal_reviews(path: Path = REGISTRY) -> pd.DataFrame:
    """每条封存段复核 + 对应的发现期 / 验证期均值，标出是否同号。"""
    r = load(path)
    s = r[r["阶段"] == "封存段"].copy()
    if s.empty:
        return s
    for phase, col in (("发现期", "发现期均值"), ("验证期", "验证期均值")):
        m = r[r["阶段"] == phase].drop_duplicates(KEY, keep="last").set_index(KEY)["均值"]
        s[col] = [m.get(tuple(k), np.nan) for k in s[KEY].values]
    s["三段同号"] = (np.sign(s["均值"]) == np.sign(s["发现期均值"])) & (np.sign(s["均值"]) == np.sign(s["验证期均值"]))
    return s.reset_index(drop=True)


BIASED_POOLS = ("扩展池（描述）", "流动池")   # 价格面板里只有“现存 + 曾是标普成分”的股票：有幸存者偏差


def biased(family: str) -> bool:
    return any(m in str(family) for m in BIASED_POOLS)


def cleared_for_promotion(path: Path = REGISTRY, *, include_biased: bool = False) -> pd.DataFrame:
    """走完整条科学验证线的因子：晋级资格 + 封存段复核（三段同号、封存段 n ≥ SEAL_MIN_N、
    方向一致的 NW-t ≥ SEAL_MIN_T）。这是 SEE 自动试用 / 权重变化唯一认可的新因子来源。"""
    s = seal_reviews(path)
    if s.empty:
        return s
    t = s["nw_t"].astype(float) * np.sign(s["验证期均值"].astype(float))
    ok = s["三段同号"].astype(bool) & (s["n"].astype(int) >= SEAL_MIN_N) & (t >= SEAL_MIN_T)
    if not include_biased:   # 有幸存者偏差的股票池只能作参考，要在时点标普 500（含退市）上复现才算
        ok &= ~s["研究族"].map(biased)
    return s[ok].reset_index(drop=True)


def seal_report(path: Path = REGISTRY) -> str:
    """封存段复核的 Markdown 摘要（写进 shared/研究/封存段复核.md）。"""
    s = seal_reviews(path)
    lines = ["# 封存段复核（自动，每月）", "",
             f"封存段从 {SEAL_START.date()} 起。取得晋级资格（发现期 / 验证期同号、验证期 n ≥ {MIN_N}、族内 Holm p < {ALPHA}）"
             "的因子，在封存段上**只算一次**并登记；以后不重算、不调参。是否升级由用户决定，自动流程不改任何权重。", ""]
    pend = pending_seal_reviews(path)
    if s.empty:
        lines.append("还没有复核记录。")
    else:
        lines += ["| 研究族 | 因子 | 持有期 | 封存段区间 | n | 均值 | NW-t | p | 发现期均值 | 验证期均值 | 三段同号 |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, x in s.iterrows():
            lines.append(f"| {x['研究族']} | {x['因子']} | {x['持有期']} | {x['开始']}–{x['结束']} | {int(x['n'])} | "
                         f"{x['均值']:.4f} | {x['nw_t']:.2f} | {x['p']:.3g} | {x['发现期均值']:.4f} | "
                         f"{x['验证期均值']:.4f} | {'✅' if x['三段同号'] else '❌'} |")
        if (s["n"] < MIN_N).any():
            lines += ["", f"⚠️ 封存段样本 n < {MIN_N} 的只作方向参考，不足以单独下结论。"]
        clr = cleared_for_promotion(path)
        b = cleared_for_promotion(path, include_biased=True)
        b = b[b["研究族"].map(biased)]
        if not b.empty:
            lines += ["", "⚠️ 以下在“约 3000 流动池 / 扩展池”通过封存段，但这个股票池有幸存者偏差（价格面板里没有已退市的非标普小盘股），"
                      "只作线索，须在时点标普 500（含退市）上复现：" + "、".join(b["因子"].astype(str) + "（" + b["持有期"].astype(str) + "）")]
        lines += ["", f"走完验证线（三段同号、封存段 n ≥ {SEAL_MIN_N}、同向 NW-t ≥ {SEAL_MIN_T}）：" +
                  ("无" if clr.empty else "、".join(clr["因子"].astype(str) + "（" + clr["研究族"].astype(str) + "）")),
                  "这些因子才可能进入 SEE 自动试用；正式权重仍按 data/simons/auto_upgrade.json 的门槛和用户规则。"]
    lines += ["", f"等待复核：{len(pend)} 条" + ("" if pend.empty else "（" + "、".join(pend["因子"].astype(str)) + "）")]
    return "\n".join(lines) + "\n"


def forward_open_returns(open_: pd.DataFrame, close: pd.DataFrame, horizon: int, cost: float = 0.001) -> pd.DataFrame:
    """统一口径的未来收益：t 日收盘信号 → t+1 开盘买入 → t+1+h 开盘卖出，单边成本 cost。
    r = P_exit·(1−c) / (P_entry·(1+c)) − 1。退出日没有开盘价（退市 / 停牌）时用退出日之前最后一个有效收盘价
    （同 backtest_utils.exit_prices，不把退市股从样本里删掉）；样本末尾退出日还没到的一律 NaN。结果的索引是信号日 t。"""
    entry = open_.shift(-1)
    exit_ = open_.shift(-(horizon + 1))
    fallback = close.ffill().shift(-horizon)
    exit_ = exit_.where(exit_.notna(), fallback.where(entry.notna()))
    exit_.iloc[max(0, len(exit_) - horizon - 1):] = np.nan   # 样本末尾：退出日还没到，不是退市，不能用收盘价代替
    with np.errstate(divide="ignore", invalid="ignore"):
        r = exit_ * (1 - cost) / (entry * (1 + cost)) - 1
    return r.where(entry > 0).replace([np.inf, -np.inf], np.nan)


def run_study(signal: pd.DataFrame, open_: pd.DataFrame, close: pd.DataFrame, *, horizon: int, family: str,
              study: str, factor: str, split, universe: pd.DataFrame | None = None, universe_name: str = "",
              params: str = "", hypothesis: str = "", data_sha: str = "", seed="", cost: float = 0.001,
              min_n: int = 30, quantiles: int = 5, final_review: bool = False, register_results: bool = True,
              path: Path = REGISTRY, budgets: Path | None = None) -> dict:
    """统一入口（任务 41 第 4 条 / 任务 43）。signal：日期×股票，t 日收盘可得。
    1. 研究模式先把全部输入截到封存段之前（final_review=True 时不截）；
    2. 未来收益按 forward_open_returns，减去当日横截面均值成超额收益；
    3. 逐日 Spearman IC、分组多空（最高组 − 最低组）；
    4. 按实际成交日 split_cohorts(holding_sessions=h，入场 t+1、退出 t+1+h) 分发现 / 验证，跨界的两边都不用；
    5. NW 滞后 = max(h, 自动)；两段都登记（检验受试验预算约束）。"""
    from quant_lab.backtest_utils import split_cohorts
    from quant_lab.mre.cross_section import ic_series, quantile_returns
    from quant_lab.mre.timeseries import newey_west, nw_auto_lags

    if not final_review:
        signal, open_, close = (truncate(x) for x in (signal, open_, close))
        if universe is not None:
            universe = truncate(universe)
    sessions = pd.DatetimeIndex(open_.index)
    fwd = forward_open_returns(open_, close, horizon, cost)
    sig = signal.reindex(index=sessions, columns=open_.columns)
    if universe is not None:
        sig = sig.where(universe.reindex(index=sessions, columns=open_.columns).fillna(False).astype(bool))
    excess = fwd.sub(fwd.where(sig.notna()).mean(axis=1), axis=0)
    ic = ic_series(sig, excess, "spearman", min_n=max(5, quantiles * 2))
    spread = quantile_returns(sig, excess, q=quantiles)["多空"]
    dates = ic.dropna().index
    disc, val = split_cohorts(dates, None, pd.Timestamp(split), sessions=sessions, holding_sessions=horizon)
    exit_pos = sessions.searchsorted(dates, side="right") + horizon
    last_exit = sessions[min(int(exit_pos.max()), len(sessions) - 1)] if len(dates) else sessions[-1]
    check_window(last_exit, final_review=final_review)
    out = {"ic": ic, "spread": spread, "阶段": {}}
    for phase, mask in (("发现期", disc), ("验证期", val)):
        x = ic.loc[dates[mask]]
        lags = max(horizon, nw_auto_lags(len(x)))
        nw = newey_west(x, lags)
        sp = newey_west(spread.reindex(x.index).dropna(), lags)
        res = {"n": nw["n"], "开始": x.index.min() if len(x) else pd.NaT, "结束": x.index.max() if len(x) else pd.NaT,
               "IC均值": nw["mean"], "NW_t": nw["t"], "p": nw["p"], "多空均值": sp["mean"], "多空NW_t": sp["t"],
               "滞后": lags, "样本够": nw["n"] >= min_n}
        out["阶段"][phase] = res
        if register_results and nw["n"] > 0:
            register(family=family, study=study, factor=factor, phase=phase, start=res["开始"], end=res["结束"],
                     n=nw["n"], mean=nw["mean"], nw_t=nw["t"] if np.isfinite(nw["t"]) else float("nan"),
                     params=params, universe=universe_name, horizon=f"{horizon}日", hypothesis=hypothesis,
                     data_sha=data_sha, seed=seed, path=path, budgets=budgets, skip_duplicate=True,
                     failure="" if nw["n"] >= min_n else f"样本不足 n={nw['n']}<{min_n}",
                     note="final_review" if final_review else "")
    return out


def seal_study(signal: pd.DataFrame, open_: pd.DataFrame, close: pd.DataFrame, *, horizon: int, family: str,
               study: str, factor: str, params: str = "", universe: pd.DataFrame | None = None,
               universe_name: str = "", horizon_label: str | None = None, data_sha: str = "", cost: float = 0.001,
               path: Path = REGISTRY, budgets: Path | None = None) -> dict:
    """封存段复核（晋级评审，每个变体只做一次）：同一套口径，只统计入场日 ≥ SEAL_START 的样本，
    登记为阶段“封存段”。已复核过的（同族同研究同因子同参数同持有期）直接报错，防止反复看封存段。"""
    label = horizon_label or f"{horizon}日"
    r = load(path)
    if not r.empty and ((r["研究族"] == family) & (r["研究"] == study) & (r["因子"] == factor)
                        & (r["参数"] == str(params)) & (r["持有期"] == label) & (r["阶段"] == "封存段")).any():
        raise SealedDataError(f"{family} · {factor} · {params} · {label} 已做过封存段复核，不能重复")
    out = run_study(signal, open_, close, horizon=horizon, family=family, study=study, factor=factor,
                    split=SEAL_START, universe=universe, universe_name=universe_name, cost=cost,
                    final_review=True, register_results=False)
    v = out["阶段"]["验证期"]
    if v["n"] > 0:
        register(family=family, study=study, factor=factor, phase="封存段", start=v["开始"], end=v["结束"], n=v["n"],
                 mean=v["IC均值"], nw_t=v["NW_t"] if np.isfinite(v["NW_t"]) else float("nan"), params=params,
                 universe=universe_name, horizon=label, data_sha=data_sha, path=path, budgets=budgets,
                 note="晋级评审（封存段，只复核一次）")
    return v
