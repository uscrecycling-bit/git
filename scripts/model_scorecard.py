"""模型成绩单（实盘纸面跟踪，模型“自己学”）：把 data/signals/ 里每个模型发过的信号，按真实后续行情自动打分。

规则（写死，不调参；口径见 quant_lab/scorecard_eval.py，2026-12-22 重做）
  每条信号：下一个开盘入场，持有到该模型自己的持有期；同一股票持有期内只算一次；每边扣 0.10%。
  个股同时比 SPY 和等权股票池；SPY / QQQ / IWM / DIA 用绝对收益。
  自动降级：≥6 个独立时间窗口且 t ≤ −2.6 → 模型共识不再计票。
  待升级：≥12 个独立时间窗口且 t ≥ +2.2、且跑赢 SPY → 只提示，必须经统一回测确认后由人工改状态（防止追逐运气）。
输出 data/model_registry.json（共识投票读取）、shared/模型成绩单.md。不构成投资建议。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import pro_model as pm  # noqa: E402
from quant_lab import scorecard_eval as se  # noqa: E402
from quant_lab import signals as sg  # noqa: E402
from simons_evolution.paper_competition import compare_paired  # noqa: E402

INDEX = {"SPY", "QQQ", "IWM", "DIA"}


def score(sig: pd.DataFrame, o: pd.DataFrame, H: int) -> pd.DataFrame:
    """未去重的逐条收益，只给下面“冠军 / 挑战者”同日同股配对用。"""
    days = o.index
    rows = []
    for _, r in sig.iterrows():
        d = sg_dir(r["方向"])
        if d == 0 or r["代码"] not in o.columns:
            continue
        i = days.searchsorted(pd.Timestamp(r["日期"]), side="right")  # 下一个交易日开盘
        if i + H >= len(days):
            continue
        a, b = o[r["代码"]].iloc[i], o[r["代码"]].iloc[i + H]
        if not (np.isfinite(a) and np.isfinite(b) and a > 0):
            continue
        ret = b / a - 1
        if r["代码"] not in INDEX:
            ret -= o["SPY"].iloc[i + H] / o["SPY"].iloc[i] - 1
        rows.append({"模型": r["模型"], "日期": r["日期"], "代码": r["代码"], "方向收益": d * ret})
    return pd.DataFrame(rows)


def sg_dir(x):
    return {"多": 1, "空": -1}.get(str(x), 0)


def load_pool(days: pd.DatetimeIndex) -> se.Pool:
    """等权股票池用仓库日线（data/kline，Alpaca 派生）；多读 60 天给 20 日均成交额预热。"""
    since = days[0] - pd.Timedelta(days=60)
    op, dv = {}, {}
    for p in sorted((ROOT / "data" / "kline").glob("*.csv")):
        if p.stem in INDEX:
            continue
        k = pd.read_csv(p, index_col=0, parse_dates=True)
        k = k[(k.index >= since) & ~k.index.duplicated(keep="last")]
        if len(k):
            op[p.stem], dv[p.stem] = k["Open"], k["Close"] * k["Volume"]
    return se.Pool(pd.DataFrame(op), pd.DataFrame(dv), days)


def fmt(x) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{x:+.2%}"


def main():
    sig = sg.load_all()
    if sig.empty:
        print("没有信号")
        return
    sig["日期"] = pd.to_datetime(sig["日期"])
    tks = sorted(set(sig["代码"].astype(str)) | {"SPY"})
    st = (sig["日期"].min() - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    o = pm.download_prices(tks, st)["Open"]
    reg_path = ROOT / "data" / "model_registry.json"
    reg = json.loads(reg_path.read_text(encoding="utf-8")) if reg_path.exists() else {}
    L = ["# 模型成绩单（纸面跟踪，自动更新）", "",
         "怎么打分（2026-12-22 重做）：下一个开盘入场，持有到**该模型自己的持有期**；同一股票在持有期内**只算一次**；每边扣 0.10% 成本；"
         "个股同时比 **SPY** 和**等权股票池**（信号日均成交额 ≥2,000 万美元），大盘 ETF 用绝对收益。",
         "“独立窗口”= 不同持有期时间段的个数：同一时间段里 90 只股票只算 1 个样本。t 按窗口算（Newey–West）。",
         "≥6 个窗口且 t ≤ −2.6 → **自动降级**（不再计票）；≥12 个窗口且 t ≥ +2.2 并跑赢 SPY → **待升级**（需统一回测确认）。", "",
         "| 模型 | 回测状态 | 持有期 | 原始信号 | 已到期（去重） | 独立窗口 | 比 SPY | 比等权 | t | 进行中 | 进行中暂算（比等权） | 自动结论 |",
         "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    s5, s20 = score(sig, o, 5), score(sig, o, 20)
    paired = {str(h): compare_paired(frame, horizon=h) for h, frame in ((5, s5), (20, s20))}
    pair_path = ROOT / "data" / "simons" / "paper_competition.json"
    pair_path.parent.mkdir(parents=True, exist_ok=True)
    pair_path.write_text(json.dumps({"updated": f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%dT%H:%M:%SZ}",
                                     "method": "same date and ticker; close signal, next open entry; 10bp per side",
                                     "comparisons": paired}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    ev = se.evaluate(sig, o, load_pool(o.index))
    for m, g in sig.groupby("模型"):
        r = se.summarize(ev[ev["模型"] == m])
        H = se.hold_days(m)
        num = lambda x, k=5: None if not np.isfinite(x) else round(float(x), k)  # noqa: E731
        old = {k: v for k, v in reg.get(m, {}).items() if k not in ("n20", "mean20", "t20")}  # 旧口径字段不再使用
        reg[m] = {**old, "live_status": r["status"], "hold_days": H, "n": r["n"], "windows": r["windows"], "vs_spy": num(r["spy"]),
                  "vs_equal_weight": num(r["ew"]), "t": num(r["t"], 2), "updated": f"{pd.Timestamp.today():%Y-%m-%d}"}
        L.append(f"| {m} | {g['状态'].iloc[-1]} | {H} 日 | {len(g)} | {r['n']} | {r['windows']} | {fmt(r['spy'])} | {fmt(r['ew'])} | "
                 f"{'—' if not np.isfinite(r['t']) else format(r['t'], '+.2f')} | {r['n_live']} | {fmt(r['live_ew'])} | {r['status']} |")
    reg_path.write_text(json.dumps(reg, ensure_ascii=False, indent=1), encoding="utf-8")
    L += ["", "## 冠军 / 挑战者配对纸面成绩", "",
          "冠军为统一模型；挑战者为西蒙斯多信号研究流。只比较同一信号日、同一股票且双方均有已到期结果的样本；每边扣 0.10% 入场与 0.10% 出场成本。未配对样本数和覆盖率一并报告。5/20 日滚动窗口重叠，配对 t 仅描述，不作为晋级显著性证据。", "",
          "| 持有期 | 配对数 | 覆盖率 | 冠军净均值 | 挑战者净均值 | 挑战者胜率 | 配对 t | 状态 |",
          "|---:|---:|---:|---:|---:|---:|---:|---|"]
    for h in ("5", "20"):
        p = paired[h]
        pct = lambda v: "—" if v is None else f"{v:.0%}"  # noqa: E731
        tval = "—" if p["paired_t"] is None else f"{p['paired_t']:+.2f}"
        L.append(f"| {h} 日 | {p['paired_observations']} | {pct(p['paired_coverage'])} | {fmt(p['mean_champion_net'])} | "
                 f"{fmt(p['mean_challenger_net'])} | {pct(p['challenger_win_rate'])} | {tval} | {p['status']} |")
    L += ["", "说明：纸面跟踪只看信号发出之后的真实行情；窗口少时运气成分大，所以升级仍要经过统一回测。“进行中暂算”没有到期，不能当成绩。",
          "持有 126 日（约 6 个月）的模型，纸面至少要约 3 年才满 6 个窗口，短期内只能靠统一回测判断。海龟等有自己离场规则的模型，这里按固定 20 日近似。",
          "等权股票池只含目前仍有日线文件的股票，有轻微幸存者偏差。",
          "每周六另有模型自动重训 / 重测（`backtests/weekly.txt`），大盘预测每天用最新已到期数据重训。不构成投资建议。"]
    (ROOT / "shared" / "模型成绩单.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
