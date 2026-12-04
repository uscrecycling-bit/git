"""模型成绩单（实盘纸面跟踪，模型“自己学”）：把 data/signals/ 里每个模型发过的信号，按真实后续行情自动打分。

规则（写死，不调参）
  每条信号：下一个开盘入场，看 5 / 20 个交易日；多 = 收益，空 = −收益，中性不计。
  个股信号用相对 SPY 的超额；SPY / QQQ / IWM 等大盘信号用绝对收益。
  自动降级：已到期信号 ≥30 条且 20 日方向收益的 t ≤ −2 → “自动降级”，模型共识不再计票。
  待升级：≥60 条且 t ≥ +2 → “待升级”，只提示，必须经统一回测确认后由人工改状态（防止追逐运气）。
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
from quant_lab import signals as sg  # noqa: E402

INDEX = {"SPY", "QQQ", "IWM", "DIA"}


def score(sig: pd.DataFrame, o: pd.DataFrame, H: int) -> pd.DataFrame:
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
         "每个模型发出的信号按真实后续行情打分：下一个开盘入场，多 = 赚涨幅、空 = 赚跌幅；个股算相对 SPY 的超额。",
         "≥30 条且 20 日 t ≤ −2 → **自动降级**（不再计票）；≥60 条且 t ≥ +2 → **待升级**（需统一回测确认）。", "",
         "| 模型 | 回测状态 | 信号数 | 5 日已到期 | 5 日平均 | 20 日已到期 | 20 日平均 | 20 日胜率 | t | 自动结论 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    s5, s20 = score(sig, o, 5), score(sig, o, 20)
    for m, g in sig.groupby("模型"):
        a = s5[s5["模型"] == m]["方向收益"] if len(s5) else pd.Series(dtype=float)
        b = s20[s20["模型"] == m]["方向收益"] if len(s20) else pd.Series(dtype=float)
        t = b.mean() / (b.std(ddof=1) / np.sqrt(len(b))) if len(b) > 2 and b.std() > 0 else np.nan
        live = "样本不足"
        if reg.get(m, {}).get("live_status") == "退役":
            continue
        if len(b) >= 30 and t <= -2:
            live = "自动降级"
        elif len(b) >= 60 and t >= 2:
            live = "待升级"
        elif len(b) >= 10:
            live = "跟踪中"
        reg[m] = {"live_status": live, "n20": int(len(b)), "mean20": None if b.empty else round(float(b.mean()), 5),
                  "t20": None if not np.isfinite(t) else round(float(t), 2), "updated": f"{pd.Timestamp.today():%Y-%m-%d}"}
        status = g["状态"].iloc[-1]
        f = lambda x: "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:+.2%}"  # noqa: E731
        L.append(f"| {m} | {status} | {len(g)} | {len(a)} | {f(a.mean() if len(a) else None)} | {len(b)} | "
                 f"{f(b.mean() if len(b) else None)} | {'' if b.empty else f'{(b > 0).mean():.0%}'} | "
                 f"{'' if not np.isfinite(t) else f'{t:+.2f}'} | {live} |")
    reg_path.write_text(json.dumps(reg, ensure_ascii=False, indent=1), encoding="utf-8")
    L += ["", "说明：纸面跟踪只看信号发出之后的真实行情，是最诚实的样本外成绩；但信号少时运气成分大，所以升级仍要经过统一回测。",
          "每周六另有模型自动重训 / 重测（`backtests/weekly.txt`），大盘预测每天用最新已到期数据重训。不构成投资建议。"]
    (ROOT / "shared" / "模型成绩单.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
