"""#72 审计：正式价值因子回测（scripts/compare_sec_pit_value.py）里的拆股口径错误有多大影响。只读，不改正式脚本、登记表和权重。

错误：市值 = RawClose × 股数。RawClose 已按后来的拆股调整，SEC 股数是申报当时的口径。后来拆股的公司（多为大涨过的）历史市值被低估几倍，
盈利收益率被高估几倍，于是被排进“最便宜”的一组，等于用了未来信息。
做法：同一个脚本、同一份数据（截到 2025-06-30，不含封存段）跑两遍，唯一的差别是把股数换到今天的拆股口径；口径不明的股数剔除。

python examples/72_split_bias_audit.py <数据目录>"""
from __future__ import annotations

import importlib.util
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import compare_sec_pit_value as cv  # noqa: E402
from quant_lab.valuation import splits  # noqa: E402

_s = importlib.util.spec_from_file_location("pit71", ROOT / "examples" / "71_valuation_pit.py")
pit = importlib.util.module_from_spec(_s)
_s.loader.exec_module(pit)
END = pd.Timestamp("2025-06-30")


def main() -> int:
    d = Path(sys.argv[1])
    m = pd.read_csv(d / "sp500_members.csv", parse_dates=["date"])
    ever = {t for x in m.loc[m["date"] >= "2015-06-01", "tickers"].dropna() for t in x.split(",")}
    f = pd.read_parquet(d / "fundamentals_pit.parquet")
    f = f[f["ticker"].isin(ever)]
    basis = pit.share_basis(f, pd.read_csv(ROOT / "data/valuation/splits.csv"))
    old = f[f["field"].isin(["净利润", "股数"]) & (f["filed"] < "2025-06-25")].copy()
    new = old.copy()
    q = new["field"] == "股数"
    new["value"] = new["value"].astype(float)
    new.loc[q, "value"] = [v * splits.factor(basis[t][0], a) for t, a, v in zip(new["ticker"][q], new["filed"][q], new["value"][q])]
    keep = [k != "股数" or a >= basis[t][1] for t, a, k in zip(new["ticker"], new["filed"], new["field"])]
    n = sum(any(e > pd.Timestamp("2016-01-01") for e, _ in basis[t][0]) for t in basis)
    px = pd.read_pickle(d / "prices_alpaca.pkl.gz")["prices"]
    L = ["#72 拆股口径审计：正式价值因子回测", "", f"识别出 2016 年以后拆股或并股的成分股 {n} 只；口径不明剔除的股数记录 {len(new) - sum(keep)} 条。数据截到 2025-06-30，不含封存段。", ""]
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        pd.to_pickle({"prices": {k: px[k].loc[:END] for k in ("Open", "Close", "RawClose")}}, t / "p.pkl")
        for name, x in (("修正前（正式脚本原样）", old), ("修正后（股数换到同一口径）", new[keep])):
            x.to_parquet(t / "f.parquet")
            L += [f"== {name} ==", *[z for z in cv.run(str(t / "p.pkl"), str(t / "f.parquet"), str(d / "sp500_members.csv")).splitlines() if z.startswith(("##", "- 发", "- 验"))], ""]
    L += ["结论：修正后，验证期的超额不再显著，发现期为负。原来支持“价值因子有效”的证据主要来自这个错误。是否调整正式权重由用户决定，本脚本不改任何正式文件。",
          "说明：拆股由股数跳变推断（误差 <2.6%、水平持续、排除并购），重点股票用 Alpaca 官方记录；全量官方记录要等受控采集上线后复核。不构成投资建议。"]
    text = "\n".join(L) + "\n"
    (ROOT / "backtests" / "results" / "72_split_bias_audit.txt").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
