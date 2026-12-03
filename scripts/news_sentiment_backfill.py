"""新闻情绪回补（FinBERT）：Alpaca/Benzinga 新闻 → 逐条打分 → 按（日期，股票）汇总，存 data/news_sent/<年>.csv.gz。

只保存汇总后的数字（条数、平均情绪、最强正负面），不保存新闻原文（有许可限制）。
"生效日"：美东 16:00 以后发布的新闻算到下一个自然日，避免用到收盘后才出现的消息。
情绪分 = P(正面) − P(负面)，模型 ProsusAI/finbert（基于 2014 年前的金融语料训练，未来信息泄露风险低）。
按年分块，已完成的年份跳过；每次运行受时间预算 NEWS_BUDGET_MIN 限制，可多次运行续跑。
用法：python scripts/news_sentiment_backfill.py [起始年] [结束年]
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant_lab import alpaca_data as ad  # noqa: E402

DEST = ROOT / "data" / "news_sent"
MODEL = os.getenv("FINBERT_MODEL", "ProsusAI/finbert")


class Scorer:
    def __init__(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        torch.set_num_threads(os.cpu_count() or 2)
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.m = AutoModelForSequenceClassification.from_pretrained(MODEL).eval()
        lab = {v.lower(): k for k, v in self.m.config.id2label.items()}
        self.pos, self.neg = lab["positive"], lab["negative"]

    def __call__(self, texts: list[str], bs: int = 64) -> np.ndarray:
        out = []
        with self.torch.no_grad():
            for i in range(0, len(texts), bs):
                enc = self.tok(texts[i:i + bs], padding=True, truncation=True, max_length=64, return_tensors="pt")
                p = self.torch.softmax(self.m(**enc).logits, dim=-1).numpy()
                out.append(p[:, self.pos] - p[:, self.neg])
        return np.concatenate(out) if out else np.array([])


def effective_date(ts: pd.Series) -> pd.Series:
    t = pd.to_datetime(ts, utc=True).dt.tz_convert("America/New_York")
    d = t.dt.normalize().dt.tz_localize(None)
    return d.where(t.dt.hour < 16, d + pd.Timedelta(days=1))


def do_month(scorer, start: pd.Timestamp) -> pd.DataFrame:
    end = start + pd.offsets.MonthBegin(1)
    rows = []
    for page in ad.news(start, min(end, pd.Timestamp.now(tz="America/New_York").tz_localize(None))):
        for n in page:
            syms = [s for s in (n.get("symbols") or []) if s.isalpha() and len(s) <= 5]
            if syms and n.get("headline"):
                rows.append((n["created_at"], n["headline"], syms))
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=["created_at", "headline", "symbols"])
    df["s"] = scorer(df["headline"].tolist())
    df["date"] = effective_date(df["created_at"])
    df["n_sym"] = df["symbols"].str.len()
    df = df[df["n_sym"] <= 5]  # 一条新闻挂太多股票的多是板块综述，去掉
    df = df.explode("symbols").rename(columns={"symbols": "symbol"})
    g = df.groupby(["date", "symbol"])["s"]
    out = pd.DataFrame({"n": g.size(), "sent": g.mean(), "max": g.max(), "min": g.min()}).reset_index()
    out["src"] = str(start.to_period("M"))  # 来源月份（续跑时按它替换，生效日可能跨到下个月）
    return out


def main(y0: int, y1: int):
    if not ad.has_keys():
        print("需要 Alpaca 钥匙")
        return
    DEST.mkdir(parents=True, exist_ok=True)
    budget, t0 = float(os.getenv("NEWS_BUDGET_MIN", "320")) * 60, time.time()
    scorer = Scorer()
    print(f"模型 {MODEL} 加载完成", flush=True)
    for y in range(y1, y0 - 1, -1):  # 新的年份先做
        path = DEST / f"{y}.csv.gz"
        done = pd.read_csv(path, parse_dates=["date"]) if path.exists() else pd.DataFrame()
        have = set(done["src"].astype(str)) if len(done) else set()
        for m in pd.period_range(f"{y}-01", f"{y}-12", freq="M")[::-1]:
            if m.start_time > pd.Timestamp.today() or (str(m) in have and m < pd.Timestamp.today().to_period("M")):
                continue
            if time.time() - t0 > budget:
                print("时间预算用完，下次继续", flush=True)
                return
            t1 = time.time()
            part = do_month(scorer, m.start_time)
            if len(part):
                done = pd.concat([done[done["src"].astype(str) != str(m)] if len(done) else done, part])
                done.sort_values(["date", "symbol"]).to_csv(path, index=False, compression="gzip")
            print(f"  {m}：{int(part['n'].sum()) if len(part) else 0} 条（按股票展开），用时 {time.time()-t1:.0f} 秒", flush=True)
    print("全部完成")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]) if a else 2015, int(a[1]) if len(a) > 1 else pd.Timestamp.today().year)
