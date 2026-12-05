"""把最新异常期权汇总推到 Discord（DISCORD_WEBHOOK_URL），附 CSV 明细。不打印网址。不构成投资建议。"""
import glob
import os
import sys

import pandas as pd
import requests

url = os.getenv("DISCORD_WEBHOOK_URL", "").strip()
if not url:
    sys.exit("❌ 没有 DISCORD_WEBHOOK_URL")
files = sorted(glob.glob("data/options_unusual/*.csv"))
if not files:
    sys.exit("❌ 没有异常期权数据")
f = files[-1]
day = os.path.basename(f)[:-4]
d = pd.read_csv(f)
g = d.assign(看涨=d["成交额(百万$)"].where(d["方向"] == "看涨", 0), 看跌=d["成交额(百万$)"].where(d["方向"] == "看跌", 0)) \
     .groupby("代码")[["看涨", "看跌"]].sum()
g["合计"] = g.sum(axis=1)
g = g.sort_values("合计", ascending=False).head(12)
lines = [f"🔥 **异常期权 · {day} 收盘**（新开仓 ≥3 倍原持仓、≥50 万美元；看不出买卖方，状态：观察）", "```",
         f"{'代码':<6}{'看涨(百万$)':>10}{'看跌(百万$)':>10}  倾向"]
for tk, r in g.iterrows():
    lean = "偏多" if r["看涨"] > 2 * r["看跌"] else "偏空" if r["看跌"] > 2 * r["看涨"] else "分歧"
    lines.append(f"{tk:<6}{r['看涨']:>12.1f}{r['看跌']:>12.1f}  {lean}")
lines.append("```")
top = d[d["虚值%"] > -5].sort_values("成交额(百万$)", ascending=False).head(8)  # 去掉深度价内（多为换仓）
lines.append("**有方向意义的大单（剔除深度价内）**")
for _, r in top.iterrows():
    lines.append(f"• {r['代码']} {r['方向']} {r['行权价']:g}（{r['到期']}，{int(r['到期天数'])} 天，虚值 {r['虚值%']:+.1f}%）"
                 f" {r['成交额(百万$)']:.1f} 百万，量/仓 {r['量/仓']}")
lines.append("明细见附件 CSV。不构成投资建议。")
msg = "\n".join(lines)[:1990]
with open(f, "rb") as fh:
    r = requests.post(url, data={"content": msg, "username": "量化信号"},
                      files={"file": (f"异常期权-{day}.csv", fh, "text/csv")}, timeout=60)
print("✅ 已推送" if r.status_code in (200, 204) else f"❌ Discord 返回 {r.status_code}")
sys.exit(0 if r.status_code in (200, 204) else 1)
