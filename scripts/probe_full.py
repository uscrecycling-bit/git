import sys, time, threading, collections, gzip, json
from pathlib import Path
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R), str(R / "scripts")]
import live_window as w
from quant_lab import live_tape as lt
t = lt.Tape(w.dark_names()); w.connect_github(t); t.start(threading.Event()); t0 = time.time()
C = collections.Counter
while time.time() - t0 < 700:
    time.sleep(20); a = time.time(); s = t.state(); b = time.time() - a
    print("全天核对", round(time.time() - t0), "秒 成交", len(t.options.rows), "单子", len(t.orders), "暗池", len(t.dark.rows), "待上色", len(t.colorless), "待补", s["dark_ready"] or "无", "算一次", round(b, 2), "秒 大小KB", len(json.dumps(s)) // 1024, len(gzip.compress(json.dumps(s).encode(), 3)) // 1024, "出错", s["errors"], flush=True)
    if s["option_ready"] and not s["dark_ready"] and len(t.known) == len(t.premium) and not t.colorless and time.time() - t0 > 120: break
t.sync(); t.state(); t.made = (-1, 0); t.combine()
o = t.orders
print("全天核对 对账", t.option_sync, "|", t.dark_sync, "| OI", len(t.oi), "| 出错", dict(t.err))
print("全天核对 单腿", sum(not x["multi"] for x in o), dict(C(x["side"] for x in o if not x["multi"])), "组合", sum(x["multi"] for x in o), dict(C(x["side"] for x in o if x["multi"])))
print("全天核对 组合种类", C(x["name"] for x in o if x["multi"]).most_common(20))
two = [x for x in o if x["name"] in ("Call Spread", "Put Spread")]; print("全天核对 价差单", len(two), dict(C(x["side"] for x in two)))
K = [t.card(x["id"]) for x in o]; json.dumps(K)
print("全天核对 卡片", len(K), "有图", sum(bool(k["payoff"]) for k in K), "颜色", dict(C(k["side"] for k in K)), "组合里", dict(C(k["side"] for k, x in zip(K, o) if x["multi"])), "估算", sum(bool(x.get("tilt")) for x in o))
print("全天核对 没有保本", sum(bool(k["payoff"]) and k["payoff"]["stats"][1][1] == "没有" for k in K), "没有中文名", dict(C(x["name"] for x in o if x["multi"] and x["name"] not in lt.NAMES)))
print("全天核对 暗池点开", sum("今天合计" in t.dark_ticket(x["id"]) for x in t.dark.all()[:300]))
