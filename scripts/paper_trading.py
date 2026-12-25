"""Alpaca 模拟账户 · 短 / 中 / 长三线自动操作（设计见 shared/设计/SQRC操作系统-V2.0.md；选股和执行细节沿用 V1.0）。

只连 Alpaca **模拟**地址（PAPER_URL 写死），启动时校验账号是模拟账户（account_number 以 PA 开头），否则退出。
用户 2026-12-06 批准；Claude 专门负责。不碰真实账户，不构成投资建议。

用法（GitHub Actions paper-trading.yml）：
  python scripts/paper_trading.py open     # 开盘后 9:35：同步 → 按上一交易日收盘信号离场 → 新开仓 → 挂止损
  python scripts/paper_trading.py guard    # 10:05：同步成交 → 核对每个持仓都有止损单（买单自带止损）
  python scripts/paper_trading.py close    # 收盘后 16:10：同步 → 确保止损 → 记净值 → 写报告 → Discord
  python scripts/paper_trading.py plan     # 本地 / 无密钥：只打印今天会买卖什么（不连账户）
密钥：优先 APCA_PAPER_KEY_ID / APCA_PAPER_SECRET_KEY，没有就用 APCA_API_KEY_ID / APCA_API_SECRET_KEY。
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "paper_trading"
K = ROOT / "data" / "kline"
PAPER_URL = "https://paper-api.alpaca.markets"  # 写死：永远不连真实账户
DATA_URL = "https://data.alpaca.markets"        # 只读行情（现价、当日收盘），不能下单

LINES = {  # 资金占比、最多几只、单笔风险（占总资金）、订单前缀
    # 用户 2026-12-06：“先注重在中短线跟中线，长线不要” → 长线停用（share 0），资金给短线 40%、中线 60%
    # 2026-12-24 V2.0：中线最多 5 只 × 单只 10%，实际只能用 50%，额度改为 50%
    "短线": {"share": 0.40, "max_n": 4, "risk": 0.005, "pre": "S"},
    "中线": {"share": 0.50, "max_n": 5, "risk": 0.01, "pre": "M"},
    "长线": {"share": 0.0, "max_n": 0, "risk": 0.01, "pre": "L"},
}
MAX_POS = 0.10       # 单只 ≤ 总资金 10%
MONTH_STOP = -0.06   # 当月亏 6% 暂停新开仓
DRAWDOWN_STOP = -0.12  # 从最高净值回撤 12%：停开新仓，直到在 开关.json 写“回撤重置日”（用户 2026-12-24）
SECTOR_MAX = 0.30    # 同一行业 ≤ 总资金 30%；共振榜没有行业的（标为 SPY）无法检查
LONG_STOP = 0.15     # 长线止损 15%
COLS = ["线", "代码", "入场日", "入场价", "股数", "止损", "初始风险", "批次", "已减半", "状态", "备注"]


# ---------- 数据 ----------
def kline(t: str) -> pd.DataFrame:
    return pd.read_csv(K / f"{t}.csv", index_col=0, parse_dates=True)


def atr14(b: pd.DataFrame) -> float:
    tr = pd.concat([b["High"] - b["Low"], (b["High"] - b["Close"].shift()).abs(), (b["Low"] - b["Close"].shift()).abs()], axis=1).max(axis=1)
    return float(tr.ewm(alpha=1 / 14, adjust=False).mean().iloc[-1])


def load_state() -> pd.DataFrame:
    p = D / "持仓.csv"
    if p.is_file():
        s = pd.read_csv(p, dtype=str).fillna("")
        return s.reindex(columns=COLS, fill_value="")
    return pd.DataFrame(columns=COLS)


def save_state(s: pd.DataFrame) -> None:
    D.mkdir(parents=True, exist_ok=True)
    s.to_csv(D / "持仓.csv", index=False)


def switch_on() -> bool:
    p = D / "开关.json"
    return not p.is_file() or json.loads(p.read_text(encoding="utf-8")).get("enabled", True) is True


def value_lists() -> tuple[set, set]:
    sys.path.insert(0, str(ROOT / "scripts"))
    import resonance_board as rb  # noqa: PLC0415
    good, _ = rb.good_company_set()
    return rb.value_set(), good


# ---------- 选股（纯函数，可测试） ----------
def no_earnings(r: pd.DataFrame) -> pd.Series:
    """财报前不开新仓（用户 2026-12-17 同意：12-17 中线买了次日发财报的 CCL）。
    共振榜“财报”列在 5 个自然日（约 3 个交易日）内有财报时标 ⚠️MM-DD；已持仓照常管理。"""
    if "财报" not in r:
        return pd.Series(True, index=r.index)
    return r["财报"].fillna("").astype(str).str.strip().eq("")


def pick_short(r: pd.DataFrame, taken: set, n: int) -> pd.DataFrame:
    """短线 = 技术 + 资金 + 情绪三者同向（用户 2026-12-06：“短线就依赖你那个技术分析跟资金分析、情绪分析”）：
    技术：②上升、技术 ≥4、ADX ≥20、20 日跑赢 SPY；资金：5 日大单净流入（>0）；情绪：不贪婪（恐慌消退 / 中性最好）；
    SQM 没有顶部 / 派发信号。按 20 日相对强度排序。💭 未验证，观察。"""
    m = ((r["阶段"] == "②上升") & (r["技术"] >= 4) & (r["ADX值"] >= 20) & (r["相对20"] > 0)
         & (r["资金"] > 0) & ~r["情绪档"].astype(str).str.contains("贪婪") & ~r["统一结论"].astype(str).str.match("🟠|🔴")
         & ~r["代码"].isin(taken) & no_earnings(r))
    return r[m].sort_values("相对20", ascending=False).head(n)


def pick_mid(r: pd.DataFrame, taken: set, n: int) -> pd.DataFrame:
    """中线·SQM：✅（价值因子）+ ②上升 + 技术 ≥3；按趋势分。"""
    m = (r["统一结论"].astype(str).str.startswith("✅") & (r["阶段"] == "②上升") & (r["技术"] >= 3)
         & ~r["代码"].isin(taken) & no_earnings(r))
    return r[m].sort_values("趋势分", ascending=False).head(n)


def pick_long(r: pd.DataFrame, taken: set, n: int, value: set, good: set) -> pd.DataFrame:
    """长线·价值 + 基本面：价值前 20% ∩ 好公司 ∩ 非④下跌；按趋势分（同等便宜里先买走势健康的）。"""
    m = r["代码"].isin(value & good) & (r["阶段"] != "④下跌") & ~r["代码"].isin(taken)
    return r[m].sort_values("趋势分", ascending=False).head(n)


def not_correlated(t: str, held: list, day=None, hi: float = 0.7) -> bool:
    if not held:
        return True
    try:
        px = pd.DataFrame({x: kline(x)["Close"] for x in held + [t]})
        if day is not None:
            px = px[px.index <= day]
        c = px.pct_change().tail(120).corr()[t].drop(t)
        return not (c > hi).any()
    except Exception:  # noqa: BLE001
        return False


def shares(equity: float, line: str, px: float, stop: float, line_room: float, gate: float, batch: float = 1.0) -> int:
    """股数 = min(单笔风险 × 闸门 ÷ 每股风险, 单只 10% × 闸门, 剩余额度) × 批次比例。
    V1 的闸门只减风险，止损近时被 10% 上限盖住，减半没有效果（HPQ 2026-12-23）。"""
    if px <= 0 or stop >= px:
        return 0
    risk = equity * LINES[line]["risk"] * gate
    n = min(risk / (px - stop), equity * MAX_POS * gate / px, max(line_room, 0) / px) * batch
    return max(int(n), 0)


def stop_for(line: str, row: pd.Series, a: float) -> float:
    c = float(row["收盘"])
    if line == "短线":
        return round(c + 0.3 * a - a, 2)            # 限价（收盘 + 0.3ATR）下方 1 ATR
    if line == "中线":
        s = min(float(row["止损价"]) if pd.notna(row["止损价"]) else c - a, c - a)
        return round(max(s, c * 0.92), 2)           # 最多 8%
    return round(c * (1 - LONG_STOP), 2)


def exit_reason(p: pd.Series, row: pd.Series | None, b: pd.DataFrame, value: set, good: set, month_start: bool) -> tuple[str, str]:
    """返回（动作, 原因）：动作 = 'all' / 'half' / ''。只用上一交易日收盘及以前的数据。"""
    c = float(b["Close"].iloc[-1])
    entry, r0 = float(p["入场价"]), float(p["初始风险"] or 0)
    held_days = int((b.index > pd.Timestamp(p["入场日"])).sum())
    halved = p["已减半"] == "1"
    sqm_sell = row is not None and bool(pd.Series([str(row["统一结论"])]).str.match("🟠|🔴").iloc[0])
    if p["线"] == "短线":
        if r0 > 0 and not halved and c >= entry + 2 * r0:
            return "half", "+2R 先卖一半"
        if halved and c < b["Close"].tail(10).mean():
            return "all", "减半后跌破 10 日线"
        if held_days >= 10 and (r0 <= 0 or c < entry + r0):
            return "all", "10 天没到 +1R（时间止损）"
        if sqm_sell:
            return "all", "SQM 顶部 / 派发"
    elif p["线"] == "中线":
        if not halved and c >= entry * 1.20:
            return "half", "+20% 先卖一半"
        if len(b) >= 50 and c < b["Close"].tail(50).mean():
            return "all", "收盘跌破 50 日线"
        if sqm_sell:
            return "all", "SQM 顶部 / 派发"
    elif p["线"] == "长线" and month_start:
        if p["代码"] not in value:
            return "all", "月度复核：掉出价值前 20%"
        if p["代码"] not in good:
            return "all", "月度复核：不再是好公司（盈利能力 / 应计质量）"
    return "", ""


# ---------- Alpaca 模拟账户 ----------
class Paper:
    def __init__(self) -> None:
        import requests  # noqa: PLC0415
        k = os.getenv("APCA_PAPER_KEY_ID") or os.getenv("APCA_API_KEY_ID") or ""
        s = os.getenv("APCA_PAPER_SECRET_KEY") or os.getenv("APCA_API_SECRET_KEY") or ""
        if not k or not s:
            raise SystemExit("没有 Alpaca 密钥")
        self.h = requests.Session()
        self.h.headers.update({"APCA-API-KEY-ID": k, "APCA-API-SECRET-KEY": s})
        acct = self.get("/v2/account")
        if not str(acct.get("account_number", "")).startswith("PA"):
            raise SystemExit("不是 Alpaca 模拟账户，拒绝运行")
        self.acct = acct

    def _req(self, method: str, path: str, **kw):
        r = self.h.request(method, PAPER_URL + path, timeout=30, **kw)
        if r.status_code in (401, 403):
            raise SystemExit(f"模拟地址拒绝这组密钥（HTTP {r.status_code}）：需要在 Alpaca Paper 页面生成模拟密钥，存为 APCA_PAPER_KEY_ID / APCA_PAPER_SECRET_KEY")
        if r.status_code >= 400:  # 打印 Alpaca 的错误说明（不含密钥），便于排查
            try:
                msg = r.json().get("message", "")
            except ValueError:
                msg = ""
            print(f"Alpaca {method} {path.split('?')[0]} → HTTP {r.status_code} {msg}")
        r.raise_for_status()
        return r.json() if r.text else {}

    def get(self, path, **params):
        return self._req("GET", path, params=params)

    def order(self, sym: str, qty: int, side: str, typ: str = "market", tif: str = "day", limit=None, stop=None, cid: str = "", attached_stop=None):
        body = {"symbol": sym, "qty": str(qty), "side": side, "type": typ, "time_in_force": tif}
        if limit is not None:
            body["limit_price"] = f"{limit:.2f}"
        if stop is not None:
            body["stop_price"] = f"{stop:.2f}"
        if attached_stop is not None:  # OTO：主单成交后自动激活止损；跟随主单当天有效，收盘后由 ensure_stops 换成长期有效
            body |= {"order_class": "oto", "stop_loss": {"stop_price": f"{attached_stop:.2f}"}}
        if cid:
            body["client_order_id"] = cid[:48]
        return self._req("POST", "/v2/orders", json=body)

    def snapshot(self, sym: str) -> dict:
        """只读行情快照；取不到返回 {}（由调用方决定怎么处理，不猜价格）。"""
        try:
            r = self.h.get(f"{DATA_URL}/v2/stocks/{sym}/snapshot", params={"feed": "iex"}, timeout=30)
            return r.json() or {} if r.status_code == 200 else {}
        except Exception as exc:  # noqa: BLE001
            print(f"⚠️ {sym} 行情快照取不到：{type(exc).__name__}")
            return {}

    def last_price(self, sym: str) -> float | None:
        """今天的最新成交价；没有今天的成交就返回 None。"""
        q = self.snapshot(sym).get("latestTrade") or {}
        return float(q["p"]) if q.get("p") and ny_date(q.get("t")) == date.today() else None

    def day_close(self, sym: str) -> float | None:
        """今天的日线收盘；日期不是今天就返回 None。"""
        b = self.snapshot(sym).get("dailyBar") or {}
        return float(b["c"]) if b.get("c") and ny_date(b.get("t")) == date.today() else None

    def cancel(self, oid: str):
        return self._req("DELETE", f"/v2/orders/{oid}")

    def open_orders(self, sym: str | None = None) -> list:
        o = self.get("/v2/orders", status="open", limit=500)
        return [x for x in o if sym is None or x["symbol"] == sym]

    def positions(self) -> dict:
        return {p["symbol"]: p for p in self.get("/v2/positions")}


def ny_date(ts) -> date | None:
    try:
        return pd.Timestamp(ts).tz_convert("America/New_York").date()
    except (TypeError, ValueError):
        return None


def gap_block(price: float | None, stop: float) -> str:
    """下单前检查跳空：现价已到止损或更低就不买（2026-12-18 KOD：止损 128.56，跳空后 123.28 成交）。返回不买的原因，空 = 可以买。"""
    if price is None or not np.isfinite(price):
        return "拿不到今天的现价"
    return f"现价 {price:.2f} 已在止损 {stop:.2f} 或以下" if price <= stop else ""


def fix_spy(nv: pd.DataFrame, close: pd.Series, today: str, today_close: float | None) -> pd.DataFrame:
    """SPY 基准按日期对齐。收盘步骤 16:13 运行时 data/kline 还没有当天日线，旧写法会记成前一天的收盘。
    已有日线的日期一律用日线回填；当天用行情快照，取不到就留空，下次运行自动补。"""
    nv = nv.copy()
    nv["SPY"] = pd.to_numeric(nv["SPY"], errors="coerce")
    for i, d in nv["日期"].items():
        d0 = pd.Timestamp(d)
        if len(close) and d0 <= close.index[-1]:
            nv.at[i, "SPY"] = round(float(close.asof(d0)), 2)
        elif d == today:
            nv.at[i, "SPY"] = np.nan if today_close is None else round(float(today_close), 2)
    return nv


def spy_text(nv: pd.DataFrame) -> str:
    a, b = nv["SPY"].iloc[0], nv["SPY"].iloc[-1]
    return f"{b / a - 1:+.2%}" if pd.notna(a) and pd.notna(b) else "待更新"


# ---------- 流程 ----------
def sync(api: Paper, s: pd.DataFrame) -> pd.DataFrame:
    """按 Alpaca 实际持仓更新状态：待成交 → 持有（记成交均价）；持有但仓位没了 → 已平仓（多半是止损触发）。"""
    pos = api.positions()
    open_buys = {o["symbol"] for o in api.open_orders() if o["side"] == "buy"}
    for i, p in s.iterrows():
        t = p["代码"]
        if p["状态"] == "待成交":
            if t in pos:
                s.at[i, "状态"] = "持有"
                s.at[i, "入场价"] = f"{float(pos[t]['avg_entry_price']):.2f}"
                s.at[i, "股数"] = str(int(float(pos[t]["qty"])))
                s.at[i, "初始风险"] = f"{float(s.at[i, '入场价']) - float(p['止损']):.2f}"
            elif t not in open_buys:
                s.at[i, "状态"] = "未成交撤销"
        elif p["状态"] == "持有":
            if t not in pos:
                s.at[i, "状态"] = "已平仓"
                s.at[i, "备注"] = (p["备注"] + "｜仓位已清（止损触发或手动）").strip("｜")
            else:
                s.at[i, "股数"] = str(int(float(pos[t]["qty"])))
    return s


def wait_no_sells(api: Paper, t: str) -> None:
    """撤单是异步的：等卖单撤完、股数释放，否则新卖单会被 422 拒绝。"""
    for _ in range(20):
        if not [o for o in api.open_orders(t) if o["side"] == "sell"]:
            return
        time.sleep(0.5)


def ensure_stops(api: Paper, s: pd.DataFrame, overnight: bool = False) -> None:
    """每个持仓都要有覆盖全部股数的 GTC 止损单；不对就撤掉重挂。"""
    pos = api.positions()
    for _, p in s[s["状态"] == "持有"].iterrows():
        t = p["代码"]
        if t not in pos:
            continue
        qty = int(float(pos[t]["qty"]))
        stops = [o for o in api.open_orders(t) if o["side"] == "sell" and o["type"] == "stop"]
        if sum(int(float(o["qty"])) for o in stops) == qty and all(abs(float(o["stop_price"]) - float(p["止损"])) < 0.01 for o in stops) and not (
                overnight and any(o.get("time_in_force", "gtc") != "gtc" for o in stops)):  # 收盘后：买单自带的当天止损换成长期有效
            continue
        try:
            for o in stops:
                api.cancel(o["id"])
            # 撤单是异步的：等股数从“挂单占用”里释放，否则新止损单会被 422 拒绝
            for _ in range(20):
                if not [o for o in api.open_orders(t) if o["side"] == "sell" and o["type"] == "stop"]:
                    break
                time.sleep(0.5)
            if qty > 0:
                cid = f"{LINES[p['线']]['pre']}-STOP-{t}-{datetime.now():%m%d%H%M%S}"
                api.order(t, qty, "sell", "stop", "gtc", stop=float(p["止损"]), cid=cid)
        except Exception as exc:  # 一只出错不影响其他持仓挂止损
            resp = getattr(exc, "response", None)
            msg = ""
            if resp is not None:
                try:
                    msg = resp.json().get("message", "")
                except ValueError:
                    pass
            if "less than current price" in msg and qty > 0:
                # 现价已在止损价下方 = 止损已触发：按规则离场（收盘后挂的市价单在下一个开盘成交）
                api.order(t, qty, "sell", "market", "day", cid=f"{LINES[p['线']]['pre']}-STOPX-{t}-{datetime.now():%m%d%H%M%S}")
                print(f"🔴 {t} 现价已低于止损 {float(p['止损']):.2f}：挂市价卖出 {qty} 股")
            else:
                print(f"⚠️ {t} 止损单没挂上：{type(exc).__name__} {msg}")


def month_paused(equity: float) -> bool:
    p = D / "净值.csv"
    if not p.is_file():
        return False
    nv = pd.read_csv(p, parse_dates=["日期"])
    prev = nv[nv["日期"] < pd.Timestamp(date.today().replace(day=1))]
    if prev.empty:
        return False
    return equity / float(prev["净值"].iloc[-1]) - 1 <= MONTH_STOP


def drawdown_paused(equity: float) -> bool:
    """从最高净值回撤超过 12% 就停开新仓；触发后不会因为反弹自动恢复，要人工写“回撤重置日”。"""
    p, sw = D / "净值.csv", D / "开关.json"
    nv = pd.read_csv(p, parse_dates=["日期"]) if p.is_file() else pd.DataFrame(columns=["日期", "净值"])
    since = json.loads(sw.read_text(encoding="utf-8")).get("回撤重置日", "") if sw.is_file() else ""
    if since:
        nv = nv[nv["日期"] >= pd.Timestamp(since)]
    v = pd.Series([*nv["净值"].astype(float), float(equity)])
    return bool((v / v.cummax() - 1).min() <= DRAWDOWN_STOP)


def market_gate(status: str, above200: bool) -> dict:
    """操作系统第 ① 步：大盘状态 → 总仓位上限、两条线额度、新仓系数。状态读不到按“承压”。"""
    if "调整" in status:
        return {"状态": "调整中", "上限": 0.0, "系数": 0.0, "额度": {"短线": 0.0, "中线": 0.0}}
    if "确认上升" in status and above200:
        return {"状态": "确认上升", "上限": 0.90, "系数": 1.0, "额度": {"短线": 0.40, "中线": 0.50}}
    return {"状态": "承压", "上限": 0.50, "系数": 0.5, "额度": {"短线": 0.20, "中线": 0.30}}


def sqm_cap() -> float:
    """SQM 闸门的总仓位上限（广度、恐慌消退、波动预测、大盘状态）。和共振榜用同一函数、同一数据；算不出按 0.5。"""
    try:
        import resonance_board as rb  # noqa: PLC0415
        from quant_lab import unified_model as um  # noqa: PLC0415
        spyb = kline("SPY")
        day = spyb.index[-1]
        vol, fc = um.load_inputs(ROOT)
        ctx = rb.market_context(asof=day)
        g = um.market_gate(ctx.get("上200"), bool(ctx.get("冲洗")), um.panic_subsiding(vol, asof=day),
                           um.vol_factor(fc, asof=day), rb.market_status(spyb))
        return float(g["仓位上限"])
    except Exception as exc:  # noqa: BLE001
        print(f"⚠️ SQM 闸门算不出（{type(exc).__name__}），按 50%")
        return 0.5


def stricter(g: dict, cap: float) -> dict:
    """两个闸门合成一个：总仓位取更低的上限，新仓系数取更严的。"""
    k = 0.0 if cap <= 0 else 0.5 if cap < 0.8 else 1.0
    out = {**g, "上限": min(g["上限"], cap), "系数": min(g["系数"], k)}
    if out["系数"] < g["系数"]:
        base = market_gate("调整中" if k == 0 else "承压", True)
        out |= {"额度": base["额度"], "状态": f"{g['状态']}，SQM {'不开新仓' if k == 0 else '减半'}"}
    return out


def current_gate() -> dict:
    spyb = kline("SPY")
    try:
        import resonance_board as rb  # noqa: PLC0415
        status = str(rb.market_status(spyb)["状态"])
    except Exception:  # noqa: BLE001
        status = ""
    return stricter(market_gate(status, bool(spyb["Close"].iloc[-1] >= spyb["Close"].tail(200).mean())), sqm_cap())


def gate_text(g: dict, equity: float, mv: dict) -> str:
    used = sum(mv.values()) / equity if equity else 0.0
    why = ("大盘调整中" if g["系数"] == 0 else "当月亏损到 6%" if month_paused(equity) else "从最高点回撤到 12%" if drawdown_paused(equity)
           else "已到上限" if used >= g["上限"] else "")
    return f"🚦 大盘{g['状态']}：总仓位上限 {g['上限']:.0%}，已用 {used:.0%}" + (f"，不开新仓（{why}）" if why else "")


def sector(rr: pd.DataFrame, t: str) -> str:
    v = str(rr.at[t, "行业"]) if t in rr.index and "行业" in rr else ""
    return {"SMH": "XLK", "SPY": "", "nan": ""}.get(v, v)


def plan(s: pd.DataFrame, equity: float, mv: dict, month_start: bool) -> tuple[list, list]:
    """返回（卖单计划, 买单计划）。只用 data/resonance_board.csv 与 data/kline（上一交易日收盘）。"""
    r = pd.read_csv(ROOT / "data/resonance_board.csv")
    rr = r.set_index("代码")
    value, good = value_lists()
    g = current_gate()
    gate = g["系数"]
    sells = []
    for i, p in s[s["状态"] == "持有"].iterrows():
        act, why = exit_reason(p, rr.loc[p["代码"]] if p["代码"] in rr.index else None, kline(p["代码"]), value, good, month_start)
        if act:
            sells.append({"i": i, "代码": p["代码"], "动作": act, "原因": why})
    buys = []
    total = equity * g["上限"] - sum(mv.values())  # 总仓位剩余额度；当天要卖的先不算腾出来，次日再用
    if gate <= 0 or total <= 0 or month_paused(equity) or drawdown_paused(equity):
        return sells, buys
    active = s[s["状态"].isin(["持有", "待成交"])]
    taken = set(active["代码"])
    held = list(taken)
    by_sector: dict[str, float] = {}
    for t, v in mv.items():
        by_sector[sector(rr, t)] = by_sector.get(sector(rr, t), 0.0) + v
    for line, cfg in LINES.items():
        if cfg["max_n"] <= 0:
            continue  # 停用的线
        mine = active[active["线"] == line]
        room = equity * g["额度"].get(line, cfg["share"]) - sum(mv.get(t, 0.0) for t in mine["代码"])
        slots = cfg["max_n"] - len(mine)
        if line == "长线":
            if not month_start:
                continue
            for i, p in mine.iterrows():  # 已有长线：第 2、3 批
                if p["状态"] == "持有" and int(p["批次"] or 1) < 3 and p["代码"] in value & good and p["代码"] in rr.index:
                    row = rr.loc[p["代码"]]
                    n = shares(equity, line, float(row["收盘"]), float(p["止损"]), room, gate, 1 / 3)
                    if n > 0:
                        buys.append({"线": line, "代码": p["代码"], "股数": n, "类型": "market", "限价": None, "止损": float(p["止损"]), "加仓行": i})
                        room -= n * float(row["收盘"])
            cand = pick_long(r, taken, 3 * cfg["max_n"], value, good)
        elif line == "中线":
            cand = pick_mid(r, taken, 3 * cfg["max_n"])
        else:
            cand = pick_short(r, taken, 3 * cfg["max_n"])
        for _, row in cand.iterrows():
            if slots <= 0 or room <= 0 or total <= 0:
                break
            t = row["代码"]
            if not not_correlated(t, held):
                continue
            try:
                a = atr14(kline(t))
            except Exception:  # noqa: BLE001
                continue
            stop = stop_for(line, row, a)
            lim = round(float(row["收盘"]) + 0.3 * a, 2) if line == "短线" else None
            px = lim or float(row["收盘"])
            sec = sector(rr, t)
            left = equity * SECTOR_MAX - by_sector.get(sec, 0.0) if sec else room
            n = shares(equity, line, px, stop, min(room, total, left), gate, 1 / 3 if line == "长线" else 1.0)
            if n <= 0:
                continue
            buys.append({"线": line, "代码": t, "股数": n, "类型": "limit" if lim else "market", "限价": lim, "止损": stop})
            taken.add(t)
            held.append(t)
            room -= n * px
            total -= n * px
            by_sector[sec] = by_sector.get(sec, 0.0) + n * px
            slots -= 1
    return sells, buys


def first_trading_day_of_month(api: Paper) -> bool:
    today = date.today()
    cal = api.get("/v2/calendar", start=today.replace(day=1).isoformat(), end=today.isoformat())
    return bool(cal) and cal[0]["date"] == today.isoformat()


def opened_today() -> bool:
    p = D / "开盘日.txt"
    return p.is_file() and p.read_text(encoding="utf-8").strip() == date.today().isoformat()


def previous_session(api: Paper) -> str:
    today = date.today()
    cal = api.get("/v2/calendar", start=(today - pd.Timedelta(days=12)).isoformat(), end=today.isoformat())
    return max((c["date"] for c in cal if c["date"] < today.isoformat()), default="")


def stale_data(api: Paper) -> str:
    """行情和选股名单必须是上一交易日的；不是就不开新仓（离场照做）。返回原因，空 = 正常。"""
    want = previous_session(api)
    if not want:
        return "交易日历没读到"
    k = str(kline("SPY").index[-1].date())
    b = str(pd.read_csv(ROOT / "data/resonance_board.csv", usecols=["price_as_of"])["price_as_of"].dropna().max())[:10]
    bad = [f"{n}停在 {d}" for n, d in (("行情", k), ("选股名单", b)) if d != want]
    return f"应为 {want}，{'、'.join(bad)}" if bad else ""


def unprotected(api: Paper, s: pd.DataFrame) -> list[str]:
    """没有被止损单完全覆盖的持仓；账户里有、记录里没有的持仓也算。"""
    pos, orders = api.positions(), api.open_orders()
    cover: dict[str, int] = {}
    for o in orders:
        if o["side"] == "sell" and o["type"] == "stop":
            cover[o["symbol"]] = cover.get(o["symbol"], 0) + int(float(o["qty"]))
    return sorted(t for t, p in pos.items() if cover.get(t, 0) < int(float(p["qty"])))


def run_open(api: Paper) -> list[str]:
    clock = api.get("/v2/clock")
    if not clock.get("is_open"):
        return ["今天休市，不操作"]
    if opened_today():      # 开盘步骤有两个启动来源（价格监控 + GitHub 定时），一天只做一次
        print("今天的开盘步骤已做过，不重复下单")
        return []
    s = sync(api, load_state())
    for o in api.open_orders():  # 昨天没成交的买入限价单撤掉
        if o["side"] == "buy" and not str(o["submitted_at"]).startswith(date.today().isoformat()):
            api.cancel(o["id"])
    ensure_stops(api, s)          # 先补挂，再检查；仍有缺口就不开新仓
    naked = unprotected(api, s)
    pos = api.positions()
    mv = {t: float(p["market_value"]) for t, p in pos.items()}
    equity = float(api.get("/v2/account")["equity"])
    sells, buys = plan(s, equity, mv, first_trading_day_of_month(api))
    log = [gate_text(current_gate(), equity, mv)]
    for x in sells:
        p = s.loc[x["i"]]
        t = p["代码"]
        if t not in pos:
            continue
        qty = int(float(pos[t]["qty"]))
        n = qty if x["动作"] == "all" else qty // 2
        if n <= 0:
            continue
        for o in api.open_orders(t):
            if o["side"] == "sell":
                api.cancel(o["id"])
        wait_no_sells(api, t)
        api.order(t, n, "sell", cid=f"{LINES[p['线']]['pre']}-SELL-{t}-{date.today():%m%d}")
        if x["动作"] == "all":
            s.at[x["i"], "状态"] = "已卖出"
        else:
            s.at[x["i"], "已减半"] = "1"
            if p["线"] == "短线" and float(p["入场价"]) > float(p["止损"]):  # V2.0 💭：剩余部分止损提到买入价
                s.at[x["i"], "止损"] = f"{float(p['入场价']):.2f}"
            try:  # 剩下的一半马上重挂止损，不等 10:07
                api.order(t, qty - n, "sell", "stop", "gtc", stop=float(s.at[x["i"], "止损"]), cid=f"{LINES[p['线']]['pre']}-STOP-{t}-{datetime.now():%m%d%H%M%S}")
            except Exception as exc:  # noqa: BLE001
                naked.append(t)
                log.append(f"⚠️ {t} 卖一半后止损没挂上（{type(exc).__name__}），10:07 再补")
        s.at[x["i"], "备注"] = (p["备注"] + f"｜{date.today()} {x['原因']}").strip("｜")
        log.append(f"🔴 {p['线']} 卖 {t} {n} 股：{x['原因']}")
    # GitHub 定时常延迟数小时：开盘 1 小时后才跑到这里就不再开新仓（规则是“次日开盘入场”），离场照做
    veto = [x for x in (stale_data(api), f"没有完整止损：{'、'.join(sorted(set(naked)))}" if naked else "") if x]
    if buys and veto:
        log.append(f"⛔ 今天不开新仓：{'；'.join(veto)}（跳过 {', '.join(b['代码'] for b in buys)}）")
        buys = []
    ts = pd.Timestamp(clock.get("timestamp")).tz_convert("America/New_York")
    if ts.hour * 60 + ts.minute > 10 * 60 + 35:
        if buys:
            log.append(f"⏰ 开盘步骤 {ts:%H:%M} 才运行（定时延迟），今天不开新仓：跳过 {', '.join(b['代码'] for b in buys)}")
        buys = []
    for b in buys:
        why = gap_block(api.last_price(b["代码"]), float(b["止损"]))
        if why:
            log.append(f"⛔ {b['线']} 不买 {b['代码']}：{why}")
            continue
        try:  # 买单带着止损一起提交：一成交止损就生效；带不上就不买
            api.order(b["代码"], b["股数"], "buy", b["类型"], "day", limit=b["限价"], cid=f"{LINES[b['线']]['pre']}-BUY-{b['代码']}-{date.today():%m%d}",
                      attached_stop=b["止损"])
        except Exception as exc:  # noqa: BLE001
            log.append(f"⛔ {b['线']} 不买 {b['代码']}：买单和止损没能一起提交（{type(exc).__name__}）")
            continue
        if "加仓行" in b:
            i = b["加仓行"]
            s.at[i, "批次"] = str(int(s.at[i, "批次"] or 1) + 1)
            s.at[i, "备注"] = (s.at[i, "备注"] + f"｜{date.today()} 第 {s.at[i, '批次']} 批 {b['股数']} 股").strip("｜")
            s.at[i, "状态"] = "持有"
        else:
            s.loc[len(s)] = {"线": b["线"], "代码": b["代码"], "入场日": date.today().isoformat(), "入场价": "", "股数": str(b["股数"]),
                             "止损": f"{b['止损']:.2f}", "初始风险": "", "批次": "1", "已减半": "", "状态": "待成交", "备注": ""}
        log.append(f"🟢 {b['线']} 买 {b['代码']} {b['股数']} 股（{'限价 ' + format(b['限价'], '.2f') if b['限价'] else '市价'}，止损 {b['止损']:.2f}）")
    save_state(s)
    (D / "开盘日.txt").write_text(date.today().isoformat() + "\n", encoding="utf-8")
    return log if len(log) > 1 else [*log, "今天没有买卖"]


def run_guard(api: Paper) -> list[str]:
    s = sync(api, load_state())
    save_state(s)
    ensure_stops(api, s)
    return []


def run_close(api: Paper) -> list[str]:
    s = sync(api, load_state())
    save_state(s)
    ensure_stops(api, s, overnight=True)
    acct = api.get("/v2/account")
    pos = api.positions()
    eq = float(acct["equity"])
    line_mv = {ln: sum(float(pos[t]["market_value"]) for t in s[(s["线"] == ln) & (s["状态"] == "持有")]["代码"] if t in pos) for ln in LINES}
    p = D / "净值.csv"
    nv = pd.read_csv(p) if p.is_file() else pd.DataFrame(columns=["日期", "净值", "现金", "短线市值", "中线市值", "长线市值", "SPY"])
    today = date.today().isoformat()
    again = bool((nv["日期"] == today).any())       # 当天已记过：只更新，不再发一遍 Discord
    nv = nv[nv["日期"] != today].reset_index(drop=True)
    nv.loc[len(nv)] = [today, round(eq, 2), round(float(acct["cash"]), 2), *(round(line_mv[ln], 2) for ln in LINES), np.nan]
    nv = fix_spy(nv, kline("SPY")["Close"], today, api.day_close("SPY"))
    nv.to_csv(p, index=False)
    report(s, nv, pos)
    if again:
        print("今天已发过收盘汇报，只更新记录")
        return []
    first = nv.iloc[0]
    return [f"📒 模拟盘 {date.today()}：净值 {eq:,.0f}（累计 {eq / float(first['净值']) - 1:+.2%}，SPY {spy_text(nv)}）"
            + "；" + "，".join(f"{ln} {line_mv[ln]:,.0f}" for ln in LINES)]


def report(s: pd.DataFrame, nv: pd.DataFrame, pos: dict) -> None:
    first, last = nv.iloc[0], nv.iloc[-1]
    L = [f"# Alpaca 模拟账户 · 三线 · {last['日期']}", "",
         "💭 Alpaca **模拟账户**（paper），不碰真实账户，不构成投资建议。规则：`shared/设计/SQRC操作系统-V2.0.md`；Claude 负责。", "",
         f"**净值** {float(last['净值']):,.0f}（自 {first['日期']} {float(last['净值']) / float(first['净值']) - 1:+.2%}；同期 SPY {spy_text(nv)}）　现金 {float(last['现金']):,.0f}", ""]
    for ln in [x for x in LINES if LINES[x]["max_n"] > 0 or (s["线"] == x).any()]:
        rows = s[(s["线"] == ln) & (s["状态"].isin(["持有", "待成交"]))]
        L += [f"## {ln}（最多 {LINES[ln]['share']:.0%}，大盘承压时减少，最多 {LINES[ln]['max_n']} 只）", ""]
        if rows.empty:
            L += ["空仓。", ""]
            continue
        L += ["| 代码 | 状态 | 入场日 | 入场价 | 股数 | 止损 | 现价 | 盈亏 | R 倍数 |", "|---|---|---|---:|---:|---:|---:|---:|---:|"]
        for _, p in rows.iterrows():
            q = pos.get(p["代码"])
            cur = float(q["current_price"]) if q else np.nan
            ent = float(p["入场价"]) if p["入场价"] else np.nan
            r0 = float(p["初始风险"]) if p["初始风险"] else np.nan
            L.append(f"| {p['代码']} | {p['状态']} | {p['入场日']} | {ent:.2f} | {p['股数']} | {p['止损']} | {cur:.2f} | {cur / ent - 1:+.1%} | {(cur - ent) / r0:+.1f} |"
                     if q and ent == ent else f"| {p['代码']} | {p['状态']} | {p['入场日']} | — | {p['股数']} | {p['止损']} | — | — | — |")
        L += [""]
    done = s[s["状态"].isin(["已卖出", "已平仓"])]
    if len(done):
        L += ["## 已结束", ""] + [f"- {p['线']} {p['代码']}（{p['入场日']} 入 {p['入场价']}）：{p['备注']}" for _, p in done.tail(20).iterrows()] + [""]
    (ROOT / "shared" / "模拟盘.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def discord(lines: list[str]) -> None:
    url = os.getenv("DISCORD_WEBHOOK_URL", "").strip()
    if not url or not lines:
        return
    import requests  # noqa: PLC0415
    requests.post(url, json={"content": "\n".join(lines)[:1990], "username": "模拟盘"}, timeout=30)


def main(mode: str) -> int:
    if mode == "plan":  # 不连账户：用空仓、10 万估算
        sells, buys = plan(load_state(), 100_000.0, {}, month_start=True)
        print(json.dumps({"卖": sells, "买": buys}, ensure_ascii=False, indent=1, default=str))
        return 0
    if not switch_on():
        print("模拟盘总开关关闭：不下单")
        return 0
    try:
        api = Paper()
    except SystemExit as e:
        discord([f"⚠️ 模拟盘没有运行：{e}"])
        print(e)
        return 0
    out = {"open": run_open, "guard": run_guard, "close": run_close}[mode](api)
    for x in out:
        print(x)
    if mode in ("open", "close") and out != ["今天休市，不操作"]:
        discord(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "plan"))
