/* SQRC看盘价格图：TradingView Lightweight Charts 5.4.0。库加载失败时退回本地 canvas。 */
(function () {
  const INTERVALS = ["1m", "5m", "15m", "1h", "1D"];
  const SMA_COLOR = {20: "#f5c451", 50: "#60a5fa", 200: "#c084fc"};
  const state = {
    symbol: "SPY", interval: "5m", walls: true, collapsed: false,
    bars: [], sma: {}, lastKey: "", markers: [], detail: null,
    chart: null, candle: null, volume: null, smaSeries: {}, markerApi: null,
    wallLines: [], fallback: false, poll: 0, loading: false, pickSync: ""
  };

  function $(id) { return document.getElementById(id); }
  function money(v) {
    v = Number(v) || 0; const a = Math.abs(v), sg = v < 0 ? "-" : "";
    return a >= 1e9 ? sg + "$" + (a / 1e9).toFixed(2) + "B" : a >= 1e6 ? sg + "$" + (a / 1e6).toFixed(1) + "M" : a >= 1e3 ? sg + "$" + (a / 1e3).toFixed(0) + "K" : sg + "$" + a.toFixed(0);
  }
  function tierOf(r) {
    if (r.flow && r.flow.tier) return r.flow.tier;
    if (r.is_box_spread) return "unk";
    if (r.side === "bull" || r.side === "bear") return r.side;
    if (r.side === "pin" || r.side === "mid" || r.side === "combo") return "neut";
    return "unk";
  }
  function darkDir(r) { const d = (r.dark || {}).dir; return d === "buy" || d === "sell" ? d : "unk"; }
  function sessionDay(s) {
    const d = (s && (s.history_day || s.option_day || s.day)) || "";
    return /^\d{4}-\d{2}-\d{2}$/.test(d) ? d : "";
  }
  function eventUnix(row, day) {
    if (row && row.ns) return Math.floor(Number(row.ns) / 1e9);
    const t = String((row && row.time) || "");
    if (!day || !/^\d{2}:\d{2}/.test(t)) return null;
    const iso = day + "T" + t.slice(0, 8) + "-05:00";
    const ms = Date.parse(iso);
    return isFinite(ms) ? Math.floor(ms / 1000) : null;
  }
  function barTimeFor(unix, bars, interval) {
    if (!bars.length || unix == null) return null;
    if (interval === "1D") {
      const day = new Date(unix * 1000).toLocaleDateString("en-CA", {timeZone: "America/New_York"});
      for (let i = bars.length - 1; i >= 0; i--) if (String(bars[i].time) <= day) return bars[i].time;
      return bars[0].time;
    }
    let hit = bars[0].time;
    for (const b of bars) {
      if (Number(b.time) <= unix) hit = b.time;
      else break;
    }
    return hit;
  }
  function watchSymbols(s) {
    const list = (s && Array.isArray(s.watchlist) && s.watchlist.length) ? s.watchlist.slice() : ["QQQ", "SPY", "IWM", "TSLA", "SPCX", "SPX", "MU", "GOOGL", "NVDA", "AVGO", "VST", "SMH"];
    if (s && s.crypto) { if (!list.includes("BTC")) list.push("BTC"); if (!list.includes("ETH")) list.push("ETH"); }
    return list.filter(Boolean);
  }

  function ensureDom() {
    if ($("pxchart")) return;
    const host = document.createElement("div");
    host.id = "pxchart";
    host.innerHTML = '<div id="pxbar"><button type="button" id="pxtog" title="折叠 / 展开价格图">价格图</button><span class="pxtitle" id="pxsym">SPY</span><div id="pxtickers" role="group" aria-label="价格图股票"></div><div id="pxivls" role="group" aria-label="K线周期"></div><button type="button" id="pxwalls" class="on" title="显示 Call Wall / Put Wall">Walls</button><div id="pxsma"></div></div><div id="pxbody"><div id="pxhost"></div><canvas id="pxfallback"></canvas><div id="pxdetail"></div></div><div id="pxnote" class="dim"></div>';
    const stick = $("stickynav");
    if (stick && stick.parentNode) stick.parentNode.insertBefore(host, stick.nextSibling);
    else document.body.insertBefore(host, document.body.firstChild);
    $("pxtog").onclick = () => { state.collapsed = !state.collapsed; host.classList.toggle("collapsed", state.collapsed); try { localStorage.setItem("pxchart_collapsed", state.collapsed ? "1" : "0"); } catch (e) {} if (!state.collapsed) resize(); };
    $("pxwalls").onclick = () => { state.walls = !state.walls; $("pxwalls").classList.toggle("on", state.walls); drawWalls(window.__sqrcLast); };
    $("pxivls").onclick = (e) => { const b = e.target.closest("button[data-i]"); if (!b) return; setIntervalName(b.dataset.i); };
    $("pxtickers").onclick = (e) => { const b = e.target.closest("button[data-s]"); if (!b) return; setSymbol(b.dataset.s); };
    try { state.collapsed = localStorage.getItem("pxchart_collapsed") === "1"; } catch (e) {}
    host.classList.toggle("collapsed", state.collapsed);
    INTERVALS.forEach((iv) => { const b = document.createElement("button"); b.type = "button"; b.dataset.i = iv; b.textContent = iv; if (iv === state.interval) b.className = "on"; $("pxivls").append(b); });
  }

  function paintTickers(s) {
    const box = $("pxtickers"); if (!box) return;
    const names = watchSymbols(s);
    if (!names.includes(state.symbol)) state.symbol = names[0] || "SPY";
    box.replaceChildren(...names.map((t) => { const b = document.createElement("button"); b.type = "button"; b.dataset.s = t; b.textContent = t; if (t === state.symbol) b.className = "on"; return b; }));
    if ($("pxsym")) $("pxsym").textContent = state.symbol;
    document.querySelectorAll("#pxivls button").forEach((b) => b.classList.toggle("on", b.dataset.i === state.interval));
  }

  function setSymbol(sym) {
    state.symbol = String(sym || "SPY").toUpperCase();
    state.lastKey = "";
    paintTickers(window.__sqrcLast);
    loadBars(true);
  }
  function setIntervalName(iv) {
    if (!INTERVALS.includes(iv)) return;
    state.interval = iv;
    state.lastKey = "";
    paintTickers(window.__sqrcLast);
    loadBars(true);
  }
  function lwcReady() { return !!(window.LightweightCharts && LightweightCharts.createChart && LightweightCharts.CandlestickSeries); }

  function mountChart() {
    const el = $("pxhost"); if (!el) return;
    if (!lwcReady()) { mountFallback(); return; }
    state.fallback = false;
    $("pxchart").classList.remove("fallback");
    if (state.chart) { try { state.chart.remove(); } catch (e) {} state.chart = null; }
    const dark = {
      layout: {background: {color: "#0a0f18"}, textColor: "#93a0b5", fontSize: 12},
      grid: {vertLines: {color: "#1e293b"}, horzLines: {color: "#1e293b"}},
      rightPriceScale: {borderColor: "#1e293b"},
      timeScale: {borderColor: "#1e293b", timeVisible: state.interval !== "1D", secondsVisible: false},
      crosshair: {mode: LightweightCharts.CrosshairMode ? LightweightCharts.CrosshairMode.Normal : 0},
      handleScroll: {mouseWheel: true, pressedMouseMove: true, horzTouchDrag: true, vertTouchDrag: false},
      handleScale: {axisPressedMouseMove: true, mouseWheel: true, pinch: true}
    };
    state.chart = LightweightCharts.createChart(el, Object.assign({width: el.clientWidth || 320, height: el.clientHeight || 280}, dark));
    state.candle = state.chart.addSeries(LightweightCharts.CandlestickSeries, {
      upColor: "#22c55e", downColor: "#ef4444", borderVisible: false, wickUpColor: "#22c55e", wickDownColor: "#ef4444"
    });
    state.volume = state.chart.addSeries(LightweightCharts.HistogramSeries, {
      priceFormat: {type: "volume"}, priceScaleId: "vol", color: "#334155"
    });
    state.chart.priceScale("vol").applyOptions({scaleMargins: {top: 0.82, bottom: 0}});
    state.smaSeries = {};
    [20, 50, 200].forEach((n) => {
      state.smaSeries[n] = state.chart.addSeries(LightweightCharts.LineSeries, {color: SMA_COLOR[n], lineWidth: 1, priceLineVisible: false, lastValueVisible: false});
    });
    if (LightweightCharts.createSeriesMarkers) state.markerApi = LightweightCharts.createSeriesMarkers(state.candle, []);
    state.chart.subscribeClick(onChartClick);
    resize();
  }

  function mountFallback() {
    state.fallback = true;
    $("pxchart").classList.add("fallback");
    drawFallback();
  }

  function resize() {
    if (state.fallback) { drawFallback(); return; }
    const el = $("pxhost"); if (!el || !state.chart) return;
    state.chart.applyOptions({width: el.clientWidth || 320, height: el.clientHeight || 280});
  }

  function candleData(bars) { return bars.map((b) => ({time: b.time, open: b.open, high: b.high, low: b.low, close: b.close})); }
  function volumeData(bars) { return bars.map((b) => ({time: b.time, value: b.volume || 0, color: b.close >= b.open ? "#14532d" : "#7f1d1d"})); }

  function applyBars(full) {
    const bars = state.bars;
    if (!bars.length) { note("没有 K 线"); return; }
    if (state.fallback || !state.candle) { drawFallback(); paintSmaLegend(); return; }
    if (full) {
      state.candle.setData(candleData(bars));
      state.volume.setData(volumeData(bars));
      [20, 50, 200].forEach((n) => state.smaSeries[n] && state.smaSeries[n].setData((state.sma["sma" + n] || [])));
      state.chart.timeScale().fitContent();
    } else {
      const last = bars[bars.length - 1];
      state.candle.update({time: last.time, open: last.open, high: last.high, low: last.low, close: last.close});
      state.volume.update({time: last.time, value: last.volume || 0, color: last.close >= last.open ? "#14532d" : "#7f1d1d"});
      [20, 50, 200].forEach((n) => {
        const pts = state.sma["sma" + n] || [];
        if (pts.length && state.smaSeries[n]) state.smaSeries[n].update(pts[pts.length - 1]);
      });
    }
    paintSmaLegend();
    applyMarkers(window.__sqrcLast);
    drawWalls(window.__sqrcLast);
  }

  function paintSmaLegend() {
    const box = $("pxsma"); if (!box) return;
    const last = state.bars[state.bars.length - 1];
    box.replaceChildren();
    [20, 50, 200].forEach((n) => {
      const pts = state.sma["sma" + n] || [];
      if (!pts.length) return;
      const v = pts[pts.length - 1].value;
      const s = document.createElement("span");
      s.style.color = SMA_COLOR[n];
      s.innerHTML = "SMA" + n + " <b>" + Number(v).toFixed(2) + "</b>";
      if (last) s.className = last.close >= v ? "up" : "down";
      box.append(s);
    });
  }

  function note(t) { if ($("pxnote")) $("pxnote").textContent = t || ""; }

  function buildMarkers(s) {
    const bars = state.bars, iv = state.interval, day = sessionDay(s), out = [], index = [];
    const sym = state.symbol;
    for (const r of (s && s.options) || []) {
      if (String(r.ticker || "").toUpperCase() !== sym) continue;
      const tier = tierOf(r), unix = eventUnix(r, day), time = barTimeFor(unix, bars, iv);
      if (time == null) continue;
      const m = {
        time, position: tier === "bear" ? "belowBar" : "aboveBar",
        color: tier === "bull" ? "#22c55e" : tier === "bear" ? "#ef4444" : tier === "neut" ? "#94a3b8" : "#e8eef7",
        shape: tier === "bull" ? "arrowUp" : tier === "bear" ? "arrowDown" : "circle",
        text: tier === "unk" ? "?" : ""
      };
      out.push(m);
      index.push({kind: "o", time, row: r, tier});
    }
    for (const r of (s && s.dark) || []) {
      if (String(r.ticker || "").toUpperCase() !== sym) continue;
      const dir = darkDir(r), unix = eventUnix(r, day), time = barTimeFor(unix, bars, iv);
      if (time == null) continue;
      const delayed = !!(r.is_delayed || (r.dark || {}).delayed);
      out.push({
        time, position: dir === "sell" ? "belowBar" : "aboveBar",
        color: delayed ? "#f5c451" : dir === "buy" ? "#22c55e" : dir === "sell" ? "#ef4444" : "#94a3b8",
        shape: delayed ? "square" : "circle",
        text: delayed ? "D" : (dir === "buy" ? "B" : dir === "sell" ? "S" : "?")
      });
      index.push({kind: "d", time, row: r, dir, delayed});
    }
    const cryptoRows = (((s && s.crypto) || {}).large_trades) || [];
    for (const r of cryptoRows) {
      const raw = String(r.symbol || "").toUpperCase();
      const tick = raw.startsWith("BTC") ? "BTC" : raw.startsWith("ETH") ? "ETH" : "";
      if (tick !== sym) continue;
      const side = String(r.side || "").toUpperCase();
      const unix = r.exchange_ts || r.receive_ts || (r.ns ? Number(r.ns) / 1e9 : null);
      const time = barTimeFor(unix, bars, iv);
      if (time == null) continue;
      out.push({
        time, position: side === "SELL" ? "belowBar" : "aboveBar",
        color: side === "BUY" ? "#22c55e" : side === "SELL" ? "#ef4444" : "#94a3b8",
        shape: side === "SELL" ? "arrowDown" : "arrowUp",
        text: side === "BUY" || side === "SELL" ? side[0] : "?"
      });
      index.push({kind: "c", time, row: r, dir: side === "BUY" ? "buy" : side === "SELL" ? "sell" : "unk"});
    }
    state.markers = index;
    return out;
  }

  function applyMarkers(s) {
    const marks = buildMarkers(s || {});
    if (state.markerApi && state.markerApi.setMarkers) state.markerApi.setMarkers(marks);
    else if (state.candle && state.candle.setMarkers) state.candle.setMarkers(marks);
    if (state.fallback) drawFallback();
  }

  function clearWalls() {
    if (!state.candle) return;
    state.wallLines.forEach((ln) => { try { state.candle.removePriceLine(ln); } catch (e) {} });
    state.wallLines = [];
  }
  function drawWalls(s) {
    if (state.fallback) { drawFallback(); return; }
    clearWalls();
    if (!state.walls || !state.candle || !s) return;
    const w = (s.gex_walls || {})[state.symbol] || {};
    const add = (price, color, title) => {
      if (price == null || !isFinite(Number(price))) return;
      state.wallLines.push(state.candle.createPriceLine({price: Number(price), color, lineWidth: 1, lineStyle: 2, axisLabelVisible: true, title}));
    };
    add(w.call_wall, "#22c55e", "Call Wall");
    add(w.put_wall, "#ef4444", "Put Wall");
  }

  function detailHtml(hit) {
    if (!hit) return "";
    const r = hit.row;
    if (hit.kind === "o") {
      const legs = r.legs || [], leg = legs[0] || {};
      const strike = legs.map((l) => (l.strike != null ? l.strike : "") + (l.right || "")).filter(Boolean).join(" / ");
      const exp = legs.map((l) => l.exp || l.exp_short || "").filter(Boolean).join(" / ");
      const src = r.dir_source || r.ocim_reason || r.reason || ((r.flow || {}).nbbo_pos) || "";
      const label = hit.tier === "bull" ? "BULL" : hit.tier === "bear" ? "BEAR" : hit.tier === "neut" ? "NEUT" : "?";
      return "<b>" + r.ticker + " " + label + "</b> · Premium " + money(r.money) +
        (strike ? " · Strike " + strike : "") + (exp ? " · Expiry " + exp : "") +
        " · Side " + label + (src ? " · dir_source " + src : "") +
        (r.time ? " · " + r.time : "");
    }
    if (hit.kind === "c") {
      const side = String(r.side || "?").toUpperCase();
      return "<b>" + (r.symbol || state.symbol) + " " + side + "</b> · Premium " + money(r.notional || r.money) +
        (r.price != null ? " · Price " + Number(r.price).toFixed(2) : "") +
        " · Side " + side + " · dir_source " + (r.dir_source || "EXCHANGE");
    }
    const D = r.dark || {};
    const side = hit.dir === "buy" ? "BUY" : hit.dir === "sell" ? "SELL" : "?";
    return "<b>" + r.ticker + " " + side + "</b> · Premium " + money(r.money) +
      (r.price != null ? " · Price " + Number(r.price).toFixed(2) : "") +
      " · Side " + side + (r.dir_source ? " · dir_source " + r.dir_source : "") +
      (hit.delayed ? " · Delayed" : "") + (r.time ? " · " + r.time : "");
  }

  function showDetail(hit) {
    const box = $("pxdetail"); if (!box) return;
    if (!hit) { box.classList.remove("on"); box.replaceChildren(); return; }
    box.innerHTML = detailHtml(hit);
    box.classList.add("on");
  }

  function onChartClick(param) {
    if (!param || param.time == null) { showDetail(null); return; }
    const hits = state.markers.filter((m) => String(m.time) === String(param.time));
    showDetail(hits[0] || null);
  }

  function drawFallback() {
    const cv = $("pxfallback"); if (!cv) return;
    const bars = state.bars, w = cv.clientWidth || 320, h = cv.clientHeight || 240;
    cv.width = w * (window.devicePixelRatio || 1); cv.height = h * (window.devicePixelRatio || 1);
    const ctx = cv.getContext("2d"); ctx.setTransform(window.devicePixelRatio || 1, 0, 0, window.devicePixelRatio || 1, 0, 0);
    ctx.fillStyle = "#0a0f18"; ctx.fillRect(0, 0, w, h);
    if (!bars.length) { ctx.fillStyle = "#93a0b5"; ctx.fillText("没有 K 线", 12, 24); return; }
    const hi = Math.max(...bars.map((b) => b.high)), lo = Math.min(...bars.map((b) => b.low));
    const pad = (hi - lo) * 0.08 || 1, top = 10, bot = 28, left = 8, right = 8;
    const X = (i) => left + (i + 0.5) * (w - left - right) / bars.length;
    const Y = (v) => top + (hi + pad - v) / (hi - lo + 2 * pad) * (h - top - bot);
    const cw = Math.max(1.5, (w - left - right) / bars.length * 0.6);
    bars.forEach((b, i) => {
      const up = b.close >= b.open; ctx.strokeStyle = ctx.fillStyle = up ? "#22c55e" : "#ef4444";
      const x = X(i); ctx.beginPath(); ctx.moveTo(x, Y(b.high)); ctx.lineTo(x, Y(b.low)); ctx.stroke();
      const y1 = Y(Math.max(b.open, b.close)), y2 = Y(Math.min(b.open, b.close));
      ctx.fillRect(x - cw / 2, y1, cw, Math.max(1, y2 - y1));
    });
    state.markers.forEach((m) => {
      const i = bars.findIndex((b) => String(b.time) === String(m.time)); if (i < 0) return;
      ctx.fillStyle = m.kind === "d" ? (m.delayed ? "#f5c451" : m.dir === "sell" ? "#ef4444" : "#22c55e") : (m.tier === "bear" ? "#ef4444" : m.tier === "bull" ? "#22c55e" : "#94a3b8");
      ctx.beginPath(); ctx.arc(X(i), Y(bars[i].high) - 6, 3, 0, Math.PI * 2); ctx.fill();
    });
  }

  async function loadBars(full) {
    if (state.loading && full) return;
    state.loading = true;
    const s = window.__sqrcLast || {};
    const day = sessionDay(s);
    const q = "/api/bars?symbol=" + encodeURIComponent(state.symbol) + "&interval=" + encodeURIComponent(state.interval) + (day ? "&day=" + encodeURIComponent(day) : "") + (full ? "" : "&last=1");
    try {
      const got = await (await fetch(q, {cache: "no-store"})).json();
      if (got.error && got.error !== "no bars" && full) { note(got.error); state.loading = false; return; }
      const bars = Array.isArray(got.bars) ? got.bars : [];
      if (full || !state.bars.length) {
        state.bars = bars; state.sma = got.sma || {};
        applyBars(true);
      } else if (bars.length) {
        const last = bars[bars.length - 1];
        const prev = state.bars[state.bars.length - 1];
        if (!prev || String(prev.time) === String(last.time)) {
          state.bars[state.bars.length - 1] = last;
        } else if (!prev || last.time > prev.time) {
          state.bars.push(last);
        }
        if (got.sma) {
          [20, 50, 200].forEach((n) => {
            const add = (got.sma["sma" + n] || []).slice(-1)[0];
            if (!add) return;
            const arr = state.sma["sma" + n] || (state.sma["sma" + n] = []);
            if (arr.length && String(arr[arr.length - 1].time) === String(add.time)) arr[arr.length - 1] = add;
            else arr.push(add);
          });
        }
        applyBars(false);
      }
      note((got.source ? got.source : "no bars") + (got.note ? " · " + got.note : "") + (got.empty ? " · 没有 K 线" : ""));
    } catch (e) { if (full) note("K 线没读到"); }
    state.loading = false;
  }

  function startPoll() {
    if (state.poll) return;
    state.poll = window.setInterval(function () { if (!state.collapsed) loadBars(false); }, 2000);
  }

  function mount() {
    ensureDom();
    paintTickers(window.__sqrcLast);
    if (lwcReady()) mountChart(); else mountFallback();
    loadBars(true);
    startPoll();
    window.addEventListener("resize", resize);
    const fb = $("pxfallback");
    if (fb) fb.addEventListener("click", (e) => {
      const bars = state.bars; if (!bars.length) return;
      const rect = fb.getBoundingClientRect();
      const i = Math.max(0, Math.min(bars.length - 1, Math.floor((e.clientX - rect.left) / rect.width * bars.length)));
      const hit = state.markers.find((m) => String(m.time) === String(bars[i].time));
      showDetail(hit || null);
    });
  }

  function onState(s, pick) {
    window.__sqrcLast = s;
    if (!$("pxchart")) return;
    if (pick && pick !== state.pickSync) { state.pickSync = pick; setSymbol(pick); }
    else paintTickers(s);
    applyMarkers(s);
    drawWalls(s);
  }

  window.SqrcChart = {mount, onState, setSymbol, loadBars, state};
})();
