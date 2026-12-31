// 投资大师持仓追踪：只读展示 docs/institutional_holdings.json。不改评分，不下单。
export const OPT = new Set(["CALL", "PUT"]);
export const esc = x => String(x ?? "").replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
export const unpack = d => d.rows.map(r => Object.fromEntries(d.fields.map((f, i) => [f, r[i]])));
export const int = v => v == null ? "—" : Math.round(v).toLocaleString("en-US");
export const money = v => v == null ? "未核实" : v >= 1e8 ? (v / 1e8).toLocaleString("en-US", {maximumFractionDigits: 1}) + " 亿美元" : (v / 1e4).toLocaleString("en-US", {maximumFractionDigits: 0}) + " 万美元";
export const pct = v => v == null ? "" : (v > 0 ? "+" : "") + v.toFixed(Math.abs(v) < 100 ? 1 : 0) + "%";
const NAMES = {NEW: "新建仓", ADD: "加仓", CUT: "减仓", EXIT: "清仓", REVIEW: "待核", HOLD: "不变", BASE: "持有"};
const ONAMES = {NEW: "新出现披露", ADD: "披露增加", CUT: "披露减少", EXIT: "退出披露", REVIEW: "待核", HOLD: "不变", BASE: "持有"};
export const label = r => (OPT.has(r.kind) ? ONAMES : NAMES)[r.action];
const TONE = {NEW: "up", ADD: "up", CUT: "cut", EXIT: "down", REVIEW: "cut"};
export const BOARDS = [
  {id: "new", icon: "🟢", title: "最新新建仓榜", act: "NEW"}, {id: "add", icon: "🟢", title: "最新加仓榜", act: "ADD"},
  {id: "cut", icon: "🟠", title: "最新减仓榜", act: "CUT"}, {id: "exit", icon: "🔴", title: "最新清仓榜", act: "EXIT"},
  {id: "shared", icon: "⭐", title: "多机构共同操作榜"}, {id: "options", icon: "📊", title: "Call 及 Put 期权变动榜"}];

/** 变动部分的市值估计（按申报市值折算），只用来排序。 */
export function moved(r) {
  if (r.action === "NEW") return r.value ?? -1;
  if (r.action === "EXIT") return r.value_prev ?? -1;
  if (r.action === "ADD") return r.value == null || !r.shares ? -1 : r.value * (1 - r.shares_prev / r.shares);
  if (r.action === "CUT") return r.value_prev == null || !r.shares_prev ? -1 : r.value_prev * (1 - r.shares / r.shares_prev);
  return -1;
}
export const matches = (r, q) => { const s = q.trim().toUpperCase(); return !s || r.ticker.toUpperCase() === s || (s.length > 1 && r.ticker.toUpperCase().startsWith(s)) || (s.length > 2 && r.issuer.toUpperCase().includes(s)); };
/** period 为空 = 每家机构自己的最新一季。 */
export function select(rows, f, latest) {
  return rows.filter(r => (f.period ? r.period === f.period : r.period === latest[r.inst]) && (!f.inst || r.inst === f.inst) && (!f.kind || r.kind === f.kind) && (!f.major || r.major) && matches(r, f.q || ""));
}
export const board = (rows, act) => rows.filter(r => !OPT.has(r.kind) && r.action === act).sort((a, b) => moved(b) - moved(a));
/** 同一季度、同一证券至少两家机构有动作。blocked：未确认的 “机构|季度”，不参与统计。 */
export function sharedBoard(sel, blocked = new Set()) {
  const g = new Map();
  for (const r of sel) if (["NEW", "ADD", "CUT", "EXIT"].includes(r.action) && !["NOTE", "WARRANT"].includes(r.kind) && !blocked.has(r.inst + "|" + r.period)) {
    const k = r.period + r.cusip + (OPT.has(r.kind) ? r.kind : ""); if (!g.has(k)) g.set(k, {r, up: [], down: []}); g.get(k)[["NEW", "ADD"].includes(r.action) ? "up" : "down"].push(r);
  }
  const net = e => Math.abs(e.up.length - e.down.length);
  return [...g.values()].filter(e => new Set([...e.up, ...e.down].map(r => r.inst)).size > 1).sort((a, b) => net(b) - net(a) || b.up.length + b.down.length - a.up.length - a.down.length);
}
export const optionBoard = rows => rows.filter(r => OPT.has(r.kind) && ["NEW", "ADD", "CUT", "EXIT", "REVIEW"].includes(r.action)).sort((a, b) => moved(b) - moved(a));

/** 页面上要显示哪些榜。点开一家机构时只有它自己的四个股票榜和期权榜，共同操作榜属于综合看板。 */
export function boardsFor(inst, kind) {
  return BOARDS.filter(b => !(b.act && OPT.has(kind)) && !(b.id === "options" && kind && !OPT.has(kind)) && !(inst && b.id === "shared"));
}

if (typeof document !== "undefined") {
  const $ = id => document.getElementById(id), RAW = "https://raw.githubusercontent.com/uscrecycling-bit/git/main/docs/";
  const f = {q: "", period: "", kind: "", major: false, inst: ""}, open = new Set();
  let d, rows, inst, latest, blocked, score = {}, backTo = 0;
  const read = async (base, name) => { const c = new AbortController(), t = setTimeout(() => c.abort(), 16000); try { const r = await fetch(base + name, {cache: "no-store", signal: c.signal}); if (!r.ok) throw Error("HTTP " + r.status); return await r.json(); } finally { clearTimeout(t); } };
  const load = async name => { if (location.hostname.endsWith("github.io")) { try { return await read(RAW, name); } catch { /* 改读网站自带的副本 */ } } return read("", name); };
  const link = (u, t) => /^https:\/\//.test(u || "") ? `<a href="${esc(u)}" rel="noopener">${esc(t)}</a>` : esc(t);
  const src = r => { const x = d.filings.find(x => x.inst === r.inst && x.period === r.period); return x?.docs.find(y => y.accession === r.accession)?.url || x?.docs[0]?.url; };
  const secName = r => `${r.ticker ? esc(r.ticker) + " · " : ""}${esc(r.issuer)}`;
  const line = (r, who = true) => `<div class="row"><div class="l1"><strong>${secName(r)}</strong><em class="${TONE[r.action] || ""}">${esc(label(r))}${["ADD", "CUT"].includes(r.action) ? " " + pct(r.chg_pct) : ""}</em></div>
<div class="l2">${who ? esc(inst[r.inst].name) + " · " : ""}${OPT.has(r.kind) ? (r.kind === "CALL" ? "Call" : "Put") + " · " : r.kind === "ETF" ? "ETF · " : ""}${esc(r.title)} · 截止 ${r.period}</div>
<div class="l2">${OPT.has(r.kind) ? "标的股数" : "股数"} ${r.shares_prev == null ? "" : int(r.shares_prev) + " → "}${int(r.shares)} · ${r.action === "EXIT" ? "上季末" : ""}${OPT.has(r.kind) ? "标的市值" : "市值"} ${money(r.action === "EXIT" ? r.value_prev : r.value)}${r.weight ? " · 占 " + r.weight.toFixed(1) + "%" : ""} · ${link(src(r), "SEC 原文")}</div>${r.note ? `<div class="l2 warn">${esc(r.note)}</div>` : ""}</div>`;
  const list = (name, items, fn, empty) => { const id = f.inst + ":" + name, all = open.has(id); return (items.length ? items.slice(0, all ? undefined : 5).map(fn).join("") : `<p class="note">${empty}</p>`) + (items.length > 5 ? `<button class="more" data-more="${id}">${all ? "收起" : "展开全部 " + items.length + " 条"}</button>` : ""); };

  const sharedRow = e => { const who = a => a.map(r => esc(inst[r.inst].name) + " " + esc(label(r)) + (["ADD", "CUT"].includes(r.action) ? " " + pct(r.chg_pct) : "")).join("、"); const split = e.up.length && e.down.length;
    return `<div class="row"><div class="l1"><strong>${secName(e.r)}${OPT.has(e.r.kind) ? " " + (e.r.kind === "CALL" ? "Call" : "Put") : ""}</strong><em class="${split ? "cut" : e.up.length ? "up" : "down"}">${split ? `分歧 ${e.up.length} 增 ${e.down.length} 减` : e.up.length ? e.up.length + " 家同增" : e.down.length + " 家同减"}</em></div>${e.up.length ? `<div class="l2"><span class="up">增</span> ${who(e.up)}</div>` : ""}${e.down.length ? `<div class="l2"><span class="down">减</span> ${who(e.down)}</div>` : ""}</div>`; };

  function detail() {
    const i = inst[f.inst], box = $("detail"); box.hidden = $("back").hidden = !i; if (!i) { box.innerHTML = ""; return; }
    const p = f.period || i.latest, x = d.filings.find(x => x.inst === i.key && x.period === p), o = x && Object.fromEntries(["NEW", "ADD", "CUT", "EXIT"].map(k => [k, x.options[k]]));
    $("back").textContent = `← 收起 ${i.name}，返回全部机构`;
    box.innerHTML = `<h2 tabindex="-1">${esc(i.name)}（${esc(i.zh)}）的操作明细</h2><p class="note">已展开 · 下面只显示这一家${x ? ` · 截止 ${x.period}，${x.filed} 公布` : ""}</p>${!x ? `<p class="note warn">这一季没有数据</p>` : x.compare === "OK" ? `<div class="l2">股票 / ETF：新建仓 ${x.counts.NEW} · 加仓 ${x.counts.ADD} · 减仓 ${x.counts.CUT} · 清仓 ${x.counts.EXIT}</div><div class="l2">Call / Put：新出现 ${o.NEW} · 增加 ${o.ADD} · 减少 ${o.CUT} · 退出 ${o.EXIT}</div>` : `<p class="note warn">${COMPARE[x.compare]}</p>`}`;
  }
  /** 点开、换一家或收起。收起后回到点开前的位置，综合看板原样恢复。 */
  function expand(key) {
    if (!f.inst) backTo = scrollY;
    f.inst = f.inst === key ? "" : key; render();
    if (f.inst) { $("detail").scrollIntoView(); $("detail").querySelector("h2").focus({preventScroll: true}); } else scrollTo(0, backTo);
  }
  function lookup() {
    const box = $("lookup"); if (f.q.trim().length < 1) { box.innerHTML = ""; return; }
    const hit = rows.filter(r => (!f.inst || r.inst === f.inst) && matches(r, f.q)); if (!hit.length) { box.innerHTML = `<section><h2>单股反查</h2><p class="note">${f.inst ? esc(inst[f.inst].name) : "六家机构"}近 8 季的申报里没有找到“${esc(f.q)}”。没披露不等于没有持仓。</p></section>`; return; }
    const keys = [...new Set(hit.map(r => r.inst + "|" + r.cusip + "|" + (OPT.has(r.kind) ? r.kind : "EQ")))], s = score[hit.find(r => r.ticker)?.ticker];
    box.innerHTML = `<section><header><h2>单股反查：${esc(f.q.trim().toUpperCase())}</h2><span>${keys.length} 项持仓记录</span></header>${s ? `<p class="note">SQRC 读数（只读，${esc(s.price_as_of)}）：收盘 ${esc(s.price)} · 价值 ${esc(s.value ?? "—")} · 动量 ${esc(s.momentum ?? "—")} · 资金 ${esc(s.moneyflow ?? "—")} · 恐惧贪婪 ${esc(s.fg ?? "—")}。机构动作不参与评分。</p>` : ""}${
      list("lookup", keys, k => { const [i, c, t] = k.split("|"), h = hit.filter(r => r.inst === i && r.cusip === c && (OPT.has(r.kind) ? r.kind : "EQ") === t).sort((a, b) => b.period.localeCompare(a.period));
        return `<div class="row"><div class="l1"><strong>${esc(inst[i].name)} · ${secName(h[0])}${t === "EQ" ? "" : t === "CALL" ? " Call" : " Put"}</strong></div>${h.map(r => `<div class="l2">${r.period}：${int(r.shares)} ${OPT.has(r.kind) ? "标的股" : "股"} · <span class="${TONE[r.action] || ""}">${esc(label(r))}${["ADD", "CUT"].includes(r.action) ? " " + pct(r.chg_pct) : ""}</span> · ${link(src(r), "SEC")}</div>`).join("")}</div>`; }, "")}</section>`;
  }
  function render() {
    const sel = select(rows, f, latest);
    $("cards").innerHTML = d.institutions.map(i => { const x = d.filings.find(x => x.inst === i.key && x.period === (f.period || i.latest)), c = x?.counts;
      return `<button class="card" data-inst="${i.key}" aria-expanded="${f.inst === i.key}" aria-controls="detail"><b>${esc(i.name)}</b><small>${esc(i.zh)}</small>${x ? `<div class="big">${money(x.total)}</div><small>截止 ${x.period}</small><small>${x.filed} 公布</small>${x.compare === "OK" ? `<small>建 ${c.NEW} · 加 ${c.ADD} · 减 ${c.CUT} · 清 ${c.EXIT}</small>` : `<small class="warn">${COMPARE[x.compare]}</small>`}` : `<small class="warn">${i.latest ? "这一季没有数据" : "暂不可用"}</small>`}${i.stale ? `<small class="warn">本次没确认，显示的是上次结果</small>` : ""}<small class="go">${f.inst === i.key ? "▾ 已展开，点击收起" : "▸ 点开看明细"}</small></button>`; }).join("");
    detail(); lookup();
    const data = {}; for (const b of BOARDS) data[b.id] = b.act ? board(sel, b.act) : b.id === "shared" ? sharedBoard(sel, blocked) : optionBoard(sel);
    const shown = boardsFor(f.inst, f.kind);
    $("jump").innerHTML = shown.map(b => `<a href="#b-${b.id}">${b.icon} ${b.title.replace("最新", "")} ${data[b.id].length}</a>`).join("");
    $("boards").innerHTML = shown.map(b => `<section id="b-${b.id}"><header><h2>${b.icon} ${b.title}</h2><span>${data[b.id].length} 条</span></header>${b.id === "options" ? `<p class="note">单独统计，不和股票加减仓混在一起。</p>` : b.id === "shared" ? `<p class="note">同一季度、同一证券至少两家机构有动作。${blocked.size ? "未确认的机构不计入：" + d.institutions.filter(i => i.blocked.length).map(i => esc(i.name)).join("、") + "。" : ""}</p>` : ""}${list(b.id, data[b.id], b.id === "shared" ? sharedRow : r => line(r), "没有符合条件的记录。")}</section>`).join("");
    const tl = [...d.filings.map(x => ({t: x.accepted || x.filed, day: x.filed, i: x.inst, html: `<strong>${esc(inst[x.inst].name)} 13F · ${x.period}</strong>`, sub: (x.compare === "OK" ? `股票：建 ${x.counts.NEW}、加 ${x.counts.ADD}、减 ${x.counts.CUT}、清 ${x.counts.EXIT}；期权变动 ${["NEW", "ADD", "CUT", "EXIT"].reduce((n, k) => n + x.options[k], 0)}` : COMPARE[x.compare]) + " · " + x.docs.map(y => link(y.url, y.form + (y.amendment ? "（" + y.amendment + "）" : ""))).join("、")})),
      ...d.events.filter(e => e.status === "VERIFIED").map(e => ({t: e.accepted || e.filed, day: e.filed, i: e.inst, html: `<strong>${esc(inst[e.inst].name)} ${esc(e.form)}</strong>`, sub: `${"标的 " + esc(e.issuer)} · 报告义务变化，不等于买卖 · ${link(e.url, "SEC 原文")}`}))].filter(x => !f.inst || x.i === f.inst).sort((a, b) => b.t.localeCompare(a.t));
    $("timeline").innerHTML = `<header><h2>披露时间线</h2><span>${tl.length} 条</span></header>` + list("timeline", tl, x => `<div class="row"><div class="l1">${x.html}<em>${x.day}</em></div><div class="l2">${x.sub}</div></div>`, "没有记录。");
    $("psh").hidden = !!f.inst && f.inst !== "pershing";
    const p = d.psh, all = p.docs.filter(x => p.sheets[x.url]).map(x => ({...x, ...p.sheets[x.url]})), s = all.filter(x => x.status === "OK"), a = s[0], b = s[1], bad = all.filter(x => x.status !== "OK");
    $("psh").innerHTML = `<header><h2>阿克曼专项 · PSH 官方资料</h2></header><p class="note">PSH 是 Pershing Square 旗下的上市基金。月报名单比 13F 新，但只说明持有，不代表买卖；PSH 的比例和集团 13F 口径不同，不能相加。集团持有的自家股票不是 PSH 买入。</p>${a ? `<div class="row"><div class="l1"><strong>${esc(a.title)}</strong><em>${esc(a.date)}</em></div><div class="l2">来源：${link(a.url, "PSH 官方月报")}，${esc(a.checked)} 读取</div><div class="l2">${a.names.map(esc).join("、")}</div>${b ? `<div class="l2">相比上一份：新出现 ${a.names.filter(n => !b.names.includes(n)).map(esc).join("、") || "无"}；不再列出 ${b.names.filter(n => !a.names.includes(n)).map(esc).join("、") || "无"}</div>` : ""}</div>` : ""}${bad.map(x => `<div class="l2 warn">${esc(x.title)}：${x.status === "FAILED" ? "没读到，会重试" : "名单没核实，请看原文"}</div>`).join("")}${list("psh", p.docs, x => `<div class="row"><div class="l1"><strong>${link(x.url, x.title)}</strong><em>${esc(x.date || "日期见原文")}</em></div><div class="l2">${esc(x.kind)}</div></div>`, "PSH 官网拒绝自动读取，清单暂缺。请直接看页面底部的官网链接。")}`;
    const wait = d.events.filter(e => e.status === "PENDING" && (!f.inst || e.inst === f.inst)).length;
    $("quality").innerHTML = `<header><h2>数据状态</h2></header>${wait ? `<p class="note">另有 ${wait} 份 13D / 13G 的申报人或标的还没核实，暂不列入时间线。</p>` : ""}` + d.institutions.filter(i => !f.inst || i.key === f.inst).map(i => { const x = d.filings.find(x => x.inst === i.key && x.period === i.latest); return `<div class="row"><div class="l1"><strong>${esc(i.name)}</strong><em class="${x && x.complete && x.compare === "OK" && x.unit !== "UNVERIFIED" && !i.stale ? "up" : "cut"}">${i.stale ? "本次未确认" : x ? (x.complete ? "行数和合计核对通过" : "不完整") : "无数据"}</em></div>${i.issues.map(m => `<div class="l2 warn">${esc(m)}</div>`).join("")}${x ? `<div class="l2">${esc(x.entity)}（CIK ${x.cik}）· ${UNIT[x.unit]}（${x.unit_samples} 只核对）</div>${x.notes.map(n => `<div class="l2 warn">${esc(n)}</div>`).join("")}` : ""}</div>`; }).join("");
  }
  const COMPARE = {OK: "", MISSING_PRIOR: "缺上一季，不判断变动", ENTITY_CHANGED: "申报主体更换，和上季不可比", UNIT_UNVERIFIED: "金额单位未核实，不判断变动", INCOMPLETE: "申报不完整，不判断变动"};
  const UNIT = {USD: "金额单位：美元", USD_THOUSANDS: "按千美元申报，已换算成美元", UNVERIFIED: "金额单位未核实"};
  try {
    d = await load("institutional_holdings.json");
    if (d.schema !== 2 || !d.rows?.length) throw Error("还没有数据");
    rows = unpack(d); inst = Object.fromEntries(d.institutions.map(i => [i.key, i])); blocked = new Set(d.institutions.flatMap(i => i.blocked.map(p => i.key + "|" + p))); latest = Object.fromEntries(d.institutions.map(i => [i.key, i.latest]));
    $("period").innerHTML = `<option value="">各家最新一季</option>` + [...new Set(d.filings.map(x => x.period))].sort().reverse().map(p => `<option>${p}</option>`).join("");
    const newest = Object.values(latest).filter(Boolean).sort().at(-1), age = (Date.now() - Date.parse(newest)) / 864e5;
    $("state").innerHTML = `数据更新：${esc(new Date(d.generated).toLocaleString("zh-CN", {timeZone: "America/New_York", dateStyle: "medium", timeStyle: "short"}))}（美东）· 最新季度 ${newest}${age > 140 ? `<br><span class="warn">⚠️ 已超过正常公布时间，数据可能过期。</span>` : ""}`;
    $("main").hidden = false; render();
    load("scorecard.json").then(s => { score = Object.fromEntries((s.rows || []).map(r => [r.ticker, r])); if (f.q) lookup(); }).catch(() => {});
  } catch (e) { $("state").innerHTML = e.message === "HTTP 404" || e.message === "还没有数据" ? "还没有数据：采集任务第一次跑完后才会显示。" : "读取失败，请稍后刷新。" + `<br><small>${esc(e.message)}</small>`; }
  $("q").addEventListener("input", e => { f.q = e.target.value; render(); });
  $("period").addEventListener("change", e => { f.period = e.target.value; render(); });
  $("kind").addEventListener("change", e => { f.kind = e.target.value; render(); });
  $("major").addEventListener("change", e => { f.major = e.target.checked; render(); });
  document.addEventListener("click", e => { const c = e.target.closest("[data-inst]"), m = e.target.closest("[data-more]"); if (c) expand(c.dataset.inst); if (e.target.closest("[data-back]")) expand(f.inst); if (m) { const k = m.dataset.more; open.has(k) ? open.delete(k) : open.add(k); render(); } });
}
