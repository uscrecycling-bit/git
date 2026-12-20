import test from "node:test";
import assert from "node:assert/strict";
import {parseCSV, csvSummary, parseWatchdog, buildDashboard} from "../docs/institutional-core.mjs";
const watchdog=`# 数据库体检 · 2026-12-19
| 数据 | 最新日期 | 状态 | 工作流 |
| 行情面板（Alpaca） | 2026-12-18 | ✅ | price-data.yml |
| 主力资金 | 2026-12-18 | ✅ | flow-backfill.yml |
## 工作流上一轮
| price-data.yml | 2026-12-19 17:00 | failure |
## 覆盖率
| 主力资金（逐笔） | 0 / 1240 | ⚠️ 0% |
| 日 K | 2804 / 3125 | ✅ 90% |
| 无效 | 4 / 3 | 100% |
| 空 | 0 / 0 | — |
`;
const manifest={files:{alpaca:{tickers:4463,last_session:"2026-12-18"},flow:{tickers:1240,last_session:"2026-12-18",rows:61254},finra:{tickers:4809,last_session:"2026-12-18"},options:{tickers:806,last_session:"2026-12-14"},ats:{last_session:"2026-11-23"},fundamentals:{last_session:"2026-12-11"}}};
const sixa={last_allowed_close:"2026-12-18"};
const row=(m,k)=>m.rows.find(r=>r.key===k);
test("CSV quoted fields, blank values and actual valid column dates",()=>{
  assert.deepEqual(parseCSV('date,"test, A"\r\n2026-12-17,"a""b"'),[["date","test, A"],["2026-12-17",'a"b']]);
  const x=csvSummary("日期,10年美债,2年美债\n2026-12-09,4.2,3.9\n2026-12-10,,3.8\n2026-12-11,,\n");
  assert.equal(x.last,"2026-12-10");assert.equal(x.rows,2);assert.equal(x.latestColumns["10年美债"],"2026-12-09");
  assert.equal(csvSummary("bad,data\nnone,no"),null);
});
test("watchdog parses actual numerator and denominator, rejects invalid coverage",()=>{
  const w=parseWatchdog(watchdog);
  assert.equal(w.date,"2026-12-19");assert.equal(w.coverage["主力资金（逐笔）"].pct,0);
  assert.equal(w.coverage["日 K"].total,3125);
  assert.equal(w.coverage["无效"],undefined);assert.equal(w.coverage["空"],undefined);
});
test("fresh manifest does not hide low coverage or prior job failure",()=>{
  const d=buildDashboard({manifest,sixa,watchdog});
  assert.equal(row(d,"alpaca").status,"warning");assert.equal(row(d,"flow").status,"warning");
  assert.equal(row(d,"flow").tickers,1240);assert.equal(row(d,"flow").coverage.fresh,0);
  assert.equal(row(d,"finra").status,"ok");assert.equal(row(d,"options").status,"warning");
  assert.equal(row(d,"ats").status,"delayed");assert.equal(row(d,"fundamentals").status,"stored");
  assert.equal(row(d,"raw_ticks").status,"pending");
});
test("missing sources remain unknown, not healthy or zero",()=>{
  const d=buildDashboard({});
  assert.equal(row(d,"alpaca").status,"pending");assert.equal(row(d,"flow").tickers,null);
  assert.equal(row(d,"treasury").status,"pending");assert.equal(row(d,"treasury").workflow,null);
  assert.equal(row(d,"ff").rowCount,null);assert.equal(row(d,"members").status,"pending");assert.equal(d.metrics[0].value,"—");
});
test("new free data evidence becomes visible, private stays private",()=>{
  const d=buildDashboard({freeStatus:{evidence:"local live retrieval; not a GitHub Actions run",sources:{treasury:{status:"success",rows:10,last:"2026-12-18",observed_at:"2026-12-19T12:00:00Z"},alfred_CPI:{status:"success",rows:7,actual_vintage_date:"2026-12-17"},alfred_UNRATE:{status:"failed"}, "nasdaqlisted.txt":{status:"success",rows:5},"otherlisted.txt":{status:"success",rows:8}}}});
  assert.equal(row(d,"treasury").rowCount,10);assert.equal(row(d,"treasury").observed,"2026-12-19T12:00:00Z");
  assert.match(row(d,"treasury").reason,/不是 Actions/);assert.equal(row(d,"alfred").status,"failed");
  assert.equal(row(d,"nasdaq").status,"private");assert.equal(row(d,"nasdaq").rowCount,13);
});
test("macro timeout and filing dates are distinguished from report periods",()=>{
  const d=buildDashboard({fred:"日期,10年美债,2年美债\n2026-12-10,4.1,3.9\n",macroReport:"FRED 流动性取数失败",smart:"#### 基金· 2026-09-30（2026-11-16 公布）"});
  assert.equal(row(d,"fred").status,"warning");
  assert.equal(row(d,"sec_holdings").last,"2026-11-16");assert.equal(row(d,"sec_holdings").first,"2026-09-30");
});
test("frontend reads independent sources, supports search and refresh",async()=>{
  const elements={};
  globalThis.document={getElementById(id){return elements[id]??=( {value:"",innerHTML:"",textContent:"",disabled:false,hidden:false,listeners:{},addEventListener(k,fn){this.listeners[k]=fn;}} );}};
  const original=globalThis.fetch;let upgraded=false;
  const sourceMap={"data/prices_manifest.json":manifest,"docs/sixa.json":sixa,"shared/数据库体检.md":watchdog};
  globalThis.fetch=async u=>{
    const path=decodeURIComponent(u.split("/main/")[1]);
    const data=upgraded&&path==="data/macro/free_sources/status.json"?{sources:{treasury:{status:"success",rows:9248,last:"2026-12-18"}}}:sourceMap[path];
    return {ok:data!==undefined,status:data===undefined?404:200,json:async()=>data,text:async()=>data};
  };
  const wait=async pred=>{for(let i=0;i<100;i++){if(pred())return;await new Promise(r=>setTimeout(r,5));}throw Error("Render timeout");};
  try{
    await import("../docs/institutional.mjs");await wait(()=>!elements.refresh.disabled&&elements.catalog.innerHTML.includes('data-key="alpaca"'));
    assert.match(elements.metrics.innerHTML,/4,463/);assert.match(elements.coverage.innerHTML,/0 \/ 1,240/);
    assert.match(elements.notice.textContent,/正式分支文件未找到/);assert.match(elements.catalog.innerHTML,/待验证/);
    elements.search.value="ThetaData";elements.search.listeners.input();
    assert.match(elements.catalog.innerHTML,/data-key="options_feat"/);assert.doesNotMatch(elements.catalog.innerHTML,/data-key="alpaca"/);
    elements.search.value="";elements.status.value="attention";elements.status.listeners.change();
    assert.doesNotMatch(elements.catalog.innerHTML,/data-key="finra"/);
    elements.status.value="";upgraded=true;await elements.refresh.listeners.click();
    assert.match(elements.catalog.innerHTML,/9,248/);
    assert.match(elements.catalog.innerHTML,/data-key="treasury"/);
  }finally{globalThis.fetch=original;delete globalThis.document;}
});
