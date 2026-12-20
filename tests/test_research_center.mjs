import test from "node:test";
import assert from "node:assert/strict";
import {archiveEntries,filterEntries,parseReport,decodeBlob,tableCells,ARCHIVE,DIMENSIONS} from "../docs/research-core.mjs";
const sha="a".repeat(40),sha2="b".repeat(40);
const newFile="TSLA-2026-12-18-四维深度复核-2026-12-19.md";
const oldFile="TSLA-2026-12-18-技术与暗池独立复查.md";
test("recursive directory only accepts report markdown and preserves report versions",()=>{
  const rows=archiveEntries([{path:oldFile,type:"blob",sha:sha2},{path:newFile,type:"blob",sha},{path:"AMD-2026-12-17-研究.md",type:"blob",sha},{path:"综合研究.md",type:"blob",sha},{path:"README.md",type:"blob",sha},{path:"../escape.md",type:"blob",sha},{path:"secret.json",type:"blob",sha},{path:"NVDA",type:"tree",sha}]);
  assert.equal(rows.length,4);assert.equal(rows[0].name,newFile);assert.equal(rows[0].ticker,"TSLA");assert.equal(rows[0].tradeDate,"2026-12-18");assert.equal(rows[0].laterDate,"2026-12-19");
  assert.equal(rows.at(-1).ticker,null);assert.equal(rows[0].path,ARCHIVE+"/"+newFile);
  assert.equal(filterEntries(rows,{ticker:"TSLA",date:"2026-12-18"}).length,2);assert.equal(filterEntries(rows,{search:"amd"}).length,1);
  assert.equal(filterEntries(rows,{ticker:"unknown"}).length,1);
});
test("explicit four dimensions, dates, scenarios and review are preserved",()=>{
  const md=`# 特斯拉
研究日：2026-12-19（美东）；最后完整交易日：2026-12-18。
## 结论先行
**短期转多，但尚未确认。**
## 四维摘要（观察）
|维度|复核判断|确认证据 / 反证|
|---|---|---|
|技术|短期转多|200MA下降|
|资金|两日回流|持续性不足|
|情绪|中性转暖|市场仍偏恐惧|
|威科夫|SOS候选|LPS未确认|
## 12 支撑与阻力
|区域|口径|
|---|---|
|379–382|均线|
## 13 情景与风控
400突破待确认
## 后续验证结果
2026-12-23：观察期尚未到期。
`;
  const r=parseReport(md);assert.equal(r.reportDate,"2026-12-19");assert.equal(r.tradeDate,"2026-12-18");assert.equal(r.period,"收盘后研究");
  assert.equal(r.dims.技术分析.judgment,"短期转多");assert.equal(r.dims.威科夫分析.evidence,"LPS未确认");assert.match(r.conclusion.text,/尚未确认/);assert.match(r.levels.text,/379/);assert.match(r.conditions.text,/400/);assert.match(r.review.text,/尚未到期/);
});
test("old freeform and missing dates stay unknown rather than inferred",()=>{
  const r=parseReport("# TSLA 技术资金复查\n日期：2026-12-18（美东盘中至盘尾快照，非最终收盘报告）\n## 1. 核心结论\n偏多。\n## 2. 技术\n上涨。\n## 后续研究\n计划验证。",{name:oldFile,tradeDate:"2026-12-18"});
  assert.equal(r.period,"盘中 / 非最终收盘");assert.equal(r.tradeDate,null);assert.equal(r.reportDate,null);assert.equal(r.review,null);
  for(const k of DIMENSIONS)assert.equal(r.dims[k],null);
});
test("no misleading dimensions sourced from unrelated price or prose sections",()=>{
  const r=parseReport("# TSLA\n## 核心结论\n技术偏多，资金回流。\n## 价格\n|技术|假标签|\n|威科夫|假标签|");
  assert.equal(r.dims.技术分析,null);assert.equal(r.dims.威科夫分析,null);
  assert.deepEqual(tableCells("|技术|观察\\|待验证|证据|"),["技术","观察|待验证","证据"]);assert.equal(tableCells("|---|:---:|"),null);
});
test("immutable blob identity and utf8 content checked",()=>{
  const text="# 四维摘要\n技术观察";
  assert.equal(decodeBlob({sha,encoding:"base64",content:Buffer.from(text).toString("base64")},sha),text);
  assert.throws(()=>decodeBlob({sha:sha2,encoding:"base64",content:"YQ=="},sha));
  assert.throws(()=>decodeBlob({sha,encoding:"base64",size:3*1024*1024,content:""},sha));
});
test("mock browser: archive index, chosen report, copy, print, filter and failed refresh",async()=>{
  class El{
    constructor(tag="div"){this.tag=tag;this.children=[];this.listeners={};this.dataset={};this.value="";this.text="";this.disabled=false;this.open=false;}
    set textContent(x){this.text=String(x);this.children=[];}get textContent(){return this.text+this.children.map(x=>x.textContent??String(x)).join("");}
    append(...nodes){this.children.push(...nodes);}replaceChildren(...nodes){this.text="";this.children=[...nodes];}
    addEventListener(k,fn){this.listeners[k]=fn;}setAttribute(k,v){this[k]=v;}add(o){this.append(o);}
  }
  const els={};const originals={document:globalThis.document,fetch:globalThis.fetch,Option:globalThis.Option,location:globalThis.location,history:globalThis.history,window:globalThis.window,navigator:Object.getOwnPropertyDescriptor(globalThis,"navigator")};
  const doc={getElementById(id){return els[id]??=(new El());},createElement(tag){const e=new El(tag);Object.defineProperty(e,"id",{set(id){els[id]=e;}});return e;},createTextNode(s){const e=new El();e.textContent=s;return e;}};
  globalThis.document=doc;globalThis.Option=function(label,v){const e=new El("option");e.value=v;e.textContent=label;return e;};globalThis.location={href:"https://example.test/research.html"};globalThis.history={replaceState(_a,_b,url){globalThis.location.href=url.href;}};let printed=false,copied="";
  globalThis.window={print(){printed=true;}};Object.defineProperty(globalThis,"navigator",{configurable:true,value:{clipboard:{writeText:async s=>{copied=s;}}}});
  const md="# TSLA\n研究日：2026-12-19；最后完整交易日：2026-12-18。\n## 结论先行\n短期转多。\n## 四维摘要\n|维度|判断|证据|\n|---|---|---|\n|技术|短期转多|量能改善|\n|资金|回流|持续待验|\n|情绪|中性|恐慌缓解|\n|威科夫|SOS候选|未确认|";
  let fail=false;globalThis.fetch=async url=>{if(fail)return {ok:false,status:403};let data;if(url.includes("/contents/"))data=[{name:"ChatGPT",type:"dir",sha}];else if(url.includes("/git/trees/"))data={tree:[{path:newFile,type:"blob",sha},{path:oldFile,type:"blob",sha:sha2}],truncated:false};else if(url.endsWith(sha))data={sha,encoding:"base64",content:Buffer.from(md).toString("base64")};else data={sha:sha2,encoding:"base64",content:Buffer.from("# TSLA 盘中\n非最终收盘报告\n## 核心结论\n待确认。").toString("base64")};return {ok:true,json:async()=>data};};
  const wait=async pred=>{for(let i=0;i<100;i++){if(pred())return;await new Promise(r=>setTimeout(r,5));}throw Error("render timeout");};
  const find=(node,txt)=>node.tag==="button"&&node.textContent===txt?node:node.children.map(x=>find(x,txt)).find(Boolean);
  try{
    await import("../docs/research.mjs");await wait(()=>els.report?.textContent.includes("SOS候选")&&!els.refresh.disabled);
    assert.match(els.count.textContent,/2 \/ 2/);assert.match(els.report.textContent,/2026-12-19/);assert.match(els.report.textContent,/同一股票/);assert.match(els.report.textContent,/未提供独立的后验复盘结果/);
    await find(els.report,"复制报告").listeners.click();assert.equal(copied,md);
    find(els.report,"打印").listeners.click();assert.equal(printed,true);
    els.search.value="技术与暗池";els.search.listeners.input();await wait(()=>els.report.textContent.includes("无独立摘要"));
    assert.match(els.count.textContent,/1 \/ 2/);
    fail=true;await els.refresh.listeners.click();assert.match(els.notice.textContent,/保留此前成功读取/);
  }finally{
    for(const k of ["document","fetch","Option","location","history","window"]){if(originals[k]===undefined)delete globalThis[k];else globalThis[k]=originals[k];}
    if(originals.navigator)Object.defineProperty(globalThis,"navigator",originals.navigator);else delete globalThis.navigator;
  }
});
