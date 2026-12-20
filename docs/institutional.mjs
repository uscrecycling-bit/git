import {buildDashboard, GROUPS, STATUS, workflowLink, blobLink} from "./institutional-core.mjs";
const $=id=>document.getElementById(id);
const esc=x=>String(x??"—").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const num=x=>typeof x==="number"&&Number.isFinite(x)?x.toLocaleString("en-US"):"—";
const attention=new Set(["warning","pending","private","failed"]);
const raw="https://raw.githubusercontent.com/uscrecycling-bit/git/main/";
const files={
  manifest:["data/prices_manifest.json","json"],watchdog:["shared/数据库体检.md"],sixa:["docs/sixa.json","json"],
  fred:["data/macro/fred_long.csv"],cboe:["data/macro/vol_family.csv"],cotES:["data/macro/cot_es.csv"],cotNQ:["data/macro/cot_nq.csv"],
  ff:["data/macro/ff_factors.csv"],smart:["shared/聪明钱.md"],freeStatus:["data/macro/free_sources/status.json","json"],
  members:["data/sp500_members_manifest.json","json"],macroReport:["shared/宏观环境.md"]
};
let model=null,group="",loading=false;
const pill=(s,label=STATUS[s])=>'<span class="pill '+esc(s)+'">'+esc(label)+'</span>';
const link=(u,title)=>u?'<a href="'+esc(u)+'">'+esc(title)+'</a>':"";
async function read(path,type){
  const controller=new AbortController(),timeout=setTimeout(()=>controller.abort(),16000);
  try{
    const response=await fetch(raw+path.split("/").map(encodeURIComponent).join("/"),{cache:"no-store",signal:controller.signal});
    if(!response.ok)throw Object.assign(new Error("HTTP "+response.status),{status:response.status});
    return type==="json"?await response.json():await response.text();
  }finally{clearTimeout(timeout);}
}
function renderOverview(){
  const m=model;
  const time=new Intl.DateTimeFormat("zh-CN",{timeZone:"America/New_York",dateStyle:"short",timeStyle:"medium"}).format(new Date(m.loadedAt));
  $("meta").innerHTML='<span>6A 参考交易日 <b>'+esc(m.reference)+'</b></span><span>数据库体检日 <b>'+esc(m.watch.date)+'</b></span><span>页面读取时间（美东） <b>'+esc(time)+'</b></span>';
  $("metrics").innerHTML=m.metrics.map(a=>'<article class="metric"><div class="name">'+esc(a.label)+'</div><div class="value">'+esc(a.value)+'<span class="unit">'+esc(a.unit)+'</span></div><small>'+esc(a.hint)+'</small></article>').join("");
  $("coverage").innerHTML='<p>体检快照 '+esc(m.watch.date)+'；分母为各数据集体检时统计的股票数。</p>'+["日 K","主力资金（逐笔）"].map(k=>{
    const c=m.watch.coverage[k];
    if(!c)return '<div class="coverage-row"><span>'+esc(k)+'</span><span class="sub">暂无分母</span><span>—</span></div>';
    return '<div class="coverage-row"><span>'+esc(k)+'</span><div class="track" role="progressbar" aria-label="'+esc(k)+'" aria-valuemin="0" aria-valuemax="100" aria-valuenow="'+c.pct.toFixed(1)+'"><i class="'+(c.pct<80?"low":"")+'" style="width:'+c.pct+'%"></i></div><span class="number">'+num(c.fresh)+' / '+num(c.total)+' · '+c.pct.toFixed(1)+'%</span></div>';
  }).join("")+'<p style="margin-top:10px">覆盖率低于 80% 标为需关注（沿用体检口径）。</p>';
  const counts=Object.fromEntries(Object.keys(STATUS).map(k=>[k,m.rows.filter(r=>r.status===k).length]));
  $("health").innerHTML='<p>'+m.rows.length+' 项数据集；'+m.alerts+' 项需关注、待验证或待私有归档。</p><div class="status-line">'+Object.keys(STATUS).filter(k=>counts[k]>0).map(k=>pill(k,STATUS[k]+" "+counts[k])).join("")+'</div><p>'+link(blobLink("shared/数据库体检.md"),"查看体检与工作流记录")+' · 非实时接口连通测试</p>';
}
function renderTabs(){
  $("tabs").innerHTML=["",...GROUPS].map(g=>'<button type="button" class="tab" data-group="'+esc(g)+'" aria-pressed="'+(group===g)+'">'+esc(g||"全部")+'</button>').join("");
}
function datasetRow(r){
  const spans=[r.tickers!=null?num(r.tickers)+" 只标的":null,r.rowCount!=null?num(r.rowCount)+" 行":null,r.sessions!=null?num(r.sessions)+" 个交易日":null].filter(Boolean);
  const d=spans.length?spans.map(esc).join("<br>"):"—";
  const coverage=r.coverage?num(r.coverage.fresh)+" / "+num(r.coverage.total)+" · "+r.coverage.pct.toFixed(1)+"%":"未提供";
  return '<tr data-key="'+esc(r.key)+'"><td data-label="数据集"><strong>'+esc(r.title)+'</strong><span class="sub">'+esc(r.provider)+' · '+esc(r.frequency)+'</span></td>'+
    '<td data-label="历史规模">'+d+'</td><td data-label="数据日期"><strong class="date">'+esc(r.last)+'</strong><span class="sub date">'+(r.first?"起始 "+esc(r.first):"起始 —")+'</span>'+(r.observed?'<span class="sub date">观察 '+esc(r.observed)+'</span>':'')+'</td>'+
    '<td data-label="最新日覆盖">'+esc(coverage)+(r.coverage?'<span class="sub">体检 '+esc(r.watchDate)+'</span>':'')+'</td>'+
    '<td data-label="数据状态">'+pill(r.status)+'<div class="row-note">'+esc(r.reason)+'</div></td>'+
    '<td data-label="验收证据"><div class="links">'+link(r.link,r.linkLabel)+link(workflowLink(r.workflow),"工作流")+'</div>'+(r.run?'<div class="row-note">体检记录：'+esc(r.run.status)+'<br>'+esc(r.run.at)+' UTC</div>':'<div class="row-note">无该工作流体检记录</div>')+'<details class="row-note"><summary>数据口径</summary>'+esc(r.note)+'</details></td></tr>';
}
function renderCatalog(){
  if(!model)return;
  const q=$("search").value.trim().toLowerCase(), s=$("status").value;
  const rows=model.rows.filter(r=>(!group||r.group===group)&&(!s||(s==="attention"?attention.has(r.status):s===r.status))&&(!q||[r.title,r.provider,r.group,r.reason,r.note].join(" ").toLowerCase().includes(q)));
  $("visible-count").textContent="显示 "+rows.length+" / "+model.rows.length+" 项";
  $("catalog").innerHTML=GROUPS.map(g=>{
    const list=rows.filter(r=>r.group===g);if(!list.length)return "";
    return '<section class="group"><h3>'+esc(g)+' <small>'+list.length+' 项</small></h3><table><colgroup><col style="width:19%"><col style="width:13%"><col style="width:15%"><col style="width:13%"><col style="width:20%"><col style="width:20%"></colgroup><thead><tr><th>数据集 / 来源</th><th>历史规模</th><th>最新数据日期</th><th>最新日覆盖</th><th>数据状态</th><th>验收证据 / 说明</th></tr></thead><tbody>'+list.map(datasetRow).join("")+'</tbody></table></section>';
  }).join("")||'<div class="empty">没有符合筛选条件的数据集。</div>';
}
async function refresh(){
  if(loading)return;loading=true;$("refresh").disabled=true;$("refresh").textContent="读取中…";
  const errors=[];
  try{
    const pairs=await Promise.all(Object.entries(files).map(async ([key,[path,type]])=>{
      try{return [key,await read(path,type)];}
      catch(e){errors.push({key,path,message:e.status===404?"正式分支文件未找到":e.name==="AbortError"?"读取超时":"读取失败"});return [key,null];}
    }));
    model=buildDashboard(Object.fromEntries(pairs));
    const main=errors.filter(e=>!["ff","freeStatus","members"].includes(e.key)),optional=errors.filter(e=>["ff","freeStatus","members"].includes(e.key));
    const messages=[];
    if(main.length)messages.push("部分资料读取失败，相关状态与覆盖率不能确认："+main.map(e=>e.path+"（"+e.message+"）").join("；"));
    if(optional.length)messages.push("待补齐或待验证："+optional.map(e=>e.path+"（"+e.message+"）").join("；"));
    $("notice").hidden=!messages.length;$("notice").textContent=messages.join("。");
    renderOverview();renderCatalog();
  }catch(e){
    model=null;$("catalog").innerHTML='<div class="empty">页面处理失败，请刷新重试，或直接查看体检报告。</div>';
    $("metrics").innerHTML="";$("coverage").textContent="无法确认";$("health").textContent="无法确认";$("notice").hidden=true;$("meta").textContent="本次读取失败";
  }finally{loading=false;$("refresh").disabled=false;$("refresh").textContent="刷新数据";}
}
$("tabs").addEventListener("click",e=>{
  const button=e.target.closest("button[data-group]");if(!button)return;
  group=button.dataset.group;for(const tab of $("tabs").querySelectorAll("button"))tab.setAttribute("aria-pressed",String(tab.dataset.group===group));renderCatalog();
});
$("search").addEventListener("input",renderCatalog);$("status").addEventListener("change",renderCatalog);$("refresh").addEventListener("click",refresh);
renderTabs();refresh();
