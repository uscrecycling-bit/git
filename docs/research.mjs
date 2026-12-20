import {API, ARCHIVE, REPO, DIMENSIONS, archiveEntries, filterEntries, parseReport, decodeBlob, sourceLink, tableCells, plain} from "./research-core.mjs";
const $=id=>document.getElementById(id);
const make=(tag,text,cls)=>{const n=document.createElement(tag);if(text!==undefined&&text!==null)n.textContent=text;if(cls)n.className=cls;return n;};
function link(text,href){const a=make("a",text);a.href=href;return a;}
const archiveDir=REPO+"/tree/main/"+ARCHIVE.split("/").map(encodeURIComponent).join("/");
const pendingPath=ARCHIVE+"/TSLA-2026-12-18-四维深度复核-2026-12-19.md";
let entries=[],selected=null,loading=false,readSeq=0,truncated=false,cache=new Map();
async function fetchJSON(path){
  const controller=new AbortController(),timeout=setTimeout(()=>controller.abort(),15000);
  try{
    const r=await fetch(API+path,{cache:"no-store",signal:controller.signal,headers:{Accept:"application/vnd.github+json"}});
    if(!r.ok)throw Error(r.status===403||r.status===429?"GitHub 公开 API 暂时限流":"HTTP "+r.status);
    return await r.json();
  }finally{clearTimeout(timeout);}
}
async function fetchIndex(){
  const root=await fetchJSON("/contents/"+ARCHIVE.split("/").slice(0,-1).map(encodeURIComponent).join("/")+"?ref=main");
  if(!Array.isArray(root))throw Error("主分支目录格式无效");
  const dir=root.find(x=>x.name==="ChatGPT"&&x.type==="dir"&&/^[0-9a-f]{40}$/i.test(x.sha??""));
  if(!dir)throw Error("正式分支 ChatGPT 报告目录未找到");
  const tree=await fetchJSON("/git/trees/"+dir.sha+"?recursive=1");
  if(!Array.isArray(tree.tree))throw Error("档案树格式无效");
  return {entries:archiveEntries(tree.tree),truncated:tree.truncated===true};
}
function notice(message,pending=false){
  $("notice").replaceChildren(make("span",message));
  if(pending)$("notice").append(document.createTextNode(" "),link("查看 TSLA 收盘报告 PR #127",REPO+"/pull/127"));
}
function opts(id,values,label){
  const sel=$(id),old=sel.value;sel.replaceChildren(new Option(label,""));
  for(const v of values)sel.add(new Option(v==="unknown"?"文件名未明确":v,v));
  if(values.includes(old))sel.value=old;
}
function fillFilters(){
  const values=k=>[...new Set(entries.map(e=>e[k]??"unknown"))].sort((a,b)=>k==="tradeDate"?b.localeCompare(a):a.localeCompare(b));
  opts("ticker",values("ticker"),"所有股票");opts("date",values("tradeDate"),"所有行情日");
}
function visible(){return filterEntries(entries,{ticker:$("ticker").value,date:$("date").value,search:$("search").value});}
function renderList(){
  const rows=visible();$("count").textContent="显示 "+rows.length+" / "+entries.length+" 份";
  $("list").replaceChildren();
  if(!rows.length){$("list").append(make("p","没有符合条件的档案。","empty"));return;}
  for(const r of rows){
    const b=make("button",null,"report-btn");b.type="button";b.dataset.path=r.path;b.setAttribute("aria-pressed",String(r.path===selected?.path));
    b.append(make("strong",(r.ticker??"未分类")+" · "+(r.tradeDate??"文件名日期未知")),make("small",r.name.replace(/\.md$/i,"")));b.addEventListener("click",()=>selectReport(r,true));$("list").append(b);
  }
}
function renderMarkdown(md,container){
  const lines=md.split(/\r?\n/);let para=[],list=null,code=null;
  const flush=()=>{if(para.length){container.append(make("p",para.map(plain).join("\n")));para=[];}list=null;};
  for(let i=0;i<lines.length;i++){
    const line=lines[i];
    if(/^\s*```/.test(line)){flush();if(code!==null){container.append(make("pre",code.join("\n")));code=null;}else code=[];continue;}
    if(code!==null){code.push(line);continue;}
    const h=line.match(/^#{1,6}\s+(.+)$/);
    if(h){flush();container.append(make(line.startsWith("# ")||line.startsWith("## ")?"h2":"h3",plain(h[1])));continue;}
    if(/^\s*\|.*\|\s*$/.test(line)){
      flush();const block=[];while(i<lines.length&&/^\s*\|.*\|\s*$/.test(lines[i])){const a=tableCells(lines[i]);if(a)block.push(a);i++;}i--;
      if(!block.length)continue;
      const outer=make("div",null,"table-wrap"),table=make("table");block.forEach((cells,j)=>{const tr=make("tr");cells.forEach(c=>tr.append(make(j===0?"th":"td",c)));table.append(tr);});outer.append(table);container.append(outer);continue;
    }
    if(/^\s*[-*+]\s+/.test(line)){if(!list){flush();list=make("ul");container.append(list);}list.append(make("li",plain(line.replace(/^\s*[-*+]\s+/,""))));continue;}
    if(!line.trim()){flush();continue;}list=null;para.push(line);
  }
  flush();if(code!==null)container.append(make("pre",code.join("\n")));
}
function sectionNode(title,s,undefinedText){
  const el=make("section",null,"section");el.append(make("h3",title));
  if(s){const content=make("div",null,"segment");renderMarkdown(s.lines.join("\n"),content);el.append(content);}
  else el.append(make("p",undefinedText,"muted"));return el;
}
function renderReport(r,p){
  const root=$("report");root.replaceChildren();
  const top=make("div",null,"report-top"),title=make("h2",p.title),actions=make("div",null,"actions"),copy=make("button","复制报告"),print=make("button","打印");
  copy.type=print.type="button";actions.append(copy,print,link("GitHub 原文",sourceLink(r.path)));top.append(title,actions);
  const meta=make("div",null,"metadata");
  for(const [k,v] of [["股票",r.ticker??"未明确"],["行情日",p.tradeDate??(r.tradeDate?r.tradeDate+"（文件名）":"未明确")],["报告形成日",p.reportDate??"正文未明确"],["时点",p.period],["记录性质","独立研究观察"]]){
    const x=make("span",k+" ");x.append(make("b",v));meta.append(x);
  }
  root.append(top,meta);
  if(p.conclusion){const b=make("div",null,"conclusion");b.append(make("h3","报告核心结论"),make("div",p.conclusion.text));root.append(b);}
  root.append(make("h2","四维分析结果"));
  const grid=make("div",null,"dimension-grid");
  for(const d of DIMENSIONS){
    const v=p.dims[d],e=make("div",null,"dimension");e.append(make("div",d,"label"),make("h3",v?.judgment??"无独立摘要"));
    e.append(make("p",v?.evidence||"原报告未提供此维度的明确摘要；请阅读正文，不自动推断。"));grid.append(e);
  }
  root.append(grid);
  root.append(sectionNode("关键价位",p.levels,"原报告无独立关键价位章节。"));
  root.append(sectionNode("情景、确认与失效条件",p.conditions,"原报告无独立情景风险章节，请查看正文。"));
  root.append(sectionNode("后续复盘 / 验证记录",p.review,"该报告未提供独立的后验复盘结果；不视为验证成功。"));
  const related=entries.filter(e=>r.ticker&&r.tradeDate&&e.ticker===r.ticker&&e.tradeDate===r.tradeDate&&e.path!==r.path);
  if(related.length){const rel=make("section",null,"section");rel.append(make("h3","同一股票 / 行情日的其他档案"),make("p","盘中、收盘及补记为不同观察时点；不自动认定为后验验证。","muted"));
    const list=make("div",null,"actions");for(const e of related){const b=make("button",e.name.replace(/\.md$/i,""));b.type="button";b.addEventListener("click",()=>{selectReport(e,true);});list.append(b);}rel.append(list);root.append(rel);
  }
  const full=make("details",null,"full"),summ=make("summary","阅读全文"),body=make("div",null,"full-body");renderMarkdown(p.markdown,body);full.append(summ,body);root.append(full);
  const ev=make("p","归档内容 blob："+r.sha,"muted evidence");root.append(ev);const status=make("p","","muted");status.id="copy-status";status.setAttribute("role","status");root.append(status);
  copy.addEventListener("click",async()=>{try{if(!navigator.clipboard?.writeText)throw Error("clipboard");await navigator.clipboard.writeText(p.markdown);status.textContent="已复制完整报告。";}catch{full.open=true;status.textContent="浏览器未允许复制。可展开正文后长按选择，或打开 GitHub 原文。";}});
  print.addEventListener("click",()=>{full.open=true;window.print();});
}
async function selectReport(r,setURL){
  selected=r;const seq=++readSeq;renderList();
  if(setURL){const url=new URL(location.href);url.searchParams.set("report",r.path);history.replaceState(null,"",url);}
  $("report").replaceChildren(make("p","正在读取报告…","empty"));
  try{
    let md=cache.get(r.sha);if(md===undefined){md=decodeBlob(await fetchJSON("/git/blobs/"+r.sha),r.sha);cache.set(r.sha,md);}
    if(seq!==readSeq)return;renderReport(r,parseReport(md,r));
  }catch(err){if(seq!==readSeq)return;const e=make("div",null,"empty");e.append(make("p","不能读取当前报告："+err.message),link("打开 GitHub 原文",sourceLink(r.path)));$("report").replaceChildren(e);}
}
function filtersChanged(){
  renderList();const rows=visible();
  if(!rows.length){selected=null;++readSeq;$("report").replaceChildren(make("p","没有符合筛选的报告。","empty"));return;}
  if(!rows.some(e=>e.path===selected?.path))selectReport(rows[0],true);
}
async function refresh(){
  if(loading)return;loading=true;$("refresh").disabled=true;$("refresh").textContent="读取中…";
  try{
    const result=await fetchIndex();entries=result.entries;truncated=result.truncated;fillFilters();
    const pending=!truncated&&!entries.some(r=>r.path===pendingPath);
    notice("正式分支：已读取 "+entries.length+" 份 ChatGPT Markdown 档案。"+(truncated?" GitHub 返回的档案树不完整，数量仅为已读取部分。":"")+(pending?" 12/18 TSLA 收盘四维报告尚未出现在当前 main 档案目录。":""),pending);
    const rows=visible(),requested=new URL(location.href).searchParams.get("report");
    const target=rows.find(x=>x.path===requested)||rows.find(x=>x.path===selected?.path)||rows[0];
    if(target)await selectReport(target,false);else filtersChanged();
  }catch(err){
    notice("本次读取目录失败："+err.message+"。"+(entries.length?"保留此前成功读取的列表；不能确认最新主分支状态。":"可直接查看 GitHub 档案目录。"));
    $("notice").append(document.createTextNode(" "),link("GitHub 档案目录",archiveDir));
    if(!entries.length){$("count").textContent="不可确认";$("report").replaceChildren(make("p","没有已验证的报告目录。","empty"));}
  }finally{loading=false;$("refresh").disabled=false;$("refresh").textContent="刷新档案";}
}
$("ticker").addEventListener("change",filtersChanged);$("date").addEventListener("change",filtersChanged);$("search").addEventListener("input",filtersChanged);$("refresh").addEventListener("click",refresh);refresh();
