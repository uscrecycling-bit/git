// Read-only archive interpretation. Display authored evidence, never generate scores/signals.
export const REPO = "https://github.com/uscrecycling-bit/git";
export const API = "https://api.github.com/repos/uscrecycling-bit/git";
export const ARCHIVE = "shared/分析报告/ChatGPT";
const datePattern = /\d{4}-\d{2}-\d{2}/g;
export const DIMENSIONS = ["技术分析","资金分析","情绪分析","威科夫分析"];
export const sourceLink = path => REPO+"/blob/main/"+path.split("/").map(encodeURIComponent).join("/");
export function plain(s="") {return String(s).replace(/\[([^\]]+)\]\((https?:\/\/[^)]+)\)/g,"$1 ($2)").replace(/\*\*|__|\x60/g,"").trim();}
export function archiveEntries(tree){
  if(!Array.isArray(tree))throw Error("档案目录格式无效");
  return tree.filter(x=>x?.type==="blob"&&typeof x.path==="string"&&/\.md$/i.test(x.path)&&!/^(?:README|INDEX|索引|目录)\.md$/i.test(x.path.split("/").at(-1))&&x.mode!=="120000"&&!x.path.split("/").some(v=>!v||v===".."||v===".")&&/^[0-9a-f]{40}$/i.test(x.sha??"")).map(x=>{
    const name=x.path.split("/").at(-1), dates=name.match(datePattern)??[], ticker=name.match(/^([A-Z][A-Z0-9.-]{0,13})-(?=\d{4}-\d{2}-\d{2})/)?.[1]??null;
    return {path:ARCHIVE+"/"+x.path,name,ticker,tradeDate:dates[0]??null,laterDate:dates[1]??null,sha:x.sha,size:x.size??null};
  }).sort((a,b)=>(b.tradeDate??"").localeCompare(a.tradeDate??"")||(b.laterDate??"").localeCompare(a.laterDate??"")||b.name.localeCompare(a.name,"zh-CN"));
}
export function filterEntries(entries,{ticker="",date="",search=""}={}){
  const q=search.trim().toLowerCase();
  return entries.filter(e=>(!ticker||(e.ticker??"unknown")===ticker)&&(!date||(e.tradeDate??"unknown")===date)&&(!q||[e.ticker,e.name,e.tradeDate,e.laterDate].join(" ").toLowerCase().includes(q)));
}
export function sections(md){
  const result=[];let current={heading:"",lines:[]}, code=false;
  for(const line of String(md).split(/\r?\n/)){
    if(/^\s*```/.test(line)){code=!code;current.lines.push(line);continue;}
    const m=!code&&line.match(/^#{1,6}\s+(.+?)\s*#*\s*$/);
    if(m){if(current.heading||current.lines.length)result.push(current);current={heading:plain(m[1]),lines:[]};}
    else current.lines.push(line);
  }
  if(current.heading||current.lines.length)result.push(current);
  return result;
}
export function tableCells(line){
  if(!/^\s*\|.*\|\s*$/.test(line))return null;
  const text=line.trim().slice(1,-1);let field="",cells=[],escaped=false;
  for(const c of text){if(escaped){field+=c;escaped=false;}else if(c==="\\"){escaped=true;}else if(c==="|"){cells.push(plain(field));field="";}else field+=c;}
  cells.push(plain(field));
  if(cells.every(v=>/^:?[ -]{3,}:?$/.test(v)))return null;
  return cells;
}
function dimension(name){
  const key=plain(name).replace(/\s/g,"");
  if(/^(技术|技术分析|技术面|TA)$/.test(key))return DIMENSIONS[0];
  if(/^(资金|资金分析|主力资金|资金面|MA)$/.test(key))return DIMENSIONS[1];
  if(/^(情绪|情绪分析|情绪面|SA)$/.test(key))return DIMENSIONS[2];
  if(/^(威科夫|威科夫分析|Wyckoff)$/.test(key))return DIMENSIONS[3];
  return null;
}
function takeSection(sect,pattern){
  const a=sect.find(s=>pattern.test(s.heading));if(!a)return null;
  return {heading:a.heading,lines:a.lines.filter(l=>l.trim()),text:a.lines.filter(l=>l.trim()).map(plain).join("\n")};
}
export function parseReport(md,entry={}){
  const s=sections(md),title=s.find(x=>x.heading)?.heading??entry.name??"研究报告";
  // Use explicit date wording, never infer a cutoff from date of retrieval.
  const front=String(md).split("\n").slice(0,16).join("\n");
  const reportDate=front.match(/(?:研究日|报告形成日期|报告日期|研究日期|报告日)\s*[：:]\s*(\d{4}-\d{2}-\d{2})/)?.[1]??null;
  const tradeDate=front.match(/(?:最后完整交易日|行情截至|行情日期|数据截至|最后交易日)\s*[：:]?\s*(\d{4}-\d{2}-\d{2})/)?.[1]??null;
  let period="未明确";
  if(/非最终收盘报告|盘中至盘尾|盘中快照|盘中报告/.test(front))period="盘中 / 非最终收盘";
  else if(/最后完整交易日|收盘后的|收盘研究|收盘复核|收盘后|收盘报告/.test(front))period="收盘后研究";
  const dims=Object.fromEntries(DIMENSIONS.map(k=>[k,null]));
  // Only explicit four-dimensional summary sections. Never substitute inferred signals.
  const ds=s.filter(x=>/四维.*(?:摘要|结论|总览|总结|分析结果)|(?:核心|分析)结论|综合判断/.test(x.heading));
  for(const a of ds){
    for(const line of a.lines){
      const cells=tableCells(line);if(!cells||cells.length<2)continue;
      const d=dimension(cells[0]);if(d&&!dims[d])dims[d]={judgment:cells[1],evidence:cells.slice(2).join("；")};
    }
  }
  const conclusion=takeSection(s,/结论先行|核心结论|综合结论|报告结论|核心判断/);
  const levels=takeSection(s,/关键支撑阻力|支撑与阻力|支撑阻力|关键价位/);
  const conditions=takeSection(s,/情景与风控|情景与风险收益|情景.*风险|确认条件|确认与失效/);
  const review=takeSection(s,/后续验证结果|后验误差记录|预测复盘结果|实际结果复核|验证结果|复盘结果/);
  return {title,reportDate,tradeDate,period,dims,conclusion,levels,conditions,review,markdown:md};
}
export function decodeBlob(data,expected){
  if(data?.sha!==expected||data?.encoding!=="base64"||typeof data.content!=="string")throw Error("报告 blob 与目录记录不一致");
  if(typeof data.size==="number"&&data.size>2*1024*1024)throw Error("报告超过网页预览范围，请到 GitHub 阅读");
  const bytes=Uint8Array.from(atob(data.content.replace(/\s/g,"")),c=>c.charCodeAt(0));
  return new TextDecoder("utf-8",{fatal:true}).decode(bytes);
}
