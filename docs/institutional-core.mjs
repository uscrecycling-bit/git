// Read-only interpretation of published SQRC evidence. No API keys or orders.
export const REPO = "https://github.com/uscrecycling-bit/git";
const dateRE = /\b\d{4}-\d{2}-\d{2}\b/;
export const day = x => String(x ?? "").match(dateRE)?.[0] ?? null;
const asNumber = x => typeof x === "number" && Number.isFinite(x) && x >= 0 ? x : null;
const count = x => asNumber(x) === null ? "—" : x.toLocaleString("en-US");
export const workflowLink = f => f ? REPO + "/actions/workflows/" + encodeURIComponent(f) : null;
export const blobLink = p => REPO + "/blob/main/" + p.split("/").map(encodeURIComponent).join("/");
export const releaseLink = REPO + "/releases/tag/data-prices";
export const STATUS = {ok:"最新数据", warning:"需关注", stored:"已有数据", pending:"待验证", delayed:"正常延迟口径", failed:"采集异常", private:"仅验证 / 待私有归档"};
export const GROUPS = ["股票行情", "主力资金与暗池", "期权数据", "基本面与机构持仓", "宏观经济", "期货持仓", "量化因子", "数据基础设施"];

export function parseCSV(text) {
  const rows=[]; let field="", row=[], quote=false;
  for(let i=0;i<text.length;i++){
    const c=text[i];
    if(quote){if(c==='"'&&text[i+1]==='"'){field+='"';i++;}else if(c==='"'){quote=false;}else field+=c;}
    else if(c==='"'){quote=true;}
    else if(c===','){row.push(field);field="";}
    else if(c==='\n'){row.push(field);if(row.some(v=>v!==""))rows.push(row);row=[];field="";}
    else if(c!=='\r')field+=c;
  }
  if(field||row.length){row.push(field);if(row.some(v=>v!==""))rows.push(row);}
  if(quote)throw Error("Unclosed CSV quote");
  return rows;
}

export function csvSummary(text, opts={}) {
  if(typeof text!=="string"||!text.trim())return null;
  try{
    const [head,...rows]=parseCSV(text.replace(/^\uFEFF/,""));
    if(!head)return null;
    const dateIndex=opts.dateColumn ? head.indexOf(opts.dateColumn) : 0;
    if(dateIndex<0)return null;
    const present=v=>v!==undefined&&String(v).trim()!==""&&String(v).trim()!=="."&&String(v).trim().toLowerCase()!=="nan";
    const valid=rows.filter(r=>day(r[dateIndex])===r[dateIndex]&&r.some((v,i)=>i!==dateIndex&&present(v)));
    const dates=valid.map(r=>r[dateIndex]).sort();
    if(!dates.length)return null;
    const latestColumns=Object.fromEntries(head.slice(1).map((key,i)=>{
      const entries=valid.filter(r=>present(r[i+1])).map(r=>r[dateIndex]).sort();
      return [key,entries.at(-1)??null];
    }));
    return {rows:valid.length,first:dates[0],last:dates.at(-1),columns:head.length-1,latestColumns};
  }catch{return null;}
}

export function parseWatchdog(md) {
  const out={date:null,datasets:{},runs:{},coverage:{},reports:{}};
  if(typeof md!=="string")return out;
  out.date=day(md.split("\n")[0]);let section="data";
  for(const line of md.split(/\r?\n/)){
    if(line.startsWith("## ")){
      section=line.includes("工作流上一轮")?"runs":line.includes("覆盖率")?"coverage":line.includes("报告是否最新")?"reports":"other";
      continue;
    }
    if(!line.startsWith("|"))continue;
    const p=line.split("|").slice(1,-1).map(x=>x.trim().replaceAll("`",""));
    if(!p.length||p[0].includes("---"))continue;
    if(section==="data"&&p.length>=4&&p[3].endsWith(".yml"))out.datasets[p[0]]={last:day(p[1]),status:p[2],workflow:p[3]};
    if(section==="runs"&&p[0].endsWith(".yml"))out.runs[p[0]]={at:p[1],status:p[2]};
    if(section==="coverage"&&p.length>=3){
      const pair=p[1].match(/^(\d+)\s*\/\s*(\d+)$/);
      if(pair){const fresh=+pair[1],total=+pair[2];if(total>0&&fresh<=total)out.coverage[p[0]]={fresh,total,pct:100*fresh/total};}
    }
    if(section==="reports"&&p.length>=3&&day(p[1]))out.reports[p[0]]={date:day(p[1]),status:p[2]};
  }
  return out;
}

function manifestRow(files,key,def,watch,reference) {
  const item=files?.[key],first=day(item?.first_session),last=day(item?.last_session);
  const coverage=watch.coverage[def.coverageKey]??null;
  const check=watch.datasets[def.watchKey]??null;
  const run=watch.runs[def.workflow]??null;
  let status="pending",reason="正式清单未提供该数据集";
  if(item&&last&&(!reference||last<=reference)){
    status="stored";reason="已在 Release 清单登记，非实时接口探测";
    if(def.daily&&reference&&last===reference){status="ok";reason="清单最新交易日与 6A 参考日一致";}
    if(def.daily&&reference&&last<reference){status="warning";reason="清单最新交易日早于 6A 参考日";}
    if(def.delayed){status="delayed";reason=def.delayed;}
    if(check&&check.status.includes("⚠")){status="warning";reason="体检报告提示数据落后；查看体检日期";}
    if(coverage&&coverage.pct<80){status="warning";reason="体检时点覆盖率低于 80%，最长历史日期不代表全部标的已更新";}
    if(run&&["failure","timed_out","startup_failure","cancelled"].includes(run.status)){status="warning";reason+="；体检记录的上次任务异常";}
  }else if(last&&reference&&last>reference){status="warning";reason="清单日期晚于 6A 参考日，请核实参考日与版本";}
  return {...def,key,first,last,status,reason,coverage,run,check,watchDate:watch.date,
    tickers:asNumber(item?.tickers),rowCount:asNumber(item?.rows),sessions:asNumber(item?.sessions),
    link:item?releaseLink:null,linkLabel:"Release 清单"};
}

function csvRow(text,def,watch,reference) {
  const info=csvSummary(text),run=watch.runs[def.workflow]??null;
  let status=info?"stored":"pending",reason=info?"正式分支已存在数字表；未直接探测供应商接口":"未读取到正式历史文件";
  if(info&&def.daily&&reference){
    status=info.last===reference?"ok":"warning";
    reason=info.last===reference?"最新记录与 6A 参考日一致":"最新记录与 6A 参考日不同，核查更新时间";
  }
  if(info&&def.delayed){status="delayed";reason=def.delayed;}
  if(info&&run&&["failure","timed_out","startup_failure","cancelled"].includes(run.status)){status="warning";reason+="；体检记录的上次任务异常";}
  return {...def,first:info?.first??null,last:info?.last??null,rowCount:info?.rows??null,
    tickers:null,sessions:null,coverage:null,run,status,reason,watchDate:watch.date,
    link:info?blobLink(def.path):null,linkLabel:"查看历史表"};
}
const defs=[
  ["alpaca",{group:"股票行情",title:"全市场股票行情",provider:"Alpaca SIP",frequency:"交易日",daily:true,workflow:"price-data.yml",watchKey:"行情面板（Alpaca）",coverageKey:"日 K",note:"Release 历史标的为去重过的历史覆盖；仓库日K覆盖率分母来自读到的本地文件，两个口径不可直接相除。"}],
  ["spliced",{group:"股票行情",title:"长历史衔接行情",provider:"Alpaca / 历史衔接",frequency:"交易日",daily:true,workflow:"price-data.yml",note:"历史覆盖不等于无幸存者偏差；回测仍需逐日使用时点股票池。"}],
  ["features",{group:"股票行情",title:"股票量化特征",provider:"SQRC 派生",frequency:"交易日",daily:true,workflow:"price-data.yml",watchKey:"全部股票特征",note:"派生特征，不是交易所原始逐档订单簿。"}],
  ["flow",{group:"主力资金与暗池",title:"逐笔主力资金汇总",provider:"Alpaca SIP",frequency:"交易日",daily:true,workflow:"flow-backfill.yml",watchKey:"主力资金",coverageKey:"主力资金（逐笔）",note:"主动方向为估算；历史股票数不是当天更新数量。"}],
  ["finra",{group:"主力资金与暗池",title:"场外卖空成交量",provider:"FINRA",frequency:"交易日",daily:true,workflow:"darkpool.yml",watchKey:"暗池每日卖空量（FINRA）",note:"包含 ATS 及非 ATS 报告设施；卖空量不等于净卖出。"}],
  ["ats",{group:"主力资金与暗池",title:"ATS 暗池周度统计",provider:"FINRA ATS",frequency:"周度 / 延迟",delayed:"公开 ATS 周度统计有约 2–4 周发布延迟；未核实当前应发布的具体周。",workflow:"darkpool.yml",note:"成交量、笔数，不识别买卖方向。"}],
  ["dp_levels",{group:"主力资金与暗池",title:"场外大宗价位",provider:"SQRC / Alpaca",frequency:"交易日",daily:true,workflow:"data-watchdog.yml",note:"价位聚合是成交代理，不代表机构持仓。"}],
  ["options",{group:"期权数据",title:"期权历史",provider:"Alpaca",frequency:"交易日",daily:true,workflow:"options-hist.yml",watchKey:"期权历史",note:"日度近月汇总，不是完整逐合约 OPRA 原始档案。"}],
  ["options_feat",{group:"期权数据",title:"期权特征",provider:"ThetaData",frequency:"周度采集",workflow:"options-feat.yml",watchKey:"期权特征（ThetaData，周度）",note:"现有授权派生特征；清单不证明完整链与全历史权限。"}],
  ["occ",{group:"期权数据",title:"期权未平仓量",provider:"OCC",frequency:"日度 / 公布滞后",workflow:"occ-data.yml",delayed:"OI 公布有滞后，需按实际可获得日使用；不以同日价格作为 OI 发布时间。",note:"未平仓不等于方向性开仓。"}],
  ["options_unified",{group:"期权数据",title:"统一期权数据库",provider:"SQRC / 多源融合",frequency:"随采集",daily:true,workflow:"data-watchdog.yml",note:"与其他期权表存在重叠，不相加统计。"}],
  ["fundamentals",{group:"基本面与机构持仓",title:"SEC 时点基本面",provider:"SEC EDGAR",frequency:"按申报日 / 周度刷新",workflow:"fundamentals-macro.yml",watchKey:"基本面（SEC，按申报日）",note:"以申报时点为准，申报日期与财务期不同。"}],
];
const macroDefs=[
  ["fred",{key:"fred",group:"宏观经济",title:"宏观长历史 / 国债利率",provider:"FRED / 官方后备源",frequency:"日/周/月",path:"data/macro/fred_long.csv",workflow:"fundamentals-macro.yml",note:"当前修订值与不同发布频率并存，不等同 ALFRED 时点数据库。"}],
  ["cboe",{key:"cboe",group:"宏观经济",title:"VIX 波动率家族",provider:"Cboe",frequency:"交易日",path:"data/macro/vol_family.csv",daily:true,workflow:"free-data.yml",note:"波动率指数，不是期权链。"}],
  ["cotES",{key:"cot_es",group:"期货持仓",title:"COT 标普期货持仓",provider:"CFTC / ES",frequency:"周度",path:"data/macro/cot_es.csv",workflow:"free-data.yml",note:"报告期≠发布日期。可获得日期应查看原表的可用日或推算标志。",delayed:"周度持仓发布有滞后，最新报告期并非发布日期。"}],
  ["cotNQ",{key:"cot_nq",group:"期货持仓",title:"COT 纳指期货持仓",provider:"CFTC / NQ",frequency:"周度",path:"data/macro/cot_nq.csv",workflow:"free-data.yml",note:"报告期≠发布日期。可获得日期应查看原表的可用日或推算标志。",delayed:"周度持仓发布有滞后，最新报告期并非发布日期。"}],
  ["ff",{key:"ff",group:"量化因子",title:"Fama–French 五因子 + 动量",provider:"Kenneth French",frequency:"月度发布 / 周度下载",path:"data/macro/ff_factors.csv",workflow:"fundamentals-macro.yml",note:"源方约有 1–2 个月发布滞后。用于收益归因；不将当前因子版本假设成历史 PIT。"}],
];

function freeRows(status, watch) {
  const defs=[
    ["treasury","宏观经济","财政部收益率曲线","US Treasury","data/macro/free_sources/treasury_curve.csv"],
    ["bls","宏观经济","CPI / 就业 / 失业率","BLS","data/macro/free_sources/bls_current.csv"],
    ["eia","宏观经济","美国原油库存","EIA","data/macro/free_sources/eia_crude_stocks_current.csv"],
    ["alfred","宏观经济","经济数据历史版本","ALFRED",null],
    ["nasdaq","数据基础设施","当前上市证券目录","Nasdaq Trader",null]
  ];
  return defs.map(([key,group,title,provider,path])=>{
    const all=Object.entries(status?.sources??{}).filter(([k])=>key==="alfred"?k.startsWith("alfred_"):key==="nasdaq"?["nasdaqlisted.txt","otherlisted.txt"].includes(k):k===key);
    const good=all.filter(([,v])=>v?.status==="success");
    const privateOnly=path===null;
    const failed=all.some(([,v])=>["failed","failure","error"].includes(v?.status));
    const first=good.map(([,v])=>day(v.first)).filter(Boolean).sort()[0]??null;
    const last=good.map(([,v])=>day(v.last)).filter(Boolean).sort().at(-1)??null;
    const lastVintage=good.map(([,v])=>day(v.actual_vintage_date)).filter(Boolean).sort().at(-1)??null;
    let result=good.length?(privateOnly?"private":"stored"):"pending";
    let reason=good.length?(privateOnly?"有成功采集记录；长期私有归档未确认":"有成功采集记录；不证明接口实时在线"):"正式主分支未提供成功采集证据";
    if(failed){result="failed";reason="最近验收包含失败，核对旧文件是否保留";} else if(all.length&&good.length!==all.length){result="warning";reason="仅部分子来源成功，核对验证记录";}
    if(good.length&&typeof status.evidence==="string"&&status.evidence.includes("local live retrieval"))reason+="；证据来自本地验收，不是 Actions 结果";
    return {key,group,title,provider,frequency:key==="treasury"?"交易日":key==="bls"?"月度":key==="eia"?"周度":key==="nasdaq"?"当期目录":"按版本",
      first,last,tickers:null,sessions:null,rowCount:good.length?good.reduce((n,[,v])=>n+(asNumber(v.rows)??0),0):null,
      status:result,reason,coverage:null,observed:all.map(([,v])=>v?.observed_at).filter(v=>typeof v==="string").sort().at(-1)??null,run:watch.runs["free-source-extensions.yml"]??null,workflow:status?"free-source-extensions.yml":null,watchDate:watch.date,
      link:all.length?(privateOnly||failed?blobLink("data/macro/free_sources/status.json"):blobLink(path)):null,linkLabel:privateOnly?"查看验证证据":"查看历史表",
      note:key==="alfred"?"成功快照行数可跨版本重复；最新实际版本："+(lastVintage??"未知")+"。未公开明细，不等于完整 vintage 库。":key==="nasdaq"?"证券目录不是历史退市名册，且两个目录包含多类证券、可能重叠。":"政府公开数值；BLS/EIA 为当前修订版本，非历史 PIT。"};
  });
}

export function buildDashboard(input={}) {
  const watch=parseWatchdog(input.watchdog),reference=day(input.sixa?.last_allowed_close),files=input.manifest?.files??{};
  const rows=defs.map(([key,def])=>manifestRow(files,key,def,watch,reference));
  rows.push({key:"raw_ticks",group:"股票行情",title:"原始逐笔 / Level 2 订单簿",provider:"交易所 / SIP 原始档案",frequency:"逐笔",status:"pending",reason:"现有清单未证明完整原始逐笔或 Level 2 历史归档",note:"主力资金汇总不等于完整逐笔库；未自动增加任何订阅。"});
  const macroRows=macroDefs.map(([key,def])=>csvRow(input[key],def,watch,reference));
  const macro=macroRows.find(r=>r.key==="fred");
  if(typeof input.macroReport==="string"&&/FRED[^\n]{0,30}取数失败/.test(input.macroReport)){
    macro.status="warning";macro.reason="最近公开宏观报告记录 FRED 取数失败；官方后备源是否恢复生产刷新仍待新报告验收";
  }
  const macroInfo=csvSummary(input.fred);
  if(macroInfo){
    const yields=["10年美债","2年美债"].map(k=>({key:k,date:macroInfo.latestColumns[k]??null}));
    macro.note+=" 末条有效收益率："+yields.map(x=>x.key+" "+(x.date??"未读取")).join("；")+"。";
  }
  for(const [k,rowKey] of [["cotES","cot_es"],["cotNQ","cot_nq"]]){
    const data=csvSummary(input[k]),r=macroRows.find(x=>x.key===rowKey);
    if(data)r.note+=" 有实际可用日字段的最近报告期："+(data.latestColumns["可用日"]??"未填写")+"（不是发布时间；不代表最新持仓已公布）。";
  }
  rows.push(...macroRows);
  const smart=typeof input.smart==="string"?input.smart:"";
  const filings=[...smart.matchAll(/^#### .+?· (\d{4}-\d{2}-\d{2})（(\d{4}-\d{2}-\d{2}) 公布）/gm)];
  const periods=filings.map(x=>x[1]).sort(),published=filings.map(x=>x[2]).sort();
  rows.push({key:"sec_holdings",group:"基本面与机构持仓",title:"13F 机构持仓 / Form 4 内部人",provider:"SEC EDGAR",frequency:"季度 / 事件",first:periods[0]??null,last:published.at(-1)??null,rowCount:null,tickers:null,sessions:null,
    status:filings.length?"delayed":"pending",reason:filings.length?"报告包含 "+filings.length+" 条有公布日期的持仓条目；最新报告期 "+periods.at(-1):"未解析出有申报日期的持仓记录",
    note:"显示最新已公布 13F 日期，并非所有基金同一时点。Form 4 明细见报告；不据此推断实时持仓。",
    link:smart?blobLink("shared/聪明钱.md"):null,linkLabel:"查看机构持仓报告",workflow:"free-data.yml",run:watch.runs["free-data.yml"]??null,watchDate:watch.date,coverage:null});
  rows.push(...freeRows(input.freeStatus,watch));
  const m=input.members, mdate=day(m?.last_snapshot);
  rows.push({key:"members",group:"数据基础设施",title:"标普500时点成分",provider:"PIT 成分数据库",frequency:"周度",first:day(m?.first_snapshot),last:mdate,rowCount:asNumber(m?.rows),tickers:null,sessions:null,coverage:null,
    status:mdate?"stored":"pending",reason:mdate?"正式清单已有快照":"正式主分支时点成分清单未读取到；不视为完整历史股票池",
    note:"用于减少幸存者偏差；当前交易日需有可用快照。",workflow:"sp500-members.yml",run:watch.runs["sp500-members.yml"]??null,watchDate:watch.date,link:mdate?blobLink("data/sp500_members_manifest.json"):null,linkLabel:"查看清单"});
  const metrics=[["历史行情标的",files.alpaca?.tickers,"只","Release Alpaca 历史覆盖"],["逐笔资金标的",files.flow?.tickers,"只","Release 资金历史覆盖"],["统一期权标的",files.options_unified?.tickers,"只","跨来源去重清单"],["SEC 基本面标的",files.fundamentals?.tickers,"只","按申报日的历史覆盖"]].map(([label,n,unit,hint])=>({label,value:count(n),unit,hint}));
  return {rows:rows.sort((a,b)=>GROUPS.indexOf(a.group)-GROUPS.indexOf(b.group)),reference,watch,metrics,sourceLoaded:{manifest:!!input.manifest,watchdog:!!watch.date,sixa:!!reference},
    alerts:rows.filter(r=>["warning","failed","pending","private"].includes(r.status)).length,
    loadedAt:new Date().toISOString()};
}
