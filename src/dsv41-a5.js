"use strict";
const dataset = window.DSV41_A5;
const stringFields = new Set(dataset.text_fields);
dataset.points = dataset.rows.map(row=>Object.fromEntries(dataset.fields.map((f,i)=>
  [f,stringFields.has(f) && row[i]!==null ? dataset.strings[row[i]] : row[i]])));
for (const k of ["fields","text_fields","rows","strings"]) delete dataset[k];
const $ = id => document.getElementById(id);
const fmt = (v, n = 2) => Number.isFinite(v) ? v.toLocaleString("zh-CN", {maximumFractionDigits:n}) : "—";
const pct = v => Number.isFinite(v) ? fmt(v) + "%" : "—";
const bw = () => Number($("bandwidth").value);
const logical = p => Number.isFinite(p.gb_s) ? p.gb_s / (10 * bw()) : null;
const shownMBU = p => logical(p) > 100 ? null : logical(p);
const byDuration = (a,b) => b.total_us - a.total_us;
const sum = (rows, key) => rows.reduce((s,p) => s+p[key],0);
function element(tag, text, className) {
  const el = document.createElement(tag);
  if (text != null) el.textContent = text;
  if (className) el.className = className;
  return el;
}
function choices(id, pairs, desired) {
  const node = $(id);
  node.replaceChildren(...pairs.map(([v,t]) => new Option(t,v)));
  if (pairs.some(([v]) => v === desired)) node.value = desired;
}
function tableRow(row, fields) {
  for (const field of fields) {
    const cell = document.createElement("td");
    if (field instanceof Node) cell.append(field);
    else cell.textContent = field;
    row.append(cell);
  }
}
let phase = location.hash === "#decode" ? "decode" : "prefill";
let expanded = false;
const capture = () => dataset.captures.find(c => c.phase === phase);
const rows = () => dataset.points.filter(p => p.phase === phase);
const meta = id => dataset.operators[id];
const label = id => meta(id).label;
const stages = {
  engram:["Engram 支路","哈希查表 → gather / dequant → gate，回注选定层"],
  hc:["HC 与归一化","四路残差 → HcPre → RMS；子层输出 → HcPost"],
  projection:["注意力投影","Q / KV 投影、RoPE → 压缩缓存；输出投影回残差"],
  attention:["稀疏注意力","索引器选 KV → 窗口与稀疏 QK / PV → 输出"],
  moe:["专家与路由","门控 → dispatch → gate/up、SwiGLU、down → combine"],
  comm:["通信与传输","KV / HCCL 等设备通信任务"],
  other:["其他 / 共享算子","调度、草稿准备、采样和无法唯一归属的通用算子"]
};
function showGraph() {
  window.renderDsvFlow($("flow"),phase,(block,filter="")=>{
    $("block").value=block; $("search").value=filter; expanded=false; showHot(); $("hotspots").scrollIntoView();
  });
  $("flow-note").textContent = phase === "prefill"
    ? "Prefill 按块建立 KV，索引器的候选集合随层与上下文变化。23 次输入准备产生 8192 行输出，窗口内还出现 128、256 等短块。"
    : "Decode 读取历史 KV，并包含 DSpark 草稿及验证。191 次草稿映射与采样收集期间还观察到 31 次输入准备。M 包含图执行的 token 槽，不能直接当作在线请求数。";
}
function showPhase() {
  const c = capture(), r = rows(), measured = r.filter(p=>Number.isFinite(p.cube_pct)||Number.isFinite(p.vector_pct));
  for (const button of document.querySelectorAll("[data-phase]")) button.setAttribute("aria-pressed",String(button.dataset.phase===phase));
  $("phase-note").textContent = (phase==="prefill"?"2026-11-24 08:43":"2026-11-24 09:46")+" 采集 · rank 2 / device 2 · EP8 · CANN 9.3.0。两份采集的主机名均与现场 950DT_9582 对应，默认带宽为 4.0 TB/s；1.4 TB/s 用于对照其他机型。";
  $("finding").textContent=phase==="prefill"
    ? "主干 MegaMoE 占 33.43%，其次是 Engram 主机侧取数 / 反量化（10.62%）与 RmsNorm（10.28%）。M=8192 的主干 MegaMoE 有 460 次调用，设备均值 8.833 ms。"
    : "两种 MegaMoE 签名合计占 49.99%。E384 / top6 在 M=384 时均值 631.52 μs。E128 / top3 在 M=210 时的 30 次调用中，P50 为 207.55 μs，P95 达 520.64 ms，长尾显著影响均值。采集未定位长尾原因。";
  $("stats").replaceChildren(...[[fmt(c.calls,0),"kernel 调用"],[fmt(c.total_us/1e6,3)+" s","累计设备耗时"],[String(c.hotspots.length),"原始 kernel 类型"],[pct(100*sum(measured,"total_us")/c.total_us),"有 MFU 分项的耗时覆盖"]].map(([v,t])=>{
    const el=element("div",null,"stat"); el.append(element("strong",v),element("span",t)); return el;
  }));
  const ops = new Set(r.filter(p=>Number.isFinite(p.m)).map(p=>p.op));
  const sorted = c.hotspots.filter(h=>ops.has(h.op)).sort(byDuration);
  const wanted = ops.has($("op").value) ? $("op").value : sorted.find(h=>label(h.op)==="QuantBatchMatmulV3")?.op;
  choices("op",sorted.map(h=>[h.op,label(h.op)]),wanted);
  const experts=dataset.megamoe.points.filter(p=>p.phase===phase);
  const variants=[...new Set(experts.sort((a,b)=>b.experts-a.experts).map(p=>p.op))];
  choices("expert-variant",variants.map(op=>[op,label(c.hotspots.find(h=>meta(h.op).raw===op).op)]),$("expert-variant").value);
  $("all-sigs").hidden=true;
  showGraph(); showSeries(); showHot(); showExperts(); showPadding();
  window.dsv41Forward?.setPhase(phase);
  window.dsv41Trends?.setPhase(phase);
  window.dsv41Normal?.setPhase(phase);
}
function showSeries() {
  const points=rows().filter(p=>p.op===$("op").value && Number.isFinite(p.m));
  const group=new Map();
  for(const p of points){
    if(!group.has(p.series)) group.set(p.series,[]);
    group.get(p.series).push(p);
  }
  const sorted=[...group].sort((a,b)=>new Set(b[1].map(p=>p.m)).size-new Set(a[1].map(p=>p.m)).size || sum(b[1],"total_us")-sum(a[1],"total_us"));
  const previous=$("series").value;
  const preferred=sorted.some(([k])=>k===previous)?previous:sorted.find(([k])=>k.includes("K=1280 N=32768"))?.[0];
  choices("series",sorted.map(([k,ps])=>[k,(ps[0].series_label || k)+" · "+ps.length+" 点"]),preferred);
  const active=points.filter(p=>p.series===$("series").value);
  $("axis").value=active.some(p=>Number.isFinite(p.gb_s)||Number.isFinite(p.cube_pct)||Number.isFinite(p.vector_pct))?"util":"time";
  showPoints();
}
const colors=["#096757","#9f421b","#345aab"];
function svgElement(tag, attrs, text) {
  const node=document.createElementNS("http://www.w3.org/2000/svg",tag);
  for(const [k,v] of Object.entries(attrs))node.setAttribute(k,String(v));
  if(text!=null)node.textContent=text; return node;
}
function draw(points, time, root, legend, metrics) {
  const valid=metrics.filter(([,fn])=>points.some(p=>Number.isFinite(fn(p))));
  root.replaceChildren(); legend.replaceChildren();
  if(!valid.length){root.append(element("p","该签名缺少可计算的利用率分子。切换到设备耗时可查看计时。","callout"));return;}
  const svg=svgElement("svg",{viewBox:"0 0 920 250",class:"plot",role:"img","aria-label":time?"shape 与设备耗时":"shape 与利用率"}); root.append(svg);
  const values=points.map(p=>p.m), min=Math.min(...values),max=Math.max(...values);
  const logAxis=max/min>=12 && min>0;
  const scale=x=>logAxis?Math.log2(x):x;
  const x=m=>max===min?478:74+805*(scale(m)-scale(min))/(scale(max)-scale(min));
  const top=Math.max(0.01,...points.flatMap(p=>valid.map(([,fn])=>fn(p)).filter(Number.isFinite)))*1.08;
  const y=v=>200-162*v/top;
  const text=(px,py,t,anchor="start")=>svg.append(svgElement("text",{x:px,y:py,"text-anchor":anchor,fill:"#48626b","font-size":13},t));
  text(12,20,time?"μs":"%");
  for(let i=0;i<=4;i++){const v=top*i/4;svg.append(svgElement("line",{x1:71,x2:885,y1:y(v),y2:y(v),stroke:"#dce7e1"}));text(62,y(v)+4,fmt(v,top<2?2:1),"end");}
  const ticks=[...new Set(values)].sort((a,b)=>a-b); let lastX=-100;
  for(const m of ticks){const px=x(m);if(m===max||((px-lastX>=54)&&(x(max)-px>=48))){text(px,218,String(m),"middle");lastX=px;}}
  text(480,241,logAxis?"局部张量行数 M（对数轴）":"局部张量行数 M","middle");
  metrics.forEach(([key,fn],i)=>{
    if(!valid.some(([k])=>k===key))return;
    let prev=null;
    for(const p of points){const v=fn(p);if(!Number.isFinite(v)){prev=null;continue;}
      if(prev&&prev.m!==p.m)svg.append(svgElement("line",{x1:x(prev.m),y1:y(fn(prev)),x2:x(p.m),y2:y(v),stroke:colors[i],"stroke-width":2}));
      const dot=svgElement("circle",{cx:x(p.m),cy:y(v),r:4,fill:colors[i]});dot.append(svgElement("title",{},key+" · M="+p.m+" · "+fmt(v,3)+(time?" μs":"%")+" · "+p.calls+" 次"));svg.append(dot);prev=p;}
    const item=element("span",key);item.style.setProperty("--c",colors[i]);legend.append(item);
  });
}
function showPoints() {
  const ps=rows().filter(p=>p.op===$("op").value && p.series===$("series").value && Number.isFinite(p.m)).sort((a,b)=>a.m-b.m);
  const time=$("axis").value==="time";
  const metrics=time?[["均值",p=>p.mean_us],["P50",p=>p.p50_us],["P95",p=>p.p95_us]]:[["Cube MFU",p=>p.cube_pct],["Vector 有用算术",p=>p.vector_pct],["逻辑 MBU",shownMBU]];
  draw(ps,time,$("chart"),$("legend"),metrics); const samples=$("samples");samples.replaceChildren(); const details=element("ul");
  for (const p of ps){
    const tr=element("tr");tableRow(tr,[p.m,fmt(p.calls,0),fmt(p.mean_us,3),fmt(p.p50_us,3),fmt(p.p95_us,3),pct(p.cube_pct),pct(p.vector_pct),logical(p)>100?"见明细":pct(shownMBU(p)),fmt(p.gb_s,2)]);samples.append(tr);
    const li=element("li");li.append(element("b","M="+p.m+" · "+fmt(p.calls,0)+" 次"),element("pre","输入 "+p.ins+" ["+p.it+"]\n输出 "+p.outs+" ["+p.ot+"]\n"+(p.formula||"未恢复完整工作量")+"\n"+(p.qualification||"")+"\n有效读取 "+fmt(p.read_bytes)+" B / 写入 "+fmt(p.write_bytes)+" B · 原始逻辑 MBU "+pct(logical(p))+" · 最大耗时 "+fmt(p.peak_us,3)+" μs"));details.append(li);
  }
  $("details").replaceChildren(details);
  const first = ps[0];
  $("shape-note").textContent = first?.context_m != null
    ? "M 来自同一 stream 两侧 HcPre / HcPost 一致的张量行数。"+first.qualification
    : first?.qualification || "完整工作量缺失时仅显示设备计时。";
}
function showExperts(){
  const ps=dataset.megamoe.points.filter(p=>p.phase===phase && p.op===$("expert-variant").value).sort((a,b)=>a.m-b.m);
  const mbu=p=>bw()===4?p.logical_mbu_850e_pct:p.logical_mbu_850_pct;
  draw(ps,false,$("expert-chart"),$("expert-legend"),[["均衡 Cube MFU",p=>p.mfu_pct],["冷读 MBU",p=>mbu(p)<=100?mbu(p):null]]);
  $("expert-summary").textContent="令 R 为本卡实收的路由行，S 为共享专家数。有效矩阵工作量 = 6 × 5120 × 2304 × (R + S×M)。本图设各 rank 有效 M 相同、R=M×top-k，各本地专家均分，权重冷读一次。路由 W4 解量化后按 FP8 乘加，分母采用 865 TFLOP/s。MBU 另计每 32 个权重的 1 B scale、输入输出及路由张量。";
  const table=$("expert-points");table.replaceChildren();
  for(const p of ps){const tr=element("tr");tableRow(tr,[p.m,p.calls,fmt(p.mean_us,3),fmt(p.recv_expected,0),pct(p.mfu_pct),pct(mbu(p))]);table.append(tr);}
}
function showPadding(){
  $("padding").hidden=phase!=="decode";const table=$("pad-data");table.replaceChildren();
  for(const p of dataset.decode_slots.points){
    const counts=Object.entries(p.scheduled_hist).map(([s,n])=>s+" × "+n).join("，");
    const prefix=bw()===4?"850e":"850";
    const tr=element("tr");tableRow(tr,[p.m,counts,fmt(p.target_calls,0),pct(p.graph_mfu_pct),pct(p.slot_mfu_upper_pct),pct(p["graph_mbu_"+prefix+"_pct"]),pct(p["slot_mbu_"+prefix+"_pct"])]);table.append(tr);
  }
}
function weightedCell(ps, get, hideOver=false){
  const known=ps.filter(p=>Number.isFinite(get(p)));
  if(!known.length)return "—";
  const us=sum(known,"total_us"), total=sum(ps,"total_us");
  const value=known.reduce((s,p)=>s+get(p)*p.total_us,0)/us;
  const display=hideOver && value>100?"见明细":pct(value);
  const cell=element("span",display+(us<total-.001?"*":""));
  cell.title="已推导签名的设备时长占比 "+pct(100*us/total)+" · 原值 "+pct(value);
  return cell;
}
function showSignatures(id){
  const points=rows().filter(p=>p.op===id).sort(byDuration);
  $("sig-title").textContent=label(id)+" · "+points.length+" 个签名与上下文分组";
  const list=element("ol");
  for(const p of points){
    const li=element("li");
    li.append(element("b",fmt(p.calls,0)+" 次 · 均值 "+fmt(p.mean_us,3)+" μs"),
      element("pre","输入 "+p.ins+" ["+p.it+"] "+p.ifmt+"\n输出 "+p.outs+" ["+p.ot+"] "+p.ofmt+
      "\nCube "+pct(p.cube_pct)+" · "+fmt(p.cube_flops)+" FLOP / 调用 · "+(p.cube_basis||"—")+
      "\nVector "+pct(p.vector_pct)+" · "+fmt(p.vector_flops)+" FLOP / 调用 · "+(p.vector_basis||"—")+
      "\n逻辑 MBU "+pct(logical(p))+" · 读 "+fmt(p.read_bytes)+" B，写 "+fmt(p.write_bytes)+" B / 调用"+
      "\n"+(p.formula||"")+" "+p.qualification));
    list.append(li);
  }
  $("sig-list").replaceChildren(list);$("all-sigs").hidden=false;$("all-sigs").open=true;$("all-sigs").scrollIntoView();
}
function showHot() {
  const c=capture(),r=rows(), block=$("block").value,query=$("search").value.trim().toLowerCase();
  const hs=c.hotspots.filter(h=>(block==="all"||meta(h.op).block===block)&&((label(h.op)+" "+meta(h.op).raw).toLowerCase().includes(query))).sort(byDuration);
  $("coverage").textContent="当前 "+hs.length+" 个类型，共 "+fmt(sum(hs,"total_us")/1000,2)+" ms，占本阶段 "+pct(100*sum(hs,"total_us")/c.total_us)+"。";
  const node=$("hot");node.replaceChildren();
  for(const h of (expanded?hs:hs.slice(0,12))) {
    const ps=r.filter(p=>p.op===h.op), hasCurve=ps.some(p=>Number.isFinite(p.m));
    const title=element(hasCurve?"button":"span",label(h.op),hasCurve?"oplink":"");title.title=meta(h.op).raw;
    if(hasCurve)title.onclick=()=>{$("op").value=h.op;showSeries();$("curves").scrollIntoView();};
    const signatures=element("button",ps.length+" 组","oplink");signatures.onclick=()=>showSignatures(h.op);
    const tr=element("tr");tableRow(tr,[title,fmt(h.calls,0),fmt(h.total_us/1000),fmt(h.total_us/h.calls,3),pct(h.share_pct),weightedCell(ps,p=>p.cube_pct),weightedCell(ps,p=>p.vector_pct),weightedCell(ps,logical,true),signatures]);node.append(tr);
  }
  $("more").hidden=hs.length<=12;$("more").textContent=expanded?"收起":"展开全部 "+hs.length+" 个类型";
}
choices("block",[["all","全部环节"],...Object.entries(stages).map(([k,[t]])=>[k,t])],"all");
for(const b of document.querySelectorAll("[data-phase]")) b.onclick=()=>{phase=b.dataset.phase;expanded=false;showPhase();};
$("op").onchange=showSeries; $("series").onchange=()=>{showPoints();}; $("axis").onchange=showPoints;
$("bandwidth").onchange=()=>{window.dsv41Forward?.setBandwidth(bw());window.dsv41Trends?.setBandwidth(bw());window.dsv41Normal?.setBandwidth(bw());showPoints();showExperts();showHot();showPadding();$("all-sigs").hidden=true;}; $("expert-variant").onchange=showExperts;
$("block").onchange=$("search").oninput=()=>{expanded=false;showHot();};
$("more").onclick=()=>{expanded=!expanded;showHot();};
$("download").onclick=()=>{const url=URL.createObjectURL(new Blob([JSON.stringify(dataset)],{type:"application/json"}));const a=element("a");a.href=url;a.download="deepseek-v41-a5.json";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
$("capture-method").textContent="2026-11-24 的两份 kernel_details.csv 均采自 rank 2、device 2。EP 通信组含 8 个 rank。设备记录 32 AIC / 64 AIV，torch_npu 2.10.0.post7。只读核查 SQLite 的 34 项 PMU 后，确认采集使用 PipelineUtilization。P50 及 P95 按签名内的单次设备时长统计。";
for(const [t,url] of dataset.sources){const a=element("a",t);a.href=url;const li=element("li");li.append(a);$("sources").append(li);}
window.renderQsli($("qsli-content"), dataset.qsli);
$("bench-proj").onchange=$("bench-axis").onchange=showProjectionBench;
if(dataset.hbm_bench.rows.some(p=>Number.isFinite(p.hbm_window_mbu_pct))){
  $("bench-axis").append(new Option("硬件窗口 / 逻辑 MBU (%)","hardware"));
}
showProjectionBench();
$("norm-width").onchange=showNormBench;
showNormBench();
showPhase();
