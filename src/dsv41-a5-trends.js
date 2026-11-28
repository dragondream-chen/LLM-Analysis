/* [Role] Compare one exact signature across the capture's forward windows.
 * [Invariants] Each point uses total work / total time for one signature and
 * one window. Removing a call removes its time and its numerator together.
 * [Timeouts & Locks] One static asset per phase, shared across selections.
 * [Side-Effect Policy] Local DOM rendering and navigation to the call ledger.
 */
(() => {
  const section=document.getElementById("forward-compare");
  const id=name=>document.getElementById("fwt-"+name);
  const loaded=new Map(), pending=new Map();
  let stage=document.querySelector('[data-phase][aria-pressed="true"]').dataset.phase;
  let bandwidth=Number(document.getElementById("bandwidth").value), visible=false;
  const options=(select,list,preferred)=>{
    select.replaceChildren(...list.map(([v,t])=>new Option(t,v)));
    if(list.some(([v])=>v===preferred))select.value=preferred;
  };
  function load(key){
    if(loaded.has(key))return Promise.resolve();
    if(pending.has(key))return pending.get(key);
    const s=document.createElement("script");
    const p=new Promise((resolve,reject)=>{
      s.onload=()=>loaded.has(key)?resolve():reject(Error("文件未提供 "+key+" 数据"));
      s.onerror=()=>reject(Error("无法读取 "+s.src));
    }).finally(()=>{s.remove();pending.delete(key);});
    s.src="data/dsv41-forward/trends-"+key+".js";pending.set(key,p);document.head.append(s);
    return p;
  }
  window.dsv41ForwardTrends=(key,series)=>loaded.set(key,series);
  function failure(e){
    id("note").textContent=e.message+"。";const b=document.createElement("button");b.textContent="重试";
    b.onclick=update;id("note").append(b);
  }
  const point=sig=>window.DSV41_A5.points[sig];
  const rawName=p=>window.DSV41_A5.operators[p.op].label;
  async function update(){
    const key=stage;
    id("plot").replaceChildren();id("body").replaceChildren();id("note").textContent="正在读取 "+key+" 的逐窗口统计…";
    try{await load(key);}catch(e){if(stage===key)failure(e);return;}
    if(stage!==key)return;
    const sigs=Object.keys(loaded.get(key));
    const names=new Map(sigs.map(i=>[point(i).op,rawName(point(i))]));
    const rms=sigs.find(i=>rawName(point(i))==="RmsNorm");
    options(id("op"),[...names].sort((a,b)=>a[1].localeCompare(b[1])),names.has(id("op").value)?id("op").value:point(rms).op);
    selectOp();
  }
  function selectOp(){
    const sigs=Object.keys(loaded.get(stage)).filter(i=>point(i).op===id("op").value)
      .sort((a,b)=>point(b).total_us-point(a).total_us);
    const preferred=sigs.find(i=>point(i).ins===(stage==="prefill"?"8192":"384")+",5120;5120");
    options(id("sig"),sigs.map(i=>{const p=point(i);return [i,(p.ins==="N/A"?"上下文 M="+(p.context_m??"？"):p.ins)+" · "+p.it+" · #"+i];}),
      sigs.includes(id("sig").value)?id("sig").value:preferred);
    selectSig();
  }
  function selectSig(){
    const p=point(id("sig").value);
    const list=[["time","平均设备耗时 (μs)"]];
    if(Number.isFinite(p.cube_pct))list.push(["cube","Cube MFU (%)"]);
    if(Number.isFinite(p.vector_pct))list.push(["vector","Vector 有用算术 (%)"]);
    if(Number.isFinite(p.gb_s))list.push(["mbu","逻辑 MBU (%)"]);
    options(id("metric"),list,id("metric").value);render();
  }
  const fmt=v=>Number.isFinite(v)?v.toLocaleString("zh-CN",{maximumFractionDigits:3}):"—";
  function value(p,n,ns,metric){
    if(!n||!ns)return null;
    const us=ns/(1000*n);
    if(metric==="time")return us;
    if(metric==="mbu")return p.gb_s*p.mean_us/(10*bandwidth*us);
    return p[metric+"_pct"]*p.mean_us/us;
  }
  const svg=(tag,attrs,text)=>{
    const n=document.createElementNS("http://www.w3.org/2000/svg",tag);
    for(const [k,v] of Object.entries(attrs))n.setAttribute(k,v);
    if(text!=null)n.textContent=text;
    return n;
  };
  function render(){
    const sig=id("sig").value,p=point(sig),metric=id("metric").value,unit=metric==="time"?" μs":"%";
    const rows=loaded.get(stage)[sig];
    const pts=rows.map(([w,n,ns,d,dns,mx])=>({w,n,d,mx:mx/1000,raw:value(p,n,ns,metric),clean:value(p,n-d,ns-dns,metric)}));
    const exclusions=pts.reduce((s,r)=>s+r.d,0), launches=pts.reduce((s,r)=>s+r.n,0);
    id("note").textContent=stage+" · "+pts.length+" 个含此签名的窗口 · "+launches.toLocaleString()+" 次调用 · 可排除 "+exclusions+
      " 次。"+(metric==="time"?"数值为每次调用的平均设备时间。":"按每个窗口内有分子的调用累计工作量和累计设备时间计算。")+
      " 图中保留原始值，复测支持的长尾可在明细中核对。";
    const plottable=v=>Number.isFinite(v)&&(metric!=="mbu"||v<=100);
    const values=pts.flatMap(p=>[p.raw,p.clean]).filter(v=>plottable(v)&&v>0);
    if(metric==="mbu"&&pts.some(a=>a.raw>100||a.clean>100))id("note").append(" 超过 100% 的逻辑 MBU 原值可展开下表查看。");
    const lo=values.length?Math.min(...values):0,hi=values.length?Math.max(...values):1;
    const log=lo>0&&hi/lo>32;
    const floor=log?Math.log10(lo*.85):0,ceil=log?Math.log10(hi*1.2):(hi*1.08||1);
    const xMin=pts[0].w,xMax=pts[pts.length-1].w;
    const x=w=>xMax===xMin?485:72+(w-xMin)*804/(xMax-xMin);
    const y=v=>185-151*((log?Math.log10(v):v)-floor)/(ceil-floor);
    const plot=svg("svg",{class:"plot",viewBox:"0 0 920 246",role:"img","aria-label":"同一签名的逐窗口原始和排除后结果"});
    const text=(x,y,v,anchor="start",fill="#405a60")=>plot.append(svg("text",{x,y,fill,"font-size":13,"text-anchor":anchor},v));
    text(14,18,metric==="time"?"μs":"%");
    for(let i=0;i<5;i++){
      const t=floor+(ceil-floor)*i/4,v=log?10**t:t,py=y(v);
      plot.append(svg("line",{x1:71,x2:880,y1:py,y2:py,stroke:"#d4e2dd"}));text(64,py+4,fmt(v),"end");
    }
    const ticks=new Set(Array.from({length:6},(_,i)=>Math.round(xMin+(xMax-xMin)*i/5)));
    for(const w of ticks)text(x(w),205,String(w),"middle");
    text(480,233,"forward 窗口编号"+(log?" · 纵轴为对数":"") ,"middle");
    text(100,19,"● 原始","start","#0a6657");text(200,19,"◇ 剔除复测支持的长尾后","start","#994119");
    const tbody=document.createDocumentFragment();
    for(const a of pts){
      const go=clean=>window.dsv41Forward.openWindow(stage,a.w,Number(sig),clean?"clean":"raw");
      const addMark=(c,clean)=>{
        const v=clean?a.clean:a.raw;if(!plottable(v))return;
        let mark;
        if(clean){const xx=x(a.w),yy=y(v);mark=svg("path",{d:`M ${xx} ${yy-4} l 4 4 -4 4 -4 -4 z`,fill:"white",stroke:c,"stroke-width":1.8});}
        else mark=svg("circle",{cx:x(a.w),cy:y(v),r:4.3,fill:c});
        mark.style.cursor="pointer";
        mark.append(svg("title",{},`窗口 ${a.w} · ${clean?"忽略后":"原始"} ${fmt(v)}${unit} · 排除 ${a.d} / ${a.n}`));mark.addEventListener("click",()=>go(clean));plot.append(mark);
      };
      addMark("#0a6657",false);if(a.d)addMark("#b35420",true);
      const tr=document.createElement("tr"),btn=document.createElement("button");btn.type="button";btn.className="oplink";btn.textContent="#"+a.w;btn.onclick=()=>go(false);
      for(const v of [btn,String(a.n),String(a.d),fmt(a.raw)+unit,a.clean==null?"—":fmt(a.clean)+unit,fmt(a.mx)]){
        const td=document.createElement("td");if(v instanceof Node)td.append(v);else td.textContent=v;tr.append(td);
      }tbody.append(tr);
    }
    id("plot").replaceChildren(plot);id("body").replaceChildren(tbody);
  }
  id("op").onchange=selectOp;id("sig").onchange=selectSig;id("metric").onchange=render;
  window.dsv41Trends={
    setPhase(key){if(stage===key)return;stage=key;if(visible)update();},
    setBandwidth(v){bandwidth=Number(v);if(visible&&loaded.get(stage)?.[id("sig").value])render();}
  };
  const observer=new IntersectionObserver(entries=>{if(entries.some(e=>e.isIntersecting)){
    visible=true;observer.disconnect();update();
  }},{rootMargin:"160px"});observer.observe(section);
})();
