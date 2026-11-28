/* [Role] Render a real representative forward for each capture phase.
 * [Invariants] Rows retain role, module and complete profiler signature. All
 * selected shares use full module/window denominators before visual filtering.
 * [Timeouts & Locks] One local data script. [Side-Effect Policy] Report DOM only.
 */
(() => {
  "use strict";
  const container = document.getElementById("normal-forward");
  if (!container) return;
  const field = id => container.querySelector("#nf-" + id);
  const model = () => window.DSV41_A5;
  const study = () => window.DSV41_NORMAL_FORWARD;
  let phase = document.querySelector('[data-phase][aria-pressed="true"]')?.dataset.phase || "prefill";
  let bw = Number(document.getElementById("bandwidth")?.value || 4);
  let ready = false, expanded = false, current = null;
  const visibleLimit = 30;
  const currentPhase = () => study().phases[phase];
  const mode = () => field("mode").value;
  const number = (v, digits = 2) => Number.isFinite(v)
    ? v.toLocaleString("zh-CN",{maximumFractionDigits:digits}) : "—";
  const percent = v => Number.isFinite(v) ? number(v) + "%" : "—";
  const usec = n => Number.isFinite(n) ? number(n / 1000,3) : "—";
  const msec = n => Number.isFinite(n) ? number(n / 1e6,3) + " ms" : "—";
  const pretty = p => model().operators[p.op].label;
  const point = r => model().points[r.sid];
  const roles = () => study().roles || window.DSV41_FORWARD_INDEX?.roles || [];
  const role = r => roles()[r.role] || "角色 " + r.role;
  const key = r => r.role + "/" + r.module + "/" + r.sid;
  function elem(tag, value, cls) {
    const item = document.createElement(tag);
    if (value != null) item.textContent = value;
    if (cls) item.className = cls;
    return item;
  }
  function select(id, entries) {
    const dropdown = field(id), old = dropdown.value;
    dropdown.replaceChildren(...entries.map(([v,t]) => new Option(t,String(v))));
    if (entries.some(([v]) => String(v) === old)) dropdown.value=old;
  }
  const meanNs = (r, m) => r[m+"_calls"] ? r[m+"_ns"] / r[m+"_calls"] : null;
  function shape(r) {
    return r.ins && r.ins!=="N/A" ? r.ins : "未记录" + (r.context_m ? " · 外围 M=" + r.context_m : "");
  }
  function typeCounts(counts) {
    return Object.entries(counts || {}).map(([label,n])=>label+" × "+n).join(" / ") || "未记录";
  }
  const types = row => Object.keys(row.task_types || {}).join(" / ") || Object.keys(row.core_types || {}).join(" / ") || "—";
  function rates(r,m) {
    const p=point(r), ns=meanNs(r,m);
    const scale=v=>ns>0 && Number.isFinite(v) && p.mean_us>0 ? v*p.mean_us*1000/ns : null;
    const usefulGBs=scale(p.gb_s);
    return [scale(p.cube_pct),scale(p.vector_pct),usefulGBs==null?null:usefulGBs/(10*bw)];
  }
  function stat(value,label) {
    const node=elem("div",null,"nf-stat");
    node.append(elem("strong",value),elem("span",label));
    return node;
  }
  function context() {
    const f=currentPhase(), c=f.cohort;
    const delta=f.clean_ns-c.median_clean_ns;
    const deltaLabel=Number.isFinite(delta) ? (delta>0?"+":"")+msec(delta) : "—";
    const workload = Object.entries(c.shape || {}).map(([k,v])=>{
      const label={target_m:"主干",replay_m:"回放",draft_m:"草稿"}[k] || k;
      return v == null || v===0 || (Array.isArray(v) && v.length===0) ? null : label+" M="+v;
    }).filter(Boolean).join("，");
    field("context").textContent=(phase==="prefill"?"Prefill":"Decode")
      +" · 代表窗口 #"+f.window_id+(workload?" · "+workload:"")+"。同工况有 "+number(c.count,0)
      +" 个窗口，清洗后的累计设备时间中位数为 "+msec(c.median_clean_ns)+"。本次标记间隔 "+msec(f.wall_ns)+"。";
    field("stats").replaceChildren(
      stat(msec(f.raw_ns),"代表窗 · 原始累计"),
      stat(msec(f.clean_ns),"代表窗 · 忽略异常后"),
      stat(deltaLabel,"清洗后与同工况中位数之差"),
      stat(number(f.drop_calls,0)+" / "+number(f.raw_calls,0),"可剔除 / 原始调用数"));
    const methods = [
      study().method?.selection, study().method?.scope,
      "同工况窗口 "+(c.ids||[]).map(n=>"#"+n).join("、")+"。每个窗口按设备调用的开始时间归档；分母为所有流上完整 kernel 时长之和，重叠执行的设备时间分别计入。",
      "同一行固定模型角色、模块与完整 kernel 签名。单次均值为该行累计耗时除以该行调用数。模块热点与全窗热点分别用该模块和全窗口累计耗时作分母，筛选和折叠不改变分母。",
      "有分子的 Cube、Vector 和逻辑 MBU 按保留调用的总工作量及总设备时间计算。Vector 只计已定价基本算术；含图补齐行时，以张量 shape 计算的利用率可能高于有效 token 口径。逻辑 MBU 当前使用 "+bw+" TB/s。",
      "复测支持的异常在清洗口径下仅剔除对应调用。其余统计长尾和小样本待查项仍保留。点击算子名可比较该行的原始、清洗后以及同工况各窗口累计耗时中位数。",
      study().method?.types
    ].filter(Boolean);
    field("method").replaceChildren(...methods.map(t=>elem("p",t)));
    field("caption").textContent=(phase==="prefill"?"Prefill":"Decode")+" · 代表窗 #"+f.window_id
      +" · "+(mode()==="raw"?"原始调用":"忽略复测支持的异常")+" · MBU 分母 "+bw+" TB/s";
  }
  function bar(value,color) {
    const n=elem("span",percent(value),"nf-bar");
    n.style.setProperty("--bar-color",color);
    n.style.setProperty("--bar-stop",Math.min(100,Math.max(0,value || 0))+"%");
    return n;
  }
  function cell(row,value,cls) {
    const td=elem("td",null,cls);
    if (value instanceof Node) td.append(value); else td.textContent=value;
    row.append(td); return td;
  }
  function extra(r) {
    const p=point(r), row=elem("tr",null,"nf-more"), td=elem("td");
    td.colSpan=12; row.append(td);
    const heading=elem("strong",pretty(p)+" · "+role(r)+" · 签名 #"+r.sid);
    const sec=(x)=>number(x,0)+" 次";
    const work=elem("pre",r.name+"\n输入 ["+r.ins+"] "+r.it+" · "+r.ifmt
      +"\n输出 ["+r.outs+"] "+r.ot+" · "+r.ofmt);
    const raw="原始 "+sec(r.raw_calls)+" · 单次均值 "+usec(meanNs(r,"raw"))+" μs · 累计 "+usec(r.raw_ns)+" μs";
    const clean="清洗后 "+sec(r.clean_calls)+" · 单次均值 "+usec(meanNs(r,"clean"))+" μs · 累计 "+usec(r.clean_ns)
      +" μs（剔除 "+sec(r.drop_calls)+"，"+usec(r.drop_ns)+" μs）";
    const workloadMedian=mode()==="raw"?r.cohort_raw_p50_ns:r.cohort_p50_ns;
    const delta=r[mode()+"_ns"]-workloadMedian;
    const cohort="同工况 "+r.cohort_n+" 窗中本行出现于 "+r.cohort_present
      +" 窗。各窗同口径累计耗时中位数 "+usec(workloadMedian)+" μs，缺席窗计零。"
      +"该行在代表窗与中位数的差为 "+(delta>0?"+":"")+usec(delta)+" μs。";
    td.append(heading,work,elem("p",raw+"。"+clean+"。"),elem("p",cohort),
      elem("p","清洗后单次 P50 / P95："+usec(r.p50_ns)+" / "+usec(r.p95_ns)+" μs。"
        +"设备任务 "+typeCounts(r.task_types)+"；核心类型 "+typeCounts(r.core_types)+"。"));
    const v=rates(r,mode());
    td.append(elem("p",(p.formula || "该签名没有可恢复的算量公式。")+" "+(p.qualification||"")
      +" 当前原始百分比为 Cube "+percent(v[0])+"、Vector "+percent(v[1])+"、逻辑 MBU "+percent(v[2])+"。"));
    if(window.dsv41Forward){
      const b=elem("button","查看代表窗内该签名的调用（全部角色）","oplink");
      b.type="button"; b.onclick=()=>window.dsv41Forward.openWindow(phase,currentPhase().window_id,r.sid,mode());
      td.append(b);
    }
    return row;
  }
  function draw() {
    if(!ready)return;
    const f=currentPhase(), m=mode();
    const ns=m+"_ns", calls=m+"_calls", winNs=f[ns];
    const modules=new Map(f.modules.map(r=>[r.module,r]));
    const query=field("search").value.trim().toLowerCase();
    const mod=field("module").value, rol=field("role").value;
    const filtered=f.rows.filter(r=>{
      if(mod!=="*" && r.module!==mod || rol!=="*" && r.role!==Number(rol))return false;
      return !query || [r.module,r.op,r.name,shape(r),r.outs,r.it,r.ot,pretty(point(r))]
        .some(v=>String(v).toLowerCase().includes(query));
    });
    filtered.sort((a,b)=>{
      if(field("sort").value==="module" && a.module!==b.module)
        return modules.get(b.module)[ns]-modules.get(a.module)[ns] || a.module.localeCompare(b.module);
      if(field("sort").value==="average")return (meanNs(b,m)||0)-(meanNs(a,m)||0) || a.sid-b.sid;
      return b[ns]-a[ns] || a.sid-b.sid;
    });
    const shown=expanded ? filtered : filtered.slice(0,visibleLimit);
    const groupTime=filtered.reduce((sum,r)=>sum+r[ns],0);
    field("count").textContent="显示 "+number(shown.length,0)+" / "+number(filtered.length,0)
      +" 行。筛选范围累计 "+msec(groupTime)+"，占全窗 "+percent(winNs?100*groupTime/winNs:null)+"。";
    const out=document.createDocumentFragment();
    for(const r of shown){
      const p=point(r), row=elem("tr"), id=key(r);
      cell(row,r.module,"nf-module");
      const kernel=elem("button",pretty(p),"oplink"); kernel.type="button";
      kernel.setAttribute("aria-expanded",String(current===id)); kernel.title=r.name;
      kernel.onclick=()=>{current=current===id?null:id;draw();};
      const nameCell=cell(row,kernel,"nf-name");
      nameCell.append(elem("small",role(r)));
      if(r.drop_calls)nameCell.append(elem("small","可剔除 "+r.drop_calls+" 次","nf-tag"));
      const dims=cell(row,elem("code",shape(r)),"nf-shape");dims.title=shape(r);
      cell(row,number(r[calls],0));cell(row,usec(meanNs(r,m)));cell(row,usec(r[ns]));
      const typeCell=cell(row,types(r),"nf-kind"); typeCell.title=typeCounts(r.task_types)+" · "+typeCounts(r.core_types);
      const moduleNs=modules.get(r.module)[ns];
      cell(row,bar(moduleNs?100*r[ns]/moduleNs:null,"#b3d9ef"));
      cell(row,bar(winNs?100*r[ns]/winNs:null,"#f5cc9a"));
      const vals=rates(r,m);
      cell(row,percent(vals[0]));cell(row,percent(vals[1]));
      cell(row,vals[2]!=null && vals[2]>100 ? ">100 · 明细" : percent(vals[2]));
      out.append(row);
      if(current===id)out.append(extra(r));
    }
    field("rows").replaceChildren(out);
    field("all").hidden=filtered.length<=visibleLimit;
    field("all").textContent=expanded?"收起至前 "+visibleLimit+" 行":"查看全部 "+filtered.length+" 行";
  }
  function phaseChanged() {
    field("phase").value=phase;
    if(!ready)return;
    const f=currentPhase();
    select("module",[["*","全部模块"],...f.modules.map(r=>[r.module,r.module])]);
    select("role",[["*","全部角色"],...[...new Set(f.rows.map(r=>r.role))].sort((a,b)=>a-b).map(i=>[i,roles()[i] || "角色 "+i])]);
    expanded=false; current=null; context();draw();
  }
  function renderData() {
    try {
      if (!model()?.points || !study()?.phases?.[phase])throw Error("代表窗统计或主报告签名字典缺失。");
      ready=true;field("view").hidden=false;phaseChanged();
    } catch(e) {field("context").textContent="表格初始化失败。"+e.message;}
  }
  function load() {
    if(study()) {renderData();return;}
    const node=elem("script");
    node.src="data/dsv41-forward/normal.js";
    node.onload=()=>{node.remove();renderData();};
    node.onerror=()=>{
      node.remove();
      const retry=elem("button","重试");retry.type="button";retry.onclick=load;
      field("context").replaceChildren("无法读取代表窗数据。 ",retry);
    };
    document.head.append(node);
  }
  window.dsv41Normal={
    setPhase(value){if((value==="prefill"||value==="decode")&&phase!==value){phase=value;phaseChanged();}},
    setBandwidth(value){if((Number(value)===4 || Number(value)===1.4) && Number(value)!==bw){
      bw=Number(value);if(ready){context();draw();}}}
  };
  field("phase").onchange=()=>{
    phase=field("phase").value;
    const host=document.querySelector('[data-phase="'+phase+'"]');
    if(host && host.getAttribute("aria-pressed")!=="true")host.click();
    phaseChanged();
  };
  field("mode").onchange=()=>{current=null;context();draw();};
  for(const id of ["module","role","sort","search"]){
    field(id)[id==="search"?"oninput":"onchange"]=()=>{current=null;expanded=false;draw();};
  }
  field("all").onclick=()=>{expanded=!expanded;draw();};
  if(location.hash==="#normal-forward" || !("IntersectionObserver" in window)) load();
  else {
    const observer=new IntersectionObserver(entries=>{
      if(entries.some(entry=>entry.isIntersecting)){observer.disconnect();load();}
    },{rootMargin:"140px"});
    observer.observe(container);
  }
})();
