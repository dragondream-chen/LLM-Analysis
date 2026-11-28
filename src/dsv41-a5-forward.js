/* [Role] Explore one capture window at a time, including individual kernel calls.
 * [Invariants] Signature IDs refer to the aggregate dataset. Utilization uses the
 * original per-launch numerator and this call's complete device duration.
 * [Timeouts & Locks] Lazy script loads work on file: and HTTP. Cache two windows.
 * [Side-Effect Policy] Update the local report DOM. Load only packaged data.
 */
(() => {
  "use strict";
  const section = document.getElementById("forward-calls");
  if (!section) return;
  const get = name => section.querySelector("#fw-" + name);
  const model = () => window.DSV41_A5;
  const number = (v, digits = 3) => Number.isFinite(v)
    ? v.toLocaleString("zh-CN", {maximumFractionDigits: digits}) : "—";
  const us = n => number(n) + " μs";
  const pageSize = 40;
  const cache = new Map(), loading = new Map();
  let started = false, ready = false, generation = 0;
  let destination = null, initPromise = null;
  let loaded = null, records = [], visible = [], selectedOrdinal = null, page = 0;
  const fragment = () => document.createDocumentFragment();
  function el(tag, text) {
    const node = document.createElement(tag);
    if (text !== null && text !== undefined) node.textContent = text;
    return node;
  }
  function options(name, items, wanted) {
    const select = get(name), nodes = fragment();
    for (const [value, label, tip] of items) {
      const option = new Option(label, String(value));
      if (tip) option.title = tip;
      nodes.append(option);
    }
    select.replaceChildren(nodes);
    if (items.some(item => String(item[0]) === String(wanted))) select.value = String(wanted);
  }
  function status(message, error = false) {
    get("status").textContent = message;
    get("status").classList.toggle("fw-error", error);
  }
  function tr(cells) {
    const row = el("tr");
    for (const value of cells) {
      const cell = el("td");
      if (value instanceof Node) cell.append(value); else cell.textContent = String(value);
      row.append(cell);
    }
    return row;
  }
  function script(url) {
    return new Promise((resolve, reject) => {
      const s = document.createElement("script");
      const done = err => {
        clearTimeout(timer);
        s.remove();
        if (err) reject(err); else resolve();
      };
      const timer = setTimeout(() => done(Error("加载超时 " + url)), 30000);
      s.src = url;
      s.onload = () => done();
      s.onerror = () => done(Error("无法加载 " + url));
      document.head.append(s);
    });
  }
  const key = (phase, id) => phase + "/" + id;
  window.dsv41ForwardChunk = (phase, id, events) => {
    const name = key(phase, id);
    const request = loading.get(name);
    if (request) request.events = events;
  };
  async function windowData(phase, win) {
    const name = key(phase, win.id);
    if (cache.has(name)) {
      const events = cache.get(name);
      cache.delete(name);
      cache.set(name, events);
      return events;
    }
    if (loading.has(name)) return loading.get(name).promise;
    const request = {};
    loading.set(name, request);
    request.promise = script(win.file).then(() => {
      if (!Array.isArray(request.events) || request.events.length !== win.count)
        throw Error("文件与窗口索引的调用数不一致：" + win.file);
      cache.set(name, request.events);
      while (cache.size > 2) cache.delete(cache.keys().next().value);
      return request.events;
    }).finally(() => loading.delete(name));
    return request.promise;
  }

  const manifest = () => window.DSV41_FORWARD_INDEX;
  const audit = () => window.DSV41_FORWARD_AUDIT;
  const phase = () => get("phase").value;
  const windows = () => manifest().phases[phase()].windows;
  const roleName = role => manifest().roles[role] || "未归因";
  const point = id => model().points[id];
  const opName = p => model().operators[p.op].label;
  const rawOp = p => model().operators[p.op].raw;
  const sigText = p => "输入 [" + p.ins + "] " + p.it + " · " + p.ifmt
    + " → 输出 [" + p.outs + "] " + p.ot + " · " + p.ofmt
    + (p.context_m == null ? "" : " · 外围 M=" + p.context_m);
  const checks = id => audit().benches?.[id] || [];
  const excluded = r => r.flag?.exclude === true;
  const flags = {isolated_supported:"复测支持的长尾", statistical_tail:"统计长尾", review:"小样本待查"};
  function flagName(r) {
    if (!r.flag) return "保留";
    if (excluded(r)) return "复测支持 · 可剔除";
    return (flags[r.flag.status] || "待查") + " · 保留";
  }
  function quantile(sorted, q) {
    const f = (sorted.length - 1) * q;
    const lo = Math.floor(f), hi = Math.ceil(f);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (f - lo);
  }
  function describe(records) {
    if (!records.length) return ["0","—","—","—"];
    const sorted = records.map(r => r.event[3] / 1000).sort((a,b) => a-b);
    const total = sorted.reduce((acc,v) => acc + v, 0);
    return [number(total / 1000), number(total / sorted.length),
            number(quantile(sorted,.5)), number(sorted[Math.ceil(.95*sorted.length)-1])];
  }
  function efficiency(p, event) {
    const duration = event[3] / 1000;
    const scale = value => duration > 0 && Number.isFinite(value) && p.mean_us > 0
      ? value * p.mean_us / duration : null;
    const gbps = scale(p.gb_s);
    return [scale(p.cube_pct), scale(p.vector_pct),
            gbps === null ? null : gbps / (10 * Number(get("bw").value))];
  }
  function rate(v, hideHigh = false) {
    if (!Number.isFinite(v)) return "—";
    return hideHigh && v > 100 ? ">100 · 详见分子" : number(v, 2);
  }
  function insertDescription(dl, term, value) {
    dl.append(el("dt",term), el("dd",value));
  }

  function detail(record) {
    const dest = get("detail");
    if (!record) {dest.hidden = true; dest.replaceChildren(); return;}
    dest.hidden = false;
    const [ordinal,stream,start,duration,id,role,layer,contextM] = record.event;
    const p = point(id), values = efficiency(p, record.event);
    const title = el("h3","调用 #" + ordinal + " · " + opName(p));
    const full = el("pre",p.name + "\n" + sigText(p));
    if (rawOp(p) !== p.name) full.textContent += "\nType = " + rawOp(p);
    const dl = el("dl");
    const local = " · 本窗口开始后 " + us((start - loaded.win.start_ns)/1000);
    insertDescription(dl,"调用位置",roleName(role) + (layer ? " · 子段内第 " + layer + " 个层对" : "")
      + " · stream " + stream + local + (contextM ? " · 外围张量 M=" + contextM : ""));
    const evidence = manifest().evidence?.[record.event[8]];
    if (evidence) insertDescription(dl,"归属依据",evidence);
    insertDescription(dl,"完整设备耗时",us(duration/1000));
    insertDescription(dl,"利用率分子",p.formula || "该签名缺少可计算的有效工作量。");
    if (p.qualification) insertDescription(dl,"适用条件",p.qualification);
    insertDescription(dl,"Cube / Vector",rate(values[0])+" / "+rate(values[1])+" %"
      + (p.cube_basis ? " · "+p.cube_basis : "") + (p.vector_basis ? " · "+p.vector_basis : ""));
    insertDescription(dl,"逻辑访存","读 "+number(p.read_bytes,0)+" B，写 "+number(p.write_bytes,0)
      +" B；当前分母 "+ get("bw").value +" TB/s，原始估计 "+rate(values[2])+" %");
    const stat = audit().bySig?.[id];
    if (stat) {
      const ref = [number(stat.n,0)+" 次", "P50 "+us(stat.p50_us), "P95 "+us(stat.p95_us)];
      if (Number.isFinite(stat.threshold_us)) ref.push("长尾阈值 "+us(stat.threshold_us));
      insertDescription(dl,"同签名统计",ref.join(" · "));
    }
    insertDescription(dl,"异常判定",record.flag?.reason || "当前规则保留该次调用。");
    const benches = checks(id);
    if (!benches.length) insertDescription(dl,"独立复测","暂无匹配此精确签名的单算子复测。");
    for (const b of benches) {
      const samples = Array.isArray(b.samples) ? b.samples.length : b.samples;
      const note = [b.name,number(samples,0)+" 次","均值 "+us(b.mean_us),"P50 "+us(b.p50_us),"P95 "+us(b.p95_us),
                    b.qualification, b.source].filter(Boolean);
      insertDescription(dl,"同签名单算子",note.join(" · "));
    }
    dest.replaceChildren(title,full,dl);
  }
  function weightedSummary(sample, clean) {
    const scoped = get("op").value !== "*" || get("sig").value !== "*";
    get("weight-table").hidden = !scoped;
    get("weight-note").textContent = scoped
      ? "每个分项分别累计有分子的完整调用耗时。加权利用率等于合计理想时间 ÷ 已覆盖设备时间；时间覆盖取当前算子筛选内的累计设备时间作分母。"
      : "选择算子或精确签名可查看原始及剔除后的 Cube、Vector 和逻辑带宽分项，包括各分项的样本数和时间覆盖。";
    const result = fragment();
    if (scoped) for (const [scope,group] of [["原始",sample],["剔除后",clean]]) {
      const totals = [[0,0,0],[0,0,0],[0,0,0]];
      let allUs = 0;
      for (const r of group) {
        const duration = r.event[3]/1000;
        allUs += duration;
        const p = point(r.event[4]);
        efficiency(p,r.event).forEach((pct,i)=>{
          if (!Number.isFinite(pct)) return;
          totals[i][0]++;
          totals[i][1] += duration;
          totals[i][2] += duration*pct/100;
        });
      }
      totals.forEach(([n,time,ideal],i)=>{
        const percentage=time>0?100*ideal/time:null;
        const output = i===2 && percentage>100 ? ">100 · 冷读模型" : number(percentage,2)+(percentage!==null?"%":"");
        result.append(tr([scope,["Cube","Vector 有用算术","逻辑带宽"][i],number(n,0)+" / "+number(group.length,0),
          number(time),allUs>0?number(100*time/allUs,1)+"%":"—",n?number(ideal):"—",output]));
      });
    }
    get("weights").replaceChildren(result);
  }

  function drawEvents() {
    const pages = Math.max(1,Math.ceil(visible.length / pageSize));
    page = Math.min(page,pages-1);
    get("prev").disabled = page <= 0;
    get("next").disabled = page + 1 >= pages;
    get("page").textContent = (page + 1) + " / " + pages;
    const nodes = fragment(), slice = visible.slice(page*pageSize, (page+1)*pageSize);
    let chosen = slice.find(r=>r.event[0]===selectedOrdinal) || slice[0];
    if (chosen) selectedOrdinal = chosen.event[0];
    for (const r of slice) {
      const [ordinal,,start,duration,id,role] = r.event;
      const p=point(id), capacity=efficiency(p,r.event), bench=checks(id)[0];
      const button = el("button","#"+ordinal);
      button.type = "button";
      button.setAttribute("aria-pressed",String(r===chosen));
      button.onclick = () => {selectedOrdinal = ordinal; drawEvents();};
      const row = tr([button,roleName(role),opName(p),number((start-loaded.win.start_ns)/1000),
                      number(duration/1000),rate(capacity[0]),rate(capacity[1]),rate(capacity[2],true),
                      bench ? number(bench.mean_us) : "—",flagName(r)]);
      row.children[2].title = sigText(p);
      if (r===chosen) row.setAttribute("data-selected","");
      if (r.flag) row.className = "fw-flagged";
      nodes.append(row);
    }
    get("events").replaceChildren(nodes);
    detail(chosen);
  }
  function filterRecords() {
    if (!loaded) return;
    const role = get("role").value, op = get("op").value, sig = get("sig").value;
    const selected = records.filter(r => (role === "*" || r.event[5] === Number(role))
      && (op === "*" || point(r.event[4]).op === op)
      && (sig === "*" || r.event[4] === Number(sig)));
    const clean = selected.filter(r=>!excluded(r));
    const removed = selected.length - clean.length;
    const cleanOnly = get("mode").value === "clean";
    get("summary").replaceChildren(tr(["原始",number(selected.length,0),0,...describe(selected)]),
      tr(["忽略已标记异常",number(clean.length,0),number(removed,0),...describe(clean)]));
    weightedSummary(selected,clean);
    visible = (cleanOnly ? clean : selected).slice().sort(get("sort").value === "slow"
      ? (a,b)=>b.event[3]-a.event[3] || a.event[0]-b.event[0]
      : (a,b)=>a.event[2]-b.event[2] || a.event[0]-b.event[0]);
    status("本窗口 "+number(records.length,0)+" 次，筛选命中 "+number(selected.length,0)
      +" 次。当前显示 "+number(visible.length,0)+" 次，已剔除 "+number(cleanOnly ? removed : 0,0)+" 次。");
    page=0;
    drawEvents();
  }
  function updateSigs() {
    const role = get("role").value, op = get("op").value, ids = new Set();
    for (const {event:e} of records) if ((role === "*" || e[5] === Number(role))
      && (op === "*" || point(e[4]).op === op)) ids.add(e[4]);
    const items = [...ids].sort((a,b)=>opName(point(a)).localeCompare(opName(point(b))) || a-b)
      .map(id=>{
        const p=point(id), sig=sigText(p);
        return [id,opName(p)+" · "+sig+" · #"+id,p.name+" · "+sig];
      });
    options("sig",[["*","全部签名"],...items],destination?.sig ?? get("sig").value);
    filterRecords();
  }
  function updateOps() {
    const role = get("role").value, ops = new Map();
    for (const {event:e} of records) if (role === "*" || e[5] === Number(role)) {
      const p=point(e[4]); ops.set(p.op,opName(p));
    }
    const wantedOp=destination?.sig != null ? point(destination.sig)?.op : get("op").value;
    options("op",[["*","全部算子"],...[...ops].sort((a,b)=>a[1].localeCompare(b[1]))],wantedOp);
    updateSigs();
  }
  async function changeWindow() {
    const id = ++generation, which = phase();
    const win = windows().find(w=>String(w.id)===get("window").value);
    get("results").hidden=true;
    get("window-note").textContent="";
    loaded=null; records=[]; visible=[];
    if (!win) {status("此阶段没有可用窗口。"); return;}
    status("正在加载 "+which+" 窗口 "+win.id+"…");
    try {
      const events = await windowData(which,win);
      if (generation !== id) return;
      loaded={phase:which,win};
      records=events.map(event=>{
        if (!point(event[4])) throw Error("调用缺少签名 #"+event[4]);
        return {event,flag:window.classifyForwardTiming(event[4],event[3])};
      });
      const boundary=win.marker_boundary ? (win.crosses_next ? "，"+win.crosses_next+" 次调用跨过下一标记" : "")
        : "，末窗截至采集结束";
      get("window-note").textContent = "相对采集开始 "+number(win.start_ns/1e6)+"–"+number(win.end_ns/1e6)
        +" ms"+boundary+"。窗口标记 "+manifest().phases[which].marker+"。"
        +"调用按设备开始时间归档；模型角色按调用边界、同流层对等证据分别判定。";
      const roles = [...new Set(records.map(r=>r.event[5]))].sort((a,b)=>a-b);
      options("role",[["*","全部角色"],...roles.map(r=>[r,roleName(r)])],destination ? "*" : get("role").value);
      get("results").hidden=false;
      selectedOrdinal=null; updateOps(); destination=null;
    } catch(e) {if(generation===id) fail("窗口加载失败",e,changeWindow);}
  }
  function fail(title,error,retryAction) {
    status(title+"。"+error.message,true);
    const b=el("button","重试");
    b.type="button"; b.onclick=retryAction; get("status").append(" ",b);
  }
  function changePhase() {
    if (!ready) return;
    const wins=windows(), desired=get("window").value;
    const preferred=destination?.id ?? (wins.some(w=>String(w.id)===desired) ? desired : wins.find(w=>w.id!==0)?.id);
    options("window",wins.map(w=>[w.id,(w.id===0?"首个标记前":"Forward "+w.id)+" · "+number(w.count,0)+" 次调用"]),preferred);
    return changeWindow();
  }
  async function initialize() {
    started=true;
    try {
      await Promise.all([manifest() || script("data/dsv41-forward/index.js"),
                         audit() || script("data/dsv41-forward/anomalies.js")]);
      if (!manifest()?.phases || !model()?.points || typeof window.classifyForwardTiming!=="function")
        throw Error("索引、主报告或异常判定文件未就绪。");
      const method=el("p","设备时长来自每次完整 kernel。Cube、Vector 及逻辑 MBU 使用同签名的逐调用工作量除以此次设备时长。含图补齐行时，以张量 shape 计的结果可能高于有效 token 口径。多流累计时长可超过窗口跨度。P50 为中位数，P95 为升序第 ⌈0.95n⌉ 次。");
      const rules=Array.isArray(audit().method) ? audit().method.join(" ") : audit().method;
      const fallback="异常剔除使用离线判据。仅统计长尾与小样本待查保留在两个视图中，异常标记不确定长尾根因。";
      get("method-text").replaceChildren(method,el("p",manifest().qualification || ""),
        el("p",typeof rules==="string" ? rules : fallback));
      ready=true; await changePhase();
    } catch(e) {fail("索引加载失败",e,init);}
  }
  function init() {
    if (ready) return Promise.resolve();
    if (!initPromise) initPromise=initialize().finally(()=>{initPromise=null;});
    return initPromise;
  }
  get("phase").onchange=()=>{
    destination=null;
    const host=document.querySelector('[data-phase="'+phase()+'"]');
    if (host && host.getAttribute("aria-pressed")!=="true") host.click();
    changePhase();
  };
  get("window").onchange=()=>{destination=null;changeWindow();};
  get("role").onchange=updateOps; get("op").onchange=updateSigs;
  for (const name of ["sig","mode","sort"]) get(name).onchange=filterRecords;
  get("bw").onchange=()=>{
    const host=document.getElementById("bandwidth");
    if (host && host.value!==get("bw").value) {
      host.value=get("bw").value;
      host.dispatchEvent(new Event("change",{bubbles:true}));
    }
    if(loaded)filterRecords();
  };
  get("prev").onclick=()=>{if(page>0){page--;drawEvents();}};
  get("next").onclick=()=>{page++;drawEvents();};
  window.dsv41Forward = {
    setPhase(value) {
      if (["prefill","decode"].includes(value) && phase()!==value) {
        get("phase").value=value; destination=null; if (ready) changePhase();
      }
    },
    setBandwidth(value) {
      if (![1.4,4].includes(Number(value))) return;
      const normalized=String(Number(value));
      if (get("bw").value!==normalized) {
        get("bw").value=normalized; if (loaded) filterRecords();
      }
    },
    async openWindow(which,id,sigId,mode) {
      if (!["prefill","decode"].includes(which)) throw Error("未知阶段 "+which);
      get("phase").value=which;
      if (["raw","clean"].includes(mode)) get("mode").value=mode;
      destination={id,sig:sigId};
      section.scrollIntoView({block:"start"});
      if (!ready) await init(); else await changePhase();
    },
    load:init
  };
  window.dsv41Forward.setPhase(location.hash==="#decode" ? "decode"
    : document.querySelector('[data-phase][aria-pressed="true"]')?.dataset.phase);
  window.dsv41Forward.setBandwidth(document.getElementById("bandwidth")?.value);
  if ("IntersectionObserver" in window) {
    const observer=new IntersectionObserver(entries=>{
      if (entries.some(entry=>entry.isIntersecting)) {observer.disconnect(); if(!started)init();}
    },{rootMargin:"120px"});
    observer.observe(section);
  } else init();
})();
