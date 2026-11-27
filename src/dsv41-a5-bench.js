/* [Role] Compare isolated MXFP8 launches and model-trace measurements.
 * [Invariants] The isolated series has fixed K/N and one device. Model values
 * require the same M, weight layout and scale geometry. Keep samples separate.
 * [Timeouts & Locks] Synchronous rendering. [Side-Effect Policy] DOM only.
 */
function showProjectionBench() {
  const study=dataset.projection_bench;
  const series=new Map();
  for(const row of study.rows){
    const key="K"+row.k+" → N"+row.n;
    if(!series.has(key))series.set(key,[]);
    series.get(key).push(row);
  }
  choices("bench-proj",[...series.keys()].map(s=>[s,s]),$("bench-proj").value||"K1280 → N32768");
  const bench=series.get($("bench-proj").value).slice().sort((a,b)=>a.m-b.m);
  $("bench-note").textContent="每个 shape 预热 4 次，随后在无 AI Core PMU 的 pass 中计时 12 次，另采 12 次 Memory PMU。固定权重、输入和随机种子，输出首元素以 CPU FP32 点积校验。核侧 main_mem 带宽单独保存在下载数据中。";
  const metric=$("bench-axis").value;
  const physical=r=>dataset.hbm_bench.rows.find(p=>p.k===r.k && p.n===r.n && p.m===r.m);
  const refp=new Map();
  for(const p of dataset.points){
    if(!Number.isFinite(p.m)||label(p.op)!=="QuantBatchMatmulV3")continue;
    for(const r of bench){
      if(p.m!==r.m)continue;
      const target=[r.m+","+r.k,r.n+","+r.k,r.n+","+(r.k/64)+",2",r.m+","+(r.k/64)+",2"].join(";");
      if(p.ins!==target||p.it!=="DT_FLOAT8_E4M3FN;DT_FLOAT8_E4M3FN;DT_FLOAT8_E8M0;DT_FLOAT8_E8M0"||p.ifmt!=="ND;ND;ND;ND"||p.ot!=="DT_BF16")continue;
      const key=p.phase+"-"+p.m;
      if(!refp.has(key))refp.set(key,[]);
      refp.get(key).push(p);
    }
  }
  const benchMetric=metric==="time"?"mean_us":metric==="logical"?"logical_mbu_pct":metric==="hardware"?"hardware_mbu_pct":"cube_pct";
  const getTrace=(r,phase)=>{
    const group=refp.get(phase+"-"+r.m);
    if(!group||metric==="hardware")return null;
    const us=sum(group,"total_us");
    if(metric==="time")return us/sum(group,"calls");
    if(metric==="logical")return group.reduce((acc,p)=>acc+p.gb_s*p.total_us,0)/us/40;
    return group.reduce((acc,p)=>acc+p.cube_pct*p.total_us,0)/us;
  };
  const visible=v=>metric==="logical" && v>100?null:v;
  const lines=metric==="hardware"?[["持续发射 · HBM 窗口实测",r=>physical(r)?.hbm_window_mbu_pct],["单次调用 · 逻辑 MBU",r=>r.logical_mbu_pct<=100?r.logical_mbu_pct:null]]:
    [["单算子 · r195",r=>visible(r[benchMetric])],["在图 Prefill",r=>visible(getTrace(r,"prefill"))],["在图 Decode",r=>visible(getTrace(r,"decode"))]];
  draw(bench,metric==="time",$("bench-chart"),$("bench-legend"),lines);
  const body=$("bench-table");body.replaceChildren();
  for(const r of bench){
    const tr=element("tr");
    tableRow(tr,[r.m,r.samples_us.length,fmt(r.mean_us,3),pct(r.cube_pct),pct(r.logical_mbu_pct),pct(physical(r)?.hbm_window_mbu_pct),
      Number.isFinite(getTrace(r,"prefill"))?(metric==="time"?fmt(getTrace(r,"prefill"),3)+" μs":pct(getTrace(r,"prefill"))):"—",
      Number.isFinite(getTrace(r,"decode"))?(metric==="time"?fmt(getTrace(r,"decode"),3)+" μs":pct(getTrace(r,"decode"))):"—"]);body.append(tr);
  }
  const hbody=$("hbm-data");hbody.replaceChildren();
  const all=dataset.hbm_bench.rows;
  const good=sum(all,"hbm_intervals"), bad=sum(all,"rejected_intervals");
  $("hbm-quality").textContent="24 组窗口共 "+(good+bad)+" 个采样区间，采用 "+good+" 个。"+bad+" 个区间同时出现八路原始计数接近 2³⁷ 且聚合带宽超过峰值十倍的异常。下载数据保留未筛均值和异常值。每窗口至少 5 个有效区间，且覆盖所采时长的 75%。";
  for(const r of bench){
    const h=physical(r);if(!h)continue;
    const tr=element("tr");tableRow(tr,[r.m,fmt(h.hbm_read_gb_s),fmt(h.hbm_write_gb_s),pct(h.hbm_window_mbu_pct),pct(h.kernel_duty_pct),fmt(h.duration_us/1000),h.hbm_intervals+" / "+(h.hbm_intervals+h.rejected_intervals)]);hbody.append(tr);
  }
}
function showNormBench(){
  const study=dataset.norm_bench;
  const widths=[...new Set(study.points.map(p=>String(p.h)))];
  choices("norm-width",widths.map(h=>[h,h]),$("norm-width").value||"5120");
  const ps=study.points.filter(p=>p.h===Number($("norm-width").value)).sort((a,b)=>a.m-b.m);
  draw(ps,false,$("norm-chart"),$("norm-legend"),[["Vector 有用算术 · 条件估算",p=>p.mfu_vector_fp32_pct],
    ["逻辑 MBU · 4 TB/s",p=>p.logical_mbu_850e_pct<=100?p.logical_mbu_850e_pct:null]]);
  $("norm-note").textContent="使用 r195、BF16 输入与权重，每个 shape 预热 8 次并单独计时 12 次。Vector 分子为 M × (4H+1)，按 FP32 中间算术归一化，排除 rsqrt 和类型转换。逻辑字节为 4MH + 2H + 4M。M=8192、H=5120 时，单算子均值为 51.35 μs；在图 P50 为 51.94 μs，P95 为 57.82 μs，最长 31.81 ms 的长尾拉高了在图均值。";
  const table=$("norm-data");table.replaceChildren();
  for(const p of ps){const tr=element("tr");tableRow(tr,[p.m,p.device_us.length,fmt(p.mean_us,3),fmt(p.p50_us,3),pct(p.mfu_vector_fp32_pct),pct(p.logical_mbu_850e_pct),fmt(p.cold_bytes/p.mean_us/1000)]);table.append(tr);}
}
