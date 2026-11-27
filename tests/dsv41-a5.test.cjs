const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const context = {window:{}};
const asset = path.join(__dirname,"../data/dsv41-a5.js");
vm.runInNewContext(fs.readFileSync(asset,"utf8"),context);
const data = context.window.DSV41_A5;
const fields = new Set(data.text_fields);
const points = Array.from(data.rows, row=>Object.fromEntries(data.fields.map((k,i)=>
  [k,fields.has(k) && row[i]!==null?data.strings[row[i]]:row[i]])));
const sum = (a,k)=>a.reduce((acc,p)=>acc+p[k],0);
function close(actual,expected,tolerance){
  assert.ok(Math.abs(actual-expected)<=tolerance,actual+" ≠ "+expected);
}

for(const c of data.captures){
  const rows=points.filter(p=>p.phase===c.phase);
  for(const h of c.hotspots){
    const ps=rows.filter(p=>p.op===h.op);
    assert.equal(sum(ps,"calls"),h.calls);
    close(sum(ps,"total_us"),h.total_us,0.001);
  }
  close(sum(c.hotspots,"total_us"),c.total_us,0.001);
  const plotted = new Set();
  for(const p of rows.filter(p=>p.m!==null)){
    const key=JSON.stringify([p.op,p.series,p.m]);
    assert.ok(!plotted.has(key),"colliding shape point "+key);
    plotted.add(key);
  }
}
// Use the rank-2 main-graph projection to cross-check shape, padding and units.
const q = points.find(p=>p.phase==="decode" && p.ins==="384,1280;32768,1280;32768,20,2;384,20,2"
  && data.operators[p.op].label==="QuantBatchMatmulV3");
assert.equal(q.calls,3480);
const flops=2*384*1280*32768;
const bytes=(384+32768)*1280*(1+1/32)+384*32768*2;
close(q.cube_pct,100*flops*q.calls/(q.total_us*865e6),1e-8);
close(q.gb_s,bytes*q.calls/(q.total_us*1000),1e-8);
const d=data.decode_slots.points.find(p=>p.m===384);
assert.equal(d.target_calls,q.calls);
close(d.graph_mfu_pct,q.cube_pct,1e-8);
close(d.slot_mfu_upper_pct,d.graph_mfu_pct*(13*372+74*378)/(87*384),1e-8);
for(const p of data.megamoe.points){
  assert.equal(p.experts_at_floor*p.rows_floor+p.experts_at_floor_plus_one*(p.rows_floor+1),p.m*p.topk);
  close(p.mfu_pct,100*p.flops/(p.mean_us*865e6),1e-8);
  close(p.logical_mbu_850e_pct,100*p.cold_bytes/(p.mean_us*4e6),1e-8);
}
for(const r of data.qsli.rows){
  assert.equal(r.samples_us.length,10);
  const total=r.samples_us.reduce((a,b)=>a+b,0);
  close(r.qk_mfu_pct,100*r.qk_flops*r.samples_us.length/(total*1730e6),0.00051);
}
for(const r of data.projection_bench.rows){
  const total=r.samples_us.reduce((a,b)=>a+b,0);
  assert.equal(r.samples_us.length,12);
  assert.equal(r.pmu_samples_us.length,12);
  close(r.cube_pct,100*2*r.m*r.k*r.n*12/(total*865e6),1e-8);
  const bytes=(r.m+r.n)*r.k*(1+1/32)+2*r.m*r.n;
  close(r.logical_mbu_pct,100*bytes*12/(total*4e6),1e-8);
}
for(const r of data.norm_bench.points){
  const us=r.device_us.reduce((a,b)=>a+b,0)/r.device_us.length;
  assert.equal(r.device_us.length,12);
  close(r.mfu_vector_fp32_pct,100*r.m*(4*r.h+1)/(us*27e6),1e-8);
  close(r.logical_mbu_850e_pct,100*(4*r.m*r.h+2*r.h+4*r.m)/(us*4e6),1e-8);
}
for(const r of data.hbm_bench.rows){
  assert.ok(r.quality_pass && r.hbm_intervals>=5 && r.valid_time_pct>=75);
  close(r.hbm_window_mbu_pct,(r.hbm_read_gb_s+r.hbm_write_gb_s)/40,1e-8);
  close(r.kernel_duty_pct,100*r.active_us/r.duration_us,1e-8);
}
console.log("Verified trace totals, shape series, padded slots, balanced experts, QSLI, r195 projections, RMSNorm and HBM windows.");
