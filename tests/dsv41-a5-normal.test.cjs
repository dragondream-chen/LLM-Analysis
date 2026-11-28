/* [Role] Verify the representative-forward tables against individual device calls.
 * [Invariants] Every launch in the selected window contributes once. A missing
 * signature in a cohort window contributes zero ns to its per-window median.
 * [Timeouts & Locks] Bounded local, synchronous reads, one call chunk at a time.
 * [Side-Effect Policy] Read-only.
 */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const folder = path.join(__dirname, "../data/dsv41-forward");
const browser = {};
const sandbox = vm.createContext({window: browser});
function load(file) {
  vm.runInContext(fs.readFileSync(path.join(folder, file), "utf8"), sandbox);
}
function median(ns) {
  const sorted = [...ns].sort((a,b) => a-b);
  const mid = Math.floor(sorted.length/2);
  return sorted.length%2 ? sorted[mid] : (sorted[mid-1]+sorted[mid])/2;
}
function close(a, b) {
  assert.ok(Number.isFinite(a) && Math.abs(a-b) < 1e-8*Math.max(1, Math.abs(b)), a+" vs "+b);
}
load("index.js");
load("anomalies.js");
load("normal.js");
for (const [phase, report] of Object.entries(browser.DSV41_NORMAL_FORWARD.phases)) {
  const capture = browser.DSV41_FORWARD_INDEX.phases[phase];
  const windows = Array.from(capture.windows);
  const rep = report.window_id, ids = Array.from(report.cohort.ids);
  assert.ok(ids.includes(rep) && new Set(ids).size === ids.length && ids.length === report.cohort.count);
  const present = new Map(), totals = new Map(), representative = new Map();
  for (const id of ids) {
    const win = windows.find(w=>w.id===id);
    assert.ok(id>0 && win.marker_boundary);
    const grouped = new Map();
    let total = 0;
    browser.dsv41ForwardChunk = (p, i, events) => {
      assert.equal(p, phase);
      assert.equal(i, id);
      for (const [, , , ns, sig, role] of events) {
        const key = role+"/"+sig;
        const g = grouped.get(key) || {raw:[], clean:[], tails:0};
        g.raw.push(ns);
        const flag = browser.classifyForwardTiming(sig,ns);
        if (!flag?.exclude) {
          g.clean.push(ns);
          g.tails += Number(Boolean(flag));
          total += ns;
        }
        grouped.set(key,g);
      }
    };
    load(path.basename(win.file));
    totals.set(id,total);
    for (const [key, g] of grouped) {
      if (!present.has(key)) present.set(key,new Map());
      present.get(key).set(id,g.clean.reduce((a,b)=>a+b,0));
      if (id===rep) representative.set(key,g);
    }
  }
  const middle = median(totals.values());
  assert.equal(middle,report.cohort.median_clean_ns);
  const closest = ids.sort((a,b)=>Math.abs(totals.get(a)-middle)-Math.abs(totals.get(b)-middle)||a-b)[0];
  assert.equal(rep,closest);
  const win = windows.find(w=>w.id===rep);
  assert.equal(report.raw_ns,win.total_ns);
  assert.equal(report.raw_calls,win.count);
  assert.equal(report.clean_ns,totals.get(rep));
  assert.equal(report.raw_ns-report.clean_ns,report.drop_ns);
  const modules = new Map(report.modules.map(m=>[m.module,m.clean_ns]));
  const byKey = new Map();
  let shares = 0, cleanCalls = 0, tails = 0;
  for (const r of report.rows) {
    const key = r.role+"/"+r.sid, g = representative.get(key);
    assert.ok(g,key);
    if (!byKey.has(key)) byKey.set(key,[]);
    byKey.get(key).push(r);
    assert.equal(r.drop_calls,r.raw_calls-r.clean_calls);
    assert.equal(r.drop_ns,r.raw_ns-r.clean_ns);
    assert.equal(Object.values(r.task_types).reduce((a,b)=>a+b,0),r.raw_calls);
    for (const counts of [r.core_types,r.task_types]) assert.equal(Object.values(counts).reduce((a,b)=>a+b,0),r.raw_calls);
    const upper=median(ids.map(id=>present.get(key).get(id)||0));
    assert.ok(r.cohort_p50_ns<=upper);
    if (["HcPre","HcPost"].includes(r.op)||r.op.includes("mega_moe_impl")) assert.equal(r.cohort_p50_ns,upper);
    if (modules.get(r.module)) close(r.share_module_pct,100*r.clean_ns/modules.get(r.module));
    close(r.share_window_pct,100*r.clean_ns/report.clean_ns);
    shares += r.share_window_pct;
    cleanCalls += r.clean_calls;
    tails += r.tail_calls;
  }
  for (const [key, g] of representative) {
    // A shared kernel can execute in more than one module in one forward.
    const rows=byKey.get(key);
    const sum=(field)=>rows.reduce((a,r)=>a+r[field],0);
    assert.equal(sum("raw_calls"),g.raw.length);
    assert.equal(sum("clean_calls"),g.clean.length);
    assert.equal(sum("raw_ns"),g.raw.reduce((a,b)=>a+b,0));
    assert.equal(sum("clean_ns"),g.clean.reduce((a,b)=>a+b,0));
    assert.equal(sum("tail_calls"),g.tails);
    if (rows.length===1&&g.clean.length) {
      assert.equal(rows[0].p50_ns,median(g.clean));
      assert.equal(rows[0].p95_ns,[...g.clean].sort((a,b)=>a-b)[Math.ceil(.95*g.clean.length)-1]);
    }
  }
  assert.equal(representative.size,byKey.size);
  close(shares,100);
  assert.equal(cleanCalls,report.clean_calls);
  assert.equal(tails,report.tail_calls);
  console.log(phase + " forward " + rep + ": " + report.rows.length + " rows verified across " + ids.length + " matched windows.");
}
