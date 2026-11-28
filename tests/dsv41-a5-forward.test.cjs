/* [Role] Reconcile published forward windows, launch times, trends and exclusions.
 * [Invariants] One CSV ordinal per capture launch; exact integer-ns accounting,
 * including pre-marker data and overlapping streams. Static assets run in a VM.
 * [Timeouts & Locks] Local sequential chunk reads; no network or device required.
 * [Side-Effect Policy] Read-only.
 */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const dataDir = path.resolve(process.argv[2] || path.join(__dirname, "../data"));
const folder = path.join(dataDir, "dsv41-forward");
const context = vm.createContext({window: {}});
function load(file) {
  vm.runInContext(fs.readFileSync(file, "utf8"), context, {filename: file});
}
function close(actual, expected) {
  const limit = 1e-12 * Math.max(1, Math.abs(expected));
  assert.ok(Number.isFinite(actual) && Math.abs(actual - expected) <= limit, actual + " ≠ " + expected);
}
function median(sorted) {
  return (sorted[Math.floor((sorted.length - 1) / 2)] + sorted[Math.floor(sorted.length / 2)]) / 2;
}
const asc = (a, b) => a - b;
const sum = values => values.reduce((a, b) => a + b, 0);

load(path.join(dataDir, "dsv41-a5.js"));
load(path.join(folder, "index.js"));
load(path.join(folder, "anomalies.js"));
const {DSV41_A5: base, DSV41_FORWARD_INDEX: index, DSV41_FORWARD_AUDIT: audit,
  classifyForwardTiming} = context.window;
const fields = new Set(base.text_fields);
const points = Array.from(base.rows, row => Object.fromEntries(base.fields.map((k, i) => [
  k, fields.has(k) && row[i] !== null ? base.strings[row[i]] : row[i],
])));
const durations = points.map(() => []);
assert.equal(index.signature_count, points.length);
assert.equal(Object.keys(audit.bySig).length, points.length);

let totalWindows = 0, totalCalls = 0, totalSupported = 0;
for (const [phase, capture] of Object.entries(index.phases)) {
  const original = base.captures.find(c => c.phase === phase);
  assert.equal(capture.sha256, original.sha256);
  assert.equal(capture.calls, original.calls);
  assert.equal(capture.total_ns, Math.round(original.total_us * 1000));
  const allWindows = new Map();
  let ordinal = 0, phaseNs = 0, prevEnd = null;
  for (const w of capture.windows) {
    if (prevEnd !== null) assert.equal(w.start_ns, prevEnd);
    prevEnd = w.end_ns;
    assert.equal(w.first_ordinal, ordinal + 1);
    const bySig = new Map(), roles = new Map();
    let seen = 0, previousStart = -1, latestEnd = 0, crossings = 0, ns = 0;
    context.window.dsv41ForwardChunk = (chunkPhase, id, events) => {
      assert.equal(chunkPhase, phase);
      assert.equal(id, w.id);
      assert.equal(events.length, w.count);
      if (w.id > 0) assert.equal(base.operators[points[events[0][4]].op].raw, capture.marker);
      for (const event of events) {
        const [eventOrdinal, stream, start, dt, sig, role, layer, contextM, basis] = event;
        assert.equal(event.length, index.fields.length);
        assert.equal(eventOrdinal, ++ordinal);
        assert.ok(Number.isSafeInteger(stream) && Number.isSafeInteger(start) && Number.isSafeInteger(dt));
        assert.ok(dt >= 0 && start >= previousStart && start >= w.start_ns && start <= w.end_ns);
        assert.equal(points[sig].phase, phase);
        assert.ok(index.roles[role] && index.evidence[basis] && Number.isInteger(layer) && layer >= 0);
        if (points[sig].context_m !== null) assert.equal(points[sig].context_m, contextM);
        previousStart = start;
        latestEnd = Math.max(latestEnd, start + dt);
        crossings += Number(start + dt > w.end_ns);
        ns += dt;
        seen++;
        durations[sig].push(dt);
        const g = bySig.get(sig) || [w.id, 0, 0, 0, 0, 0];
        g[1]++; g[2] += dt; g[5] = Math.max(g[5], dt);
        // Compute exclusions from the persisted rule independently of the UI callback.
        const s = audit.bySig[sig];
        const excluded = s.n >= 8 && s.supported_ns !== null && dt > s.supported_ns;
        const flag = classifyForwardTiming(sig, dt);
        assert.equal(Boolean(flag?.exclude), excluded);
        const expectedStatus = s.n < 3 || dt <= s.threshold_ns ? null
          : s.n < 8 ? "review" : excluded ? "isolated_supported" : "statistical_tail";
        assert.equal(flag?.status || null, expectedStatus);
        if (excluded) { g[3]++; g[4] += dt; totalSupported++; }
        bySig.set(sig, g);
        const rg = roles.get(role) || {n: 0, ns: 0, first: start, end: start};
        rg.n++; rg.ns += dt; rg.end = Math.max(rg.end, start + dt);
        roles.set(role, rg);
      }
    };
    load(path.join(folder, path.basename(w.file)));
    assert.equal(seen, w.count);
    assert.equal(ordinal, w.last_ordinal);
    assert.equal(ns, w.total_ns);
    assert.equal(latestEnd, w.max_event_end_ns);
    assert.equal(crossings, w.crosses_next);
    assert.equal(roles.size, w.roles.length);
    for (const r of w.roles) {
      assert.deepEqual(roles.get(r.role), {n:r.count, ns:r.total_ns, first:r.start_ns, end:r.end_ns});
    }
    assert.deepEqual(Array.from(w.segments, s => s.role), Array.from(w.roles.filter(s => [1,2,3].includes(s.role)), s => s.role));
    if (w.id !== 0) allWindows.set(w.id, bySig);
    totalWindows++;
    phaseNs += ns;
  }
  assert.equal(ordinal, capture.calls);
  assert.equal(phaseNs, capture.total_ns);
  totalCalls += ordinal;
  let actual;
  context.window.dsv41ForwardTrends = (trendPhase, series) => {assert.equal(trendPhase, phase); actual = series;};
  load(path.join(folder, "trends-" + phase + ".js"));
  for (const [sig, entries] of Object.entries(actual)) {
    let previousWindow = -1;
    for (const entry of entries) {
      const id = entry[0];
      assert.ok(id > previousWindow);
      previousWindow = id;
      const expected = allWindows.get(id)?.get(Number(sig));
      assert.deepEqual(Array.from(entry), expected, "Trend differs for " + phase + " / " + id + " / " + sig);
      allWindows.get(id).delete(Number(sig));
    }
  }
  for (const rest of allWindows.values()) assert.equal(rest.size, 0, "Trend omitted a signature/window pair");
}

for (const [i, p] of points.entries()) {
  const times = durations[i].sort(asc), s = audit.bySig[i];
  assert.equal(times.length, p.calls);
  assert.equal(sum(times), Math.round(p.total_us * 1000));
  assert.equal(s.n, times.length);
  const mid = median(times), mad = median(times.map(x => Math.abs(x - mid)).sort(asc));
  close(s.p50_us, mid/1000);
  close(s.mad_us, mad/1000);
  close(p.p95_us, times[Math.ceil(.95 * times.length) - 1]/1000);
  const threshold = Math.floor(Math.max(4*mid, mid+6*1.4826*mad, mid+20000));
  assert.equal(threshold, s.threshold_ns);
  const tails = times.length < 3 ? [] : times.filter(t => t > threshold);
  assert.equal(tails.length, s.flagged);
  assert.equal(sum(tails), Math.round(s.flagged_us * 1000));

  const bench = audit.benches[i]?.[0];
  let supported = null;
  if (bench) {
    const r = base.operators[p.op].raw === "RmsNorm"
      ? base.norm_bench.points.find(x => x.inputs === p.ins && x.outputs === p.outs && x.it === p.it && x.ot === p.ot)
      : base.projection_bench.rows.find(x => x.op === base.operators[p.op].raw
        && p.ins === [x.m+","+x.k,x.n+","+x.k,x.n+","+(x.k/64)+",2",x.m+","+(x.k/64)+",2"].join(";")
        && p.outs === x.m+","+x.n && p.it === x.dtype && p.ot === x.output_dtype);
    assert.ok(r, "No same-signature isolated launch for " + i);
    const samples = Array.from(r.device_us || r.samples_us).sort(asc);
    assert.equal(bench.samples, samples.length);
    close(bench.mean_us, sum(samples)/samples.length);
    close(bench.p50_us, median(samples));
    const p95 = samples[Math.ceil(.95*samples.length)-1];
    close(bench.p95_us, p95);
    if (s.n >= 8 && mid/1000 >= median(samples)/2 && mid/1000 <= 2*median(samples)) {
      supported = Math.max(threshold, Math.floor(1000 * Math.max(4*p95, p95+20)));
    }
  }
  assert.equal(s.supported_ns, supported);
  const dropped = supported === null ? [] : times.filter(t => t > supported);
  assert.equal(s.supported, dropped.length);
  assert.equal(Math.round(s.supported_us*1000), sum(dropped));
  // Check unrounded ideal-time and payload reconstruction against the direct numerators.
  close(p.mean_us, p.total_us/p.calls);
  for (const family of ["cube", "vector"]) {
    if (p[family+"_pct"] !== null) close(p.mean_us*p[family+"_pct"]/100,
      p[family+"_flops"]/(base.peaks[p[family+"_basis"]]*1e6));
  }
  if (p.gb_s !== null) close(p.gb_s*p.mean_us*1000, p.read_bytes+p.write_bytes);
}

console.log("Verified " + totalCalls + " launches, " + totalWindows +
  " windows and " + points.length + " exact signatures, including " + totalSupported + " supported exclusions.");
