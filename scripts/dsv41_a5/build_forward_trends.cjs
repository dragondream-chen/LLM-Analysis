/* [Role] Build the same-signature, per-window view from the released call ledger.
 * [Invariants] Retain unfiltered counts and device time independently of exclusion.
 * [Timeouts & Locks] Local serial reads. At most one call chunk is open at a time.
 * [Side-Effect Policy] Write only the two per-phase trend assets in the data folder.
 */
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const folder = path.resolve(process.argv[2] || "data/dsv41-forward");
const context = vm.createContext({window:{}});
function load(file) {
  vm.runInContext(fs.readFileSync(file,"utf8"),context,{filename:file});
}
load(path.join(folder,"index.js"));
load(path.join(folder,"anomalies.js"));
for (const [phase, capture] of Object.entries(context.window.DSV41_FORWARD_INDEX.phases)) {
  const series = {};
  for (const win of capture.windows) {
    if (win.id === 0 || win.id === "0") continue;
    const groups = new Map();
    context.window.dsv41ForwardChunk = (actualPhase, actualId, events) => {
      if (actualPhase !== phase || actualId !== win.id || events.length !== win.count) {
        throw new Error("Window and call chunk disagree: "+win.file);
      }
      for (const e of events) {
        const ns=e[3], sig=e[4];
        if (!groups.has(sig)) groups.set(sig,[win.id,0,0,0,0,0]);
        const g=groups.get(sig);
        g[1]++; g[2]+=ns; g[5]=Math.max(g[5],ns);
        if (context.window.classifyForwardTiming(sig,ns)?.exclude) {g[3]++; g[4]+=ns;}
      }
    };
    load(path.join(folder,path.basename(win.file)));
    if ([...groups.values()].reduce((n,g)=>n+g[1],0)!==win.count) throw Error("Missing window "+win.id);
    for (const [sig,g] of groups) (series[sig]??=[]).push(g);
  }
  const target=path.join(folder,"trends-"+phase+".js");
  fs.writeFileSync(target,"window.dsv41ForwardTrends("+JSON.stringify(phase)+","+JSON.stringify(series)+");\n");
}
