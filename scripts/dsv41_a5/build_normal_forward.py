"""[Role] Select measured representative forward windows and aggregate exact kernel signatures.
[Invariants] Same-role Q projection shapes define cohorts. Missing signature/windows contribute zero.
Remove only calls above the published supported threshold. Device times are integer nanoseconds.
[Timeouts & Locks] Streaming original CSV inspection; all other inputs are de-identified static assets.
[Side-Effect Policy] Write one browser-readable dataset. No changes to profiler traces.
"""
import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median


def read_js(path,prefix):
    source=path.read_text(encoding="utf-8").strip()
    if not source.startswith(prefix): raise ValueError(f"Unexpected asset {path.name}")
    value,_=json.JSONDecoder().raw_decode(source[len(prefix):])
    return value


def unpack(path):
    data=read_js(path,"window.DSV41_A5=")
    result=[]
    for row in data["rows"]:
        v={k:(data["strings"][x] if x is not None and k in data["text_fields"] else x)
           for k,x in zip(data["fields"],row)}
        op=data["operators"][v["op"]]
        result.append(dict(v,op=op["raw"],label=op["label"]))
    return result


def events(ledger,phase,w):
    p=ledger/Path(w["file"]).name
    return read_js(p,f'window.dsv41ForwardChunk("{phase}",{w["id"]},')


def flag(a,dt):
    marked=a["n"]>=3 and dt>a["threshold_ns"]
    drop=marked and a["n"]>=8 and a["supported_ns"] is not None and dt>a["supported_ns"]
    return drop,marked and not drop


def workload(rows,points):
    out=defaultdict(set)
    for r in rows:
        p=points[r[4]]
        if (r[5] in (1,2,3) and p["op"]=="QuantBatchMatmulV3" and
            ";32768,1280;" in p["ins"] and p["outs"].endswith(",32768")):
            out[r[5]].add(int(p["ins"].split(",")[0]))
    if not out[1] or any(len(x)!=1 for x in out.values()):
        raise ValueError("Missing or ambiguous target projection shape")
    return tuple(next(iter(out.get(role,())),0) for role in (1,3,2))


def choose(ledger,phase,windows,points,audit):
    groups=defaultdict(list)
    for w in windows:
        if w["id"]==0 or not w["marker_boundary"]:continue
        rs=events(ledger,phase,w)
        g=workload(rs,points)
        clean=sum(r[3] for r in rs if not flag(audit[r[4]],r[3])[0])
        groups[g].append((w["id"],clean))
    # When cohort sizes tie, prefer the one whose first observed complete window is earliest.
    g,cohort=min(groups.items(),key=lambda x:(-len(x[1]),x[1][0][0]))
    mid=median(t for _,t in cohort)
    wid=min(cohort,key=lambda x:(abs(x[1]-mid),x[0]))[0]
    return wid,{"shape":dict(zip(("target_m","replay_m","draft_m"),g)),"count":len(cohort),
                "ids":[i for i,_ in cohort],"closed_candidates":sum(map(len,groups.values())),
                "median_clean_ns":mid,"window_clean_ns":[t for _,t in cohort],
                "all_workloads":[{"shape":list(k),"count":len(v)} for k,v in sorted(groups.items())]}


def make_modules(rs,points):
    # Same-stream bracket attribution handles identical primitives in attention and FFN.
    # A secondary stream or an unmatched pre/post receives no bracket-derived ownership.
    modules={}
    lanes=defaultdict(list)
    for r in rs:lanes[r[1]].append(r)
    for lane in lanes.values():
        start=None
        for j,r in enumerate(lane):
            op=points[r[4]]["op"]
            if op=="HcPre":start=j
            if start is None or op!="HcPost":continue
            block=lane[start:j+1];start=None
            anchors=[points[e[4]]["op"] for e in block
                     if any(s in points[e[4]]["op"] for s in ("MqsmlaKernel","mega_moe_impl"))]
            if len(anchors)!=1:continue
            module="注意力" if "MqsmlaKernel" in anchors[0] else "MoE"
            for e in block:
                if e[5] in (1,2,3) and e[6]:
                    modules[e[0]]=module
    for r in rs:
        op=points[r[4]]["op"]
        if op in ("HcPre","HcPost"): mod="mHC"
        elif "engram" in op.lower(): mod="Engram"
        elif "hixl" in op.lower() or "hccl" in op.lower(): mod="通信与 KV 传输"
        elif r[0] in modules: continue
        elif r[5]==4: mod="输入准备"
        elif r[5]==5: mod="采样与验收"
        elif any(k in op.lower() for k in ("indexer","mqsmla","compressor","kvcompress","paged_kv","window_indices")):mod="注意力"
        elif "mega_moe_impl" in op or op.startswith("Moe"):mod="MoE"
        else:mod="模块未定位"
        modules[r[0]]=mod
    return modules


def rq(xs):
    if not xs:return None,None
    v=sorted(xs)
    return median(v),v[math.ceil(.95*len(v))-1]


def counters():
    return {k:0 for k in ("raw_calls","raw_ns","clean_calls","clean_ns","drop_calls","drop_ns","tail_calls","tail_ns")}


def count(acc,dt,drop,tail):
    acc["raw_calls"]+=1; acc["raw_ns"]+=dt
    bucket="drop" if drop else "clean"
    acc[bucket+"_calls"]+=1;acc[bucket+"_ns"]+=dt
    if tail:acc["tail_calls"]+=1;acc["tail_ns"]+=dt


def actual_types(csvpath,ordinal_keys,expected_sha):
    with csvpath.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=expected_sha:
            raise ValueError("Raw kernel capture fingerprint differs from public ledger")
    lookup={}
    by_key=defaultdict(lambda: (Counter(),Counter()))
    with csvpath.open(encoding="utf-8-sig",newline="") as f:
        for ordinal,r in enumerate(csv.DictReader(f),1):
            if ordinal not in ordinal_keys:continue
            group,stream,ns=ordinal_keys[ordinal]
            if int(Decimal(r["Duration(us)"])*1000)!=ns or int(r["Stream ID"])!=stream:
                raise ValueError("Original CSV identity differs from ledger")
            identity=(r["Device_id"],r["Stream ID"],r["Task ID"],r["Start Time(us)"].strip())
            if identity in lookup:raise ValueError("Ambiguous representative kernel identity")
            lookup[identity]=(group,ns)
            by_key[group][1][r["Accelerator Core"]]+=1
    matched=defaultdict(list)
    with (csvpath.parent/"task_time.csv").open(encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            k=(r["Device_id"],r["stream_id"],r["task_id"],r["task_start(us)"].strip())
            if k in lookup:
                key,ns=lookup[k]
                # The exporters can round a duration independently by 1 ns.
                # Require a unique device/stream/task/start match and agreement to that precision.
                valid=abs(int(Decimal(r["task_time(us)"])*1000)-ns)<=1
                matched[k].append(r["kernel_type"] if valid and r["kernel_type"] not in ("","N/A") else "未知")
    for k,(group,_) in lookup.items():
        hits=matched[k]
        by_key[group][0][hits[0] if len(hits)==1 else "未知"]+=1
    if len(lookup)!=len(ordinal_keys):raise ValueError("Missing source rows")
    return by_key


def stage(phase,info,ledger,points,audit,source):
    windows={w["id"]:w for w in info["windows"]}
    wid,cohort=choose(ledger,phase,windows.values(),points,audit)
    selected_rows=defaultdict(counters)
    durations=defaultdict(list)
    clean_times=defaultdict(list)
    ordinal_keys={}
    marker={}
    per_cohort=defaultdict(dict)
    raw_cohort=defaultdict(dict)
    for w in cohort["ids"]:
        rs=events(ledger,phase,windows[w])
        if w==wid:
            first=points[rs[0][4]]
            expected="_prepare_prefill_inputs_kernel" if phase=="prefill" else "_expand_idx_mapping_kernel"
            if first["op"]!=expected:raise ValueError("Unexpected workload marker")
            marker={"op":expected,"inputs":first["ins"],"outputs":first["outs"],
                    "request_rows":int(first["ins"].split(";")[0]),
                    "logits_slots":int(first["outs"].split(";")[0]) if phase=="decode" else None}
        modules=make_modules(rs,points)
        for r in rs:
            i,stream,_,ns,sid,role,*_=r
            key=(role,modules[i],sid)
            drop,tail=flag(audit[sid],ns)
            per_cohort[key][w]=per_cohort[key].get(w,0)+(0 if drop else ns)
            raw_cohort[key][w]=raw_cohort[key].get(w,0)+ns
            if w!=wid:continue
            count(selected_rows[key],ns,drop,tail)
            durations[key].append(ns)
            if not drop:clean_times[key].append(ns)
            ordinal_keys[i]=(key,stream,ns)
    ty=actual_types(source,ordinal_keys,info["sha256"])
    module_totals=defaultdict(counters)
    total=counters()
    rows=[]
    for (role,module,sid),v in selected_rows.items():
        p=points[sid]
        key=role,module,sid
        for k,n in v.items():
            total[k]+=n
            module_totals[module][k]+=n
        raw50,raw95=rq(durations[key])
        p50,p95=rq(clean_times[key])
        per=per_cohort[key]
        # Divide cumulative work by cumulative full-device kernel time for this signature.
        factor=v["clean_calls"]/v["clean_ns"] if v["clean_ns"] else None
        def eff(x,peak):
            return x*factor*100/peak if factor is not None and x is not None else None
        def pct(kind):
            # Published per-signature percentage and mean time encode the exact peak choice,
            # including hardware-specific aliases. Reuse them to avoid reclassification.
            return (p[kind+"_pct"]*p["mean_us"]*1000*factor
                    if p[kind+"_pct"] is not None and factor is not None else None)
        byte_value=p["read_bytes"]+p["write_bytes"] if p["read_bytes"] is not None and p["write_bytes"] is not None else None
        task,core=ty[key]
        if sum(task.values())!=v["raw_calls"] or sum(core.values())!=v["raw_calls"]:
            raise ValueError("Incomplete type distribution")
        rows.append(dict(sid=sid,role=role,module=module,
                    **{k:p[k] for k in ("op","label","name","ins","outs","it","ot","ifmt","ofmt","hf32","context_m")},
                    task_types=dict(sorted(task.items())),core_types=dict(sorted(core.items())),
                    **v,p50_ns=p50,p95_ns=p95,raw_p50_ns=raw50,raw_p95_ns=raw95,
                    cohort_p50_ns=median(per.get(w,0) for w in cohort["ids"]),
                    cohort_raw_p50_ns=median(raw_cohort[key].get(w,0) for w in cohort["ids"]),
                    cohort_present=len(per),cohort_n=cohort["count"],cube_pct=pct("cube"),vector_pct=pct("vector"),
                    mbu_850e_pct=eff(byte_value,4000),mbu_850_pct=eff(byte_value,1400)))
    for row in rows:
        denominator=module_totals[row["module"]]["clean_ns"]
        row["share_module_pct"]=100*row["clean_ns"]/denominator if denominator else None
        row["share_window_pct"]=100*row["clean_ns"]/total["clean_ns"]
    rows.sort(key=lambda x:(-x["clean_ns"],x["module"],x["role"],x["sid"]))
    if (total["raw_calls"]!=windows[wid]["count"] or total["raw_ns"]!=windows[wid]["total_ns"]
        or total["clean_ns"]!=cohort["window_clean_ns"][cohort["ids"].index(wid)]):
        raise ValueError("Representative window totals disagree")
    mods=[dict(module=k,**v) for k,v in sorted(module_totals.items(),key=lambda it:-it[1]["clean_ns"])]
    return dict(window_id=wid,start_ns=windows[wid]["start_ns"],end_ns=windows[wid]["end_ns"],
                wall_ns=windows[wid]["end_ns"]-windows[wid]["start_ns"],
                marker=marker,cohort=cohort,**total,modules=mods,rows=rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiling_root",type=Path)
    parser.add_argument("report_data",type=Path,help="Contains dsv41-a5.js and dsv41-forward/{index,anomalies}.js")
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    ledger=args.report_data/"dsv41-forward"
    index=read_js(ledger/"index.js","window.DSV41_FORWARD_INDEX=")
    audit=read_js(ledger/"anomalies.js","window.DSV41_FORWARD_AUDIT=")
    audit={int(k):v for k,v in audit["bySig"].items()}
    points=unpack(args.report_data/"dsv41-a5.js")
    root=args.profiling_root.resolve()
    if os.name=="nt" and root.drive.endswith(":"): root=Path("//?/"+str(root))
    result=dict(schema=1,method={
        "selection":"排除 marker 前片段及没有后继 marker 的采集末窗；按主干、replay、草稿 Q-B 投影 K1280→N32768 的实际执行 M 分组（0 表示无该角色）。选窗口数最多的组，再取清洗后累计设备时间最接近组内中位数的真窗，等距优先较早窗口。",
        "cleaning":"只剔除现有审计中达到独立同签名测量支持阈值的调用。纯统计长尾和待复核值仍计时。百分比采用该窗全部保留 kernel 设备时长之和，可包含跨流重叠。",
        "grouping":"按角色、模块和完整签名分行。同流 HcPre/HcPost 间的唯一 attention/MoE 锚点辅助模块归属。mHC、Engram、KV 通信等用显式内核标识；无法定位的模块单列。",
        "stats":"P50 是中位数；P95 是最近秩。cohort_p50_ns 先算每窗的同角色/模块/签名清洗后时长，再对完整同组窗口取中位数；缺席记 0。",
        "types":"task_types 按 device/stream/task/start 精确对接 task_time.csv.kernel_type；core_types 来自 kernel_details.csv.Accelerator Core。",
        "scope":"同组匹配的是本 rank 三种角色的实际执行投影行数。真实上下文长度、mask、专家分配、连续批中已接受 token 与 cache 热度仍可能不同。",
    },roles=index["roles"],phases={})
    for stamp,phase in (("20261124084335464","prefill"),("20261124094600138","decode")):
        src,=(p for p in root.rglob("kernel_details.csv") if stamp in p.parent.parent.name)
        result["phases"][phase]=stage(phase,index["phases"][phase],ledger,points,audit,src)
    args.output.write_text("window.DSV41_NORMAL_FORWARD="+json.dumps(result,ensure_ascii=False,
                           separators=(",",":"),allow_nan=False)+";\n",encoding="utf-8",newline="\n")
    for phase,p in result["phases"].items():
        print(phase,p["window_id"],p["cohort"]["shape"],p["cohort"]["count"],p["raw_ns"],p["clean_ns"])
        for r in p["rows"][:4]:print(" ",r["module"],r["label"],r["sid"],r["clean_ns"],r["task_types"])


if __name__=="__main__":
    main()
