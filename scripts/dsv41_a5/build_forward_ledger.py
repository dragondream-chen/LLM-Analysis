"""[Role] Attach de-identified Ascend kernel occurrences to device windows and supported subsegments.
[Invariants] One row per kernel_details.csv occurrence, nanosecond duration, published signature ID.
Window membership is by device start time. Host containment is used only after launch correlation.
[Timeouts & Locks] Read-only profiler SQLite, five-second lock timeout. CSV streams one window at a time.
[Side-Effect Policy] Write public static chunks only to the caller's output directory.
"""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import closing
import csv
from dataclasses import dataclass
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import sqlite3


FIELDS=("op","name","ins","outs","it","ot","ifmt","ofmt","hf32")
CSV_FIELDS=("Type","Name","Input Shapes","Output Shapes","Input Data Types","Output Data Types",
            "Input Formats","Output Formats","HF32 Eligible")
FUSED=("mega_moe_impl","MqsmlaKernel","Quant_lightning_indexer","QuantSparseLightningIndexer","IndexerPrologueQwKernel")
MARKERS={"prefill":"_prepare_prefill_inputs_kernel","decode":"_expand_idx_mapping_kernel"}
ROLES=["仅按时间归档","主干","草稿","Prefill replay","输入准备","采样/验收"]
BASIS=["设备时间窗","PyTorch scope ← 同线程 CANN launch","PyTorch scope ← 框架 connection 组",
       "同一 stream 的 HcPre/HcPost 与注意力或 MoE 锚点","同 stream / 同 Model ID 图归属",
       "显式输入或采样 kernel","跨窗口或冲突的 host scope"]
PREP={*MARKERS.values(),"_prepare_pos_seq_lens_kernel","_combine_sampled_and_draft_tokens_kernel",
      "_gather_block_tables_kernel","_compute_slot_mappings_kernel","_pad_v2_replayed_slots_kernel",
      "_build_packed_cache_slot_mapping_kernel","_build_c2_ring_metadata_kernel","_zero_kv_blocks_kernel"}
SAMPLING={"_gather_draft_sampled_kernel","_flatten_sampled_kernel","_rejection_sample_kernel"}


def js_json(x):
    return json.dumps(x,ensure_ascii=False,separators=(",",":"),allow_nan=False)


def load_points(path):
    source=path.read_text(encoding="utf-8").strip()
    packed=json.loads(source.removeprefix("window.DSV41_A5=").removesuffix(";"))
    points={}
    expected=[]
    for index,row in enumerate(packed["rows"]):
        p={k:(packed["strings"][v] if v is not None and k in packed["text_fields"] else v)
           for k,v in zip(packed["fields"],row)}
        p["op"]=packed["operators"][p["op"]]["raw"]
        key=(p["phase"],*(p[k] for k in FIELDS),p["context_m"])
        if key in points:
            raise ValueError("Repeated full signature in report")
        points[key]=index
        expected.append((p["calls"],round(p["total_us"]*1000)))
    return points,expected,{c["phase"]:c["sha256"] for c in packed["captures"]}


def contained(scope_list,t0,t1):
    starts,spans=scope_list
    i=bisect_right(starts,t0)-1
    return spans[i] if i>=0 and t1<=spans[i][1] else None


def correlate_prefill(path):
    """Match device launches to their *originating* host thread before evaluating CPU scopes."""
    uri=Path(str(path).removeprefix("\\\\?\\")).as_uri()+"?mode=ro"
    with closing(sqlite3.connect(uri,uri=True,timeout=5)) as db:
        names=("vllm::dsv41_decoder_replay_forward","vllm::dsa_v41_forward","vllm::moe_forward",
               MARKERS["prefill"])
        spans=defaultdict(list)
        threads=set()
        for t0,t1,tid,name in db.execute("""
            select cast(p.startNs as integer),cast(p.endNs as integer),p.globalTid,s.value
            from PYTORCH_API p join STRING_IDS s on s.id=p.name
            where s.value in (?,?,?,?) order by p.startNs""",names):
            threads.add(tid)
            spans[name].append((t0,t1))
        if len(threads)!=1 or any(not spans[n] for n in names):
            raise ValueError("Prefill scope thread or names differ")
        tid=threads.pop()
        marker_starts=[s[0] for s in spans[names[-1]]]
        replay_starts=[s[0] for s in spans[names[0]]]
        if len(replay_starts)!=len(marker_starts):
            raise ValueError("Unpaired prefill/replay host regions")
        replay_index=(replay_starts,spans[names[0]])
        # dsa_v41_forward and moe_forward must form alternating pairs in the original calling thread.
        if len(spans[names[1]])!=len(spans[names[2]]):
            raise ValueError("Unpaired host attention/MoE scope")
        ordered=[]
        host_counts=Counter()
        for i,(dsa,moe) in enumerate(zip(spans[names[1]],spans[names[2]])):
            if dsa[1]>moe[0] or i>0 and spans[names[2]][i-1][1]>dsa[0]:
                raise ValueError("Host scope nesting differs from attention → MoE")
            wid=bisect_right(marker_starts,dsa[0])
            replay=spans[names[0]][wid-1]
            if contained(replay_index,dsa[0],moe[1]):
                role=3
            elif moe[1]<=replay[0]:
                role=1
            elif dsa[0]>=replay[1]:
                role=2  # Also verified on-device by the 128-expert, top-3 kernel in mark_blocks.
            else:
                raise ValueError("Host layer straddles replay")
            host_counts[wid,role]+=1
            layer=host_counts[wid,role]
            for s in (dsa,moe):
                ordered.append((*s,wid,role,layer))
        nests=([s[0] for s in ordered],ordered)
        def scope(t0,t1):
            s=contained(nests,t0,t1)
            if s: return s[2:]
            if contained(replay_index,t0,t1):
                return bisect_right(marker_starts,t0),3,0
            return None
        out={}
        conflicts=set()
        def add(key,s,basis):
            if s is None or key in conflicts: return
            if key in out and out[key][:3]!=s:
                conflicts.add(key)
                del out[key]
            else:
                out[key]=(*s,basis)
        # Some custom operators launch synchronously. Enqueued operators instead link back
        # through CONNECTION_IDS.id to the originating PYTORCH_API record on the caller thread.
        for start,stream,task,t0,t1 in db.execute("""
            select t.startNs,t.streamId,t.taskId,a.startNs,a.endNs from TASK t
            join CANN_API a on a.connectionId=t.connectionId join STRING_IDS s on s.id=a.name
            where t.connectionId>=0 and a.globalTid=? and s.value in ('launch','aclrtLaunchKernelWithHostArgs')""",(tid,)):
            add((start,stream,task),scope(t0,t1),1)
        for start,stream,task,t0,t1 in db.execute("""
            select t.startNs,t.streamId,t.taskId,cast(p.startNs as integer),cast(p.endNs as integer)
            from TASK t join CONNECTION_IDS c on c.connectionId=t.connectionId
            join PYTORCH_API p on p.connectionId=c.id where t.connectionId>=0 and p.globalTid=?""",(tid,)):
            add((start,stream,task),scope(t0,t1),2)
        return out,dict(marker_count=len(marker_starts),replay_scope_count=len(replay_starts),
                        dsa_scope_count=len(spans[names[1]]),moe_scope_count=len(spans[names[2]]),
                        conflicting_task_scopes=len(conflicts))


@dataclass
class Event:
    ordinal:int
    stream:int
    t:int
    dt:int
    sig:tuple
    graph:int
    host:tuple|None
    role:int=0
    layer:int=0
    context:int=0
    basis:int=0

    @property
    def op(self):
        return self.sig[0]


def read_events(path,host):
    prev=None
    with path.open(encoding="utf-8-sig",newline="") as f:
        for i,r in enumerate(csv.DictReader(f),1):
            t=int(Decimal(r["Start Time(us)"].strip())*1000)
            dt=int(Decimal(r["Duration(us)"])*1000)
            stream=int(r["Stream ID"])
            if prev is not None and t<prev:
                raise ValueError("Capture is not sorted by device start time")
            prev=t
            yield Event(i,stream,t,dt,tuple(r[k].strip('"') for k in CSV_FIELDS),int(r["Model ID"]),
                        host.get((t,stream,int(r["Task ID"]))))


def mark_blocks(events,wid,phase):
    # Pair only inside one stream and bracket with equal M. A second HcPre abandons
    # the unmatched block (observed in prefill write-KV before replay).
    lanes=defaultdict(list)
    for ev in events:
        lanes[ev.stream].append(ev)
    gather=[ev.t for ev in events if ev.op=="_gather_draft_sampled_kernel"]
    if phase=="decode" and wid and len(gather)!=1:
        raise ValueError("Missing decode sampler boundary")
    per_role=Counter()
    graphs={}
    graph_lanes=defaultdict(set)
    for stream,lane in lanes.items():
        start=None
        for i,ev in enumerate(lane):
            if ev.op=="HcPre":
                start=i
            if start is None or ev.op!="HcPost": continue
            begin=lane[start]
            block=lane[start:i+1]
            start=None
            m=int(begin.sig[2].split(",")[0])
            m_out=int(ev.sig[3].split(";")[0].split(",")[-3])
            anchors=[v for v in block if "MqsmlaKernel" in v.op or "mega_moe_impl" in v.op]
            if m!=m_out or len(anchors)!=1:
                raise ValueError(f"Invalid device bracket {phase}/{wid}/{begin.ordinal}")
            anchor=anchors[0]
            if phase=="prefill":
                if not anchor.host or anchor.host[0]!=wid or not anchor.host[2]:
                    raise ValueError(f"Uncorrelated prefill anchor {wid}/{anchor.ordinal}")
                _,role,layer,_=anchor.host
            else:
                role=1 if ev.t<gather[0] else 2
                if begin.t<gather[0]<=ev.t:
                    raise ValueError("Graph straddles sampler")
                layer=per_role[role]//2+1
                if begin.graph!=ev.graph or begin.graph==4294967295:
                    raise ValueError("Unconfirmed decode graph scope")
                if begin.graph in graphs and graphs[begin.graph]!=role:
                    raise ValueError("Graph ID shared by target and draft")
                graphs[begin.graph]=role
                graph_lanes[begin.graph].add(stream)
            if ("mega_moe_impl" in anchor.op) != (per_role[role]%2==1):
                raise ValueError("Layer bracket order differs from attention → MoE")
            if "mega_moe_impl" in anchor.op:
                expected="ILj8ELj128ELj1E" if role==2 else "ILj8ELj384ELj1E"
                if expected not in anchor.op: raise ValueError("MoE branch template mismatch")
            per_role[role]+=1
            for v in block:
                v.role,v.layer,v.basis=role,layer,3
                if v.sig[2]=="N/A" and any(x in v.op for x in FUSED):
                    v.context=m
    for v in events:
        if v.host:
            owner,role,layer,basis=v.host
            if owner!=wid:
                if v.role: raise ValueError("Scope crosses into a different device block")
                v.basis=6
            else:
                if v.role and (v.role!=role or layer and v.layer!=layer): raise ValueError("Host/device role mismatch")
                v.role,v.layer,v.basis=role,layer or v.layer,basis
        elif not v.role and v.graph in graphs and v.stream in graph_lanes[v.graph]:
            v.role,v.basis=graphs[v.graph],4
        elif not v.role and v.op in PREP|SAMPLING:
            v.role,v.basis=(4 if v.op in PREP else 5),5
    if wid and phase=="decode" and per_role!={1:80,2:6}:
        raise ValueError("Decode window lacks complete paired target/draft blocks")
    if wid and phase=="prefill" and (per_role[1]!=40 or per_role[3]!=40 or per_role[2] not in (0,6)):
        raise ValueError("Incomplete prefill paired blocks")
    return per_role


def summarize(events,origin,per_role):
    roles=[]
    for role in sorted({v.role for v in events}):
        vs=[v for v in events if v.role==role]
        roles.append(dict(role=role,count=len(vs),total_ns=sum(v.dt for v in vs),start_ns=min(v.t for v in vs)-origin,
                          end_ns=max(v.t+v.dt for v in vs)-origin,layer_pairs=per_role[role]//2))
    return roles


def capture(path,phase,signatures,out,checksums,actual):
    with path.open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    if digest!=checksums[phase]:raise ValueError("Source checksum differs from published report")
    if phase=="prefill":
        host,host_info=correlate_prefill(next(path.parent.glob("ascend_pytorch_profiler*.db")))
    else:
        host,host_info={},{"scope":"采集中没有 vllm:: 前向 host scope；用设备同流块、模型 ID 与 sampler 划分。"}
    windows=[]
    evidence_counts=Counter()
    origin=None
    wi=0
    events=[]
    def emit(boundary):
        if not events: return
        per_role=mark_blocks(events,wi,phase)
        payload=[]
        for v in events:
            sid=signatures[(phase,*v.sig,v.context or None)]
            actual[sid][0]+=1
            actual[sid][1]+=v.dt
            evidence_counts[v.basis]+=1
            payload.append([v.ordinal,v.stream,v.t-origin,v.dt,sid,v.role,v.layer,v.context,v.basis])
        filename=f"{phase}-{wi:03d}.js"
        (out/filename).write_text(f"window.dsv41ForwardChunk({js_json(phase)},{wi},{js_json(payload)});\n",
                                  encoding="utf-8",newline="\n")
        roles=summarize(events,origin,per_role)
        end=max(v.t+v.dt for v in events)
        windows.append(dict(id=wi,file=f"data/dsv41-forward/{filename}",start_ns=events[0].t-origin,
                            end_ns=(end if boundary is None else boundary)-origin,max_event_end_ns=end-origin,
                            marker_boundary=boundary is not None, crosses_next=sum(v.t+v.dt>boundary for v in events) if boundary else 0,
                            count=len(events),total_ns=sum(v.dt for v in events),roles=roles,
                            segments=[v for v in roles if v['role'] in (1,2,3)],first_ordinal=events[0].ordinal,
                            last_ordinal=events[-1].ordinal))
    for ev in read_events(path,host):
        if origin is None: origin=ev.t
        if ev.op==MARKERS[phase]:
            emit(ev.t)
            events=[]
            wi+=1
        events.append(ev)
    emit(None)
    return dict(windows=windows,marker=MARKERS[phase],sha256=digest,host_evidence=host_info,
                evidence_counts=dict(sorted(evidence_counts.items())),calls=sum(w["count"] for w in windows),
                total_ns=sum(w["total_ns"] for w in windows))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiling_root",type=Path)
    parser.add_argument("report_asset",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    root=args.profiling_root.resolve()
    if os.name=="nt" and root.drive.endswith(":"):root=Path("//?/"+str(root))
    signatures,expected,checksums=load_points(args.report_asset)
    actual=[[0,0] for _ in expected]
    phases={}
    args.output.mkdir(parents=True,exist_ok=True)
    for timestamp,phase in (("20261124084335464","prefill"),("20261124094600138","decode")):
        path,=(p for p in root.rglob("kernel_details.csv") if timestamp in p.parent.parent.name)
        phases[phase]=capture(path,phase,signatures,args.output,checksums,actual)
    if list(map(tuple,actual))!=expected:raise ValueError("Occurrence counts/times differ from original signature aggregates")
    index=dict(schema=1, roles=ROLES,evidence=BASIS,fields=["ordinal","stream","start_rel_ns","duration_ns","sig_id","role","layer","context_m","evidence_id"],
               phases=phases, signature_count=len(expected),
               qualification="归档窗按设备开工时刻划分，窗口0在首个 marker 之前；末窗以采集末尾截断。"
               "主干、草稿和 Prefill replay 子段独立归因。layer 是子段执行序号，同一序号包含注意力和 MoE，未标号的事件记 0。"
               "侧流、通信和边界外的工作保留原始时长；时间重叠不能证明父子关系。")
    (args.output/"index.js").write_text("window.DSV41_FORWARD_INDEX="+js_json(index)+";\n",encoding="utf-8",newline="\n")
    print({k:(len(v["windows"]),v["calls"],v["total_ns"],v["evidence_counts"]) for k,v in phases.items()})


if __name__=="__main__":
    main()
