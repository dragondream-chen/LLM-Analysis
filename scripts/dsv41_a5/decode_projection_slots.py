"""[Role] Relate decode target-graph rows to scheduled logits slots in rank-2 traces.
[Invariants] Same forward, Expand/embedding/gather agree on S; window and target projection agree on M.
S is an upper bound on non-placeholder projection rows. Accepted tokens and masks were not recorded.
[Timeouts & Locks] Offline, streaming CSV scan.
[Side-Effect Policy] Writes a single aggregate JSON, never edits source traces.
"""
import argparse
from collections import Counter, defaultdict
import csv
import json
import os
from pathlib import Path


K, N = 1280, 32768
DECODE_ID = "20261124094600138"
VLLM = "https://github.com/vllm-project/vllm/blob/544f182d9f0c9bfe8bd7645525951d5e3692a542/vllm/v1/worker/gpu/"


def dims(value):
    return [tuple(map(int,v.split(","))) if v else () for v in value.strip('"').split(";")]


def cold(m):
    return (m+N)*K*(1+1/32) + 2*m*N


def read_window(rows):
    # The projection is repeated across layers. The gather marker separates target verification
    # from the proposal graph, whose identical K,N alone cannot identify the model branch.
    s = g = m = req = None
    in_draft = False
    prep = 0
    target = []
    draft = []
    for r in rows:
        op = r["Type"]
        if op == "_expand_idx_mapping_kernel":
            (req,), (n_plus_1,) = dims(r["Input Shapes"])
            (s,), (s2,) = dims(r["Output Shapes"])
            if n_plus_1 != req+1 or s != s2:
                raise ValueError("Unexpected expanded logits shape")
        elif op == "_prepare_prefill_inputs_kernel":
            prep += 1
        elif op == "_build_window_indices_kernel":
            (m,), = dims(r["Input Shapes"])
        elif op == "GatherV2" and not in_draft:
            (g, h), = dims(r["Output Shapes"])
            if h != 5120 or dims(r["Input Shapes"])[1] != (g,):
                raise ValueError("Unexpected input embedding lookup")
        elif op == "_gather_draft_sampled_kernel":
            if in_draft or dims(r["Input Shapes"]) != [(m,), (m,), (s,)] or dims(r["Output Shapes"]) != [(s,), (s,)]:
                raise ValueError("Ambiguous graph/sampler boundary")
            in_draft = True
        elif op == "QuantBatchMatmulV3":
            x,w,ws,xs = dims(r["Input Shapes"])
            if x[1] != K or w != (N,K) or ws != (N,K//64,2) or xs != (x[0],K//64,2) or dims(r["Output Shapes"]) != [(x[0],N)]:
                raise ValueError("Unexpected projection signature")
            if r["Input Data Types"] != "DT_FLOAT8_E4M3FN;DT_FLOAT8_E4M3FN;DT_FLOAT8_E8M0;DT_FLOAT8_E8M0" or r["Output Data Types"]!="DT_BF16":
                raise ValueError("Projection dtype changed")
            if in_draft:
                draft.append(x[0])
            else:
                if x[0] != m:
                    raise ValueError("Target execution M differs from window index M")
                target.append(float(r["Duration(us)"]))
    if s is None or g!=s or s>m or not in_draft or not target or not draft or prep>1:
        raise ValueError(f"Unmatched forward for M={m}, S={s}, embedding={g}")
    return m,s,req,prep,len(target),sum(target),len(draft)


def summarize(path):
    result = defaultdict(Counter)
    mixes = defaultdict(Counter)
    forward=[]
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            op=r["Type"]
            if op=="_expand_idx_mapping_kernel" and forward:
                yield_summary(read_window(forward),result,mixes)
                forward=[]
            if (op in {"_expand_idx_mapping_kernel","_build_window_indices_kernel","_gather_draft_sampled_kernel","_prepare_prefill_inputs_kernel"}
                or op=="GatherV2" and r["Input Shapes"].startswith('"129280,5120;')
                or op=="QuantBatchMatmulV3" and ";32768,1280;" in r["Input Shapes"]):
                forward.append(r)
    if forward:
        yield_summary(read_window(forward),result,mixes)
    out=[]
    for m,v in sorted(result.items()):
        n,t=v['target_calls'],v['total_us']
        s=v['scheduled_projection_rows']/n
        f=lambda rows: 2*rows*K*N*n/(t*865e6)*100
        b=lambda rows,bw: cold(rows)*n/(t*bw*1e6)*100
        out.append(dict(m=m, **v, scheduled_hist=dict(sorted(mixes[m].items())),
                        mean_us=t/n,scheduled_mean=s,structural_ratio=s/m,
                        graph_mfu_pct=f(m),slot_mfu_upper_pct=f(s),
                        graph_mbu_850_pct=b(m,1.4),slot_mbu_850_pct=b(s,1.4),
                        graph_mbu_850e_pct=b(m,4.0),slot_mbu_850e_pct=b(s,4.0)))
    return out


def yield_summary(win, result, mixes):
    m,s,req,prep,n,t,draft = win
    result[m].update(dict(forwards=1, target_calls=n, draft_calls_excluded=draft,
                          with_prefill_prepare=prep,scheduled_projection_rows=s*n,total_us=t,
                          execution_rows=m*n,request_instances=req))
    mixes[m][s]+=1


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiling_root",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    root=args.profiling_root.resolve()
    if os.name=="nt" and root.drive.endswith(":"):
        root=Path("//?/"+str(root))
    path,=(p for p in root.rglob("kernel_details.csv") if DECODE_ID in p.parts[-3])
    points=summarize(path)
    evidence={
        "capture":DECODE_ID,"dtype":"MXFP8 × MXFP8 → BF16","k":K,"n":N,
        "basis":"R2 主干投影（sampler gather 之前）；M 来自图投影和窗口输入，S 来自 expand 输出、词嵌入 lookup、sampler gather 的 logits 长度逐步一致。"
                "实际有效行 ≤ S ≤ M。缺少 mask、placeholder 和接受记录。slot_mfu_upper_pct 只排除了图 padding，slot_mbu 是按 S 替换激活/输出行的冷 I/O 情景，权重每调用仍读一次。",
        "sources":[VLLM+"input_batch.py#L692-L728", VLLM+"spec_decode/rejection_sampler.py#L78-L137"],
        "points":points,
    }
    args.output.write_text(json.dumps(evidence,ensure_ascii=False,separators=(",",":"))+"\n",encoding="utf-8",newline="\n")
    print(len(points),"graph shapes",sum(p["forwards"] for p in points),"forwards",
          sum(p["target_calls"] for p in points),"target projections",sum(p["draft_calls_excluded"] for p in points),"draft excluded")
    for p in points:
        print(p["m"],p["scheduled_hist"],round(p["structural_ratio"],4),round(p["graph_mfu_pct"],2),round(p["slot_mfu_upper_pct"],2))


if __name__=="__main__":
    main()
