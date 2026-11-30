"""[Role] Export pooled in-graph kernel percentiles for matched EP8 forwards.
[Invariants] Include only verified main-model windows on all eight ranks.
[Timeouts & Locks] Read-only source traces. One window retained at a time.
[Side-Effect Policy] Write one JSON containing per-shape statistics.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from extract_950dt import process, stats


def export(group_file, overlay):
    groups = json.loads(group_file.read_text(encoding="utf-8"))
    ids = defaultdict(set)
    for w in groups["group_windows"]:
        for rank in w["ranks"]:
            ids[w["phase"],rank["rank"]].add(rank["id"])
    points = defaultdict(list)
    pooled = defaultdict(list)
    ranks = defaultdict(set)
    for folder, phase in (("p","prefill"),("d","decode")):
        for csv_path in sorted((overlay / folder).glob("dp*/ASCEND_PROFILER_OUTPUT/kernel_details.csv")):
            rid = int(csv_path.parent.parent.name.split("_")[0][2:])
            process(csv_path, points, defaultdict(list), selected_ids=ids[phase,rid])
    for (phase,rank,role,op,variant,m,shape), samples in points.items():
        if role == "main":
            key = (phase,op,variant,m,shape)
            pooled[key].extend(samples)
            ranks[key].add(rank)
    result = []
    for (phase,op,variant,m,shape), samples in sorted(pooled.items()):
        result.append({"phase":phase,"op":op,"variant":variant,"M":m,"shape":shape,
                       "ranks":sorted(ranks[phase,op,variant,m,shape]),**stats(samples,"us")})
    for phase in ("prefill","decode"):
        n = sum(len(v) for (p,r),v in ids.items() if p == phase)
        for op in ("MegaMoE","MQSMLA","Q-B"):
            assert sum(p["n"] for p in result if p["phase"]==phase and p["op"]==op)==40*n
    return {"operator_points":result}


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("group",type=Path)
    p.add_argument("overlay",type=Path)
    p.add_argument("output",type=Path)
    args = p.parse_args()
    result=export(args.group,args.overlay)
    args.output.write_text(json.dumps(result,ensure_ascii=False,separators=(",",":"))+"\n",encoding="utf8",newline="\n")
