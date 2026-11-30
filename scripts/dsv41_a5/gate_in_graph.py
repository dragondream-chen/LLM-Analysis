"""[Role] Measure the target-model BF16 router matmul on the matched EP8 forwards.
[Invariants] Join by rank-local forward ID and measured M. Each forward contributes
exactly 40 routed-expert projections. Pool only the eight matched device traces.
[Timeouts & Locks] Read static profile exports one CSV row at a time.
[Side-Effect Policy] Write only the specified summary JSON.
"""
import argparse
import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path


MARKER = "_expand_idx_mapping_kernel"
GATE = "aclnnMm_MatMulV3Common_MatMulV3"


def extract(profile_root, group_file):
    group_data = json.loads(group_file.read_text(encoding="utf-8"))
    windows = [w for w in group_data["group_windows"] if w["phase"] == "decode"]
    matched = {(r["rank"], r["id"]): (r["M"], w["id"]) for w in windows for r in w["ranks"]}
    assert len(matched) == len(windows) * 8
    calls = Counter()
    times = defaultdict(list)
    global_windows = defaultdict(set)
    for source in sorted(profile_root.glob("dp*/ASCEND_PROFILER_OUTPUT/kernel_details.csv")):
        rank = int(source.parent.parent.name.split("_")[0][2:])
        current = 0
        with source.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                if r["Type"] == MARKER:
                    current += 1
                    continue
                if (rank, current) not in matched or r["Type"] != "MatMulV3":
                    continue
                m, global_id = matched[rank, current]
                if r["Input Shapes"].strip('"') != f"{m},5120;384,5120":
                    continue
                assert r["Output Shapes"].strip('"') == f"{m},384"
                assert (r["Name"], r["HF32 Eligible"], r["Accelerator Core"],
                        r["Input Data Types"], r["Output Data Types"]) == (
                    GATE, "NO", "MIX_AIC", "DT_BF16;DT_BF16", "FLOAT")
                calls[rank, current] += 1
                times[m].append(float(r["Duration(us)"]))
                global_windows[m].add(global_id)
    assert set(calls) == set(matched) and set(calls.values()) == {40}
    points = []
    for m, t in sorted(times.items()):
        t.sort()
        points.append({"M": m, "n": len(t), "rank_windows": len(t) // 40,
                       "group_windows": len(global_windows[m]), "p50_us": round(statistics.median(t), 7),
                       "p95_us": t[math.ceil(.95 * len(t)) - 1], "min_us": t[0], "max_us": t[-1]})
    return {"phase": "decode", "role": "main", "scope": "matched EP8 target forward, 40 layers",
            "matched_group_windows": len(windows), "kernel": GATE, "type": "MatMulV3", "hf32_eligible": "NO",
            "core": "MIX_AIC", "input_shapes": ["M,5120", "384,5120"], "output_shape": "M,384",
            "input_dtypes": ["DT_BF16", "DT_BF16"], "output_dtype": "FLOAT", "n": sum(calls.values()),
            "p95_method": "nearest rank", "points": points}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("profile_root", type=Path)
    parser.add_argument("group_file", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(extract(args.profile_root, args.group_file), indent=2) + "\n",
                           encoding="utf-8", newline="\n")
