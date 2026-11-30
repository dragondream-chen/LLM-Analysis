"""[Role] Match synchronous EP8 forwards across device traces.
[Invariants] Use the final target-model HcPost and four intermediate model
checkpoints, require a one-to-one match and all eight ranks, use local spans.
[Timeouts & Locks] Read-only inputs. Trace parsing uses one forward at a time.
[Side-Effect Policy] Write one JSON with the measured cross-rank distribution.
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from extract_950dt import process, stats


def match_group(phase, by_rank):
    assert set(by_rank) == set(range(8)), (phase, by_rank.keys())
    used = {rank: set() for rank in range(8)}
    matches = []
    # The device clocks are calibrated to UTC. Adjacent forwards are tens
    # of ms apart. The four EP checkpoints below must agree to <=1 ms too.
    margin_ns = 1_000_000
    for ref in by_rank[0]:
        end = ref["main"]["post_end_ns"]
        local = []
        for rank, ws in sorted(by_rank.items()):
            cand = [w for w in ws if abs(w["main"]["post_end_ns"]-end) <= margin_ns]
            if len(cand) > 1:
                raise ValueError(f"Ambiguous match at {phase} {ref['id']} rank {rank}")
            if not cand:
                break
            local.append(cand[0])
        if len(local) < 8:
            continue
        for w in local:
            assert w["id"] not in used[w["rank"]]
            used[w["rank"]].add(w["id"])
        ends = [w["main"]["post_end_ns"] for w in local]
        checkpoints = list(zip(*(w["main"]["moe_end_ns"] for w in local)))
        assert len(checkpoints) == 4
        skew = [max(seq)-min(seq) for seq in checkpoints]
        if max(max(skew), max(ends)-min(ends)) > margin_ns:
            raise ValueError(f"Checkpoint skew at {phase} {ref['id']}: {skew}")
        m_hist = Counter((w["main"]["M"], w["main"]["tail_M"]) for w in local)
        slow = max(local, key=lambda w:w["main"]["body_ms"])
        matches.append({"phase": phase, "id": ref["id"], "sum_req": sum(w["req"] for w in local),
            "sum_M": sum(w["main"]["M"] for w in local), "sum_tail_M": sum(w["main"]["tail_M"] for w in local),
            "shape_distribution":[{"M": k[0], "tail_M": k[1], "ranks": n} for k,n in sorted(m_hist.items())],
            "body_max_rank_ms": slow["main"]["body_ms"], "slow_rank": slow["rank"],
            "post_end_skew_us": (max(ends)-min(ends))/1000, "moe_checkpoint_skews_us": [v/1000 for v in skew],
            "ranks":[{"rank":w["rank"], "id":w["id"], "req":w["req"], "M":w["main"]["M"],
                      "tail_M":w["main"]["tail_M"], "body_ms":w["main"]["body_ms"],
                      "aux_prefill_prep":w["aux_prefill_prep"]} for w in local]})
    missing = {rank: sorted({w["id"] for w in ws} - used[rank]) for rank,ws in by_rank.items()}
    return matches, missing


def aggregate(local_file, overlay):
    local = (json.loads(local_file.read_text(encoding="utf8")) if local_file is not None
             else {"sources": [], "windows": []})
    sources = list(local["sources"])
    data = defaultdict(lambda:defaultdict(list))
    for w in local["windows"]:
        data[w["phase"]][w["rank"]].append(w)
    for csv_file in sorted(overlay.rglob("kernel_details.csv")):
        rows, src = process(csv_file,defaultdict(list),defaultdict(list))
        rank, phase = src["rank"], src["phase"]
        if rank in data[phase]:
            other = next(s for s in sources if (s["phase"],s["rank"]) == (phase,rank))
            assert other["sha256"] == src["sha256"]
            continue
        data[phase][rank] = [w for w in rows if "main" in w]
        src["incomplete"] = [{"id":w["id"],**w["incomplete"]} for w in rows if "incomplete" in w]
        src["excluded_unmarked_tails"] = [{"id":w["id"],**w["excluded_unmarked_tail"]} for w in rows if "excluded_unmarked_tail" in w]
        sources.append(src)
    windows, points, coverage = [], [], []
    for phase in sorted(data):
        by_rank = data[phase]
        if len(by_rank) < 8:
            coverage.append({"phase":phase,"ranks":sorted(by_rank),"matched":0})
            continue
        group, missing = match_group(phase, by_rank)
        assert group, f"No cross-rank matches in {phase}"
        coverage.append({"phase":phase,"ranks":sorted(by_rank),"matched":len(group),"unmatched_local_ids":missing})
        windows.extend(group)
        x_field = "sum_req" if phase == "decode" else "sum_tail_M"
        buckets = defaultdict(list)
        for w in group:
            buckets[w[x_field]].append(w)
        for x, ws in sorted(buckets.items()):
            points.append({"phase":phase,"axis":x_field,"x":x,**stats([round(w["body_max_rank_ms"]*1e6) for w in ws],"ms"),
                "sum_M_range":[min(w["sum_M"] for w in ws),max(w["sum_M"] for w in ws)],
                "sum_req_range":[min(w["sum_req"] for w in ws),max(w["sum_req"] for w in ws)],
                "sum_tail_M_range":[min(w["sum_tail_M"] for w in ws),max(w["sum_tail_M"] for w in ws)]})
    return {"sources":sources,"coverage":coverage,"group_windows":windows,"group_points":points}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("local", help="Prior two-rank JSON for hash reconciliation, or '-' to read all ranks from the raw capture folder alone.")
    parser.add_argument("overlay", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = aggregate(None if args.local == "-" else Path(args.local), args.overlay)
    args.output.write_text(json.dumps(data, ensure_ascii=False, separators=(",",":"))+"\n",encoding="utf8",newline="\n")
