"""[Role] Extract device-side model-body spans and in-graph operator durations.
[Invariants] Keep one rank, window and role per observation. Confirm full layer
counts and resolve fused input row count against surrounding on-stream Hc ops.
[Timeouts & Locks] Input files are local and read-only. No shared writable DB.
[Side-Effect Policy] Write one aggregate JSON. Never modify profiling input.
"""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import median


MARKERS = {"_prepare_prefill_inputs_kernel": "prefill", "_expand_idx_mapping_kernel": "decode"}
ATTENTION = {"e64e6bdf": "SWA", "ce241a01": "SWA+compressed"}


def ns(value):
    return int(Decimal(value.strip()) * 1000)


def stats(values, unit):
    scale = 1000000 if unit == "ms" else 1000
    a = sorted(values)
    def value(v):
        return round(v / scale, 7)
    return {"n": len(a), f"p50_{unit}": value(median(a)), f"p95_{unit}": value(a[math.ceil(0.95 * len(a)) - 1]),
            f"min_{unit}": value(a[0]), f"max_{unit}": value(a[-1]),
            f"mean_{unit}": value(sum(a)/len(a)), f"total_{unit}": value(sum(a))}


def segment(rows, stream, start, end, phase, rank, role, pending_points):
    scope = [r for r in rows if r[0] == stream and start <= r[1] <= end]
    assert scope[0][3] == "HcPre" and scope[-1][3] == "HcPost"
    moe, qbs, att = [], [], []
    variants, pending = [], []
    m = None
    for _, ts, dur, op, inp, out, tag in scope:
        if op == "HcPre":
            assert not pending, (phase, role, op, pending)
            m = int(inp.split(",")[0])
        elif op == "HcPost":
            assert m is not None and int(out.split(",")[-3]) == m
            for occurrence in pending:
                name, variant, shape, t = occurrence
                pending_points[phase, rank, role, name, variant, m, shape].append(t)
            pending = []
            m = None
        elif op == "Q-B":
            assert m == int(inp.split(",")[0]) == int(out.split(",")[0])
            qbs.append(m)
            pending.append((op, "K1280 N32768", f"[{m},1280] × [32768,1280]", dur))
        elif op == "MQSMLA":
            assert m
            att.append(m)
            variants.append(tag)
            pending.append((op, ATTENTION[tag], f"M={m} Hq=64 D=512", dur))
        elif op == "MegaMoE":
            assert m and tag == role
            moe.append(m)
            if role == "main":
                variant = "E384 top6"
            else:
                variant = "E128 top3"
            pending.append((op, variant, f"M={m} H=5120 I=2304", dur))
    layers = 40 if role == "main" else 3
    assert len(moe) == len(qbs) == len(att) == layers and not pending, (phase,rank,role,len(moe),len(qbs),len(att),layers)
    assert moe == att == qbs, (phase, rank, role, moe, qbs, att)
    assert Counter(variants) == ({"ce241a01": 38, "e64e6bdf": 2} if role == "main" else {"e64e6bdf": 3})
    if phase == "prefill" and role == "main":
        assert qbs == [qbs[0]]*20 + [qbs[-1]]*20
    else:
        assert len(set(qbs)) == 1
    return {"M": qbs[0], "tail_M": qbs[-1], "layers": layers, "stream": stream,
            "hc_pre": sum(r[3] == "HcPre" for r in scope), "hc_post": sum(r[3] == "HcPost" for r in scope),
            "MegaMoE": len(moe), "Q-B": len(qbs), "MQSMLA": len(att), "body_ns": end + scope[-1][2] - start}


def process(src, points, forwards, selected_ids=None):
    cap = src.parent.parent
    metadata = json.loads((cap / "profiler_metadata.json").read_text(encoding="utf-8"))
    group = next(g for g in metadata["parallel_group_info"].values() if g["group_name"] == "ep")
    rank = group["group_rank"]
    profile_info = next(cap.glob("profiler_info_*.json"), None)
    info = json.loads(profile_info.read_text()) if profile_info else {}
    assert group["global_ranks"] == list(range(8)) and cap.name.startswith(f"dp{rank}_pp0_tp0_dcp0_ep{rank}_")
    directory = next((p.name for p in cap.parents if p.name.startswith(("1125-", "1128-"))), "all-ranks")
    device_file = next(cap.glob("PROF_*/device_*/info.json.*[0-9]"), None)
    device = json.loads(device_file.read_text(encoding="utf8"))["DeviceInfo"][0] if device_file else {}
    records, events = [], []
    if "20261124084335" in cap.name:
        phase = "prefill"
    elif "20261124094600" in cap.name:
        phase = "decode"
    elif cap.parent.name in ("p", "d"):
        phase = {"p": "prefill", "d": "decode"}[cap.parent.name]
    else:
        raise ValueError(f"Cannot identify worker phase of {cap}")
    phase_marker = next(k for k, v in MARKERS.items() if v == phase)
    def flush(next_start):
        if not events:
            return
        record = {"phase": phase, "rank": rank, "source": directory, "id": len(records)+1,
                  "marker_ns": marker, "req": req, "aux_prefill_prep": aux_prefill,
                  "interval_ms": (next_start-marker)/1e6 if next_start else None}
        selected_points = points if selected_ids is None or record["id"] in selected_ids else defaultdict(list)
        main_moes = [r for r in events if r[3] == "MegaMoE" and r[6] == "main"]
        if len(main_moes) > 40:
            assert phase == "prefill" and next_start is None and len(main_moes) == 80
            end = next(r[1] for r in events if r[0] == main_moes[39][0] and r[3] == "HcPost" and r[1] > main_moes[39][1])
            extra = [r for r in events if r[1] > end]
            record["excluded_unmarked_tail"] = {"E384": len(main_moes)-40, "Q-B_M":sorted({int(r[4].split(",")[0]) for r in extra if r[3]=="Q-B"})}
            events[:] = [r for r in events if r[1] <= end]
        previous_end = marker - 1
        for role in ("main", "draft"):
            occurrences = [r for r in events if r[3] == "MegaMoE" and r[6] == role]
            if not occurrences and role == "draft":
                continue
            if len(occurrences) < (40 if role == "main" else 3) and (next_start is None or not records):
                record.setdefault("incomplete", {})[role] = {"MegaMoE":len(occurrences)}
                break
            assert occurrences and len({r[0] for r in occurrences}) == 1
            stream = occurrences[0][0]
            begin = min(r[1] for r in events if r[3] == "HcPre" and r[0] == stream and previous_end < r[1] < occurrences[0][1])
            last = next((r for r in events if r[3] == "HcPost" and r[0] == stream and occurrences[-1][1] < r[1]), None)
            if last is None and next_start is None:
                record.setdefault("incomplete", {})[role] = {"MegaMoE":len(occurrences),"final_hc_post":False}
                break
            assert last is not None
            s = segment(events, stream, begin, last[1], phase, rank, role, selected_points)
            previous_end = last[1] + last[2]
            duration = s.pop("body_ns")
            forwards[phase, rank, role, s["layers"], s["M"], s["tail_M"]].append(duration)
            record[role] = {**s, "body_ms": duration/1e6, "offset_ms": (begin-marker)/1e6,
                            "post_end_ns": previous_end,
                            "moe_end_ns": [r[1]+r[2] for i,r in enumerate(occurrences,1) if i in (10,20,30,40)]}
        records.append(record)
        events.clear()
    marker = None
    aux_prefill = False
    with src.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            op = r["Type"]
            if op == phase_marker:
                new_start = ns(r["Start Time(us)"])
                flush(new_start)
                marker = new_start
                aux_prefill = False
                req = int(r["Input Shapes"].strip('"').split(";")[0])
                continue
            if marker is None:
                continue
            if op == "_prepare_prefill_inputs_kernel":
                aux_prefill = True
                continue
            inp, out = r["Input Shapes"].strip('"'), r["Output Shapes"].strip('"')
            tag = ""
            if op in ("HcPre", "HcPost"):
                pass
            elif op == "QuantBatchMatmulV3" and out.endswith(",32768") and inp.split(";")[0].endswith(",1280"):
                op = "Q-B"
            elif "mega_moe_implILj8ELj" in op:
                tag = "main" if "mega_moe_implILj8ELj384E" in op else "draft"
                assert tag == "main" or "mega_moe_implILj8ELj128E" in op
                op = "MegaMoE"
            elif "MqsmlaKernel___call" in op:
                tag = hashlib.sha1(op.encode()).hexdigest()[:8]
                op = "MQSMLA"
            else:
                continue
            events.append((int(r["Stream ID"]), ns(r["Start Time(us)"]), ns(r["Duration(us)"]), op, inp, out, tag))
    flush(None)
    with src.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return records, {"phase": phase, "rank": rank, "collection": directory, "csv": src.as_posix().split("/A5/")[-1].split("/all-ranks/")[-1],
                     "sha256": digest, "windows": len(records), "EP": group["global_ranks"],
                     "AIC": device.get("ai_core_num"), "AIV": device.get("aiv_num"), "MHz": device.get("aic_frequency"),
                     "torch_npu": info.get("torch_npu_version"), "cann": info.get("cann_version")}


def extract(root):
    points = defaultdict(list)
    forwards = defaultdict(list)
    sources, windows = [], []
    for src in sorted(root.glob("112*-*/**/kernel_details.csv")):
        ws, provenance = process(src, points, forwards)
        windows.extend(ws)
        sources.append(provenance)
    assert len(sources) == 4
    return {"sources": sources, "forward_points": [dict(phase=phase, rank=rank, role=role, layers=layers, M=m,
                tail_M=tail, **stats(values, "ms")) for (phase,rank,role,layers,m,tail),values in sorted(forwards.items())],
            "operator_points": [dict(phase=phase,rank=rank,role=role,op=op,variant=v,M=m,shape=shape,**stats(values,"us"))
                for (phase,rank,role,op,v,m,shape),values in sorted(points.items())], "windows": windows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = extract(args.source)
    args.output.write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":"))+"\n",encoding="utf-8",newline="\n")
