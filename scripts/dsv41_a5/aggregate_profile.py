"""[Role] Stream Ascend kernel_details.csv from the two DeepSeek V4.1 A5 traces.
[Invariants] One device kernel occurrence per row. Full tensor signatures and
kernel symbols define points. Same-stream HcPre/HcPost can label a block's M.
[Timeouts & Locks] Read-only profiler database. Scratch SQLite holds samples on disk.
[Side-Effect Policy] Writes the requested aggregate JSON. Capture files stay read-only.
"""

import argparse
import csv
import hashlib
import json
import os
import sqlite3
import tempfile
from collections import Counter
from contextlib import closing
from decimal import Decimal
from pathlib import Path


FIELDS = {
    "op": "Type", "name": "Name", "ins": "Input Shapes", "outs": "Output Shapes",
    "it": "Input Data Types", "ot": "Output Data Types", "ifmt": "Input Formats",
    "ofmt": "Output Formats", "hf32": "HF32 Eligible",
}
MARKERS = {
    "_prepare_prefill_inputs_kernel", "_expand_idx_mapping_kernel",
    "_combine_sampled_and_draft_tokens_kernel", "_gather_draft_sampled_kernel",
    "HixlBatchGet", "_build_window_indices_kernel",
}
FUSED_SYMBOLS = ("mega_moe_impl", "MqsmlaKernel", "Quant_lightning_indexer",
                 "QuantSparseLightningIndexer", "IndexerPrologueQwKernel")


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def capture_meta(path):
    capture_dir = path.parent.parent
    info = json.loads(next(capture_dir.glob("profiler_info_*.json")).read_text())
    meta = json.loads((capture_dir / "profiler_metadata.json").read_text())
    device = json.loads(next(capture_dir.glob("PROF_*/device_*/info.json.*[0-9]")).read_text())["DeviceInfo"][0]
    db = next(path.parent.glob("ascend_pytorch_profiler_*.db"))
    # Python's Windows SQLite URI parser accepts the drive path without the extended prefix.
    uri = Path(str(db).removeprefix("\\\\?\\")).as_uri()
    with closing(sqlite3.connect(uri + "?mode=ro", uri=True, timeout=5)) as db_conn:
        device_id, chip = db_conn.execute("select * from NPU_INFO").fetchone()
        names = [r[0] for r in db_conn.execute(
            "select distinct value from STRING_IDS where id in (select distinct name from TASK_PMU_INFO) order by value"
        )]
    ep = next(group for group in meta["parallel_group_info"].values() if group["group_name"] == "ep")
    timestamp = capture_dir.name.split("_")[-3]
    return {
        "id": timestamp, "source": capture_dir.name, "sha256": checksum(path),
        "device": device_id, "rank": info["rank_id"], "chip": chip,
        "aic": device["ai_core_num"], "aiv": device["aiv_num"],
        "frequency_mhz": int(device["aic_frequency"]), "ep_ranks": ep["global_ranks"],
        "ep_rank": ep["group_rank"], "torch_npu": info["torch_npu_version"], "cann": info["cann_version"],
        "aic_metrics": info["config"]["experimental_config"]["_aic_metrics"],
        "pmu_names": names,
    }


def reduce_capture(path, scratch):
    meta = capture_meta(path)
    # Values are integer nanoseconds: the source stores microseconds to 3 decimals.
    scratch.execute("create table samples (point integer, ns integer)")
    scratch.execute("create table event_ids (stream,task,start,model,context, primary key(stream,task,start,model,context)) without rowid")
    points = {}
    by_op = Counter()
    counts = Counter()
    markers = Counter()
    marker_shapes = Counter()
    blocks = {}
    zero_count = 0
    last_by_stream = {}

    def store_point(signature, m, ns):
        key = (*signature, m)
        if key not in points:
            points[key] = len(points)
        scratch.execute("insert into samples values (?,?)", (points[key], ns))

    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            stream_id = row["Stream ID"]
            start = row["Start Time(us)"].strip()
            start_num = Decimal(start)
            if stream_id in last_by_stream and start_num < last_by_stream[stream_id]:
                raise ValueError(f"Out-of-order events on stream {stream_id}: inspect before bracketing")
            last_by_stream[stream_id] = start_num
            eid = (stream_id, row["Task ID"], start, row["Model ID"], row["Context ID"])
            scratch.execute("insert into event_ids values (?,?,?,?,?)", eid)
            sig = tuple(row[col].strip('"') for col in FIELDS.values())
            op, _, ins, outs, *_ = sig
            ns = int(Decimal(row["Duration(us)"]) * 1000)
            if ns < 0:
                raise ValueError("Negative device duration")
            zero_count += ns == 0
            counts[op] += 1
            by_op[op] += ns
            if op in MARKERS:
                markers[op] += 1
                marker_shapes[(op, ins, outs)] += 1
            if op in ("HcPre", "HcPost"):
                old_m, pending = blocks.pop(stream_id, (None, []))
                if op == "HcPost":
                    post_m = int(outs.split(";")[0].split(",")[-3])
                    context = old_m if old_m == post_m else None
                else:
                    context = None
                    blocks[stream_id] = (int(ins.split(",")[0]), [])
                for sig0, ns0 in pending:
                    store_point(sig0, context, ns0)
            if ins == "N/A" and stream_id in blocks and any(s in op for s in FUSED_SYMBOLS):
                blocks[stream_id][1].append((sig, ns))
            else:
                store_point(sig, None, ns)
    for _, pending in blocks.values():
        for sig, ns in pending:
            store_point(sig, None, ns)
    phase = {"20261124084335464": "prefill", "20261124094600138": "decode"}[meta["id"]]
    evidence = {
        "prefill": "出现 _prepare_prefill_inputs_kernel，随后执行长 token 块和短块。按采集窗口归组，包含尾部工作。",
        "decode": "重复出现 _expand_idx_mapping_kernel 及 _gather_draft_sampled_kernel，含投机验证、草稿和接收 KV 的工作。",
    }[phase]
    total_ns = sum(by_op.values())
    # CANN's independent op_statistic.csv splits some types by core. Recombine
    # those rows before reconciling with our kernel occurrence accounting.
    vendor_counts = Counter()
    vendor_ns = Counter()
    with (path.parent / "op_statistic.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            vendor_counts[row["OP Type"]] += int(row["Count"])
            vendor_ns[row["OP Type"]] += int(Decimal(row["Total Time(us)"])*1000)
    if vendor_counts != counts or vendor_ns != by_op:
        raise ValueError("Kernel totals differ from the CANN per-op statistics")
    meta.update(
        phase=phase, markers=dict(sorted(markers.items())), stage_evidence=evidence,
        marker_shapes=[dict(op=op, ins=i, outs=o, calls=n) for (op,i,o),n in sorted(marker_shapes.items())],
        calls=sum(counts.values()), total_us=total_ns/1000, zero_duration_calls=zero_count,
        hotspots=[dict(op=op, calls=counts[op], total_us=ns/1000, share_pct=round(ns*100/total_ns,6))
                  for op, ns in by_op.most_common()],
    )
    # Exact empirical median (mean of the middle pair) and nearest-rank p95.
    # SQLite performs the order statistics on disk without retaining the trace in RAM.
    scratch.execute("create index samples_point_ns on samples(point,ns)")
    query = """
        with ranked as (
          select point, ns, row_number() over w as r,
                 count(*) over (partition by point) as n
          from samples window w as (partition by point order by ns)
        )
        select point, count(*), sum(ns), max(ns),
               avg(case when r in ((n+1)/2,(n+2)/2) then ns end),
               max(case when r = (95*n + 99)/100 then ns end)
        from ranked group by point order by point
    """
    keys = list(points)
    result = []
    for index, count, ns, peak, median, p95 in scratch.execute(query):
        *sig, m = keys[index]
        result.append(dict(phase=phase, **dict(zip(FIELDS,sig)), context_m=m,
                           calls=count, total_us=ns/1000, mean_us=ns/(count*1000),
                           p50_us=median/1000, p95_us=p95/1000, peak_us=peak/1000))
    if sum(x["calls"] for x in result) != meta["calls"]:
        raise ValueError("Point counts differ from source rows")
    return meta, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiling_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.profiling_root.resolve()
    if os.name == "nt" and root.drive.endswith(":"):
        root = Path("//?/" + str(root))
    result = {"schema": 1, "captures": [], "points": []}
    for path in sorted(root.rglob("kernel_details.csv")):
        with tempfile.TemporaryDirectory() as temp_dir:
            scratch = sqlite3.connect(Path(temp_dir)/"samples.db", timeout=5)
            try:
                meta, points = reduce_capture(path, scratch)
            finally:
                scratch.close()
        result["captures"].append(meta)
        result["points"].extend(points)
    if sorted(c["phase"] for c in result["captures"]) != ["decode", "prefill"]:
        raise ValueError("Expected one prefill and one decode capture")
    args.output.write_text(json.dumps(result, ensure_ascii=False, separators=(",",":"))+"\n",
                           encoding="utf-8", newline="\n")
    for cap in result["captures"]:
        print(cap["phase"],cap["calls"],cap["total_us"],len(cap["hotspots"]))
    print("Shape groups", len(result["points"]))


if __name__ == "__main__":
    main()
