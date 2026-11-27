"""Align msprof's sampled HBM controller traffic with fixed projection windows.

python3 summarize_dsv41_hbm.py /tmp/hbm_scan hbm_windows.json
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sqlite3


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def kernels(paths):
    for path in paths:
        with path.open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if "QuantBatchMatmulV3" not in row["Op Name"]:
                    continue
                x, w, *_ = row["Input Shapes"].strip('" ').split(";")
                m, k = map(int, x.split(","))
                n, wk = map(int, w.split(","))
                if wk != k:
                    raise ValueError(f"Unexpected projection layout: {x}, {w}")
                start = float(row["Task Start Time(us)"])
                yield (m, k, n), start, start + float(row["Task Duration(us)"])


def summarize(root):
    db, = root.glob("PROF_*/device_*/sqlite/hbm.db")
    paths = sorted(root.glob("PROF_*/mindstudio_profiler_output/op_summary_*.csv"))
    if not paths:
        raise FileNotFoundError("Missing exported msprof kernel summary")
    spans = {}
    for shape, start, end in kernels(paths):
        a, b = spans.get(shape, (start, end))
        spans[shape] = min(a, start), max(b, end)

    # HBMbwData reports interval bandwidth in MiB/s; CANN hbm_model.SCALE
    # divides transaction bytes by 1024**2. The prior timestamp starts each
    # interval. Sum the four HBM controllers, preserving read/write direction.
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
        raw_counts = dict((t, (lo, hi)) for t, lo, hi in conn.execute("""
            SELECT timestamp / 1000.0, min(counts), max(counts) FROM HBMOriginalData
            GROUP BY timestamp"""))
        counters = list(conn.execute("""
            SELECT timestamp / 1000.0, count(*), count(DISTINCT hbmid),
                   sum(CASE WHEN event_type='read' THEN bandwidth ELSE 0 END),
                   sum(CASE WHEN event_type='write' THEN bandwidth ELSE 0 END)
            FROM HBMbwData GROUP BY timestamp ORDER BY timestamp"""))
    windows = {}
    output = {}
    for shape, (a, b) in spans.items():
        inside = [(p[0], q[0], q[3], q[4]) for p, q in zip(counters, counters[1:])
                  if p[0] >= a + 40000 and q[0] <= b - 40000 and q[1:3] == (8, 4)]
        if len(inside) < 5:
            raise ValueError(f"Insufficient HBM intervals for {shape}")
        all_us = sum(r[1] - r[0] for r in inside)
        mib_to_gb = 2**20 / 1e9
        # In the pilot, all eight controller/direction counts jumped together
        # to just below 2**37 and emitted a multi-petabyte/s device rate.
        # Keep ordinary excursions, including values slightly above 100%.
        def rollover_signature(r):
            low, high = raw_counts[r[1]]
            return (2**37 - 2**33 <= low <= high < 2**37
                    and (r[2] + r[3]) * mib_to_gb > 10 * 4000)
        intervals = [r for r in inside if not rollover_signature(r)]
        anomalies = [
            dict(dt_us=r[1]-r[0], min_counts=raw_counts[r[1]][0], max_counts=raw_counts[r[1]][1],
                 read_mib_s=r[2], write_mib_s=r[3]) for r in inside if rollover_signature(r)
        ]
        duration = sum(r[1] - r[0] for r in intervals)
        if not intervals:
            raise ValueError(f"No physically possible HBM sample in {shape}")
        def gb_s(column, samples, sample_us):
            return sum(r[column] * (r[1] - r[0]) for r in samples) / sample_us * mib_to_gb
        read, write = gb_s(2, intervals, duration), gb_s(3, intervals, duration)
        raw_mbu = (gb_s(2, inside, all_us) + gb_s(3, inside, all_us)) / 40
        adequate = (len(intervals) >= 5 and duration / all_us >= .75
                    and all((r[2] + r[3]) * mib_to_gb < 10 * 4000 for r in intervals))
        windows[shape] = [(r[0], r[1]) for r in intervals]
        output[shape] = dict(m=shape[0], k=shape[1], n=shape[2],
                             duration_us=duration, hbm_read_gb_s=read, hbm_write_gb_s=write,
                             hbm_window_mbu_pct=(read + write) / 40 if adequate else None,
                             quality_pass=adequate, anomalies=anomalies,
                             raw_window_mbu_pct=raw_mbu,
                             max_raw_gb_s=max((r[2] + r[3]) * mib_to_gb for r in inside),
                             hbm_intervals=len(intervals), rejected_intervals=len(inside)-len(intervals),
                             sampled_us=all_us, valid_time_pct=100*duration/all_us,
                             active_us=0, overlapping_kernels=0,
                             min_interval_us=min(r[1]-r[0] for r in inside),
                             max_interval_us=max(r[1]-r[0] for r in inside))
    # Clip only the accepted intervals. A single launch may straddle a sample boundary.
    for shape, start, end in kernels(paths):
        overlap = sum(max(0, min(end, last) - max(start, first)) for first, last in windows[shape])
        if overlap:
            output[shape]["active_us"] += overlap
            output[shape]["overlapping_kernels"] += 1
    for item in output.values():
        item["kernel_duty_pct"] = 100 * item["active_us"] / item["duration_us"]
    return dict(source="msprof --sys-hardware-mem=on --sys-hardware-mem-freq=100 --task-time=on",
                hbm_peak_tb_s=4, guard_us=40000, sqlite_sha256=digest(db),
                instrumentation="Each HBM interval uses four controllers, read+write, reported by CANN in MiB/s. Weighted with interval seconds, converted to decimal GB/s. Includes kernel-launch gaps. Device isolated; warm inputs. Independent of the 12-sample duration pass.",
                anomaly_rule="Exclude only simultaneous near-2^37 raw counts in all 8 controller/direction pairs (range [2^37-2^33,2^37)) AND an aggregated sample exceeding 10x hardware peak. Keep unfiltered weighted rates and affected counts.",
                quality="At least five accepted intervals and at least 75% accepted sampled duration; unresolved intervals >=10x peak invalidate the result.",
                op_summary_sha256=[digest(p) for p in paths], rows=list(output.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("msprof_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = summarize(args.msprof_root)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
