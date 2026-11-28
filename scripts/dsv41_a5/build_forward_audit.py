"""[Role] Compare full kernel signatures with r195 isolated timing passes.
[Invariants] The point index is the public report's index. Tails retain all original
samples and time; only individually supported samples may enter a sensitivity view.
[Timeouts & Locks] Source traces read-only. Temporary SQLite holds full distributions.
[Side-Effect Policy] Writes one static browser asset to the specified path.
"""
import argparse
import bisect
import itertools
import json
import math
import os
from pathlib import Path
import sqlite3
import statistics
import tempfile

from aggregate_profile import FIELDS, reduce_capture


METHOD = (
    "按阶段、kernel 符号、输入输出 shape、dtype、格式、HF32 标记和已知的同流上下文 M 分组。"
    "以整组原始样本计算中位数和 MAD。长尾线为 max(4×P50, P50+6×1.4826×MAD, P50+20 μs)，"
    "严格超过才标记。3–7 次仅提示复查；不足 3 次不作统计判定。"
    "至少 8 次且独立复测的中位数与原组中位数相差不超过 2 倍时，还要求该次 >4×独立复测 P95 "
    "且 >独测 P95+20 μs，才能在敏感性视图中剔除。独测为 r195 同规格单设备热输入，"
    "采集级别、图执行、并发与缓存条件可能不同。任何标记都不证明硬件故障或等待的根因。"
)
MATCH_SCOPE = "同算子、kernel 名、输入输出形状、精度和 ND 布局；单卡 950DT_9582 r195 热输入。历史模型图的重叠、地址、温度和逐次路由不可复现。"
TAIL_REASON = "本次高于同签名长尾阈值；缺少能支持本次剔除的同签名独测证据。"
BENCH_REASON = "明显高于同签名历史主体和 r195 独立复测区间；仅敏感性视图可剔除，不归因为单一硬件或通信故障。"
REVIEW_REASON = "同签名样本数不足 8，绝对耗时明显偏高，保留并提示复查。"


def read_js_data(path):
    text = path.read_text(encoding="utf-8")
    data = json.loads(text[text.index("{"):text.rindex("}") + 1])
    text_fields = set(data["text_fields"])
    for row in data["rows"]:
        p = dict(zip(data["fields"], row, strict=True))
        for f in text_fields:
            if p[f] is not None:
                p[f] = data["strings"][p[f]]
        p["op"] = data["operators"][p["op"]]["raw"]
        yield p


def key(p):
    return (p["phase"], *(p[f] for f in FIELDS), p["context_m"])


def nearest_rank(sorted_values, percent):
    return sorted_values[math.ceil(len(sorted_values) * percent / 100) - 1]


def bench_stats(times, name, source, qualifier, shape):
    values = sorted(times)
    return dict(name=name, source=source, qualification=qualifier, samples=len(times),
                mean_us=statistics.mean(values), p50_us=statistics.median(values),
                p95_us=nearest_rank(values, 95), min_us=values[0], max_us=values[-1], shape=shape)


def bench_index(data_dir):
    refs = {}
    rms = json.loads((data_dir / "dsv41-a5-rmsnorm.json").read_text(encoding="utf-8"))
    for r in rms["points"]:
        key = ("RmsNorm", "RmsNorm", r["inputs"], r["outputs"], r["it"], r["ot"],
               "ND;ND", "ND;ND", "NO")
        refs[key] = bench_stats(r["device_us"], "RmsNorm", "data/dsv41-a5-rmsnorm.json",
            MATCH_SCOPE + " Level0 无 PMU计时按单流顺序配对；独立 Memory pass 复核 shape，epsilon=1e-6。", r["inputs"])
    gemm = json.loads((data_dir / "dsv41-a5-projections.json").read_text(encoding="utf-8"))
    for r in gemm["rows"]:
        m, k, n = r["m"], r["k"], r["n"]
        ins = f"{m},{k};{n},{k};{n},{k//64},2;{m},{k//64},2"
        key = (r["op"], "aclnnQuantMatmulV5_QuantBatchMatmulV3_QuantBatchMatmulV3", ins,
               f"{m},{n}", r["dtype"], r["output_dtype"], r["formats"], "ND", "NO")
        refs[key] = bench_stats(r["samples_us"], r["op"], "data/dsv41-a5-projections.json",
            MATCH_SCOPE + " 无 PMU 的设备 kernel 计时；MXFP8 两侧按 32 元素分组，BF16 输出。", ins)
    return refs


def audit(values, p, bench):
    # Work in integer ns, including the strict comparison used by the browser.
    median_ns = statistics.median(values)
    mad_ns = statistics.median(abs(x - median_ns) for x in values)
    threshold_ns = math.floor(max(4 * median_ns, median_ns + 6 * 1.4826 * mad_ns,
                                  median_ns + 20_000))
    first = bisect.bisect_right(values, threshold_ns) if len(values) >= 3 else len(values)
    flagged = values[first:]
    supported_ns = None
    if bench and len(values) >= 8 and bench["p50_us"] / 2 <= median_ns / 1000 <= bench["p50_us"] * 2:
        supported_ns = max(threshold_ns, math.floor(1000 * max(4 * bench["p95_us"], bench["p95_us"] + 20)))
    cut = len(values) if supported_ns is None else bisect.bisect_right(values, supported_ns)
    return dict(n=len(values), p50_us=median_ns/1000, mad_us=mad_ns/1000, p95_us=p["p95_us"],
                max_us=values[-1]/1000, threshold_us=threshold_ns/1000, threshold_ns=threshold_ns,
                supported_ns=supported_ns, flagged=len(flagged), flagged_us=sum(flagged)/1000,
                supported=len(values)-cut, supported_us=sum(values[cut:])/1000)


def generate(root, report_dir):
    points = list(read_js_data(report_dir / "dsv41-a5.js"))
    ids = {key(p): i for i, p in enumerate(points)}
    if len(ids) != len(points):
        raise ValueError("The public point index does not uniquely identify a full signature")
    refs = bench_index(report_dir)
    audits, benches = {}, {}
    root = root.resolve()
    if os.name == "nt" and root.drive.endswith(":"):
        root = Path("//?/" + str(root))
    for path in sorted(root.rglob("kernel_details.csv")):
        with tempfile.TemporaryDirectory() as tmp:
            conn = sqlite3.connect(Path(tmp) / "samples.db", timeout=5)
            try:
                _, capture_points = reduce_capture(path, conn)
                rows = conn.execute("select point, ns from samples order by point, ns")
                for local_i, group in itertools.groupby(rows, key=lambda row: row[0]):
                    p = capture_points[local_i]
                    public_id = ids[key(p)]
                    values = [ns for _, ns in group]
                    published = points[public_id]
                    if len(values) != published["calls"] or sum(values) != round(published["total_us"]*1000):
                        raise ValueError(f"Capture no longer matches the report for point {public_id}")
                    match = refs.get(tuple(p[f] for f in FIELDS))
                    if match:
                        benches[public_id] = [match]
                    audits[public_id] = audit(values, p, match)
            finally:
                conn.close()
    if len(audits) != len(points):
        raise ValueError("Partial input: the audit requires both source captures")
    return dict(schema=1, method=METHOD, bySig=audits, benches=benches)


BROWSER = """
window.classifyForwardTiming = (pointIndex, durationNs) => {
  const d = window.DSV41_FORWARD_AUDIT;
  const s = d.bySig[pointIndex];
  if (!s || s.n < 3 || durationNs <= s.threshold_ns) return null;
  if (s.n < 8) return {status:"review",reason:d.reasons.review,exclude:false};
  if (s.supported_ns != null && durationNs > s.supported_ns)
    return {status:"isolated_supported",reason:d.reasons.supported,exclude:true};
  return {status:"statistical_tail",reason:d.reasons.tail,exclude:false};
};
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiling_root", type=Path)
    parser.add_argument("report_data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = generate(args.profiling_root, args.report_data)
    result["reasons"] = dict(review=REVIEW_REASON, supported=BENCH_REASON, tail=TAIL_REASON)
    js = "window.DSV41_FORWARD_AUDIT=" + json.dumps(result, ensure_ascii=False, separators=(",", ":")) + ";\n"
    args.output.write_text(js + BROWSER, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
