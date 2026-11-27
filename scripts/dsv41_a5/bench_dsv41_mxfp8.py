"""Profile the two MXFP8 projections from the DeepSeek-V4.1-Flash A5 traces.

Run on an idle Ascend950DT_9582: python3 bench_dsv41_mxfp8.py OUTPUT --device 7
OUTPUT must be a new directory. Two independent profiling passes are generated.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics

import torch
import torch_npu


SHAPES = [(m, k, n) for k, n in [(5120, 1280), (1280, 32768)]
          for m in (1, 16, 64, 128, 228, 252, 256, 384, 512, 1024, 2048, 8192)]
REPEATS = 12
WARMUP = 4


def packed_fp8(shape, device):
    # Positive, finite E4M3FN values. Layout matches the two ND operands.
    return torch.randint(0x30, 0x41, shape, dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)


def scale(shape, device):
    # E8M0 encoding 127 represents scale 1. Each group covers 32 lanes.
    return torch.full(shape, 127, dtype=torch.uint8, device=device)


def invoke(x, wt, weight_scale, token_scale):
    return torch_npu.npu_quant_matmul(
        x, wt, weight_scale, pertoken_scale=token_scale,
        scale_dtype=torch_npu.float8_e8m0fnu,
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        output_dtype=torch.bfloat16, group_sizes=[1, 1, 32],
    )


def warm(device):
    weights = {}
    cases = []
    for m, k, n in SHAPES:
        if (k, n) not in weights:
            w = packed_fp8((n, k), device)
            ws = scale((n, k // 64, 2), device).transpose(0, 1)
            weights[k, n] = (w.t(), ws)
        wt, ws = weights[k, n]
        x = packed_fp8((m, k), device)
        xs = scale((m, k // 64, 2), device)
        args = (x, wt, ws, xs)
        for _ in range(WARMUP):
            y = invoke(*args)
        expected = torch.dot(x[0].cpu().float(), wt[:, 0].cpu().float()).item()
        if abs(y[0, 0].item() - expected) > abs(expected) * .01:
            raise RuntimeError(f"Projection check failed for {m, k, n}")
        cases.append(args)
    return cases


def get_stats(csv_path, label, repeats):
    with csv_path.open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["Type"].lower() == "quantbatchmatmulv3"]
    if len(rows) != len(SHAPES) * repeats:
        raise ValueError(f"Expected {len(SHAPES) * repeats} projection kernels, found {len(rows)}")
    results = []
    for i, (m, k, n) in enumerate(SHAPES):
        group = rows[i * repeats:(i + 1) * repeats]
        expected = f"{m},{k};{n},{k};{n},{k//64},2;{m},{k//64},2"
        for r in group:
            actual = r["Input Shapes"].replace('"', '').replace(" ", "")
            if actual != expected or r["Output Shapes"].strip('" ') != f"{m},{n}":
                raise ValueError(f"Unexpected device layouts {actual} for expected {expected}")
        times = [float(r["Duration(us)"]) for r in group]
        counters = {}
        for field in group[0]:
            if any(key in field.lower() for key in ("main_mem", "hbm", "l2cache", "l2_cache")):
                try:
                    counters[field] = statistics.mean(float(r[field]) for r in group)
                except ValueError:
                    if any(r[field].strip() not in ("", "N/A", "NA") for r in group):
                        raise
        results.append(dict(m=m, k=k, n=n, mode=label, samples_us=times,
                            counters=counters, dtype=group[0]["Input Data Types"],
                            formats=group[0]["Input Formats"], output_dtype=group[0]["Output Data Types"]))
    return results


def run(out, device, label, cases):
    prof = torch_npu.profiler
    config = prof._ExperimentalConfig(
        profiler_level=prof.ProfilerLevel.Level1,
        aic_metrics=(prof.AiCMetrics.Memory if label == "memory" else prof.AiCMetrics.AiCoreNone),
        l2_cache=(label == "memory"),
    )
    path = out / label
    with prof.profile(activities=[prof.ProfilerActivity.CPU, prof.ProfilerActivity.NPU],
                      record_shapes=True, experimental_config=config,
                      on_trace_ready=prof.tensorboard_trace_handler(str(path))):
        for args in cases:
            for _ in range(REPEATS):
                invoke(*args)
                torch.npu.synchronize(device)
    csv_path, = path.glob("*/ASCEND_PROFILER_OUTPUT/kernel_details.csv")
    with csv_path.open("rb") as f:
        csv_hash = hashlib.file_digest(f, "sha256").hexdigest()
    return {"kernel_details_sha256": csv_hash, "rows": get_stats(csv_path, label, REPEATS)}


def summarize(result, image, device):
    """Keep counters from the separate memory pass out of timing-pass ratios."""
    rows = []
    for timing, memory in zip(result["duration"]["rows"], result["memory"]["rows"], strict=True):
        m, k, n = timing["m"], timing["k"], timing["n"]
        if (m, k, n) != (memory["m"], memory["k"], memory["n"]):
            raise ValueError("The two device traces contain different projection shapes")
        times = timing["samples_us"]
        mean_us = statistics.mean(times)
        flops = 2 * m * k * n
        read = (m + n) * (k + k // 32)
        write = 2 * m * n
        rows.append({
            "op": "QuantBatchMatmulV3", "m": m, "k": k, "n": n, "samples_us": times,
            "mean_us": mean_us, "p50_us": statistics.median(times),
            "cube_flops": flops, "cube_pct": 100 * flops / (865e6 * mean_us),
            "read_bytes": read, "write_bytes": write,
            "logical_mbu_pct": 100 * (read + write) / (4e6 * mean_us),
            "hardware_mbu_pct": None, "pmu_samples_us": memory["samples_us"],
            "pmu": memory["counters"], "dtype": timing["dtype"],
            "formats": timing["formats"], "output_dtype": timing["output_dtype"],
        })
    return {
        "hardware": torch.npu.get_device_name(device), "image": image, "rows": rows,
        "torch": result["torch"], "torch_npu": result["torch_npu"], "seed": result["seed"],
        "repeats": REPEATS, "warmup": WARMUP, "cube_peak_tflops": 865, "hbm_peak_tb_s": 4,
        "kernel_details_sha256": {mode: result[mode]["kernel_details_sha256"]
                                  for mode in ("duration", "memory")},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--image", default="unrecorded", help="Image tag actually used for this run")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(device)
    if torch.npu.mem_get_info(device)[0] < 4 * 1024 ** 3:
        raise RuntimeError("At least 4 GiB of free device memory is required")
    torch.manual_seed(20261127)
    with torch.inference_mode():
        if torch.npu.get_device_name(device) != "Ascend950DT_9582":
            raise ValueError("This sweep uses 950DT_9582 reference peaks")
        cases = warm(device)
        result = {"torch": str(torch.__version__), "torch_npu": str(torch_npu.__version__),
                  "warmup": WARMUP, "repeats": REPEATS, "seed": 20261127}
        for label in ("duration", "memory"):
            result[label] = run(args.output, device, label, cases)
            (args.output / "summary.json").write_text(
                json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"Finished {label}: {len(result[label]['rows'])} shapes", flush=True)
        (args.output / "quant_sweep.json").write_text(
            json.dumps(summarize(result, args.image, device), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
