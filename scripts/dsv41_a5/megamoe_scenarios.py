"""[Role] Model DeepGEMM-Ascend MegaMoE work against one rank's measured kernel time.
[Invariants] One template specialization, group size, tensor width and elapsed time per point.
Balanced routing and unpadded inputs are explicit hypotheses. Raw PMU MBU is unavailable.
[Timeouts & Locks] Offline arithmetic without external services or locks.
[Side-Effect Policy] Writes only the requested derived JSON or prints one user-supplied case.
"""

import argparse
import json
from pathlib import Path
import re


COMMIT = "8491bbb4b8c02a094a2318965f50c70438a3e73c"
BASE = f"https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/{COMMIT}"
SOURCES = {
    "template": BASE + "/deep_gemm/include/deep_gemm/mega_moe.hpp#L1125-L1136",
    "fp4_to_fp8": BASE + "/deep_gemm/include/deep_gemm/mega_moe.hpp#L367-L377",
    "tensors": BASE + "/deep_gemm/include/deep_gemm/layout/mega_moe.hpp#L165-L173",
    "weight_types": BASE + "/tests/test_mega_moe.py#L22-L35",
    "shared_and_routed": BASE + "/tests/test_mega_moe.py#L60-L74",
    "upstream_work": BASE + "/tests/test_mega_moe.py#L215-L239",
}
PATTERN = re.compile(r"mega_moe_implI" + r"Lj(\d+)E" * 7 + r"E")


def estimate(*, tokens, routed_rows, active_experts, duration_us, ep, experts, shared, cap,
             topk, hidden, intermediate):
    if (tokens < 0 or tokens > cap or routed_rows < 0 or active_experts < 0 or
        active_experts > min(routed_rows, experts // ep) or duration_us <= 0):
        raise ValueError("Check tokens, per-rank routed rows, active experts, capacity and duration")
    flops = 6 * hidden * intermediate * (routed_rows + tokens * shared)
    # In/out activation counted once over the external fused boundary. Internal
    # SwiGLU intermediates, reduction buffers and network transfers are separate.
    weights = 3 * hidden * intermediate
    weight_bytes = weights * (active_experts * 0.5 + (shared if tokens else 0))
    weight_scales = weights * (active_experts + (shared if tokens else 0)) / 32
    input_bytes = tokens * hidden * (1 + 1/32)
    output_bytes = tokens * hidden * 2
    routing_bytes = tokens * topk * (8 + 4)
    cold = weight_bytes + weight_scales + input_bytes + output_bytes + routing_bytes
    # Also retain upstream's independent benchmark definition. It includes a
    # per-route activation allowance and omits scaling factors and metadata.
    upstream_bytes = weights * active_experts / 2 + routed_rows * (3*hidden + 2*intermediate)
    if shared and tokens:
        upstream_bytes += weights * shared + tokens * (3*hidden + 2*intermediate*shared)
    return {
        "flops": flops, "cold_bytes": cold, "weight_bytes": weight_bytes,
        "weight_scale_bytes": weight_scales, "input_bytes": input_bytes, "output_bytes": output_bytes,
        "routing_bytes": routing_bytes, "deepgemm_benchmark_bytes": upstream_bytes,
        "mfu_pct": flops / (duration_us * 865e6) * 100,
        "logical_mbu_850_pct": cold / (duration_us * 1.4e6) * 100,
        "logical_mbu_850e_pct": cold / (duration_us * 4e6) * 100,
    }


def template(op):
    match = PATTERN.search(op)
    if not match:
        raise ValueError("Expected the seven-unsigned-int MegaMoE template")
    return dict(zip(("ep","experts","shared","cap","topk","hidden","intermediate"),map(int,match.groups())))


def generate(profile, output):
    model = {
        "source": SOURCES,
        "assumptions": [
            "M 为同 stream 上 HcPre/HcPost 匹配的块长。情景假设 M 等于有效输入 token 数，各 EP rank 的 M 相同。",
            "采用参考页确定性 GMM_balancing。每个 EP rank 有 M 个有效 token，路由全部有效，每 rank 接收 R=M×K 次。R 在 E/EP 个本地 routed experts 间以 floor/ceil 均分，任意两个专家相差至多一行。活跃数 A=min(E/EP,R)。共享专家单独处理 M 行。",
            "GEMM FLOPs=6HI(R+SM)，routed W4 转 FP8 乘加，共享 W8。分母为对应单 rank 整个融合内核均值 × 865 TFLOP/s。",
            "条件冷 I/O 含一次读取 A 个 routed 专家 W4 和 S 个 shared 专家 W8、每32权重1B scale、M 行 FP8 输入及 scale、BF16 输出和 int64 路由索引/FP32 权重。排除融合内部中间态、网络、重读。850=1.4、850E=4.0 TB/s 均为参考情景。",
            "deepgemm_benchmark_bytes 单列官方基准的 routed/shared activation 粗计，省略 scales 与 metadata。这里的分母仅有 rank 2 时间；上游 EP 基准采用所有 rank 的最大时间。",
        ],
        "points": [],
    }
    for p in json.loads(profile.read_text(encoding="utf-8"))["points"]:
        if "mega_moe_impl" not in p["op"] or p["context_m"] is None:
            continue
        config = template(p["op"])
        m = p["context_m"]
        # In particular, a larger padded block than the JIT capacity cannot
        # represent actual num_tokens and must not receive an efficiency estimate.
        if m > config["cap"]:
            continue
        r = m * config["topk"]
        experts_local = config["experts"] // config["ep"]
        lo, n_hi = divmod(r, experts_local)
        a = min(experts_local, r)
        metrics = estimate(tokens=m,routed_rows=r,active_experts=a,duration_us=p["mean_us"],**config)
        model["points"].append(dict(phase=p["phase"],op=p["op"],m=m,calls=p["calls"],mean_us=p["mean_us"],
                                    recv_expected=r,active_expected=a,rows_floor=lo,
                                    experts_at_floor=experts_local-n_hi,experts_at_floor_plus_one=n_hi,
                                    shared_rows=m*config["shared"],**config,**metrics))
    model["points"].sort(key=lambda p: (p["phase"],p["experts"],p["m"]))
    output.write_text(json.dumps(model,ensure_ascii=False,separators=(",",":"))+"\n",encoding="utf-8",newline="\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_subparsers(dest="mode",required=True)
    batch=modes.add_parser("balanced",help="Generate scenario curves from aggregate_profile.py output")
    batch.add_argument("profile",type=Path)
    batch.add_argument("output",type=Path)
    observed=modes.add_parser("routes",help="Use one actual unpadded M, kernel duration and per-local-expert route counts")
    observed.add_argument("--symbol",required=True)
    observed.add_argument("--tokens",type=int,required=True)
    observed.add_argument("--duration-us",type=float,required=True)
    observed.add_argument("--recv-counts",type=int,nargs="+",required=True)
    args=parser.parse_args()
    if args.mode=="balanced":
        generate(args.profile,args.output)
    else:
        config=template(args.symbol)
        if len(args.recv_counts)!=config["experts"]//config["ep"] or any(c<0 for c in args.recv_counts):
            parser.error("Supply a nonnegative receive count for each expert local to this rank")
        result=estimate(tokens=args.tokens,routed_rows=sum(args.recv_counts),
                        active_experts=sum(c>0 for c in args.recv_counts),duration_us=args.duration_us,**config)
        print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
