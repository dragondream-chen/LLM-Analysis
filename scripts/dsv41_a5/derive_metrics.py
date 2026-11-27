"""[Role] Derive per-call useful work for Ascend 950 operator trace groups.
[Invariants] Each numerator matches the group's complete summed device time.
[Timeouts & Locks] Offline, bounded by the number of grouped shape signatures.
[Side-Effect Policy] Read one aggregate and write one derived JSON document.
"""

import argparse
import json
from math import prod
from pathlib import Path


PEAK = {"Cube BF16": 432, "Cube FP8": 865, "Cube HF32": 216,
        "Vector FP32": 27, "Vector BF16": 54}  # TFLOP/s per rank
WIDTH = {"DT_BF16": 2, "FLOAT": 4, "FLOAT16": 2, "INT32": 4, "INT64": 8,
         "INT8": 1, "UINT8": 1, "BOOL": 1, "INT16": 2, "UINT16": 2,
         "DT_FLOAT8_E4M3FN": 1, "DT_FLOAT8_E8M0": 1, "DT_UNDEFINED": 0}
MATRIX = {"MatMulV3", "QuantBatchMatmulV3", "TransposeQuantBatchMatMul"}
ND = MATRIX | {"HcPre", "HcPost", "RmsNorm", "DynamicMxQuant",
               "InplacePartialRotaryMul", "Cast", "TensorMove", "Tile",
               "Range", "Add", "Sub", "Mul", "ConcatD", "ClipByValueV2"}


def shapes(s):
    return [tuple(map(int, t.split(","))) if t else () for t in s.split(";")]


def nbytes(ss, types):
    if len(ss) != len(types):
        raise ValueError("Tensor count does not match dtype count")
    return sum(prod(s) * WIDTH[t] for s, t in zip(ss, types))


def show_shape(s):
    return "×".join(map(str, s)) or "scalar"


def missing_reason(op):
    if "mega_moe" in op:
        return "融合专家与通信。缺 rank 实收路由、活跃专家和权重访问记录。"
    if "Mqsmla" in op or "ndexer" in op:
        return "实际 KV 长度、索引命中集合及分页读取量未导出。"
    if "engram" in op or "Hixl" in op:
        return "涉及 Host 或跨 rank 传输，缺分介质有效字节。"
    if op == "KvCompressEpilogV2":
        return "原地缓存更新。未导出有效 slot 数和布局，无法用整池容量代替读写量。"
    if op == "MoeGatingTopKHash":
        return "路由含条件散取及筛选，需 kernel 路径和实际有效读写范围。"
    return "保留实测时间，此算子未建立有效 FLOP 与访存模型。"


def derive(row, bw):
    op = row["op"]
    us = row["total_us"] / row["calls"]
    val = dict(row, mean_us=us, series=op, m=row.get("context_m"), cube_flops=None,
               vector_flops=None, read_bytes=None, write_bytes=None, cube_pct=None,
               vector_pct=None, mbu_pct=None, mbu_raw_pct=None, mbu_850_pct=None,
               mbu_850e_pct=None, gb_s=None, cube_basis=None, vector_basis=None,
               formula="", qualification=missing_reason(op))
    if "MqsmlaKernel" in op:
        val["formula"] = ("C = 4 × 64 × 512 × Σ(L_swa + L_cmp)，L 按有效 query 逐项求和。"
                          "KV 冷读 = 544 × U_swa + 320 × U_cmp，U 为本次调用的唯一物理行数。"
                          "完整访存还包括 Q/O、indices、页表及元数据。")
        val["qualification"] = ("profiling 记录了时间，未导出逐 query 的长度与索引。"
                                "M 为同一 stream 的外围 mHC 行数。")
        return val
    if op not in ND or "N/A" in (row["ins"], row["outs"]):
        return val

    a, b = shapes(row["ins"]), shapes(row["outs"])
    it, ot = row["it"].split(";"), row["ot"].split(";")
    if set(it + ot) - WIDTH.keys() or any(f not in {"ND", "NCL", "NCHW", "NHWC"}
            for f in (row["ifmt"] + ";" + row["ofmt"]).split(";")):
        return val
    x, y = a[0], b[0]
    rd, wr = nbytes(a, it), nbytes(b, ot)
    cube = vec = cp = vp = None
    note = "按每次调用逻辑输入冷读一次、输出写一次，包括权重及量化尺度。"
    m = x[0] if x else None
    detail = None
    if op in MATRIX:
        k, n = x[-1], y[-1]
        g = 1
        if op == "TransposeQuantBatchMatMul":
            if len(x) != 3 or a[1] != (x[1], k, n) or y != (m, x[1], n):
                return val
            g = x[1]
        elif len(x) != 2 or a[1] not in ((k, n), (n, k)) or y != (m, n):
            return val
        cube = 2 * m * g * k * n
        cp = {"DT_BF16": "Cube BF16", "DT_FLOAT8_E4M3FN": "Cube FP8"}.get(it[0])
        formula = "C = 2 × M × G × K × N；读 A、B 和各 scale，写 Y。"
        detail = f"G={g} K={k} N={n} · W[{show_shape(a[1])}]"
        if cp is None:
            note += "FP32 矩阵保留 FLOP，缺匹配的原生 Cube FP32 峰值。"
    elif op == "HcPre":
        m, streams, h = x
        n, k = a[1]
        if k != streams * h:
            return val
        cube, cp = 2 * m * k * n, "Cube HF32"
        vec, vp = m * (2 * k - 1 + h * (2 * streams - 1)), "Vector FP32"
        formula = ("C = 2 × M × (S·H) × (S²+2S)。V≥ = M × [2SH−1 + H(2S−1)]，"
                   "分别计平方和与 S 路加权合并，均使用整个 HcPre 的时间。")
        note += "Arch35 投影使用 HF32。V 为 FP32 已知分量下界，未计门控、Sinkhorn 和转换。"
        detail = f"S={streams} H={h} N={n}"
    elif op == "HcPost":
        batch, m, h = x
        streams = y[-2]
        vec, vp = prod(y) * (2 * streams + 1), "Vector FP32"
        formula = "V = B × M × S × H × (2S+1)。每个输出 S+1 次乘法、S 次加法。"
        detail = f"B={batch} S={streams} H={h}"
    elif op == "RmsNorm":
        h = x[-1]
        vec, vp = prod(x[:-1]) * (4 * h + 1), "Vector FP32"
        formula = "V~ = rows × (4H+1)，含平方、求和、乘 1/H、加 ε、两次逐元素乘。"
        note += "V 为按 FP32 中间算术的条件估计；rsqrt 和转换单列不计。"
    elif op == "DynamicMxQuant":
        vec, vp = prod(x), "Vector BF16"
        formula = "V~ = 元素数，每个输入计一次缩放乘法。"
        note += "V 为参考页 BF16 定标口径，排除比较、位运算、转换和组尺度生成。"
    elif op == "InplacePartialRotaryMul":
        r = a[1][-1]
        el = prod(x[:-1]) * r
        rd = el * WIDTH[it[0]] + nbytes(a[1:], it[1:])
        wr = el * WIDTH[ot[0]]
        vec, vp = 3 * el, "Vector FP32"
        formula = "V = 3 × 旋转元素数；每元素两乘一加/减。只读写被旋转通道；sin/cos 按广播前大小各读一次。"
        detail = f"X[M×{show_shape(x[1:])}] R={r}"
    else:
        # Minor memory operators can have flattened or broadcast arguments.
        # Only group single-tensor transforms by a token axis. Other shapes
        # are retained as individual signatures with no cross-shape curve.
        formula = "R = Σ输入元素数 × 各自宽度；W = Σ输出元素数 × 各自宽度。"
        if op in {"Add", "Sub", "Mul"} and all(t == ot[0] for t in it + ot):
            vp = {"FLOAT": "Vector FP32", "DT_BF16": "Vector BF16"}.get(ot[0])
            if vp:
                vec = prod(y)
                formula += " V = 输出元素数。"
        if op == "Range":
            m, detail = y[0], "输出元素数"
        elif op in {"Cast", "TensorMove", "Tile"} and x and y and x[0] == y[0]:
            detail = f"X[M×{show_shape(x[1:])}] Y[M×{show_shape(y[1:])}]"
        else:
            m, detail = None, f"X[{row['ins']}] Y[{row['outs']}]"
        if vp is None:
            note += "此项未为转换、整数运算或搬运折算浮点 MFU。"
    if detail is None:
        detail = f"X[M×{show_shape(x[1:])}]"
    detail += f" · {it[0]}→{ot[0]}"
    gb = (rd + wr) / us / 1000 if us > 0 else None
    def mbu(peak):
        return 100 * gb / (1000 * peak) if peak and gb is not None else None
    def useful(work, precision):
        return 100 * work / (us * PEAK[precision] * 1e6) if precision and us > 0 else None
    raw = mbu(bw)
    val.update(series=f"{op} · {detail}", m=m, cube_flops=cube, vector_flops=vec,
               read_bytes=rd, write_bytes=wr, cube_pct=useful(cube, cp),
               vector_pct=useful(vec, vp), cube_basis=cp, vector_basis=vp, gb_s=gb,
               mbu_raw_pct=raw, mbu_pct=raw if raw is not None and raw <= 100 else None,
               mbu_850_pct=mbu(1.4), mbu_850e_pct=mbu(4),
               formula=formula, qualification=note)
    return val


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aggregates", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--hbm-tb-s", type=float, choices=(1.4, 4.0),
                        help="Supply only for a confirmed SKU; otherwise retain both scenarios.")
    args = parser.parse_args()
    data = json.loads(args.aggregates.read_text(encoding="utf-8"))
    points = [derive(p, args.hbm_tb_s) for p in data["points"]]
    launches = {}
    for p in points:
        launches.setdefault(p["op"], set()).add(p["name"])
    for p in points:
        if len(launches[p["op"]]) > 1:
            p["series"] += " · " + p["name"]
    result = {"peaks_tflops": PEAK, "hbm_tb_s": args.hbm_tb_s, "captures": data["captures"],
              "points": points}
    args.output.write_text(json.dumps(result, separators=(",", ":"), ensure_ascii=False)
                           + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
