"""[Role] Package the two normalized A5 capture ledgers for the static report.
[Invariants] Keep every kernel signature, aggregate duration and source checksum.
[Timeouts & Locks] Local file reads and one generated asset. No network requests.
[Side-Effect Policy] Writes only the asset named by the caller.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path


REFERENCE = "https://github.com/Biuapha/LLM-Analysis/blob/7690ca00ea7d4a56de70be86e0dee97a29ca6069/"
ASCEND = "https://github.com/vllm-project/vllm-ascend/blob/168d48c8bc4cdc09278a3da35e2c9147228801f2/"
SOURCES = [
    ["复算步骤、证据边界与完整采集指纹", "docs/dsv41-a5-profiling.md"],
    ["参考页的算子框图、张量流与 prompt 来源索引", "https://biuapha.github.io/LLM-Analysis/glm53_prefill_decode_operator_block_diagram.html?v=dede271#prompt-links"],
    ["参考页逐算子 Cube、Vector 与逻辑 MBU 技术说明", REFERENCE+"data/glm53-replayssm-only-mfu-mbu-five-points-method.json"],
    ["参考页独立的 HBM 计数器 / 投影 MFU 测量表", REFERENCE+"assets/mtp5-three-path-utilization-b1-50.csv"],
    ["vLLM Ascend 官方 DeepSeek-V4.1-Flash A5 PD 部署", "https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/DeepSeek-V4.1-Flash.html"],
    ["DeepSeek-V4.1-Flash 模型实现", ASCEND+"vllm_ascend/models/deepseek_v41/model.py"],
    ["仓库中的 Flash 模型配置", "data/msmodeling/deepseek-v4.1-flash/config.json"],
]
FIELDS = ("phase","op","series","m","name","ins","it","ifmt","outs","ot","ofmt","hf32","context_m",
          "calls","total_us","mean_us","p50_us","p95_us","peak_us","cube_flops","vector_flops",
          "read_bytes","write_bytes","cube_pct","vector_pct","gb_s","cube_basis","vector_basis","formula","qualification")
TEXT_FIELDS = {"phase","op","series","name","ins","it","ifmt","outs","ot","ofmt","hf32",
               "cube_basis","vector_basis","formula","qualification"}


def operator_info(symbol):
    code = hashlib.sha256(symbol.encode()).hexdigest()[:8]
    label = symbol
    if "mega_moe_impl" in symbol:
        ep, experts, shared, cap, topk, hidden, inter = map(int, re.findall(r"Lj(\d+)E", symbol.split("EEEv")[0]+"E")[:7])
        label = f"MegaMoE · E{experts} / top{topk} / cap{cap}"
    elif symbol.startswith("_Z"):
        for pattern, title in (("MqsmlaKernel","MQSMLA"),("Quant_lightning_indexer","QuantLightningIndexer"),
                               ("QuantSparseLightningIndexer","QuantSparseLightningIndexer"),
                               ("IndexerPrologueQwKernel","IndexerPrologueQw"),("mqsmla_metadata","MQSMLA metadata"),
                               ("metadata_kernel","Metadata")):
            if pattern in symbol:
                label=f"{title} · {code[:5]}"
                break
    lower = symbol.lower()
    if "engram" in lower or symbol=="_hash_ids_kernel":
        block="engram"
    elif symbol in ("HcPre","HcPost","RmsNorm"):
        block="hc"
    elif any(term in lower for term in ("mqsmla","indexer","cache_slot","window_indices","kvcompress","dspark_swa")):
        block="attention"
    elif "mega_moe" in lower or "moegating" in lower:
        block="moe"
    elif "hixl" in lower or "hccl" in lower:
        block="comm"
    elif symbol in ("QuantBatchMatmulV3","TransposeQuantBatchMatMul","InplacePartialRotaryMul","RotaryPositionEmbedding"):
        block="projection"
    else:
        block="other"
    return code, {"label":label,"raw":symbol,"block":block}


def build(metrics, sweep, scenarios, slots, projections, norm, hbm):
    operators = dict(operator_info(p["op"]) for p in metrics["points"])
    ids = {entry["raw"]:key for key,entry in operators.items()}
    captures = []
    for capture in metrics["captures"]:
        c = {k:v for k,v in capture.items() if k != "source"}
        c["hotspots"] = [dict(h,op=ids[h["op"]]) for h in c["hotspots"]]
        captures.append(c)
    # Repeated profiler signatures and formula explanations dominate the payload.
    dictionary = {}
    rows = []
    for p in metrics["points"]:
        values=[]
        for field in FIELDS:
            val = p.get(field)
            if field == "op":
                val = ids[val]
            if field == "series" and val == p["op"]:
                val = operators[ids[p["op"]]]["label"]
            if field in TEXT_FIELDS and val is not None:
                val = dictionary.setdefault(val,len(dictionary))
            values.append(val)
        rows.append(values)
    return dict(version=1,captures=captures,operators=operators,peaks=metrics["peaks_tflops"],sources=SOURCES,
                qsli=sweep,megamoe=scenarios,decode_slots=slots,projection_bench=projections,norm_bench=norm,hbm_bench=hbm,
                fields=FIELDS,text_fields=sorted(TEXT_FIELDS),strings=list(dictionary),rows=rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("metrics","megamoe","slots","asset"):
        parser.add_argument(arg,type=Path)
    parser.add_argument("--measurements-dir",type=Path,default=Path(__file__).resolve().parents[1]/"data")
    args=parser.parse_args()
    def load(path):
        return json.loads(path.read_text(encoding="utf-8"))
    payload=build(load(args.metrics),load(args.measurements_dir/"dsv41-a5-qsli.json"),load(args.megamoe),
                  load(args.slots),load(args.measurements_dir/"dsv41-a5-projections.json"),
                  load(args.measurements_dir/"dsv41-a5-rmsnorm.json"),load(args.measurements_dir/"dsv41-a5-hbm.json"))
    args.asset.write_text("window.DSV41_A5="+json.dumps(payload,ensure_ascii=False,separators=(",",":"),allow_nan=False)+";\n",
                          encoding="utf-8",newline="\n")


if __name__ == "__main__":
    main()
