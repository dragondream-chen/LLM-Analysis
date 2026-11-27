"""[Role] Join RmsNorm independent timing/Memory passes to historical phase means.
[Invariants] Match op, input shape, dtype and output shape; retain per-launch records for both passes.
[Timeouts & Locks] Offline analysis.
[Side-Effect Policy] Write only the JSON chosen by the caller.
"""
import argparse
import json
from pathlib import Path
import statistics


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("timing","memory","aggregate","output"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    load=lambda p:json.loads(p.read_text(encoding="utf-8"))
    timing,memory,agg=map(load,(args.timing,args.memory,args.aggregate))
    assert timing["image"]==memory["image"] and timing["chip"]==memory["chip"]
    assert timing["metric_group"]=="AiCMetrics.AiCoreNone" and memory["metric_group"]=="AiCMetrics.Memory"
    data={k:timing[k] for k in ("chip","image","torch_npu","torch","warmups","measured","cache")}
    data["pmu_scope"]="CANN AI Core/Vector main_mem 带宽字段，非 HBM 控制器流量。"
    data["pmu_source"]="https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/910/devaids/Profiling/atlasprofiling_16_0069.html"
    data["points"]=[]
    for t,p in zip(timing["points"],memory["points"],strict=True):
        assert (t["m"],t["h"],t["name"])==(p["m"],p["h"],p["name"])
        historical={}
        for phase in ("prefill","decode"):
            matches=[r for r in agg["points"] if r["phase"]==phase and r["op"]=="RmsNorm"
                     and (r["ins"],r["outs"],r["it"],r["ot"])==(p["inputs"],p["outputs"],p["it"],p["ot"])]
            if matches:
                n=sum(m["calls"] for m in matches)
                historical[phase]={"calls":n,"mean_us":sum(m["total_us"] for m in matches)/n}
        point={k:t[k] for k in ("m","h","name","mean_us","p50_us","device_us","flops","cold_bytes",
                                "mfu_vector_fp32_pct","logical_mbu_850e_pct","logical_mbu_850_pct")}
        point.update(inputs=p["inputs"],outputs=p["outputs"],it=p["it"],ot=p["ot"],
                     pmu_device_us=p["device_us"],pmu_mean_us=p["mean_us"],pmu=p["pmu"],history=historical)
        point["pmu_column_means"]={k:statistics.mean(v) for k,v in p["pmu"].items()}
        data["points"].append(point)
        print(t["m"],t["h"],round(t["mean_us"],3),round(t["mfu_vector_fp32_pct"],3),
              round(t["logical_mbu_850e_pct"],2),[(k,round(v["mean_us"],3)) for k,v in historical.items()])
    args.output.write_text(json.dumps(data,ensure_ascii=False,separators=(",",":"))+"\n",encoding="utf-8",newline="\n")


if __name__=="__main__":
    main()
