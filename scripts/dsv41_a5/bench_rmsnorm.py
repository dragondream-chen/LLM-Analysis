"""[Role] Measure full-device RmsNorm task latencies and CANN Memory PMU.
[Invariants] BF16 [M,H] and BF16 [H] to BF16 [M,H] and FP32 [M,1], same warmed inputs per shape.
[Timeouts & Locks] Single selected NPU, no network, no concurrent workload orchestration.
[Side-Effect Policy] Writes a new profiler trace directory and a small de-identified result.
"""
import argparse
import csv
import json
from pathlib import Path
import statistics
import tempfile

import torch
import torch_npu


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--device",type=int,default=0)
    parser.add_argument("--image",required=True,help="Record the container image tag used for measurement")
    parser.add_argument("--pass-mode",choices=("memory","timing"),default="memory")
    args=parser.parse_args()
    torch.npu.set_device(args.device)
    free,total=torch.npu.mem_get_info(args.device)
    if free<1<<30:
        raise RuntimeError("Sweep requires 1 GiB free HBM")
    torch.manual_seed(1203)
    prof=torch_npu.profiler
    measured=12
    warmups=8
    shapes=[(m,h) for h in (512,5120) for m in (1,128,228,372,384,8192)]
    xw={shape:(torch.randn(shape,device="npu",dtype=torch.bfloat16),
               torch.ones(shape[-1],device="npu",dtype=torch.bfloat16)) for shape in shapes}
    for x,w in xw.values():
        for _ in range(warmups):
            torch_npu.npu_rms_norm(x,w,epsilon=1e-6)
    torch.npu.synchronize()
    trace_dir=Path(tempfile.mkdtemp(prefix="rmsnorm-a5-"))
    memory_pass=args.pass_mode=="memory"
    level=prof.ProfilerLevel.Level1 if memory_pass else prof.ProfilerLevel.Level0
    metric=prof.AiCMetrics.Memory if memory_pass else prof.AiCMetrics.AiCoreNone
    with prof.profile(activities=[prof.ProfilerActivity.CPU,prof.ProfilerActivity.NPU],
                      on_trace_ready=prof.tensorboard_trace_handler(str(trace_dir)),
                      experimental_config=prof._ExperimentalConfig(profiler_level=level,aic_metrics=metric)):
        for x,w in xw.values():
            for _ in range(measured):
                y,rstd=torch_npu.npu_rms_norm(x,w,epsilon=1e-6)
        torch.npu.synchronize()
    fpath,=trace_dir.rglob("kernel_details.csv")
    points={}
    task_index=0
    with fpath.open(encoding="utf-8-sig",newline="") as fh:
        reader=csv.DictReader(fh)
        for r in reader:
            if r["Type"]!="RmsNorm" and r["Name"]!="RmsNorm":
                continue
            # Level0 reports the task name and device time, with tensor fields N/A.
            # One launch stream, exact task count and fixed sequence identify each timed case.
            m,h=shapes[task_index//measured]
            task_index+=1
            if memory_pass and r["Input Shapes"].strip('"')!=f"{m},{h};{h}":
                raise ValueError("Measured shape order mismatch")
            key=(m,h)
            if key not in points:
                points[key]=dict(m=m,h=h,name=r["Name"],op="RmsNorm",inputs=r["Input Shapes"].strip('"'),
                                 outputs=r["Output Shapes"].strip('"'),it=r["Input Data Types"],
                                 ot=r["Output Data Types"],device_us=[],pmu={})
            p=points[key]
            p["device_us"].append(float(r["Duration(us)"]))
            for k,v in r.items():
                if ("main_mem" in k or k in ("aicore_time(us)","aiv_time(us)")) and v not in ("N/A",""):
                    p["pmu"].setdefault(k,[]).append(float(v))
    if set(points)!=set(shapes) or any(len(p["device_us"])!=measured for p in points.values()):
        raise ValueError("Profiler rows do not match complete measured sweep: "+str({k:len(v['device_us']) for k,v in points.items()}))
    for (m,h),p in points.items():
        p["mean_us"]=statistics.mean(p["device_us"])
        p["p50_us"]=statistics.median(p["device_us"])
        p["flops"]=m*(4*h+1)
        p["cold_bytes"]=4*m*h+2*h+4*m
        p["mfu_vector_fp32_pct"]=p["flops"]/(27e6*p["mean_us"])*100
        p["logical_mbu_850e_pct"]=p["cold_bytes"]/(4e6*p["mean_us"])*100
        p["logical_mbu_850_pct"]=p["cold_bytes"]/(1.4e6*p["mean_us"])*100
    result=dict(torch_npu=torch_npu.__version__,torch=str(torch.__version__),chip=torch.npu.get_device_name(args.device),
                image=args.image,metric_group="AiCMetrics.Memory" if memory_pass else "AiCMetrics.AiCoreNone",
                pass_mode=args.pass_mode,warmups=warmups,measured=measured,
                cache="Same input and gamma reused within each shape; allocator may reuse output buffers.",
                kernel_time_source="kernel_details.csv: Duration(us)", points=list(points.values()))
    args.output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("RESULT",args.output,len(points),"points")


if __name__=="__main__":
    main()
