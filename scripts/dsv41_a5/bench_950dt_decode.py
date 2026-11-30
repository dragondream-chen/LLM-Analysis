"""Measure Q-B (MXFP8) and the FP32 MoE router projection on one idle 950DT.

Place scripts/dsv41_a5/bench_dsv41_mxfp8.py alongside this file. Run from the
r195 image: python bench_950dt_decode.py OUTPUT --device 7. No weights needed.
"""
import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path

import torch
import torch_npu
from bench_dsv41_mxfp8 import invoke, packed_fp8, scale


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out', type=Path)
    cli.add_argument('--device', type=int, default=7)
    cli.add_argument('--hf32-gate', action='store_true', help='Allow HF32 and profile only the FP32-input MoE router projection.')
    cli.add_argument('--bf16-gate', action='store_true', help='Profile the native BF16-input router projection, accumulating to FP32.')
    args = cli.parse_args()
    args.out.mkdir(exist_ok=False)
    device = torch.device(f'npu:{args.device}')
    torch.npu.set_device(device)
    model = torch.npu.get_device_name(device)
    assert model == 'Ascend950DT_9582', model
    free, capacity = torch.npu.mem_get_info(device)
    assert free > 4*1024**3
    torch.manual_seed(20261130)
    torch.npu.matmul.allow_hf32 = args.hf32_gate
    cases = []
    warmup, samples = 6, 20
    specs = [('MoE router projection', 5120, 384)]
    if not (args.hf32_gate or args.bf16_gate):
        specs.insert(0, ('Q-B', 1280, 32768))
    for name, k, n in specs:
        if name == 'Q-B':
            wt = packed_fp8((n,k),device).t()
            ws = scale((n,k//64,2),device).transpose(0,1)
        else:
            gate_dtype = torch.bfloat16 if args.bf16_gate else torch.float32
            wt = torch.randn(n,k,device=device,dtype=gate_dtype).t()
        for m in (96,192,288,384,480):
            if name == 'Q-B':
                x = packed_fp8((m,k),device)
                xs = scale((m,k//64,2),device)
                call = lambda a=x,b=wt,c=ws,d=xs: invoke(a,b,c,d)
                op = 'QuantBatchMatmulV3'
            else:
                x = torch.randn(m,k,device=device,dtype=gate_dtype)
                if args.bf16_gate:
                    call = lambda a=x,b=wt: torch.mm(a,b,out_dtype=torch.float32)
                else:
                    call = lambda a=x,b=wt: torch.mm(a,b)
                op = 'MatMulV3'
            for _ in range(warmup):
                y = call()
            expected = torch.dot(x[0].cpu().float(),wt[:,0].cpu().float()).item()
            actual = y[0,0].item()
            assert abs(actual-expected) <= .015*max(1,abs(expected)), (name,m,actual,expected)
            cases.append((name,op,m,k,n,call))
    prof = torch_npu.profiler
    with prof.profile(activities=[prof.ProfilerActivity.CPU,prof.ProfilerActivity.NPU], record_shapes=True,
                      experimental_config=prof._ExperimentalConfig(profiler_level=prof.ProfilerLevel.Level1,
                      aic_metrics=prof.AiCMetrics.AiCoreNone),
                      on_trace_ready=prof.tensorboard_trace_handler(str(args.out/'duration'))):
        for _,_,_,_,_,call in cases:
            for _ in range(samples):
                call()
                torch.npu.synchronize(device)
    path, = (args.out/'duration').glob('*/ASCEND_PROFILER_OUTPUT/kernel_details.csv')
    with path.open(encoding='utf-8-sig') as f:
        rows = [r for r in csv.DictReader(f) if r['Type'] in {i[1] for i in cases}]
    assert len(rows) == samples*len(cases), (len(rows),samples*len(cases))
    result = []
    for i,(name,op,m,k,n,_) in enumerate(cases):
        group = rows[i*samples:(i+1)*samples]
        for row in group:
            assert row['Type']==op and row['Input Shapes'].strip('"').split(';')[:2]==[f'{m},{k}',f'{n},{k}'] and row['Output Shapes'].strip('"')==f'{m},{n}', row
        times = [float(row['Duration(us)']) for row in group]
        if args.bf16_gate:
            for row in group:
                assert row['Name']=='aclnnMm_MatMulV3Common_MatMulV3' and row['Input Data Types']=='DT_BF16;DT_BF16' and row['Output Data Types']=='FLOAT' and row['HF32 Eligible']=='NO', row
        result.append(dict(name=name,op=op,m=m,k=k,n=n,input_dtype=group[0]['Input Data Types'],output_dtype=group[0]['Output Data Types'],
                           kernel=group[0]['Name'],hf32_eligible=group[0]['HF32 Eligible'],input_formats=group[0]['Input Formats'],samples_us=times,p50_us=statistics.median(times),p95_us=statistics.quantiles(times,n=100,method='inclusive')[94],mean_us=statistics.mean(times)))
    with path.open('rb') as f:
        trace_sha=hashlib.file_digest(f,'sha256').hexdigest()
    data=dict(device=model,free_bytes_before=free,capacity_bytes=capacity,torch=str(torch.__version__),torch_npu=str(torch_npu.__version__),
              hf32=bool(torch.npu.matmul.allow_hf32),seed=20261130,warmup=warmup,repeats=samples,profiler='Level1 AiCoreNone, device kernel_details.csv Duration(us), single card, same tensors reused',kernel_details_sha256=trace_sha,rows=result)
    (args.out/'result.json').write_text(json.dumps(data,indent=2)+'\n')
    print(f'{len(cases)} shape/operator pairs, {samples} samples each, shape and numerical checks passed',flush=True)


if __name__=='__main__':
    with torch.inference_mode():
        main()
