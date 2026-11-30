#!/usr/bin/env bash

# Arguments passed by launch_online_dp.py, in order:
# $1: Comma-separated visible NPU IDs (one ID for DP8/TP1).
# $2: API port for this rank (7100-7107).
# $3: Global DP size of this role's group (8 for DP8).
# $4: Global DP rank in this role's group (0-7 for DP8).
# $5: IP address of this role's DP coordinator.
# $6: DP coordinator RPC port (12321).
# $7: Number of NPUs per DP rank, or TP size (1).

nic_name="<NETWORK_INTERFACE>"
local_ip="<LOCAL_IP>"
# Replace <YOUR_MODEL_PATH> with the actual path recorded in [Section 3.1](#31-model-weight).
MODEL_PATH="<YOUR_MODEL_PATH>"

export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_HOST_IP="$local_ip"
export HCCL_IF_IP="$local_ip"
export GLOO_SOCKET_IFNAME="$nic_name"
export TP_SOCKET_IFNAME="$nic_name"
export HCCL_SOCKET_IFNAME="$nic_name"
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export HCCL_BUFFSIZE=1600
export HCCL_CONNECT_TIMEOUT=1200
export HCCL_EXEC_TIMEOUT=2040
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export ASCEND_RT_VISIBLE_DEVICES="$1"
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'

exec vllm serve "$MODEL_PATH" \
    --host "$local_ip" \
    --port "$2" \
    --served-model-name dsv41 \
    --data-parallel-size "$3" \
    --data-parallel-size-local 1 \
    --data-parallel-rank "$4" \
    --data-parallel-address "$5" \
    --data-parallel-rpc-port "$6" \
    --tensor-parallel-size "$7" \
    --enable-expert-parallel \
    --max-model-len 1048576 \
    --max-num-batched-tokens 1024 \
    --max-num-seqs 64 \
    --gpu-memory-utilization 0.92 \
    --block-size 128 \
    --quantization deepseek_v4_fp8 \
    --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
    --tokenizer-mode deepseek_v41 \
    --tool-call-parser deepseek_v41 \
    --reasoning-parser deepseek_v41 \
    --enable-auto-tool-choice \
    --trust-remote-code \
    --enable-prefix-caching \
    --no-swa-bounded-replay \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --speculative-config '{"method":"dspark","num_speculative_tokens":5}' \
    --additional-config '{
        "multistream_overlap_shared_expert": true,
        "combine_quant_mode": 4,
        "scheduler_config": {
            "recompute_scheduler_enable": true
        }
    }' \
    --kv-transfer-config '{
        "kv_connector": "MooncakeHybridConnector",
        "kv_role": "kv_consumer",
        "kv_port": 27010,
        "kv_connector_extra_config": {
            "prefill": {
                "dp_size": 8,
                "tp_size": 1
            },
            "decode": {
                "dp_size": 8,
                "tp_size": 1
            }
        }
    }'
