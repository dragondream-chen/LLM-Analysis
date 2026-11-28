# DeepSeek-V4.1-Flash 在 Ascend A5 上的算子效率

[交互报告](../deepseek-v41-a5.html)可切换阶段、固定投影维度、查看 shape 曲线、完整 kernel 排名、MegaMoE 条件估值和 QSLI 单算子实验。页面支持直接打开本地 HTML。下载按钮导出当前版本的全部数据。

## 同一投影如何随 M 变化

以下均为 FP8 的 `QuantBatchMatmulV3`，K=1280、N=32768，权重和量化尺度口径相同。M 取本卡实际执行的张量行数。若运行时为图回放补齐了 token 槽，按 shape 导出的 FLOP 和激活字节是有效 token 工作量的上界。MBU 采用目标 950DT_9582 的 4.0 TB/s 基准，表示一次冷读逻辑输入、一次写出结果的有效字节率。

| 采集 | M | 调用次数 | 平均设备耗时 (μs) | Cube MFU | 逻辑 MBU |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prefill | 128 | 180 | 21.040 | 59.00% | 61.56% |
| Prefill | 256 | 280 | 31.581 | 78.61% | 47.79% |
| Prefill | 8192 | 460 | 820.189 | 96.86% | 18.01% |
| Decode | 168 | 320 | 25.906 | 62.89% | 52.58% |
| Decode | 252 | 400 | 31.783 | 76.89% | 47.27% |
| Decode | 384 | 3480 | 48.772 | 76.35% | 35.33% |

Prefill 的大块投影把同一组权重摊到更多行上。M 从 128 升到 8192，Cube MFU 增加约 38 个百分点，逻辑 MBU 下降约 44 个百分点。Decode 的 252 与 384 行已有相近的 Cube MFU，不能据此把相同趋势外推给未测 shape 或其他投影。

对 Decode 主干的 191 次 forward 逐步复核后，M=384 的 87 步实际调度了 372 行（13 步）或 378 行（74 步）。扣除图补齐后，该投影的 Cube MFU 从 76.35% 调整为 **74.98% 上界**，对应的逻辑 MBU 从 35.33% 调整为 35.09%。调度槽仍可含占位符。页面可展开全部 19 个 M。此项对账覆盖 7,640 次主干投影，并单独排除了 573 次草稿投影。

## 采集与覆盖

| 2026-11-24 采集窗口 | 调用数 | 原始 Type 数 | 累计设备耗时 | 有 Cube 或 Vector MFU 分项的时间占比 | 有逻辑 IO 的时间占比 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 08:43 · Prefill 为主 | 37,262 | 85 | 12.797513 s | 31.33% | 42.30% |
| 09:46 · Decode 为主 | 304,785 | 84 | 14.596883 s | 26.40% | 29.29% |

两份均为 device 2、rank 2，EP 组有 8 个 rank。Prefill 有 23 次输入准备并出现长块与尾块。Decode 有 191 次草稿映射和采样收集，还包含 31 次输入准备。按整份窗口归组，P 与 D 中都可能有辅助工作。数据中没有支持将两份 trace 还原成一轮纯阶段服务时延的边界。完整累计耗时包含跨流重叠。

历史采集写明 `Ascend950`、32 AIC、64 AIV、1.65 GHz、CANN 9.3.0、torch_npu 2.10.0.post7。两份历史采集的主机名已同现场机器匹配，并确认 Ascend950DT_9582、每台 8 卡、单卡 96 GiB。报告默认使用 **4.0 TB/s** 峰值，另提供参考页 850 的 1.4 TB/s 对照选项。QSLI 数据来自现场已有开发镜像的单算子采样。

3,946 个签名与上下文分组均保留调用数、累计时长、均值、P50、P95、最大值及输入输出证据。逐 Type 的计数和时长与原始 `op_statistic.csv` 对账。P50 是排序后中间值或中间两值的平均数，P95 使用 nearest rank。精确签名采用完整 Type、Name、输入输出 shape / dtype / format 与 HF32 标识。静态模板 cap、当前 M、请求数和有效 KV 长度分别记录或解释。

原始 `kernel_details.csv` 的 SHA-256 可用于定位同一份输入。

| 采集 | SHA-256 |
| --- | --- |
| Prefill | `168a09f6ae41e8f5a250c8777881950fed85722e4da0edfb774b6f08c2a579cd` |
| Decode | `169ba6ab8ce2cc43ebed20689537d059f5bce16bbb3059fb88e9a93fc3a76320` |

## 从组图读热点

- **Prefill** 主干 MegaMoE 占 33.43%，Engram 主机侧查表与反量化占 10.62%，RmsNorm 占 10.28%。Engram 跨越主机内存与设备，当前计数不足以拆出 HBM 字节。
- **Decode** 的 E384/top6 和 E128/top3 两条 MegaMoE 签名合占 49.99%。其中 E128/top3 在 M=210 的均值为 42.095 ms，P50 仅 0.208 ms，P95 为 520.639 ms。估值分母保留所有调用。现有数据无法定位这些长尾来自何处。
- **均衡专家情景** 假设 EP8 各卡有效输入同为 M，路由专家均分本卡收到的 M×K 行，具体整数负载最多相差一行。主干大块 M=8192 的条件 Cube MFU 为 53.12%，逻辑 MBU 为 3.02%。Decode 的 M=384 为 34.83% 和 37.41%。这两组分母是实测融合核耗时，分子需实际路由直方图才能校准。页面单列情景结果，上表覆盖率只统计具有逐签名直接推导分项的耗时。
- **稀疏注意力** 的工作量取决于有效查询与稀疏 KV 行的配对数。报告给出 MQSMLA 的 QK/PV 算式及两种压缩格式的字节模型。无法还原有效索引时，保留闭合 HC 区间内的局部 M 与设备耗时。QSLI 另有 10 组控制页表宽度和缓存条件的单算子测点。

## r195 单算子复测

在空闲的 950DT_9582 上，使用 `nightly-ci-main-a5-openeuler-cann9.3.0_20261113161300-20261127-r195` 单卡复测 MXFP8 投影。K5120→N1280 和 K1280→N32768 各取 12 个 M，范围从 1 到 8192。每个 shape 先预热 4 次，再采 12 次完整设备 kernel 耗时；独立的 Memory PMU pass 另采 12 次。权重、输入固定复用，每个 shape 的首个输出与 CPU FP32 点积按 1% 容差核对。

| K1280→N32768 | 单算子均值 | 单算子 Cube MFU | 单算子逻辑 MBU | 在图均值 | 在图 Cube MFU |
| --- | ---: | ---: | ---: | ---: | ---: |
| M=128 · Prefill 对照 | 17.660 μs | 70.29% | 73.35% | 21.040 μs | 59.00% |
| M=384 · Decode 对照 | 43.165 μs | 86.27% | 39.92% | 48.772 μs | 76.35% |
| M=8192 · Prefill 对照 | 810.438 μs | 98.03% | 18.23% | 820.189 μs | 96.86% |

同一投影 M=384 时，在图均值比单算子高约 13%；M=8192 时差异约 1.2%。这两次实验在软件、缓存状态、调度与跨算子竞争上均可能不同，单靠差值无法辨认原因。[单算子原始测点](../data/dsv41-a5-projections.json) · [复现脚本](../scripts/dsv41_a5/bench_dsv41_mxfp8.py)

**物理 HBM MBU** 使用另一次持续发射的 msprof 采集，按四个内存控制器的读写带宽求和。K1280→N32768 在 M=128、384、8192 时，窗口 MBU 分别为 **0.60%、1.32%、17.95%**，kernel 占窗口时长分别为 96.36%、96.42%、99.85%。输入和权重循环复用，冷读字节估值与控制器流量可相差很大。分析保留窗口内发射间隙，从两端各去除 40 ms，并按有效样本时长加权。412 个区间采用 401 个；剔除的 11 个同时出现八路原始计数接近 2³⁷ 且聚合速率超过峰值十倍。未筛的结果和异常样本随数据公开。[物理带宽数据](../data/dsv41-a5-hbm.json) · [激励脚本](../scripts/dsv41_a5/hbm_dsv41_mxfp8.py) · [窗口与计数器复算](../scripts/dsv41_a5/summarize_dsv41_hbm.py)

**RmsNorm** 在另一台空闲 950DT_9582 的同版 r195 上，复测 H=512 和 5120，分别取 6 个 M。H=5120、M=8192 时，单算子均值 51.35 μs，Vector 有用算术估值 12.10%，逻辑 MBU 81.70%。同形状 Prefill 的 989 次调用中，P50 为 51.94 μs，P95 为 57.82 μs，最大值为 31.81 ms，均值达 731.82 μs。典型调用接近独立复测，均值的差距主要体现在耗时分布的长尾。根因尚未定位。[RmsNorm 原始样本](../data/dsv41-a5-rmsnorm.json) · [复测脚本](../scripts/dsv41_a5/bench_rmsnorm.py)

## 逐 forward 算子耗时与利用率

两份采集分别记录了 Prefill 的 23 个窗口、37,262 次设备调用，以及 Decode 的 191 个窗口、304,785 次设备调用。Prefill 首个准备标记之前的 10 次调用单列为窗口 0。每次调用都保留原始 CSV 行序号、stream、相对开始时间、完整设备耗时、签名、模型角色和归属依据。3,946 个签名与原始报告逐一核对了次数和累计纳秒数。[逐次调用](../deepseek-v41-a5.html#forward-calls) · [同签名跨窗口比较](../deepseek-v41-a5.html#forward-compare)

Prefill 按输入准备标记分窗。通过 SQLite 将设备任务匹配到对应的 host launch 或框架 connection，再用同线程上的注意力、MoE 和 replay scope 核对模型角色。Decode 按映射展开标记分窗，以采样收集位置、同流图 ID 和成对的 HcPre / HcPost 锚点识别主干与草稿。层号表示该子段内的执行顺序。侧流上缺乏归属证据的任务保留在其开始时所在的窗口。Decode 有 8 次任务跨入下一窗口，均只计一次。最后一个窗口以采集末尾为止。

同一签名沿用原报告的逐次工作量、精度峰值与逻辑读写字节，把分母换成本次 kernel 的设备时长。汇总一个算子的多次调用时，Cube、Vector 和逻辑 MBU 各按有相应分子的调用计算，分子与设备时长均求和，另列耗时覆盖率。补齐行、权重冷读、实际路由等条件与原签名一致。缺少工作量的融合核保留实测耗时；历史 trace 缺少单次 HBM 控制器字节。一个 forward 可包含多个请求，多流 kernel 的时长也可能重叠。

**长尾判定。** 每个阶段按精确签名，在所有原始调用上计算中位数和 MAD。超过 `max(4 × P50, P50 + 6 × 1.4826 × MAD, P50 + 20 μs)` 的样本标为长尾。3–7 次样本只提示复查，至少 8 次才考虑剔除。还须同时满足同签名 r195 独测 P50 与历史 P50 相差在 2 倍以内，本次时长超过独测 P95 的 4 倍，且超过独测 P95 至少 20 μs。表中保留原始统计，剔除长尾的视图只扣除有复测支持的调用。

| 阶段 | 原始调用 | 长尾或小样本待查 | 有独测支持的可剔除调用 | 可剔除设备耗时 |
| --- | ---: | ---: | ---: | ---: |
| Prefill | 37,262 | 196 | 22 | 673.33 ms |
| Decode | 304,785 | 927 | 102 | 131.53 ms |

Prefill 窗口 1 的 `RmsNorm [8192,5120]` 有 43 次调用。原始均值 657.263 μs，剔除 1 次后其余 42 次均值 52.482 μs，同形独测均值 51.35 μs。Decode 窗口 66 的一个草稿 MegaMoE 签名有 3 次调用，其中一次耗时 520,638.597 μs；缺少可匹配的专家路由、通信和独测证据，这次耗时计入两种口径。本次异常核对复用已有 r195 单设备实测，共匹配 22 个历史签名。

窗口归属、原始调用留存和算子复测分别参考 MindIE 技能目录收录的两个分析工作流。[Ascend profiling analysis](https://github.com/pisceskkk/vllm-ascend-skills/blob/4e7417c3d88847a17ba6d61d6a9b748ad8e0bbc3/skills/ascend-profiling-analysis/SKILL.md) · [CANN 算子 profiling](https://gitcode.com/cann/cannbot-skills/blob/5891c39619a56716b6f73a335ed7709560bb2da8/ops/ops-profiling/SKILL.md)


## 正常 forward 的算子耗时表

“正常”采用典型工作负载的实测窗口。先要求窗口左右均有标记，再按主干、Prefill replay、草稿各自的 Q 投影（K=1280、N=32768）执行行数 M 分组。在每阶段窗口数最多的组中，选出清洗后累计 kernel 时长最接近组中位数的真实窗口。每个阶段保留了该窗的全部算子及未知归属项；不能匹配独测的长尾照常计入。相同投影行数下，实际 KV 长度、路由和缓存命中仍可能不同。[网页耗时表](../deepseek-v41-a5.html#normal-forward) · [Excel 工作簿](../data/dsv41-forward/normal-forward.xlsx)

| 阶段 | 代表窗 | 投影执行行数 M | 同工况窗 | 原始 → 保留调用 | 累计设备耗时（原始 → 清洗后） | 两个起始标记间隔 |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Prefill | 14 | 主干 8192，replay 256 | 14 | 1616 → 1615 | 564.611 → 533.079 ms | 439.745 ms |
| Decode | 86 | 主干 384，草稿 320 | 87 | 1569 → 1568 | 66.956 → 65.586 ms | 60.241 ms |

每行按模型角色、模块和精确签名分组。单次均值、P50 和 P95 使用该行在代表窗内的保留调用；单窗累计为这些调用的设备耗时之和。同工况 P50 对每个窗口分别求和，再跨窗取中位数，该签名在某窗缺席时计零。模块热点和全窗热点分别以对应模块或整窗的同口径累计耗时为分母。不同流可并行，累计耗时可以大于标记间隔。两者描述的都是该 rank 的批执行，单个在线请求的延迟需要服务侧时间戳。

主干 MegaMoE 在 Prefill 第 14 窗执行 20 次，累计 172.937 ms，占全窗保留设备时长的 32.44%；在 Decode 第 86 窗执行 40 次，累计 25.910 ms，占 39.51%。Prefill 的两次 Engram 主机侧读取与反量化共 60.879 ms；Decode 同类两次共 2.587 ms。投影行数、模块角色及是否包含 replay 或草稿均可在逐次明细中核对。


## 复算

在仓库根目录使用 Python 3.11 或更高版本。将 `<capture-root>` 替换为两份原始采集的共同上级目录，其中包含各自的 `ASCEND_PROFILER_OUTPUT`、profiler 元数据和设备信息。前四条命令的 JSON 为本地中间文件。

```text
python scripts/dsv41_a5/aggregate_profile.py "<capture-root>" aggregates.json
python scripts/dsv41_a5/derive_metrics.py aggregates.json metrics.json
python scripts/dsv41_a5/megamoe_scenarios.py balanced aggregates.json megamoe.json
python scripts/dsv41_a5/decode_projection_slots.py "<capture-root>" slots.json
python scripts/build_dsv41_a5.py metrics.json megamoe.json slots.json data/dsv41-a5.js
python scripts/dsv41_a5/build_forward_ledger.py "<capture-root>" data/dsv41-a5.js data/dsv41-forward
python scripts/dsv41_a5/build_forward_audit.py "<capture-root>" data data/dsv41-forward/anomalies.js
node scripts/dsv41_a5/build_forward_trends.cjs
node tests/dsv41-a5-forward.test.cjs
python scripts/dsv41_a5/build_normal_forward.py "<capture-root>" data data/dsv41-forward/normal.js
node tests/dsv41-a5-normal.test.cjs
```

有本地专家实际接收行数时，`megamoe_scenarios.py routes --help` 提供按实际直方图重算的参数。QSLI 原始采样时长、输入条件、源文件校验值在 [QSLI 数据](../data/dsv41-a5-qsli.json)。报告按组累计完整设备时间计算 MFU，同时单列延迟中位数。

## 方法来源

参考页实际提供的版本为 `7690ca0`。其会话索引将 S1、S2、S7 对应到算子、张量流和公式，S5、S6、S7 对应到分组采集和曲线。这里使用同一精度峰值、有用工作量和完整 kernel 时间。Cube 与 Vector 分列；对于参考页独立列出的硬件 MBU，历史 trace 的 34 项流水线指标均未提供 HBM 字节。[参考页与 prompt 索引](https://biuapha.github.io/LLM-Analysis/glm53_prefill_decode_operator_block_diagram.html?v=dede271#prompt-links) · [逐算子方法](https://github.com/Biuapha/LLM-Analysis/blob/7690ca00ea7d4a56de70be86e0dee97a29ca6069/data/glm53-replayssm-only-mfu-mbu-five-points-method.json)

官方 950DT 的 1P1D 示例两侧均为 DP8/TP1/EP8，配置 5 个 speculative tokens。Prefill 侧使用 eager 配置，Decode 侧使用 FULL_DECODE_ONLY。部署脚本与本次实测证据分别保留。[官方配置](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/DeepSeek-V4.1-Flash.html) · [模型层实现](https://github.com/vllm-project/vllm-ascend/blob/168d48c8bc4cdc09278a3da35e2c9147228801f2/vllm_ascend/models/deepseek_v41/model.py) · [缓存格式](https://github.com/vllm-project/vllm-ascend/blob/4d0843863d6d2c5fd4a82e83d4d49286fdfd1a8f/vllm_ascend/models/deepseek_v41/cache_config.py#L49) · [DeepGEMM 专家实现](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/8491bbb4b8c02a094a2318965f50c70438a3e73c/deep_gemm/include/deep_gemm/mega_moe.hpp)
