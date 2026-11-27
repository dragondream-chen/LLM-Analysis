/* [Role] Render phase-specific V4.1 model paths and the attention/MoE fan-in.
 * [Invariants] Edges describe model dependencies. Operator links filter observed
 * kernel families without assigning a reused projection to an individual layer.
 * [Timeouts & Locks] Local DOM construction. [Side-Effect Policy] Own container only.
 */
window.renderDsvFlow = function renderDsvFlow(container, phase, selectBlock) {
  function el(tag, cls, text) {
    const item = document.createElement(tag);
    item.className = cls;
    if (text) item.textContent = text;
    return item;
  }

  function card(title, body, kernels = [], color = "") {
    const box = el("article", "dsv-node " + color);
    box.append(el("h4", "", title), el("p", "", body));
    if (kernels.length) {
      const links = el("div", "dsv-kernels");
      for (const [block, query, label] of kernels) {
        const b = el("button", "", label || query);
        b.type = "button";
        b.title = "查看本阶段 " + query + " 的采集记录";
        b.onclick = () => selectBlock(block, query);
        links.append(b);
      }
      box.append(links);
    }
    return box;
  }

  function chain(cards, className = "") {
    const row = el("div", "dsv-chain " + className);
    for (const c of cards) row.append(c);
    return row;
  }

  const target = phase === "prefill";
  const cycle = target ? [
    card("Prompt 分块", "准备位置、slot 与 block table，读取本轮 token。",
      [["other", "_prepare_prefill_inputs_kernel"]]),
    card("因果编码器 · L0–19", "处理本轮 prompt，来源层建立可供后续层读取的压缩 KV。",
      [["attention", "KvCompressEpilogV2"]]),
    card("因果解码器 · L20–39", "官方 950DT PD 示例在 Prefill 启用 SWA bounded replay。历史 trace 可见长、短块，缺少启动参数来判定具体回放配置。"),
    card("首 token 与 KV", "末端隐状态经归一化及词表投影产生 logits。PD 模式下 KV 供 Decode 端继续使用。",
      [["other", "MatMulV3"]])
  ] : [
    card("目标模型 · L0–39", "读取已有 KV，对当前输入与候选位置做前向验证。",
      [["other", "_expand_idx_mapping_kernel"]]),
    card("验证与提交", "比较目标分布与草稿，选出接受的前缀并更新序列状态。",
      [["other", "_probabilistic_rejection_kernel"], ["other", "_post_update_kernel"]]),
    card("DSpark 草稿分支", "目标模型的中间隐状态与新采样 token 驱动草稿层，构造下一轮候选。",
      [["other", "_prepare_dflash_inputs_kernel"], ["attention", "_build_dspark_swa_indices_kernel"]]),
    card("回到下一轮验证", "合并已采样 token 与草稿 token，进入下一次目标前向。",
      [["other", "_combine_sampled_and_draft_tokens_kernel"]])
  ];

  const paths = el("div", "dsv-fan");
  paths.append(
    card("Q · 当前行", "归一化 → Q 低秩投影 → 多头展开和 RoPE。主干每行产生 64 个 512 维查询。",
      [["projection", "QuantBatchMatmulV3"], ["projection", "InplacePartialRotaryMul"]]),
    card("窗口 KV · 滑动缓存", target
      ? "写入当前块的 KV 并构造窗口索引。MQSMLA 读取本层允许访问的窗口行。"
      : "写入增量 KV。MQSMLA 按当前查询的窗口索引读取历史缓存。",
      [["attention", "KvCompressEpilogV2"], ["attention", "_build_window_indices_kernel"]], "dsv-cache"),
    card("压缩 KV 与索引 · 按层", "来源层写压缩缓存。索引器根据查询及索引缓存选出候选，结果指向 MQSMLA 要读取的压缩行。",
      [["attention", "QuantLightningIndexer"], ["attention", "QuantSparseLightningIndexer"]], "dsv-cache")
  );

  const attention = el("div", "dsv-join");
  attention.append(paths, card("汇合 · MQSMLA", "Q 与窗口 KV 参与 QK、归一化及 PV。使用压缩 KV 的层同时接收候选索引与压缩缓存；纯滑窗层走窗口路径。",
    [["attention", "MqsmlaKernel"]], "dsv-result"));
  const parts = [
    el("h3", "dsv-title", target ? "Prefill 的执行路径" : "Decode 的投机周期"),
    chain(cycle),
    el("h3", "dsv-title", "主干层的输入、分支与汇合"),
    chain([
      card("Engram · 指定层", "token 历史 → 哈希查表 → 反量化与门控。查表特征在指定层注入隐状态。",
        [["engram", "_engram_host_uva_gather_dequant_kernel"], ["engram", "_engram_gate_kernel"]], "dsv-cache"),
      card("四路残差 → 注意力输入", "HcPre 从 [M,4,5120] 生成当前子层输入及混流系数。保留残差供注意力输出合并，归一化后的输入产生 Q 与 KV。",
        [["hc", "HcPre"], ["hc", "RmsNorm"]])
    ], "dsv-pair"),
    attention,
    chain([
      card("注意力输出 → 残差", "分组输出投影与降维后，经 HcPost 合并到四路残差。",
        [["projection", "TransposeQuantBatchMatMul"], ["projection", "QuantBatchMatmulV3"], ["hc", "HcPost"]]),
      card("MoE 输入 → 门控", "下一次 HcPre 和归一化产生专家输入；门控权重与 top-k 索引交给融合专家。",
        [["hc", "HcPre"], ["moe", "MoeGatingTopKHash"]]),
      card("专家汇合 → 下一层", "dispatch → 路由专家 gate/up、SwiGLU、down，与共享专家结果合并；HcPost 将结果写回残差。",
        [["moe", "MegaMoE"], ["hc", "HcPost"]], "dsv-result")
    ])
  ];
  container.classList.add("dsv-flow");
  container.replaceChildren(...parts);
};
