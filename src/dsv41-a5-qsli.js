/* QSLI single-kernel sweep. The input contains per-launch device durations. */
(() => {
  "use strict";

  const cubeFlopsPerSecond = 1730e12;
  const hbmBytesPerSecond = 4e12;
  const candidateBlocks = 2048;
  const tokensPerBlock = 8;
  const packedKeyBytes = 64 + 4;
  const detail = new Intl.NumberFormat("zh-CN", {maximumFractionDigits: 3});

  function node(tag, content, className) {
    const el = document.createElement(tag);
    if (content !== undefined) el.textContent = content;
    if (className) el.className = className;
    return el;
  }

  function summarize(row) {
    const times = [...row.samples_us].sort((a, b) => a - b);
    const n = times.length;
    const totalSeconds = times.reduce((sum, value) => sum + value, 0) * 1e-6;
    const meanUs = totalSeconds * 1e6 / n;
    const medianUs = (times[Math.floor((n - 1) / 2)] + times[Math.floor(n / 2)]) / 2;
    const slots = candidateBlocks * tokensPerBlock;
    const qkFlops = 2 * row.q_tokens * 32 * 128 * slots;
    const mfu = 100 * n * qkFlops / (cubeFlopsPerSecond * totalSeconds);

    // All Q heads have independent packed queries, scales and weights.
    // Keys share a single head. Sequential cases alias the same 128 pages
    // across all requests; adding a second physical copy would double count.
    const queryAndResultBytes = row.q_tokens * (32 * (64 + 4 + 4) + 2048 * 4 + 512 * 4);
    const sequential = row.page_order === "seq";
    const uniqueKeyBytes = sequential ? slots * packedKeyBytes : null;
    const payloadMbu = sequential
      ? 100 * n * (queryAndResultBytes + uniqueKeyBytes) / (hbmBytesPerSecond * totalSeconds)
      : null;
    return {...row, n, meanUs, medianUs, mfu, queryAndResultBytes, uniqueKeyBytes, payloadMbu};
  }

  function condition(row) {
    if (row.page_order === "seq") return "连续页 · 热缓存";
    return row.cache_state === "coldL2" ? "随机页 · 预刷缓存" : "随机页 · 热缓存";
  }

  function shape(row) {
    const phase = row.phase === "prefill" ? "Prefill 型" : "Decode 型";
    return phase + " B" + row.batch + " × " + row.q_tokens / row.batch;
  }

  function table(caption, headers, rows) {
    const t = node("table");
    t.append(node("caption", caption));
    const hr = t.createTHead().insertRow();
    for (const label of headers) {
      const th = node("th", label);
      th.scope = "col";
      hr.append(th);
    }
    const body = t.createTBody();
    for (const cells of rows) {
      const tr = body.insertRow();
      for (const value of cells) tr.insertCell().textContent = value;
    }
    const scroller = node("div", undefined, "scroll");
    scroller.append(t);
    return scroller;
  }

  window.renderQsli = (container, sweep) => {
    const rows = (Array.isArray(sweep) ? sweep : sweep.rows).map(summarize);
    rows.sort((a, b) => b.phase.localeCompare(a.phase)
      || condition(a).localeCompare(condition(b), "zh-CN")
      || a.block_table_width - b.block_table_width);

    const pairs = new Map();
    for (const r of rows) {
      const label = shape(r) + "，" + condition(r);
      if (!pairs.has(label)) pairs.set(label, new Map());
      pairs.get(label).set(r.block_table_width, r);
    }
    const paired = [];
    for (const [label, widths] of pairs) {
      const a = widths.get(2048), b = widths.get(8192);
      if (a && b) paired.push([label, a.meanUs.toFixed(2), b.meanUs.toFixed(2),
        (100 * (b.meanUs / a.meanUs - 1)).toFixed(1) + "%", a.mfu.toFixed(2) + "% → " + b.mfu.toFixed(2) + "%"]);
    }

    container.replaceChildren();
    container.append(node("p",
      "在 Ascend950DT_9582 上复核了已有开发镜像的 10 组 QuantSparseLightningIndexer 单算子采集。每组预热 3 次，再统计 10 次完整设备 kernel。每个 query 有 2048 个候选块，每块 8 个位置，选择 512 个索引。两种输入的上下文均为 32768。"));
    container.append(table("相同 shape、页映射及缓存条件下的页表宽度实验",
      ["输入与页映射", "宽 2048 · 均值 μs", "宽 8192 · 均值 μs", "耗时增幅", "QK 槽位 MFU"], paired));
    container.append(node("p", "连续页组覆盖 16384 个不同的有效位置。随机页组按有放回抽样生成候选块，同一 query 的位置可能重复或落在因果掩码内。随机组的槽位 MFU 表示按执行槽计算的上界，其唯一有效 QK 数尚缺实测。"));

    const measured = rows.map(r => [
      shape(r), condition(r), r.block_table_width, r.n,
      r.meanUs.toFixed(2), r.medianUs.toFixed(2), r.mfu.toFixed(2) + "%",
      r.payloadMbu === null ? "候选索引值未保存" : r.payloadMbu.toFixed(2) + "%"
    ]);
    const details = node("details");
    details.append(node("summary", "10 组测点、逻辑 MBU 与计数范围"));
    details.append(table("每次启动计同一份 QK 工作，利用率均以一组启动累计的完整 kernel 耗时作分母。",
      ["输入", "页映射", "页表宽", "样本", "均值 μs", "P50 μs", "QK 槽位 MFU", "主张量逻辑 MBU"], measured));
    details.append(node("p", "QK 槽位算量为 2 × T × 32 × 128 × 2048 × 8 FLOP。T 为 query 总行数，32 为 Q 头数，128 为解包后每头的维度。按 MXFP4 Cube 峰值 1730 TFLOP/s 归一化。完整耗时包含 gather、掩码和 Top-K，表中算量只计 QK 点积。"));
    details.append(node("p", "主张量逻辑 MBU 按有效输入与输出载荷除以完整 kernel 耗时和 4.0 TB/s。每行 Q 的打包值、scale、权重合计 32 × (64 + 4 + 4) B，候选索引占 2048 × 4 B，输出索引占 512 × 4 B。连续页组的请求共享前 256 个物理页的映射，每页 128 行。候选块覆盖前 16384 行，实际触达前 128 页。只计一次候选 K 的 16384 × (64 + 4) = 1114112 B。页表、长度控制、调度元数据及内部临时空间未纳入此主张量口径。"));
    const sequentialRows = rows.filter(r => r.page_order === "seq" && r.block_table_width === 2048);
    const payload = sequentialRows.map(r => shape(r) + " 合计 " + detail.format(r.queryAndResultBytes + r.uniqueKeyBytes) + " B");
    details.append(node("p", payload.join("，") + "。随机组的候选 K 唯一行数取决于实际索引。预刷缓存表示每次启动前覆写 512 MiB 缓冲区，热缓存表示重复同一组输入。采集只有 PipeUtilization 指标，未测量 HBM 字节或缓存命中率。"));
    container.append(details);
  };
})();
