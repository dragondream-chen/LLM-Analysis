"""Render the r148 client-observed Decode latency curves from measured requests."""
import argparse
import gzip
import json
import math
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--preview", type=Path)
    args = parser.parse_args()
    summaries = json.loads((args.report / "107-service-results.json").read_bytes())
    with gzip.open(args.report / "107-requests.json.gz", "rt", encoding="utf8") as f:
        requests = json.load(f)
    rows = sorted((r for r in summaries if r["phase"] == "d"), key=lambda r: r["concurrency"])
    for r in rows:
        batch = requests[f"service-d-{r['concurrency']}"]
        assert len(batch) == r["requests"]
        assert all(x["completion_tokens"] == 64 and x["prompt_tokens"] == 1024 for x in batch)
        per_token = sorted((x["last_ms"]-x["ttft_ms"])/63 for x in batch)
        gaps = sorted(v for x in batch for v in x["itl_ms"])
        for values, p50, p95 in [(per_token, r["request_tpot_ms"], r["request_tpot_p95_ms"]),
                                 (gaps, r["itl_ms"]["p50"], r["itl_ms"]["p95"])]:
            assert math.isclose(median(values), p50)
            assert math.isclose(values[math.ceil(.95*len(values))-1], p95)
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = next(f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "SimSun") if f in fonts)
    plt.rcParams["svg.hashsalt"] = "dsv41-r148-itl"
    fig, axes = plt.subplots(2, 1, figsize=(8.0, 6.5), layout="constrained")
    fig.set_facecolor("white")
    batches = [r["concurrency"] for r in rows]
    panels = [
        ("每个请求平均生成一个 token 的耗时（TPOT）", "ms/token", "request_tpot_ms", "request_tpot_p95_ms"),
        ("客户端相邻流式输出包的时间间隔", "ms/包间隔", "p50", "p95"),
    ]
    for ax, (title, unit, p50, p95) in zip(axes, panels):
        points = rows if p50 == "request_tpot_ms" else [r["itl_ms"] for r in rows]
        for field, label, color, marker in [(p50, "P50", "#066f75", "o"), (p95, "P95", "#a84d19", "s")]:
            ys = [r[field] for r in points]
            ax.plot(batches, ys, color=color, marker=marker, label=label, linewidth=2)
            for x, y in zip(batches, ys):
                top = label == "P95"
                ax.annotate(f"{y:.2f}", (x, y), xytext=(0, 7 if top else -7), textcoords="offset points",
                            ha="center", va="bottom" if top else "top", color=color, fontsize=9)
        ax.set_title(title, loc="left", fontweight="bold", fontsize=13, pad=11)
        ax.set_xscale("log", base=2)
        ax.set_xticks(batches, labels=[str(x) for x in batches])
        ax.set_xlim(min(batches)/1.28, max(batches)*1.28)
        ax.set_ylim(0, max(r[p95] for r in points)*1.22)
        ax.set_ylabel(unit)
        ax.set_xlabel("客户端总并发请求数")
        ax.grid(axis="y", color="#dce6e7")
        ax.spines[["top","right"]].set_visible(False)
        ax.legend(loc="lower right", ncol=2, frameon=False)
    svg = args.report / "decode-itl-batch.svg"
    fig.savefig(svg, metadata={"Date":None, "Title":"DeepSeek-V4.1-Flash 950DT Decode ITL"})
    svg.write_bytes(("\n".join(line.rstrip() for line in svg.read_text(encoding="utf8").splitlines())+"\n").encode("utf8"))
    if args.preview:fig.savefig(args.preview, dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    main()
