"""Plot complete r148 rank-0 Decode iteration periods by rank-0 scheduled batch."""
import argparse
import csv
import json
from collections import defaultdict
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
    windows = json.loads((args.report / "decode-rounds.json").read_bytes())
    groups = defaultdict(list)
    for w in windows:
        assert len(w["rank_batch"]) == len(w["rank_start_ns"]) == len(w["rank_next_start_ns"]) == 8
        assert sum(w["rank_batch"]) == w["global_B"]
        duration = (w["rank_next_start_ns"][0] - w["rank_start_ns"][0]) / 1e6
        assert duration > 0
        groups[w["rank_batch"][0]].append(duration)
    batches = sorted(groups)
    with (args.report / "decode-itl-batch.csv").open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["rank0_batch","iterations","min_ms_per_iteration","p50_ms_per_iteration","max_ms_per_iteration"])
        for b in batches:
            out.writerow([b,len(groups[b]),min(groups[b]),median(groups[b]),max(groups[b])])
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = next(f for f in ("Microsoft YaHei","Noto Sans CJK SC","SimHei","SimSun") if f in fonts)
    plt.rcParams["svg.hashsalt"] = "dsv41-r148-rounds"
    fig, ax = plt.subplots(figsize=(8,3.9), layout="constrained")
    for i,b in enumerate(batches):
        ax.scatter([b]*len(groups[b]),groups[b],s=22,color="#7e9da5",alpha=.63,
                   label="单轮实测" if i==0 else None,zorder=2)
    ax.plot(batches,[median(groups[b]) for b in batches],color="#006d73",marker="o",
            markersize=4,linewidth=1.6,label="同 batch 的 P50",zorder=3)
    ax.set_title("Decode 单卡整轮迭代耗时",loc="left",fontweight="bold")
    ax.set_ylabel("ITL（ms/轮）")
    ax.set_xlabel("本轮 rank 0 实际请求数")
    ax.set_xticks(batches)
    ax.grid(axis="y",color="#dce6e7")
    ax.spines[["top","right"]].set_visible(False)
    ax.legend(loc="upper left",frameon=False)
    svg=args.report/"decode-itl-batch.svg"
    fig.savefig(svg,metadata={"Date":None,"Title":"Decode 单卡整轮迭代耗时随实际 batch 的变化"})
    svg.write_bytes(("\n".join(line.rstrip() for line in svg.read_text(encoding="utf8").splitlines())+"\n").encode("utf8"))
    if args.preview:fig.savefig(args.preview,dpi=145)
    plt.close(fig)

if __name__=="__main__":
    main()
