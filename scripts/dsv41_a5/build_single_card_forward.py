"""Render r148 forward curves using a fixed EP rank for both load and elapsed time."""
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import median

from build_950dt_section import plot, table

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "reports/dsv41-950dt-r148"
RANK = 0


def load_groups(host):
    return json.loads((REPORT / f"{host}-forward-summary.json").read_bytes())["groups"]


def panel(phase, groups):
    buckets = defaultdict(list)
    for w in groups:
        key = (w["local_M"][RANK], w["tail_M"][RANK]) if phase=="p" else (w["rank_batch"][RANK],)
        buckets[key].append(w["rank_ms"][RANK])
    series = defaultdict(list)
    rows = []
    for key, values in sorted(buckets.items()):
        series[f"后 20 层 {key[1]} 行" if phase=="p" else "主干 P50"].append((key[0],median(values),len(values)))
        rows.append([*key,len(values),f"{median(values):.3f}"])
    title = ("Prefill · 单卡 token 行数" if phase=="p" else "Decode · 单卡实际 batch") + " 与 40 层 forward 耗时"
    axis = "前 20 层每层执行的本卡 token 行数" if phase=="p" else "本轮本卡实际请求数"
    headers = (["前 20 层行数","后 20 层行数"] if phase=="p" else ["单卡实际 batch"]) + ["窗口数","40 层 P50（ms）"]
    return ('<figure><figcaption>'+title+'</figcaption>'+plot(list(series.items()),axis=axis,unit="ms",title=title)
            +'</figure>'+table(headers,rows))


def main():
    file = REPORT / "index.html"
    page = file.read_text(encoding="utf8")
    phases = [(phase,load_groups(host)) for phase,host in [("p",107),("d",112)]]
    with (REPORT/"single-card-forward.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(["phase","rank","rank_window","actual_requests","first_layer_token_rows","last_layer_token_rows","backbone_ms"])
        for phase,groups in phases:
            for w in groups:
                writer.writerow([phase,RANK,w["rank_window"][RANK],w["rank_batch"][RANK],w["local_M"][RANK],w["tail_M"][RANK],w["rank_ms"][RANK]])
    start=re.search(r'<h2(?: id="card-forward")?>3　',page).start()
    end=page.index("<h2>4",start)
    section=page[start:end]
    intro=('<h2 id="card-forward">3　单卡负载与 40 层 forward 耗时</h2>'
           '<p>两条曲线都固定观测 EP8 的 rank 0。纵轴从第一层 HcPre 起点量到第 40 层 HcPost 终点，包含该卡在主干内的通信与等待。Prefill 横轴用前 20 层的执行行数，按后 20 层行数分线；Decode 横轴用本卡该轮实际请求数。'
           '每轮对齐八卡并校验 40 次 Q-B 和 80 次 HcPost。Decode 排除主干结束前含 prefill 输入准备的窗口。数值包含 profiler 开销。</p>'
           '<p><a href="single-card-forward.csv">下载单卡逐窗负载与主干耗时</a></p>')
    chunks=[intro]
    with (REPORT/"forward-top16.csv").open(encoding="utf-8-sig",newline="") as f:
        tops=list(csv.DictReader(f))
    for phase,groups in phases:
        chunks.append(panel(phase,groups))
        pos=section.index('<h3>'+phase.upper()+' · 代表窗')
        table_start=section.index('<table',pos)
        table_end=section.index('</p>',section.index('</table>',table_start))+4
        top=next(r for r in tops if r["phase"]==phase)
        rank,window=int(top["rank"]),int(top["window"])
        w,=[w for w in groups if w["worst_rank"]==rank and w["rank_window"][rank]==window]
        chunks.append(f'<h3>{phase.upper()} · 代表窗 {window} 的 Top16</h3><p>此表取原代表窗的 rank {rank}。本卡实际 batch 为 {w["rank_batch"][rank]}，前、后段执行行数分别为 {w["local_M"][rank]}、{w["tail_M"][rank]}，40 层耗时 {w["rank_ms"][rank]:.3f} ms。按同卡同窗累计 kernel 时间排序，占比分母含所有流的 kernel 时间，重叠执行也计入。</p>')
        chunks.append(section[table_start:table_end])
    chunks.append('<p><a href="forward-top16.csv">两阶段典型 forward 的 Top16 表格（CSV）</a></p>')
    file.write_bytes((page[:start]+"\n".join(chunks)+"\n"+page[end:]).encode("utf8"))

if __name__=="__main__":
    main()
