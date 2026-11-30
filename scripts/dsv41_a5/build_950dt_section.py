"""Render the DeepSeek 950DT section from device measurements in the Pages repository."""
import json
import math
import re
from collections import defaultdict
from html import escape
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "glm53_prefill_decode_operator_block_diagram.html"
COLORS = ["#65dcc4", "#ffbb70", "#8ebaff", "#d397ee", "#f294a9"]


def number(value, decimals=2):
    return f"{value:,.{decimals}f}"


def table(headers, rows):
    head = "".join(f'<th scope="col">{escape(str(h))}</th>' for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(c))}</td>" for c in row) + "</tr>" for row in rows)
    return f'<div class="dt-scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def plot(series, *, axis, unit, title, log_x=False, category=None, connect=True):
    """Draw measured coordinates with linear Y, optional log2 X or explicit categories."""
    left, right, top, bottom, width, height = 57, 22, 18, 45, 570, 218
    points = [pt for _, entries in series for pt in entries]
    if not points:
        raise ValueError(f"Empty chart: {title}")
    xs = sorted({x for x, *_ in points})
    transform = math.log2 if log_x else float
    xlo, xhi = transform(xs[0]), transform(xs[-1])
    def xcoord(x):
        if xlo == xhi:
            return (width + left - right) / 2
        return left + (transform(x) - xlo) / (xhi - xlo) * (width - left - right)
    ymax = max(p[1] for p in points)
    scale = 10 ** math.floor(math.log10(ymax / 4)) if ymax else 1
    tick = next(v * scale for v in (1,1.25,1.5,2,2.5,3,4,5,6,7.5,10) if 4*v*scale >= ymax)
    def ycoord(y):
        return height-bottom-y/(tick*4)*(height-top-bottom)
    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}"><title>{escape(title)}</title>']
    for i in range(5):
        y = ycoord(i*tick)
        parts.append(f'<path d="M{left} {y:.2f}H{width-right}" stroke="#314956"/><text x="{left-7}" y="{y+4:.2f}" text-anchor="end">{i*tick:g}</text>')
    label = lambda x: str(category[x]) if category else str(x)
    drawn = []
    for x in [xs[0], xs[-1], *xs[1:-1]]:
        px=xcoord(x)
        if any(abs(px-q) < (65 if category else 37) for q in drawn):
            continue
        drawn.append(px)
        parts.append(f'<text x="{px:.2f}" y="{height-bottom+17}" text-anchor="middle">{escape(label(x))}</text>')
    parts.append(f'<text x="{left}" y="12">{escape(unit)}</text><text x="{(width+left-right)/2:g}" y="{height-3}" text-anchor="middle">{escape(axis)}</text>')
    for i, (name, entries) in enumerate(series):
        values = sorted(entries)
        color = COLORS[i % len(COLORS)]
        if connect and len(values)>1:
            coords=" ".join(f"{xcoord(x):.2f},{ycoord(y):.2f}" for x,y,*_ in values)
            parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="1.7" points="{coords}"/>')
        for x,y,n in values:
            tip=escape(f"{name} · {label(x)} · {number(y,3)} {unit} · n={n}")
            parts.append(f'<circle cx="{xcoord(x):.2f}" cy="{ycoord(y):.2f}" r="3.6" fill="{color}" tabindex="0" aria-label="{tip}"><title>{tip}</title></circle>')
    parts.append('</svg>')
    legend="".join(f'<span style="--series:{COLORS[i%len(COLORS)]}">{escape(s[0])}</span>' for i,s in enumerate(series))
    return f'<div class="dt-label">{legend}</div>'+"".join(parts)


def card(title, note, series, headers, rows, **options):
    return (f'<figure class="dt-card"><h3>{escape(title)}</h3><p class="dt-note">{escape(note)}</p>'
            + plot(series,title=title,**options) + '<details><summary>测点与样本数</summary>'
            + table(headers,rows) + '</details></figure>')


def limits(values):
    low,high=min(values),max(values)
    return f"{low:,}" if low==high else f"{low:,}–{high:,}"


def forward_card(data,phase,axis):
    config={
        "M":("Decode · 按本卡执行 shape","本卡主干 M（token 行）","八卡执行相同 M。M 包含图回放补齐的行；表中另列实际全局请求数。"),
        "sum_req":("Decode · 按全局请求数","全局请求数（8 卡之和）","同轮各 rank 的请求数来自输入准备算子的 idx_mapping 行数。"),
        "sum_tail_M":("Prefill · 按后 20 层的 shape","后 20 层 M（8 卡之和）","前 20 层与后 20 层可处理不同数量的 token。展开表格可查同一组的初段总行数。"),
    }
    title,label,note=config[axis]
    buckets=defaultdict(list)
    for w in data["group_windows"]:
        if w["phase"]!=phase:
            continue
        if axis=="M":
            assert len(w["shape_distribution"])==1 and w["shape_distribution"][0]["ranks"]==8
            x=w["shape_distribution"][0]["M"]
        else:
            x=w[axis]
        buckets[x].append(w)
    pts,rows=[],[]
    for x,ws in sorted(buckets.items()):
        times=sorted(w["body_max_rank_ms"] for w in ws)
        p50=median(times)
        p95=times[math.ceil(.95*len(ws))-1]
        pts.append((x,p50,len(ws)))
        rows.append([x,limits([w["sum_req"] for w in ws]),limits([w["sum_M"] for w in ws]),len(ws),number(p50,3),number(p95,3)])
    return card(title,note,[("八卡最慢 rank · P50",pts)],[{"M":"本卡 M","sum_req":"请求数","sum_tail_M":"后段总 M"}[axis],"全局请求数","初段总 M","forward 数","P50 (ms)","P95 (ms)"],rows,
                axis=label,unit="ms",connect=phase=="decode")


def op_card(data,phase):
    selected=[r for r in data["operator_points"] if r["phase"]==phase]
    families={}
    rows=[]
    for r in sorted(selected,key=lambda v:(v["op"],v["variant"],v["M"])):
        name=r["op"]
        if name=="MQSMLA":
            name+=(" · "+r["variant"])
        elif name=="Q-B":
            name="Q-B 投影"
        families.setdefault(name,[]).append((r["M"],r["p50_us"],r["n"]))
        rows.append([name,r["M"],r["n"],number(r["p50_us"],3),number(r["p95_us"],3)])
    return card(f"{phase.capitalize()} · 主干热点","八卡、40 层主干的单次调用。融合核用同一 stream 上相邻算子确认本地 M。",
                list(families.items()),["算子 / 变体","M","调用数","P50 (µs)","P95 (µs)"],rows,
                axis="本卡 M（对数刻度）",unit="µs",log_x=True)


def render(data):
    coverage={r["phase"]:r["matched"] for r in data["coverage"]}
    loads=[r for r in data["group_points"] if r["phase"]=="decode"]
    common=max(loads,key=lambda r:r["n"])
    slow=max((w for w in data["group_windows"] if w["phase"]=="decode"),key=lambda w:w["body_max_rank_ms"])
    chunks = ['<article class="dt-report"><header><div><h1>950DT · 满层 EP8 实测</h1>',
              '<p>DeepSeek-V4.1-Flash　·　40 层主干　·　DP8 / EP8　·　TP1</p></div>',
              '<a href="deepseek-v41-a5.html#normal-forward">查看正常 forward 的算子明细 ↗</a></header>']
    chunks.append('<section class="dt-block"><h2>11 月 30 日 · CANN 9.3 r207 · 950DT 满层 EP8</h2><p>单卡 Decode 11 档，覆盖 1–128 并实测 85、86 两个边界点。18 组 Prefill 服务实测；590 个完整单卡 forward，代表窗 32 条中 32 条匹配同符号独立重放。</p><a href="reports/dsv41-950dt-r207/index.html#service">TTFT 与服务端 ITL 曲线</a> · <a href="reports/dsv41-950dt-r207/index.html#forward">满层曲线与正常 forward Top 16</a> · <a href="reports/dsv41-950dt-r207/index.html#operators">单算子耗时、MFU 和 MBU</a> · <a href="reports/dsv41-950dt-r207/r207-operators.xlsx">下载 Excel</a></section>')
    chunks.append('<section class="dt-block"><h2>11 月 30 日 · 历史镜像 r148 实测</h2>'
                  '<p>两台 8 卡 950DT，CANN 9.3。P、D 各五档服务并发，共 1,848 个请求。'
                  '查看八卡实际 forward、各阶段 Top16 和单算子逐 shape 的 MFU、MBU。</p>'
                  '<h3>Decode 单卡实际 batch 与整轮迭代耗时</h3>'
                  '<img src="reports/dsv41-950dt-r148/decode-itl-batch.svg" alt="rank 0 的 52 个纯 Decode 轮次，单卡实际 batch 为 1 至 5。" width="800" height="390" style="display:block;width:100%;max-width:800px;height:auto">'
                  '<p class="dt-note">固定观测 rank 0。横轴为本轮该卡实际请求数，ITL 取这张卡相邻两轮输入准备起点之差（ms/轮），包含主干、草稿、校验及轮间等待。</p>'
                  '<a href="reports/dsv41-950dt-r148/index.html">打开 r148 历史报告与数据 ↗</a> · <a href="reports/dsv41-950dt-r148/index.html#card-forward">单卡 Prefill / Decode 主干曲线</a></section>'
                  '<details><summary>历史采集与 r195 独测（用于回溯）</summary>')
    chunks.append('<section class="dt-block"><h2>一次 forward 的 40 层耗时</h2>'
                  '<p class="dt-note">每个 rank 独立取第一层 HcPre 开始到第 40 层 HcPost 结束的设备时间差，每轮取八卡最大值，再按 shape 统计。'
                  f'区间含主干层间等待，排除前后处理、草稿和采样。共对齐 {coverage["decode"]} 个 Decode、{coverage["prefill"]} 个 Prefill forward。</p><div class="dt-grid">')
    chunks.append(forward_card(data,"decode","M"))
    chunks.append(forward_card(data,"prefill","sum_tail_M"))
    chunks.append(f'</div><details><summary>按全局请求数查看 Decode 曲线（{len(loads)} 个实测负载点）</summary>')
    chunks.append(forward_card(data,"decode","sum_req"))
    chunks.append(f'</details><p class="dt-note">Decode 全局 {common["x"]} 请求的 {common["n"]} 次 forward 中，P50 为 {common["p50_ms"]:.2f} ms，P95 为 {common["p95_ms"]:.2f} ms。'
                  f'全局 {slow["sum_req"]} 请求有一次 {slow["body_max_rank_ms"]:.2f} ms 长尾，保留在图表与下载数据中。</p></section>'
                  '<section class="dt-block"><h2>主干热点算子的单次耗时</h2>'
                  '<p class="dt-note">选取专家计算 MegaMoE、注意力 MQSMLA 和 Q-B 投影。各点为同阶段、同一变体、同一 M 的设备 kernel 时长中位数。'
                  'MQSMLA 的有效 KV 长度和专家路由分布仍可能随请求变化。</p><div class="dt-grid">')
    chunks.extend(op_card(data,phase) for phase in ("decode","prefill"))
    chunks.append('</div></section>')
    chunks.append('<section class="dt-block"><h2>11 月 30 日 · r195 单卡复测</h2><p class="dt-note">在空闲的 950DT_9582 上固定输入和权重，每个配置预热 6 次、采样 20 次。从 CANN kernel_details 读取设备耗时。独测检验每个算子的 shape 与精度设置。</p><div class="dt-grid">')
    for name,title,note in [("Q-B","Q-B 投影 · K1280 → N32768","MXFP8 输入及权重，BF16 输出。"),
                            ("MoE router projection","MoE 路由投影 · K5120 → N384","主图使用 BF16 输入和权重，输出 FP32。单卡曲线按实际输入精度标注。")]:
        groups=[]
        rows=[]
        graph=(data["gate"]["points"] if name!="Q-B" else
               [r for r in data["operator_points"] if r["op"]=="Q-B" and r["phase"]=="decode"])
        groups.append(("Decode 图内",[(r["M"],r["p50_us"],r["n"]) for r in graph]))
        rows.extend(["Decode 图内",r["M"],r["n"],number(r["p50_us"],3),number(r["p95_us"],3)] for r in graph)
        for run in data["retest"]:
            samples=[r for r in run["rows"] if r["name"]==name]
            if not samples:
                continue
            if name=="Q-B":
                mode="单卡 MXFP8"
            else:
                assert "BF16" in samples[0]["input_dtype"] and samples[0]["output_dtype"]=="FLOAT"
                mode="单卡 BF16 → FP32"
            groups.append((mode,[(r["m"],r["p50_us"],len(r["samples_us"])) for r in samples]))
            rows.extend([mode,r["m"],len(r["samples_us"]),number(r["p50_us"],3),number(r["p95_us"],3)] for r in samples)
        chunks.append(card(title,note,groups,["配置","M","调用数","P50 (µs)","P95 (µs)"],rows,axis="本卡 M（token 行）",unit="µs"))
    chunks.append('</div></section><footer>')
    chunks.extend(f'<p>{escape(note)}</p>' for note in data["source_notes"])
    chunks.append('<a href="data/dsv41-950dt-ep8.json" download>下载八卡逐窗、热点与独测原始样本</a><a href="data/dsv41-a5-projections.json" download>既有 12 种 M 的投影 MFU / MBU</a>')
    for item in data.get("links", []):
        chunks.append(f'<a href="{escape(item["href"],quote=True)}">{escape(item["text"])}</a>')
    chunks.append('</footer></details></article>')
    return "\n".join(chunks)


if __name__=="__main__":
    data=json.loads((ROOT/"data/dsv41-950dt-ep8.json").read_bytes())
    # Preserve the hand-edited HTML around this one panel on every rebuild.
    original=PAGE.read_bytes().decode("utf-8")
    marker="<!-- dsv41-950dt-report -->"
    stop="<!-- /dsv41-950dt-report -->"
    pattern=re.escape(marker)+(r"[\s\S]*?"+re.escape(stop) if stop in original else "")
    fragment=marker+"\n"+render(data)+"\n"+stop
    if "\r\n" in original:
        fragment=fragment.replace("\n","\r\n")
    if original.count(marker)!=1:
        raise ValueError("Expected one DeepSeek page 5 panel")
    PAGE.write_bytes(re.sub(pattern,lambda _:fragment,original,count=1).encode("utf-8"))
