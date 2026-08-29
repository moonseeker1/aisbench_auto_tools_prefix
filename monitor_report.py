"""Generate a dependency-free interactive HTML report from monitor metrics.csv."""

import csv
import json
import os
from collections import defaultdict


MAX_POINTS_PER_SERIES = 500
MAX_SERIES = 2000


def _downsample(points, limit=MAX_POINTS_PER_SERIES):
    if len(points) <= limit:
        return points
    step = (len(points) - 1) / (limit - 1)
    indexes = sorted({round(index * step) for index in range(limit)})
    return [points[index] for index in indexes]


def generate_html_report(metrics_csv, output_html):
    series = defaultdict(list)
    with open(metrics_csv, newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            key = (
                row["phase"],
                row["target"],
                row["role"],
                row["metric"],
                row["labels"],
            )
            if key not in series and len(series) >= MAX_SERIES:
                continue
            series[key].append([float(row["elapsed_seconds"]), float(row["value"])])

    payload = [
        {
            "phase": key[0],
            "target": key[1],
            "role": key[2],
            "metric": key[3],
            "labels": key[4],
            "points": _downsample(points),
        }
        for key, points in sorted(series.items())
    ]
    data_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")

    document = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>AISBench Metrics Monitor</title>
<style>
:root{color-scheme:dark;--bg:#0b1020;--panel:#131b2f;--grid:#34405b;--text:#e8edf7;--muted:#9aa8c3;--accent:#66d9c8}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px system-ui,sans-serif}
main{max-width:1440px;margin:auto;padding:24px}.head{display:flex;justify-content:space-between;align-items:end;gap:20px;flex-wrap:wrap}
h1{font-size:24px;margin:0 0 5px}.sub{color:var(--muted)}.controls{display:flex;gap:12px;flex-wrap:wrap}
label{display:grid;gap:5px;color:var(--muted)}select{min-width:260px;background:#0e1629;color:var(--text);border:1px solid #34405b;border-radius:7px;padding:8px}
.panel{margin-top:20px;background:var(--panel);border:1px solid #27324a;border-radius:12px;padding:14px;box-shadow:0 10px 30px #0004}
canvas{width:100%;height:520px;display:block}.legend{display:flex;gap:12px;flex-wrap:wrap;margin:12px 0;color:var(--muted)}
.legend span{display:flex;align-items:center;gap:5px}.dot{width:9px;height:9px;border-radius:50%}
table{width:100%;border-collapse:collapse;margin-top:18px;font-variant-numeric:tabular-nums}th,td{padding:8px;border-bottom:1px solid #27324a;text-align:right}
th:first-child,td:first-child{text-align:left}.notice{color:#f7c66b;margin-top:8px}.empty{padding:80px;text-align:center;color:var(--muted)}
</style>
</head>
<body><main>
<div class="head"><div><h1>AISBench Metrics Monitor</h1><div class="sub">vLLM / Ascend NPU 压测时间序列</div></div>
<div class="controls"><label>阶段<select id="phase"></select></label><label>指标<select id="metric"></select></label></div></div>
<div id="notice" class="notice"></div><section class="panel"><div id="legend" class="legend"></div><canvas id="chart"></canvas><div id="empty" class="empty" hidden>没有匹配的数据</div></section>
<section class="panel"><table><thead><tr><th>序列</th><th>采样点</th><th>首值</th><th>末值</th><th>变化量</th><th>最小</th><th>最大</th></tr></thead><tbody id="stats"></tbody></table></section>
</main>
<script>const DATA=__DATA__;
const COLORS=['#66d9c8','#ffca5c','#ff718b','#7aa2ff','#c792ea','#9ece6a','#f78c6c','#89ddff','#bb9af7','#e0af68','#73daca','#f7768e'];
const phase=document.getElementById('phase'),metric=document.getElementById('metric'),canvas=document.getElementById('chart'),ctx=canvas.getContext('2d');
function esc(v){return String(v).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
function options(el,values){el.innerHTML=values.map(v=>`<option>${esc(v)}</option>`).join('')}
const phases=[...new Set(DATA.map(x=>x.phase))];options(phase,phases);
function metricOptions(){const values=[...new Set(DATA.filter(x=>x.phase===phase.value).map(x=>x.metric))].sort();options(metric,values);const preferred=['vllm:num_requests_waiting_by_reason','vllm:num_requests_waiting','vllm:num_requests_running','vllm:kv_cache_usage_perc'];for(const p of preferred){if(values.includes(p)){metric.value=p;break}}draw()}
function shortLabels(raw){try{const x=JSON.parse(raw),keep=['engine','reason','id','device_id','model_name'];return keep.filter(k=>x[k]!==undefined).map(k=>`${k}=${x[k]}`).join(',')}catch{return raw}}
function draw(){const all=DATA.filter(x=>x.phase===phase.value&&x.metric===metric.value),selected=all.slice(0,12);document.getElementById('notice').textContent=all.length>12?`该指标有 ${all.length} 条序列，图中仅展示前 12 条；CSV 保留全部数据。`:'';
const empty=document.getElementById('empty');empty.hidden=selected.length>0;canvas.hidden=!selected.length;if(!selected.length)return;
const dpr=devicePixelRatio||1,w=canvas.clientWidth,h=canvas.clientHeight;canvas.width=w*dpr;canvas.height=h*dpr;ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);
const pad={l:78,r:24,t:25,b:48},pts=selected.flatMap(s=>s.points),xs=pts.map(p=>p[0]),ys=pts.map(p=>p[1]);let xmin=Math.min(...xs),xmax=Math.max(...xs),ymin=Math.min(...ys),ymax=Math.max(...ys);if(xmax===xmin)xmax=xmin+1;if(ymax===ymin){ymax+=1;ymin-=1}const X=x=>pad.l+(x-xmin)/(xmax-xmin)*(w-pad.l-pad.r),Y=y=>h-pad.b-(y-ymin)/(ymax-ymin)*(h-pad.t-pad.b);
ctx.strokeStyle='#34405b';ctx.fillStyle='#9aa8c3';ctx.font='12px system-ui';ctx.lineWidth=1;for(let i=0;i<=5;i++){const y=pad.t+i*(h-pad.t-pad.b)/5,v=ymax-i*(ymax-ymin)/5;ctx.beginPath();ctx.moveTo(pad.l,y);ctx.lineTo(w-pad.r,y);ctx.stroke();ctx.fillText(Number(v.toPrecision(5)).toString(),6,y+4)}for(let i=0;i<=5;i++){const x=pad.l+i*(w-pad.l-pad.r)/5,v=xmin+i*(xmax-xmin)/5;ctx.beginPath();ctx.moveTo(x,pad.t);ctx.lineTo(x,h-pad.b);ctx.stroke();ctx.fillText(v.toFixed(1)+'s',x-12,h-20)}
selected.forEach((s,i)=>{ctx.strokeStyle=COLORS[i%COLORS.length];ctx.lineWidth=2;ctx.beginPath();s.points.forEach((p,j)=>j?ctx.lineTo(X(p[0]),Y(p[1])):ctx.moveTo(X(p[0]),Y(p[1])));ctx.stroke()});
document.getElementById('legend').innerHTML=selected.map((s,i)=>`<span><i class="dot" style="background:${COLORS[i%COLORS.length]}"></i>${esc(s.role)}/${esc(s.target)} ${esc(shortLabels(s.labels))}</span>`).join('');
document.getElementById('stats').innerHTML=selected.map(s=>{const v=s.points.map(p=>p[1]),a=v[0],b=v[v.length-1];return `<tr><td>${esc(s.role)}/${esc(s.target)} ${esc(shortLabels(s.labels))}</td><td>${v.length}</td><td>${a}</td><td>${b}</td><td>${b-a}</td><td>${Math.min(...v)}</td><td>${Math.max(...v)}</td></tr>`}).join('')}
phase.onchange=metricOptions;metric.onchange=draw;addEventListener('resize',draw);metricOptions();
</script></body></html>""".replace("__DATA__", data_json)

    with open(output_html, "w", encoding="utf-8") as output:
        output.write(document)
    return output_html


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("metrics_csv")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    output = args.output or os.path.join(os.path.dirname(args.metrics_csv), "monitor_report.html")
    print(generate_html_report(args.metrics_csv, output))
