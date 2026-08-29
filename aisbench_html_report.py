"""Embed collected monitor data into AISBench's Plotly performance HTML."""

from __future__ import annotations

import argparse
import html
import json
import os
import re
from pathlib import Path

from monitor_report import build_analysis


BEGIN_MARKER = "<!-- AISBENCH_MONITOR_BEGIN -->"
END_MARKER = "<!-- AISBENCH_MONITOR_END -->"
EXP_FOLDER_PATTERN = re.compile(r"Current exp folder:\s*(.+?)\s*$")
ANSI_ESCAPE_PATTERN = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def latest_exp_folder(log_path="aisbench.log", start_offset=0):
    """Return the most recently printed AISBench experiment directory."""
    path = Path(log_path)
    if not path.exists():
        return None
    latest = None
    with path.open("rb") as source:
        source.seek(start_offset)
        content = source.read().decode("utf-8", errors="replace")
    for line in content.splitlines():
        match = EXP_FOLDER_PATTERN.search(line)
        if match:
            latest = ANSI_ESCAPE_PATTERN.sub("", match.group(1)).strip()
    return latest


def find_performance_plots(exp_dir):
    """Find AISBench request timeline plots and skip traffic-only plots."""
    directory = Path(exp_dir)
    if not directory.exists():
        return []
    return sorted(
        path
        for path in directory.rglob("*_plot.html")
        if "rps_distribution" not in path.name and "monitor" not in path.stem
    )


def _phase_analysis(monitor_dir, phase=None):
    analysis = build_analysis(monitor_dir)
    if not phase:
        return analysis
    analysis["series"] = [item for item in analysis["series"] if item["phase"] == phase]
    analysis["summaries"] = [item for item in analysis["summaries"] if item["phase"] == phase]
    analysis["distributions"] = [item for item in analysis["distributions"] if item["phase"] == phase]
    analysis["hotspots"] = [item for item in analysis["hotspots"] if item["phase"] == phase]
    analysis["observations"] = [item for item in analysis["observations"] if item["phase"] == phase]
    analysis["overview"]["phases"] = [phase]
    analysis["overview"]["phase_durations"] = {
        phase: analysis["overview"]["phase_durations"].get(phase, 0)
    }
    return analysis


def _first_request_monotonic(plot_html):
    """Read AISBench's first perf_counter timestamp from the plot's detail JSONL."""
    plot_path = Path(plot_html)
    prefix = plot_path.name.removesuffix("_plot.html")
    candidates = [plot_path.with_name(f"{prefix}_details.jsonl"),
                  plot_path.with_name(f"{prefix}_details.json")]
    first = None
    for path in candidates:
        if not path.exists():
            continue
        with path.open(encoding="utf-8", errors="replace") as source:
            for line in source:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                points = record.get("time_points") if isinstance(record, dict) else None
                if isinstance(points, list) and points:
                    value = float(points[0])
                    first = value if first is None else min(first, value)
    return first


def _align_to_request_timeline(analysis, plot_html, phase):
    """Shift phase-relative monitor seconds onto AISBench's first-request origin."""
    first_request = _first_request_monotonic(plot_html)
    boundary = next(
        (item for item in analysis.get("metadata", {}).get("phase_boundaries", [])
         if item.get("phase") == phase),
        None,
    )
    start_ns = boundary.get("start_monotonic_ns") if boundary else None
    if first_request is None or start_ns is None:
        analysis["alignment"] = {
            "mode": "phase_start", "offset_seconds": 0,
            "message": "未找到 AISBench 首请求时间锚点，服务端曲线从 phase 启动时刻计时",
        }
        return analysis
    offset = first_request - int(start_ns) / 1_000_000_000
    for series in analysis["series"]:
        series["points"] = [[point[0] - offset, point[1]] for point in series["points"]]
    for hotspot in analysis["hotspots"]:
        if hotspot.get("time") is not None:
            hotspot["time"] -= offset
    analysis["alignment"] = {
        "mode": "first_request", "offset_seconds": offset,
        "message": f"已按 AISBench 首请求对齐（phase 启动后 {offset:.6f}s）",
    }
    return analysis


def _safe_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")


def _remove_existing_extension(document):
    start = document.find(BEGIN_MARKER)
    end = document.find(END_MARKER)
    if start >= 0 and end >= start:
        return document[:start] + document[end + len(END_MARKER):]
    return document


def integrate_plot(plot_html, monitor_dir, phase=None, output_html=None):
    """Create one HTML containing the original AISBench plot and monitor plots."""
    source_path = Path(plot_html)
    destination = Path(output_html) if output_html else source_path.with_name(
        f"{source_path.stem}_monitor.html"
    )
    document = _remove_existing_extension(source_path.read_text(encoding="utf-8"))
    analysis = _phase_analysis(monitor_dir, phase)
    analysis = _align_to_request_timeline(analysis, source_path, phase) if phase else analysis
    analysis.setdefault("alignment", {
        "mode": "phase_start", "offset_seconds": 0,
        "message": "多阶段报告使用各 phase 自身的相对时间",
    })
    payload = _safe_json(analysis)
    extension = MONITOR_EXTENSION.replace("__MONITOR_DATA__", payload).replace(
        "__MONITOR_PHASE__", html.escape(phase or "全部阶段")
    )
    body_end = document.lower().rfind("</body>")
    if body_end < 0:
        document += extension
    else:
        document = document[:body_end] + extension + document[body_end:]
    destination.write_text(document, encoding="utf-8")
    return str(destination)


def integrate_exp_folder(exp_dir, monitor_dir, phase=None):
    outputs = []
    for plot_path in find_performance_plots(exp_dir):
        outputs.append(integrate_plot(plot_path, monitor_dir, phase))
    return outputs


def write_integration_manifest(monitor_dir, runs):
    outputs = []
    for run in runs:
        exp_dir = run.get("exp_dir")
        if not exp_dir:
            continue
        for report in integrate_exp_folder(exp_dir, monitor_dir, run.get("phase")):
            outputs.append({**run, "report": os.path.abspath(report)})
    manifest_path = Path(monitor_dir) / "aisbench_integrated_reports.json"
    with manifest_path.open("w", encoding="utf-8") as output:
        json.dump({"monitor_dir": os.path.abspath(monitor_dir), "reports": outputs}, output,
                  indent=2, ensure_ascii=False)
    return outputs


MONITOR_EXTENSION = r'''
<!-- AISBENCH_MONITOR_BEGIN -->
<style>
#aisbench-monitor{font:14px Arial,sans-serif;color:#202124;background:#fff;padding:24px 3%;border-top:2px solid #e5e7eb}
#aisbench-monitor h2{font-size:22px;margin:0 0 4px}#aisbench-monitor .am-sub{color:#667085;margin-bottom:18px}
#aisbench-monitor .am-stats{display:flex;gap:20px;flex-wrap:wrap;margin-bottom:14px}#aisbench-monitor .am-stat b{font-size:20px;display:block}#aisbench-monitor .am-stat span{color:#667085;font-size:12px}
#aisbench-monitor .am-plot{height:420px;width:100%;margin:12px 0 26px}#aisbench-monitor .am-grid{display:grid;grid-template-columns:1fr 1fr;gap:20px}
#aisbench-monitor .am-head{display:flex;justify-content:space-between;align-items:center;gap:12px}#aisbench-monitor select{padding:6px;border:1px solid #d0d5dd;background:white}
#aisbench-monitor table{border-collapse:collapse;width:100%;margin:10px 0 24px;font-variant-numeric:tabular-nums}#aisbench-monitor th,#aisbench-monitor td{border-bottom:1px solid #e5e7eb;padding:8px;text-align:right;white-space:nowrap}#aisbench-monitor th:first-child,#aisbench-monitor td:first-child{text-align:left}#aisbench-monitor .am-scroll{overflow:auto}
@media(max-width:900px){#aisbench-monitor .am-grid{grid-template-columns:1fr}}
</style>
<section id="aisbench-monitor">
 <h2>AISBench 服务端性能采集</h2><div class="am-sub">阶段：__MONITOR_PHASE__ · <span id="am-alignment"></span></div>
 <div class="am-stats" id="am-stats"></div>
 <div class="am-grid"><div><h3>调度队列</h3><div class="am-plot" id="am-scheduler"></div></div><div><h3>KV Cache 使用率</h3><div class="am-plot" id="am-cache"></div></div></div>
 <div class="am-grid"><div><h3>Batch 请求构成</h3><div class="am-plot" id="am-batch"></div></div><div><h3>Step 等待时间</h3><div class="am-plot" id="am-step-wait"></div></div></div>
 <div class="am-head"><h3>NPU 指标</h3><select id="am-device-metric" aria-label="选择 NPU 指标"></select></div><div class="am-plot" id="am-device"></div>
 <h3>P / D / DP 对比</h3><div class="am-scroll"><table><thead><tr><th>角色 / 实例</th><th>Running avg/max</th><th>Waiting avg/max</th><th>Deferred max</th><th>KV avg/peak</th><th>Batch P50/P99</th><th>Step wait P50/P99 ms</th><th>Prefix hit</th><th>采集错误</th></tr></thead><tbody id="am-summary"></tbody></table></div>
 <h3>阻塞热点</h3><div class="am-scroll"><table><thead><tr><th>角色 / 实例</th><th>时间 / Step</th><th>Batch</th><th>Tokens</th><th>Context</th><th>Generation</th><th>Waiting</th><th>Model wait ms</th></tr></thead><tbody id="am-hotspots"></tbody></table></div>
</section>
<script>(function(){
const D=__MONITOR_DATA__,C=['#636EFA','#EF553B','#00CC96','#AB63FA','#FFA15A','#19D3F3','#FF6692','#B6E880'];
const fmt=(v,d=2)=>v===null||v===undefined?'—':Number(v).toFixed(d).replace(/\.00$/,'');const esc=v=>String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const label=s=>`${s.role}/${s.target} · ${s.metric.replace(/^vllm:|^batch:/,'')}`;
const traces=(predicate)=>D.series.filter(s=>predicate(s.metric,s)).map((s,i)=>({x:s.points.map(p=>p[0]),y:s.points.map(p=>p[1]),name:label(s),type:'scattergl',mode:'lines',line:{width:1.5,color:C[i%C.length]},hovertemplate:'%{x:.4f}s<br>%{y:.4f}<extra>%{fullData.name}</extra>'}));
const config={scrollZoom:true,displaylogo:false,responsive:true,plotGlPixelRatio:1};const plots=[];
document.getElementById('am-alignment').textContent=D.alignment.message;
function draw(id,title,ytitle,predicate){const t=traces(predicate),el=document.getElementById(id);if(!t.length){el.innerHTML='<div style="padding:80px;text-align:center;color:#667085">没有对应采集数据</div>';return}Plotly.newPlot(el,t,{title:{text:title,font:{size:15}},height:420,margin:{l:70,r:20,t:45,b:55},hovermode:'x unified',plot_bgcolor:'white',paper_bgcolor:'white',xaxis:{title:'Relative Time (s)',showgrid:true,gridcolor:'#e5e7eb'},yaxis:{title:ytitle,showgrid:true,gridcolor:'#e5e7eb'}},config);plots.push(el)}
function prefix(x){return Object.entries(x||{}).map(([k,v])=>`${k} ${fmt(v.rate*100,1)}%`).join(' / ')||'—'}
const sums=D.summaries,wait=sums.map(x=>x.waiting_max).filter(x=>x!==null),kv=sums.map(x=>x.kv_peak).filter(x=>x!==null),rates=sums.flatMap(x=>Object.values(x.prefix).map(y=>y.rate)).filter(x=>x!==null);
document.getElementById('am-stats').innerHTML=[['采样周期',D.overview.sample_cycles],['实例 / DP',new Set(D.series.map(s=>s.target)).size],['等待峰值',wait.length?fmt(Math.max(...wait)):'—'],['KV 峰值',kv.length?fmt(Math.max(...kv)*100,1)+'%':'—'],['Prefix 命中',rates.length?fmt(rates.reduce((a,b)=>a+b,0)/rates.length*100,1)+'%':'—']].map(x=>`<div class="am-stat"><b>${x[1]}</b><span>${x[0]}</span></div>`).join('');
draw('am-scheduler','服务端调度队列','Requests',m=>m.includes('num_requests_running')||m.endsWith('num_requests_waiting')||m.includes('waiting_by_reason'));draw('am-cache','KV Cache 使用率','Ratio',m=>m.includes('kv_cache_usage_perc'));draw('am-batch','Engine Step Batch 构成','Requests / step',m=>m==='batch:context_requests'||m==='batch:generation_requests'||m==='batch:num_requests');draw('am-step-wait','Engine Step 等待时间','Milliseconds',m=>m==='batch:model_wait_elapsed_ms');
const devices=D.series.filter(s=>s.group==='device'),selector=document.getElementById('am-device-metric'),metrics=[...new Set(devices.map(s=>s.metric))].sort();selector.innerHTML=metrics.map(m=>`<option>${esc(m)}</option>`).join('');function device(){const el=document.getElementById('am-device');if(el.data)Plotly.purge(el);const metric=selector.value,t=traces((m,s)=>s.group==='device'&&m===metric);if(!t.length){el.innerHTML='<div style="padding:80px;text-align:center;color:#667085">配置 NPU Exporter 后显示</div>';return}Plotly.newPlot(el,t,{title:{text:metric,font:{size:15}},height:420,margin:{l:70,r:20,t:45,b:55},hovermode:'x unified',xaxis:{title:'Relative Time (s)'},yaxis:{title:metric}},config);plots.push(el)}selector.onchange=device;device();
document.getElementById('am-summary').innerHTML=sums.map(x=>`<tr><td>${esc(x.role)}/${esc(x.target)}</td><td>${fmt(x.running_avg)}/${fmt(x.running_max)}</td><td>${fmt(x.waiting_avg)}/${fmt(x.waiting_max)}</td><td>${fmt(x.deferred_max)}</td><td>${x.kv_avg===null?'—':fmt(x.kv_avg*100,1)+'%'}/${x.kv_peak===null?'—':fmt(x.kv_peak*100,1)+'%'}</td><td>${fmt(x.batch_p50)}/${fmt(x.batch_p99)}</td><td>${fmt(x.step_wait_p50,3)}/${fmt(x.step_wait_p99,3)}</td><td>${prefix(x.prefix)}</td><td>${x.errors}</td></tr>`).join('');
document.getElementById('am-hotspots').innerHTML=D.hotspots.slice(0,30).map(x=>`<tr><td>${esc(x.role)}/${esc(x.target)}</td><td>${x.step??fmt(x.time,3)+'s'}</td><td>${fmt(x.batch)}</td><td>${fmt(x.tokens)}</td><td>${fmt(x.context)}</td><td>${fmt(x.generation)}</td><td>${fmt(x.waiting)}</td><td>${fmt(x.model_wait_ms,3)}</td></tr>`).join('');
let syncing=false;const original=document.querySelector('body .plotly-graph-div');if(original)plots.unshift(original);plots.forEach(source=>source.on&&source.on('plotly_relayout',event=>{if(syncing)return;const a=event['xaxis.range[0]']??event['xaxis2.range[0]'],b=event['xaxis.range[1]']??event['xaxis2.range[1]'];if(a===undefined||b===undefined)return;syncing=true;Promise.all(plots.filter(p=>p!==source&&p.classList.contains('plotly-graph-div')).map(p=>Plotly.relayout(p,{'xaxis.range':[a,b]}))).finally(()=>syncing=false)}));
})();</script>
<!-- AISBENCH_MONITOR_END -->
'''


def main():
    parser = argparse.ArgumentParser(description="Embed monitor data into AISBench Plotly HTML")
    parser.add_argument("--plot", required=True, help="AISBench *_plot.html")
    parser.add_argument("--monitor-dir", required=True)
    parser.add_argument("--phase", default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    print(integrate_plot(args.plot, args.monitor_dir, args.phase, args.output))


if __name__ == "__main__":
    main()
