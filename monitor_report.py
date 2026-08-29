"""Parse monitor outputs and generate a self-contained performance dashboard."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

from dashboard_template import DASHBOARD_HTML

MAX_POINTS_PER_SERIES = 600
MAX_SERIES = 2500


def _number(value, default=None):
    try:
        number = float(value)
        return number if math.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def _downsample(points, limit=MAX_POINTS_PER_SERIES):
    if len(points) <= limit:
        return points
    step = (len(points) - 1) / (limit - 1)
    indexes = sorted({round(index * step) for index in range(limit)})
    return [points[index] for index in indexes]


def _read_csv(path):
    if not path or not Path(path).exists():
        return []
    with Path(path).open(newline="", encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))


def _percentile(values, percentile):
    values = sorted(value for value in values if value is not None)
    if not values:
        return None
    position = (len(values) - 1) * percentile / 100
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return values[lower]
    return values[lower] * (upper - position) + values[upper] * (position - lower)


def _metric_group(metric):
    lower = metric.lower()
    if metric.startswith("batch:"):
        return "batch"
    if any(token in lower for token in ("e2e", "ttft", "tpot", "request_latency")):
        return "latency"
    if any(token in lower for token in ("num_requests", "queue", "scheduler")):
        return "scheduler"
    if any(token in lower for token in ("kv_cache", "prefix_cache", "cache_usage")):
        return "cache"
    if any(token in lower for token in ("npu", "hbm", "temperature", "power", "utilization", "aicore")):
        return "device"
    return "other"


def _phase_durations(metadata, metric_rows):
    durations = {}
    for boundary in metadata.get("phase_boundaries", []):
        start, end = boundary.get("start_time_ns"), boundary.get("end_time_ns")
        if start is not None and end is not None:
            durations[boundary["phase"]] = max(0, (int(end) - int(start)) / 1_000_000_000)
    elapsed = defaultdict(list)
    for row in metric_rows:
        if (value := _number(row.get("elapsed_seconds"))) is not None:
            elapsed[row.get("phase", "unknown")].append(value)
    for phase, values in elapsed.items():
        durations.setdefault(phase, max(values) - min(values) if values else 0)
    return durations


def _series_payload(rows):
    grouped = defaultdict(list)
    for row in rows:
        elapsed, value = _number(row.get("elapsed_seconds")), _number(row.get("value"))
        if elapsed is None or value is None:
            continue
        key = (row.get("phase", "unknown"), row.get("target", "unknown"),
               row.get("role", "unknown"), row.get("metric", "unknown"), row.get("labels", "{}"))
        if key not in grouped and len(grouped) >= MAX_SERIES:
            continue
        grouped[key].append([elapsed, value])
    return [{
        "phase": key[0], "target": key[1], "role": key[2], "metric": key[3],
        "labels": key[4], "group": _metric_group(key[3]),
        "points": _downsample(sorted(points)),
    } for key, points in sorted(grouped.items())]


def _histogram(values, bins=16):
    values = [value for value in values if value is not None]
    if not values:
        return {"edges": [], "counts": []}
    low, high = min(values), max(values)
    if low == high:
        return {"edges": [low, high], "counts": [len(values)]}
    width = (high - low) / bins
    counts = [0] * bins
    for value in values:
        counts[min(bins - 1, int((value - low) / width))] += 1
    return {"edges": [low + index * width for index in range(bins + 1)], "counts": counts}


def _aggregate_at_sample(rows, predicate, reducer=sum):
    """Aggregate label/engine series at each scrape before phase statistics."""
    samples = defaultdict(list)
    for row in rows:
        if not predicate(row):
            continue
        elapsed, value = _number(row.get("elapsed_seconds")), _number(row.get("value"))
        if elapsed is not None and value is not None:
            samples[elapsed].append(value)
    return [reducer(values) for _, values in sorted(samples.items())]


def _prefix_by_scope(rows):
    result = {}
    for row in rows:
        if row.get("valid", "").lower() != "true":
            continue
        scope = row.get("scope", "unknown")
        bucket = result.setdefault(scope, {"queries": 0, "hits": 0})
        bucket["queries"] += _number(row.get("queries_delta"), 0)
        bucket["hits"] += _number(row.get("hits_delta"), 0)
    return {scope: {**values, "rate": values["hits"] / values["queries"] if values["queries"] else None}
            for scope, values in result.items()}


def _build_summaries(metric_rows, batch_rows, prefix_rows, error_rows):
    grouped_metrics, grouped_batch, grouped_prefix = defaultdict(list), defaultdict(list), defaultdict(list)
    for row in metric_rows:
        grouped_metrics[(row.get("phase", "unknown"), row.get("target", "unknown"), row.get("role", "unknown"))].append(row)
    for row in batch_rows:
        grouped_batch[(row.get("phase", "unknown"), row.get("source", "unknown"), row.get("role", "unknown"))].append(row)
    for row in prefix_rows:
        grouped_prefix[(row.get("phase", "unknown"), row.get("target", "unknown"), row.get("role", "unknown"))].append(row)
    error_counts = defaultdict(int)
    for row in error_rows:
        error_counts[(row.get("phase", "unknown"), row.get("target", "unknown"))] += 1
    summaries = []
    for phase, target, role in sorted(set(grouped_metrics) | set(grouped_batch) | set(grouped_prefix)):
        metrics, batches = grouped_metrics[(phase, target, role)], grouped_batch[(phase, target, role)]
        running = _aggregate_at_sample(metrics, lambda row: "num_requests_running" in row.get("metric", ""))
        waiting = _aggregate_at_sample(metrics, lambda row: row.get("metric", "").endswith("num_requests_waiting"))
        deferred = _aggregate_at_sample(
            metrics,
            lambda row: "num_requests_waiting_by_reason" in row.get("metric", "")
            and "deferred" in row.get("labels", ""),
        )
        kv = _aggregate_at_sample(metrics, lambda row: "kv_cache_usage_perc" in row.get("metric", ""), max)
        batch_size = [_number(row.get("num_requests")) for row in batches]
        batch_tokens = [_number(row.get("total_scheduled_tokens")) for row in batches]
        model_wait = [_number(row.get("model_wait_elapsed_ms")) for row in batches]
        summaries.append({
            "phase": phase, "target": target, "role": role,
            "running_avg": sum(running) / len(running) if running else None, "running_max": max(running) if running else None,
            "waiting_avg": sum(waiting) / len(waiting) if waiting else None, "waiting_max": max(waiting) if waiting else None,
            "deferred_max": max(deferred) if deferred else None,
            "kv_avg": sum(kv) / len(kv) if kv else None, "kv_peak": max(kv) if kv else None,
            "batch_p50": _percentile(batch_size, 50), "batch_p99": _percentile(batch_size, 99),
            "tokens_p99": _percentile(batch_tokens, 99),
            "step_wait_p50": _percentile(model_wait, 50), "step_wait_p99": _percentile(model_wait, 99),
            "prefix": _prefix_by_scope(grouped_prefix[(phase, target, role)]),
            "steps": len(batches), "errors": error_counts[(phase, target)],
        })
    return summaries


def _build_distributions(batch_rows):
    grouped = defaultdict(list)
    for row in batch_rows:
        grouped[(row.get("phase", "unknown"), row.get("source", "unknown"), row.get("role", "unknown"))].append(row)
    result = []
    for (phase, target, role), rows in sorted(grouped.items()):
        for field, label in (("num_requests", "Batch 请求数"), ("total_scheduled_tokens", "调度 Token 数"),
                             ("model_wait_elapsed_ms", "Step 等待时间 (ms)")):
            values = [_number(row.get(field)) for row in rows]
            values = [value for value in values if value is not None]
            if values:
                result.append({"phase": phase, "target": target, "role": role, "metric": field, "label": label,
                               "histogram": _histogram(values), "p50": _percentile(values, 50),
                               "p90": _percentile(values, 90), "p99": _percentile(values, 99),
                               "max": max(values), "count": len(values)})
    return result


def _build_hotspots(batch_rows, metric_rows, limit=30):
    hotspots = []
    for row in batch_rows:
        wait, queue = _number(row.get("model_wait_elapsed_ms"), 0), _number(row.get("waiting_queue_size"), 0)
        hotspots.append({"phase": row.get("phase", "unknown"), "target": row.get("source", "unknown"),
                         "role": row.get("role", "unknown"), "time": None, "step": row.get("step_index"),
                         "batch": _number(row.get("num_requests")), "tokens": _number(row.get("total_scheduled_tokens")),
                         "context": _number(row.get("context_requests")), "generation": _number(row.get("generation_requests")),
                         "waiting": queue, "model_wait_ms": wait, "score": wait + queue})
    if not hotspots:
        for row in metric_rows:
            if "num_requests_waiting" in row.get("metric", ""):
                value = _number(row.get("value"), 0)
                hotspots.append({"phase": row.get("phase", "unknown"), "target": row.get("target", "unknown"),
                                 "role": row.get("role", "unknown"), "time": _number(row.get("elapsed_seconds")),
                                 "step": None, "batch": None, "tokens": None, "context": None, "generation": None,
                                 "waiting": value, "model_wait_ms": None, "score": value})
    return sorted(hotspots, key=lambda item: item["score"], reverse=True)[:limit]


def _build_observations(summaries):
    observations = []
    for summary in summaries:
        location = f'{summary["phase"]} / {summary["role"]} / {summary["target"]}'
        if summary["waiting_max"] is not None and summary["waiting_max"] > 0:
            observations.append({"kind": "排队", "value": summary["waiting_max"], "phase": summary["phase"],
                                 "text": f'{location} 等待队列峰值为 {summary["waiting_max"]:.4g}。'})
        if summary["deferred_max"] is not None and summary["deferred_max"] > 0:
            observations.append({"kind": "调度容量", "value": summary["deferred_max"], "phase": summary["phase"],
                                 "text": f'{location} deferred 峰值为 {summary["deferred_max"]:.4g}；可与同一时刻的 batch、KV 和 step wait 联查。'})
        if summary["kv_peak"] is not None:
            observations.append({"kind": "KV Cache", "value": summary["kv_peak"], "phase": summary["phase"],
                                 "text": f'{location} KV Cache 使用率峰值为 {summary["kv_peak"]:.2%}。'})
        if summary["step_wait_p99"] is not None:
            observations.append({"kind": "Step 等待", "value": summary["step_wait_p99"], "phase": summary["phase"],
                                 "text": f'{location} model wait P99 为 {summary["step_wait_p99"]:.3f} ms（{summary["steps"]} 个 step）。'})
        for scope, prefix in summary["prefix"].items():
            if prefix["rate"] is not None:
                observations.append({"kind": "Prefix Cache", "value": prefix["queries"], "phase": summary["phase"],
                                     "text": f'{location} {scope} 命中率 {prefix["rate"]:.2%}（hits={prefix["hits"]:.0f}, queries={prefix["queries"]:.0f}）。'})
    return sorted(observations, key=lambda item: item["value"], reverse=True)[:40]


def _find_aisbench_csv(directory, explicit=None):
    if explicit:
        return Path(explicit)
    candidates = [directory / "aisbench_result.csv", directory.parent / "aisbench_result.csv",
                  directory.parent.parent / "aisbench_result.csv"]
    return next((path for path in candidates if path.exists()), None)


def build_analysis(monitor_dir, aisbench_csv=None):
    directory = Path(monitor_dir)
    if directory.is_file():
        directory = directory.parent
    metric_rows = _read_csv(directory / "metrics.csv")
    batch_metric_rows, batch_rows = _read_csv(directory / "batch_metrics.csv"), _read_csv(directory / "batch_steps.csv")
    prefix_rows, error_rows = _read_csv(directory / "prefix_cache_hit_rate.csv"), _read_csv(directory / "scrape_errors.csv")
    metadata = {}
    if (directory / "metadata.json").exists():
        with (directory / "metadata.json").open(encoding="utf-8") as source:
            metadata = json.load(source)
    all_metric_rows = metric_rows + batch_metric_rows
    series = _series_payload(all_metric_rows)
    phases = sorted({row.get("phase", "unknown") for row in all_metric_rows + batch_rows})
    targets = sorted({(row.get("role", "unknown"), row.get("target", row.get("source", "unknown")))
                      for row in all_metric_rows + batch_rows})
    aisbench_path = _find_aisbench_csv(directory, aisbench_csv)
    summaries = _build_summaries(metric_rows, batch_rows, prefix_rows, error_rows)
    return {
        "schema_version": 1, "source_dir": str(directory.resolve()), "metadata": metadata,
        "overview": {"phases": phases, "phase_durations": _phase_durations(metadata, all_metric_rows),
                     "targets": [{"role": role, "target": target} for role, target in targets],
                     "sample_cycles": metadata.get("sample_cycles", 0),
                     "scrape_failures": metadata.get("scrape_failures", len(error_rows)),
                     "metric_series": len(series), "batch_steps": len(batch_rows),
                     "batch_requests": len(_read_csv(directory / "batch_requests.csv"))},
        "series": series, "summaries": summaries, "distributions": _build_distributions(batch_rows),
        "hotspots": _build_hotspots(batch_rows, metric_rows), "observations": _build_observations(summaries),
        "aisbench": {"path": str(aisbench_path) if aisbench_path else None,
                     "rows": _read_csv(aisbench_path)[-50:] if aisbench_path else []},
    }


def generate_html_report(metrics_csv, output_html, aisbench_csv=None):
    """Backward-compatible entry point; accepts metrics.csv or a monitor directory."""
    analysis = build_analysis(metrics_csv, aisbench_csv)
    output_path = Path(output_html)
    with output_path.with_name("performance_analysis.json").open("w", encoding="utf-8") as output:
        json.dump(analysis, output, indent=2, ensure_ascii=False)
    payload = json.dumps(analysis, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    with output_path.open("w", encoding="utf-8") as output:
        output.write(DASHBOARD_HTML.replace("__DATA__", payload))
    return str(output_path)


def main():
    parser = argparse.ArgumentParser(description="Generate an AISBench performance analysis dashboard")
    parser.add_argument("input", help="monitor output directory or metrics.csv")
    parser.add_argument("--output", default=None)
    parser.add_argument("--aisbench-result", default=None)
    args = parser.parse_args()
    directory = Path(args.input).parent if Path(args.input).is_file() else Path(args.input)
    print(generate_html_report(args.input, args.output or str(directory / "monitor_report.html"), args.aisbench_result))


if __name__ == "__main__":
    main()
