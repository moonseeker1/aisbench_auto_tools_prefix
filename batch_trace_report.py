"""Align vLLM batch trace JSONL files with AISBench monitor phases."""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from pathlib import Path

from monitor_report import generate_html_report


STEP_FIELDS = (
    "phase",
    "source",
    "role",
    "timestamp_ns",
    "hostname",
    "pid",
    "data_parallel_rank",
    "data_parallel_rank_local",
    "step_index",
    "is_dummy",
    "model_wait_elapsed_ms",
    "num_requests",
    "total_scheduled_tokens",
    "context_requests",
    "context_tokens",
    "generation_requests",
    "generation_tokens",
    "running_queue_size",
    "waiting_queue_size",
    "skipped_waiting_queue_size",
    "requests_truncated",
)

REQUEST_FIELDS = STEP_FIELDS[:10] + (
    "request_id",
    "request_phase",
    "scheduled_tokens",
    "speculative_tokens",
)

BATCH_METRICS = (
    "model_wait_elapsed_ms",
    "is_dummy",
    "num_requests",
    "total_scheduled_tokens",
    "context_requests",
    "context_tokens",
    "generation_requests",
    "generation_tokens",
    "running_queue_size",
    "waiting_queue_size",
    "skipped_waiting_queue_size",
)


def parse_trace_spec(spec: str):
    if "=" not in spec:
        return "unknown", Path(spec).name, spec
    target_id, pattern = spec.split("=", 1)
    role = "unknown"
    name = target_id
    if "/" in target_id:
        role, name = target_id.split("/", 1)
    return role or "unknown", name or Path(pattern).name, pattern


def phase_for_timestamp(timestamp_ns: int, boundaries):
    for boundary in boundaries:
        end_time_ns = boundary.get("end_time_ns")
        if end_time_ns is None:
            continue
        if int(boundary["start_time_ns"]) <= timestamp_ns <= int(end_time_ns):
            return boundary["phase"], int(boundary["start_time_ns"])
    return None, None


def _base_row(record, phase, role, source):
    return {
        "phase": phase,
        "source": source,
        "role": role,
        **{field: record.get(field) for field in STEP_FIELDS[3:]},
    }


def build_report(metadata_path: str, trace_specs, output_dir: str | None = None):
    with open(metadata_path, encoding="utf-8") as source:
        metadata = json.load(source)
    boundaries = metadata.get("phase_boundaries", [])
    if not boundaries:
        raise ValueError("monitor metadata contains no completed phase boundaries")

    destination = Path(output_dir or os.path.dirname(os.path.abspath(metadata_path)))
    destination.mkdir(parents=True, exist_ok=True)
    trace_sources = []
    for spec in trace_specs:
        role, source_name, pattern = parse_trace_spec(spec)
        matches = sorted(glob.glob(pattern))
        if not matches:
            raise FileNotFoundError(f"batch trace pattern matched no files: {pattern}")
        trace_sources.extend((role, source_name, path) for path in matches)

    step_path = destination / "batch_steps.csv"
    request_path = destination / "batch_requests.csv"
    metrics_path = destination / "batch_metrics.csv"
    matched_steps = 0
    unmatched_steps = 0
    invalid_lines = 0
    writer_summaries = []

    with (
        step_path.open("w", newline="", encoding="utf-8") as step_file,
        request_path.open("w", newline="", encoding="utf-8") as request_file,
        metrics_path.open("w", newline="", encoding="utf-8") as metrics_file,
    ):
        step_writer = csv.DictWriter(step_file, fieldnames=STEP_FIELDS)
        request_writer = csv.DictWriter(request_file, fieldnames=REQUEST_FIELDS)
        metrics_writer = csv.DictWriter(
            metrics_file,
            fieldnames=(
                "timestamp_utc",
                "elapsed_seconds",
                "phase",
                "target",
                "role",
                "kind",
                "endpoint",
                "metric",
                "labels",
                "value",
            ),
        )
        step_writer.writeheader()
        request_writer.writeheader()
        metrics_writer.writeheader()

        for role, source_name, trace_path in trace_sources:
            with open(trace_path, encoding="utf-8") as trace_file:
                for line in trace_file:
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        invalid_lines += 1
                        continue
                    if record.get("record_type") == "writer_summary":
                        writer_summaries.append(
                            {"source": source_name, "path": trace_path, **record}
                        )
                        continue
                    if record.get("record_type") != "engine_step":
                        continue
                    timestamp_ns = int(record["timestamp_ns"])
                    phase, phase_start_ns = phase_for_timestamp(timestamp_ns, boundaries)
                    if phase is None:
                        unmatched_steps += 1
                        continue
                    matched_steps += 1
                    step_row = _base_row(record, phase, role, source_name)
                    step_writer.writerow(step_row)

                    request_base = {field: step_row.get(field) for field in STEP_FIELDS[:10]}
                    for request in record.get("requests", ()):
                        request_writer.writerow(
                            {
                                **request_base,
                                "request_id": request.get("request_id", ""),
                                "request_phase": request.get("phase"),
                                "scheduled_tokens": request.get("scheduled_tokens"),
                                "speculative_tokens": request.get("speculative_tokens"),
                            }
                        )

                    labels = json.dumps(
                        {
                            "hostname": record.get("hostname"),
                            "pid": record.get("pid"),
                            "data_parallel_rank": record.get("data_parallel_rank"),
                            "data_parallel_rank_local": record.get("data_parallel_rank_local"),
                        },
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                    elapsed_seconds = (timestamp_ns - phase_start_ns) / 1_000_000_000
                    for metric_name in BATCH_METRICS:
                        value = record.get(metric_name)
                        if value is None:
                            continue
                        if isinstance(value, bool):
                            value = int(value)
                        metrics_writer.writerow(
                            {
                                "timestamp_utc": "",
                                "elapsed_seconds": f"{elapsed_seconds:.9f}",
                                "phase": phase,
                                "target": source_name,
                                "role": role,
                                "kind": "batch_trace",
                                "endpoint": trace_path,
                                "metric": f"batch:{metric_name}",
                                "labels": labels,
                                "value": value,
                            }
                        )

    report_path = destination / "batch_report.html"
    generate_html_report(str(metrics_path), str(report_path))
    # Refresh the primary dashboard now that step-level data is available.
    generate_html_report(str(destination), str(destination / "monitor_report.html"))
    manifest = {
        "metadata": os.path.abspath(metadata_path),
        "trace_sources": [
            {"role": role, "source": source, "path": os.path.abspath(path)}
            for role, source, path in trace_sources
        ],
        "matched_steps": matched_steps,
        "unmatched_steps": unmatched_steps,
        "invalid_lines": invalid_lines,
        "writer_summaries": writer_summaries,
        "outputs": {
            "steps": str(step_path),
            "requests": str(request_path),
            "metrics": str(metrics_path),
            "html": str(report_path),
        },
    }
    with (destination / "batch_trace_manifest.json").open("w", encoding="utf-8") as output:
        json.dump(manifest, output, indent=2, ensure_ascii=False)
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Align vLLM batch traces with AISBench phases")
    parser.add_argument("--metadata", required=True, help="monitor metadata.json")
    parser.add_argument(
        "--trace",
        action="append",
        required=True,
        metavar="ROLE/NAME=GLOB",
        help="batch trace source; repeat for multiple P/D or DP nodes",
    )
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    manifest = build_report(args.metadata, args.trace, args.output)
    print(json.dumps(manifest["outputs"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
