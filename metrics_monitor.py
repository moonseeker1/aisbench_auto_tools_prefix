"""Continuous Prometheus metrics collection for AISBench runs.

The collector intentionally has no Prometheus client dependency.  It reads the
standard text exposition format returned by vLLM and Ascend NPU Exporter and
writes a long-form CSV that can be inspected directly or imported into pandas.
"""

from __future__ import annotations

import csv
import fnmatch
import json
import logging
import math
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import urlparse

import requests


DEFAULT_VLLM_METRICS = (
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
    "vllm:num_requests_waiting_by_reason",
    "vllm:kv_cache_usage_perc",
    "vllm:prefix_cache_queries*",
    "vllm:prefix_cache_hits*",
    "vllm:external_prefix_cache_queries*",
    "vllm:external_prefix_cache_hits*",
    "vllm:iteration_tokens_total*",
    "vllm:prompt_tokens_total",
    "vllm:generation_tokens_total",
    "vllm:request_*",
    "vllm:e2e_request_latency_seconds*",
    "vllm:time_to_first_token_seconds*",
    "vllm:time_per_output_token_seconds*",
    "vllm:nixl_*",
    "vllm:kv_connector_*",
    "vllm:mooncake_*",
    "mooncake_*",
)

DEFAULT_NPU_METRICS = (
    "machine_*npu*",
    "npu_chip_info_*",
    "npu_utilization*",
    "npu_memory*",
    "npu_hbm*",
    "npu_power*",
    "npu_temperature*",
    "container_npu*",
)

_SAMPLE_RE = re.compile(
    r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)"
    r"(?:\{(?P<labels>.*)\})?\s+"
    r"(?P<value>[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|[-+]?Inf|NaN)"
    r"(?:\s+\d+)?$"
)
_LABEL_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:\\.|[^"\\])*)"')


@dataclass(frozen=True)
class MetricsTarget:
    name: str
    url: str
    role: str = "unknown"
    kind: str = "vllm"


@dataclass
class MetricStats:
    first: float
    last: float
    minimum: float
    maximum: float
    samples: int = 1
    resets: int = 0

    def update(self, value: float) -> None:
        if value < self.last:
            self.resets += 1
        self.last = value
        self.minimum = min(self.minimum, value)
        self.maximum = max(self.maximum, value)
        self.samples += 1


def _unescape_label(value: str) -> str:
    return value.replace(r"\n", "\n").replace(r'\"', '"').replace(r"\\", "\\")


def parse_prometheus_text(text: str) -> Iterable[Tuple[str, Dict[str, str], float]]:
    """Yield metric name, labels and value from Prometheus text exposition."""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _SAMPLE_RE.match(line)
        if match is None:
            continue
        try:
            value = float(match.group("value"))
        except ValueError:
            continue
        labels_text = match.group("labels") or ""
        labels = {
            key: _unescape_label(label_value)
            for key, label_value in _LABEL_RE.findall(labels_text)
        }
        yield match.group("name"), labels, value


def normalize_metrics_url(value: str) -> str:
    value = value.strip()
    if "://" not in value:
        value = "http://" + value
    parsed = urlparse(value)
    if not parsed.hostname or not parsed.port:
        raise ValueError(f"metrics target must include host and port: {value}")
    if parsed.path in ("", "/"):
        value = value.rstrip("/") + "/metrics"
    return value


def parse_target_spec(spec: str, kind: str = "vllm") -> MetricsTarget:
    """Parse ROLE/NAME=URL, NAME=URL, or URL target notation."""
    if "=" in spec:
        target_id, url = spec.split("=", 1)
    else:
        target_id, url = "", spec

    role = "unknown"
    name = target_id.strip()
    if "/" in name:
        role, name = name.split("/", 1)

    normalized_url = normalize_metrics_url(url)
    if not name:
        parsed = urlparse(normalized_url)
        name = f"{parsed.hostname}-{parsed.port}"
    return MetricsTarget(name=name, role=role or "unknown", url=normalized_url, kind=kind)


def targets_from_config(items: Sequence[object], kind: str = "vllm") -> List[MetricsTarget]:
    targets: List[MetricsTarget] = []
    for item in items:
        if isinstance(item, str):
            targets.append(parse_target_spec(item, kind=kind))
            continue
        if not isinstance(item, Mapping):
            raise TypeError(f"monitor target must be a string or mapping, got: {type(item)!r}")
        url = str(item.get("url") or item.get("endpoint") or "")
        if not url:
            raise ValueError(f"monitor target has no url/endpoint: {item!r}")
        normalized_url = normalize_metrics_url(url)
        parsed = urlparse(normalized_url)
        targets.append(
            MetricsTarget(
                name=str(item.get("name") or f"{parsed.hostname}-{parsed.port}"),
                role=str(item.get("role") or "unknown"),
                kind=str(item.get("kind") or kind),
                url=normalized_url,
            )
        )
    return targets


class MetricsMonitor:
    """Sample multiple metrics endpoints concurrently during benchmark phases."""

    CSV_FIELDS = (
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
    )

    def __init__(
        self,
        targets: Sequence[MetricsTarget],
        output_root: str,
        interval_seconds: float = 1.0,
        timeout_seconds: float = 5.0,
        metric_patterns: Optional[Sequence[str]] = None,
        collect_all: bool = False,
    ) -> None:
        if not targets:
            raise ValueError("at least one metrics target is required")
        if interval_seconds <= 0:
            raise ValueError("monitor interval must be greater than zero")
        if timeout_seconds <= 0:
            raise ValueError("monitor timeout must be greater than zero")

        target_keys = {(target.name, target.kind) for target in targets}
        if len(target_keys) != len(targets):
            raise ValueError("monitor target names must be unique within each kind")

        run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.output_dir = os.path.abspath(os.path.join(output_root, f"monitor_{run_id}"))
        os.makedirs(self.output_dir, exist_ok=False)

        self.targets = list(targets)
        self.interval_seconds = interval_seconds
        self.timeout_seconds = timeout_seconds
        self.collect_all = collect_all
        self.metric_patterns = tuple(metric_patterns or ())
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._phase = ""
        self._phase_started_monotonic = 0.0
        self._run_started_utc = datetime.now(timezone.utc)
        self._sample_cycles = 0
        self._failures = 0
        self._failure_counts: Dict[str, int] = {}
        self._stats: Dict[Tuple[str, str, str, str, str, str], MetricStats] = {}
        self._phase_boundaries: List[Dict[str, object]] = []
        self._active_phase_boundary: Optional[Dict[str, object]] = None
        self._closed = False

        self._metrics_file = open(
            os.path.join(self.output_dir, "metrics.csv"), "w", newline="", encoding="utf-8"
        )
        self._metrics_writer = csv.DictWriter(self._metrics_file, fieldnames=self.CSV_FIELDS)
        self._metrics_writer.writeheader()
        self._errors_file = open(
            os.path.join(self.output_dir, "scrape_errors.csv"), "w", newline="", encoding="utf-8"
        )
        self._errors_writer = csv.DictWriter(
            self._errors_file,
            fieldnames=("timestamp_utc", "phase", "target", "endpoint", "error"),
        )
        self._errors_writer.writeheader()
        self._write_metadata(status="created")

    def _patterns_for(self, target: MetricsTarget) -> Sequence[str]:
        if self.metric_patterns:
            return self.metric_patterns
        return DEFAULT_NPU_METRICS if target.kind == "npu" else DEFAULT_VLLM_METRICS

    def _selected(self, target: MetricsTarget, metric_name: str) -> bool:
        if self.collect_all:
            return True
        return any(fnmatch.fnmatchcase(metric_name, pattern) for pattern in self._patterns_for(target))

    def _fetch_target(self, target: MetricsTarget):
        response = requests.get(
            target.url,
            # Service metrics endpoints are normally on an internal network and
            # must not inherit GitHub/Internet proxy environment variables.
            proxies={"http": "", "https": ""},
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        return target, list(parse_prometheus_text(response.text))

    @staticmethod
    def _timestamp() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="milliseconds")

    def _record_error(self, target: MetricsTarget, error: Exception) -> None:
        self._failures += 1
        count = self._failure_counts.get(target.name, 0) + 1
        self._failure_counts[target.name] = count
        self._errors_writer.writerow(
            {
                "timestamp_utc": self._timestamp(),
                "phase": self._phase,
                "target": target.name,
                "endpoint": target.url,
                "error": str(error),
            }
        )
        self._errors_file.flush()
        if count == 1 or count % 10 == 0:
            logging.warning("metrics scrape failed for %s (%s): %s", target.name, target.url, error)

    def sample_once(self) -> None:
        cycle_timestamp = self._timestamp()
        elapsed = max(0.0, time.monotonic() - self._phase_started_monotonic)
        with ThreadPoolExecutor(max_workers=len(self.targets)) as executor:
            future_targets = {
                executor.submit(self._fetch_target, target): target for target in self.targets
            }
            for future in as_completed(future_targets):
                target = future_targets[future]
                try:
                    _, samples = future.result()
                except Exception as error:
                    self._record_error(target, error)
                    continue

                for metric_name, labels, value in samples:
                    if not self._selected(target, metric_name) or not math.isfinite(value):
                        continue
                    labels_json = json.dumps(labels, sort_keys=True, ensure_ascii=False)
                    self._metrics_writer.writerow(
                        {
                            "timestamp_utc": cycle_timestamp,
                            "elapsed_seconds": f"{elapsed:.6f}",
                            "phase": self._phase,
                            "target": target.name,
                            "role": target.role,
                            "kind": target.kind,
                            "endpoint": target.url,
                            "metric": metric_name,
                            "labels": labels_json,
                            "value": repr(value),
                        }
                    )
                    key = (
                        self._phase,
                        target.name,
                        target.role,
                        target.kind,
                        metric_name,
                        labels_json,
                    )
                    stats = self._stats.get(key)
                    if stats is None:
                        self._stats[key] = MetricStats(value, value, value, value)
                    else:
                        stats.update(value)
        self._metrics_file.flush()
        self._sample_cycles += 1

    def _sampling_loop(self) -> None:
        next_sample = time.monotonic() + self.interval_seconds
        while not self._stop_event.is_set():
            wait_seconds = max(0.0, next_sample - time.monotonic())
            if self._stop_event.wait(wait_seconds):
                break
            self.sample_once()
            next_sample += self.interval_seconds

    def start(self, phase: str) -> None:
        if self._thread is not None:
            raise RuntimeError("metrics monitor is already running")
        self._phase = phase
        phase_started_monotonic_ns = time.monotonic_ns()
        self._phase_started_monotonic = phase_started_monotonic_ns / 1_000_000_000
        self._active_phase_boundary = {
            "phase": phase,
            "start_time_ns": time.time_ns(),
            "start_monotonic_ns": phase_started_monotonic_ns,
            "end_time_ns": None,
            "end_monotonic_ns": None,
        }
        self._stop_event.clear()
        # Establish a synchronous start boundary before load generation begins.
        self.sample_once()
        self._thread = threading.Thread(
            target=self._sampling_loop,
            name=f"metrics-monitor-{phase}",
            daemon=True,
        )
        self._thread.start()
        logging.info("metrics monitor started: phase=%s output=%s", phase, self.output_dir)

    def stop(self) -> None:
        if self._thread is None:
            return
        if self._active_phase_boundary is not None:
            self._active_phase_boundary["end_time_ns"] = time.time_ns()
            self._active_phase_boundary["end_monotonic_ns"] = time.monotonic_ns()
            self._phase_boundaries.append(self._active_phase_boundary)
            self._active_phase_boundary = None
        self._stop_event.set()
        self._thread.join(timeout=self.timeout_seconds + self.interval_seconds + 1)
        if self._thread.is_alive():
            logging.warning("metrics monitor thread did not stop before timeout")
        else:
            self._thread = None
            # Capture an explicit end boundary after AISBench has exited.
            self.sample_once()
        self.write_summary()
        logging.info("metrics monitor stopped: phase=%s", self._phase)

    def write_summary(self) -> None:
        summary_path = os.path.join(self.output_dir, "summary.csv")
        fields = (
            "phase",
            "target",
            "role",
            "kind",
            "metric",
            "labels",
            "samples",
            "first",
            "last",
            "delta",
            "minimum",
            "maximum",
            "resets",
        )
        with open(summary_path, "w", newline="", encoding="utf-8") as summary_file:
            writer = csv.DictWriter(summary_file, fieldnames=fields)
            writer.writeheader()
            for key, stats in sorted(self._stats.items()):
                phase, target, role, kind, metric_name, labels_json = key
                writer.writerow(
                    {
                        "phase": phase,
                        "target": target,
                        "role": role,
                        "kind": kind,
                        "metric": metric_name,
                        "labels": labels_json,
                        "samples": stats.samples,
                        "first": repr(stats.first),
                        "last": repr(stats.last),
                        "delta": repr(stats.last - stats.first),
                        "minimum": repr(stats.minimum),
                        "maximum": repr(stats.maximum),
                        "resets": stats.resets,
                    }
                )
        self._write_prefix_hit_summary()
        self._write_metadata(status="running" if self._thread else "stopped")

    def _write_prefix_hit_summary(self) -> None:
        output_path = os.path.join(self.output_dir, "prefix_cache_hit_rate.csv")
        fields = (
            "phase",
            "target",
            "role",
            "kind",
            "scope",
            "labels",
            "queries_delta",
            "hits_delta",
            "hit_rate",
            "valid",
        )
        metric_pairs = (
            (
                "hbm",
                "vllm:prefix_cache_queries_total",
                "vllm:prefix_cache_hits_total",
            ),
            (
                "external",
                "vllm:external_prefix_cache_queries_total",
                "vllm:external_prefix_cache_hits_total",
            ),
        )
        with open(output_path, "w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            for scope, query_name, hit_name in metric_pairs:
                for key, query_stats in sorted(self._stats.items()):
                    phase, target, role, kind, metric_name, labels_json = key
                    if metric_name != query_name:
                        continue
                    hit_key = (phase, target, role, kind, hit_name, labels_json)
                    hit_stats = self._stats.get(hit_key)
                    if hit_stats is None:
                        continue
                    queries_delta = query_stats.last - query_stats.first
                    hits_delta = hit_stats.last - hit_stats.first
                    valid = (
                        query_stats.resets == 0
                        and hit_stats.resets == 0
                        and queries_delta > 0
                        and 0 <= hits_delta <= queries_delta
                    )
                    writer.writerow(
                        {
                            "phase": phase,
                            "target": target,
                            "role": role,
                            "kind": kind,
                            "scope": scope,
                            "labels": labels_json,
                            "queries_delta": repr(queries_delta),
                            "hits_delta": repr(hits_delta),
                            "hit_rate": repr(hits_delta / queries_delta) if valid else "",
                            "valid": str(valid).lower(),
                        }
                    )

    def _write_metadata(self, status: str) -> None:
        metadata = {
            "status": status,
            "started_at_utc": self._run_started_utc.isoformat(timespec="seconds"),
            "updated_at_utc": self._timestamp(),
            "interval_seconds": self.interval_seconds,
            "timeout_seconds": self.timeout_seconds,
            "collect_all": self.collect_all,
            "metric_patterns": list(self.metric_patterns),
            "targets": [asdict(target) for target in self.targets],
            "sample_cycles": self._sample_cycles,
            "scrape_failures": self._failures,
            "failure_counts": self._failure_counts,
            "phase_boundaries": self._phase_boundaries,
        }
        with open(os.path.join(self.output_dir, "metadata.json"), "w", encoding="utf-8") as output:
            json.dump(metadata, output, indent=2, ensure_ascii=False)

    def close(self) -> None:
        if self._closed:
            return
        self.stop()
        self._write_metadata(status="complete")
        self._metrics_file.close()
        self._errors_file.close()
        try:
            from monitor_report import generate_html_report

            generate_html_report(
                os.path.join(self.output_dir, "metrics.csv"),
                os.path.join(self.output_dir, "monitor_report.html"),
            )
        except Exception as error:
            logging.warning("failed to generate monitor HTML report: %s", error)
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
