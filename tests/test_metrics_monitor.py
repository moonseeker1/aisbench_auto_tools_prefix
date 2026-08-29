import csv
import json
import os
import tempfile
import time
import unittest
from unittest.mock import patch

from metrics_monitor import (
    MetricsMonitor,
    MetricsTarget,
    normalize_metrics_url,
    parse_prometheus_text,
    parse_target_spec,
)


SAMPLE_METRICS = """
# HELP vllm:num_requests_running Number of running requests.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="demo"} 3
vllm:num_requests_waiting_by_reason{engine="0",model_name="demo",reason="deferred"} 7
vllm:prefix_cache_queries_total{engine="0",model_name="demo"} 100
vllm:prefix_cache_hits_total{engine="0",model_name="demo"} 80
python_gc_objects_collected_total{generation="0"} 99
"""


class FakeResponse:
    text = SAMPLE_METRICS

    def raise_for_status(self):
        return None


class MetricsMonitorTest(unittest.TestCase):
    def test_parse_prometheus_text(self):
        samples = list(parse_prometheus_text(SAMPLE_METRICS))
        self.assertEqual(samples[0][0], "vllm:num_requests_running")
        self.assertEqual(samples[0][1]["engine"], "0")
        self.assertEqual(samples[0][2], 3.0)

    def test_target_notation_and_url_normalization(self):
        target = parse_target_spec("prefill/p0-dp0=127.0.0.1:8000")
        self.assertEqual(target.role, "prefill")
        self.assertEqual(target.name, "p0-dp0")
        self.assertEqual(target.url, "http://127.0.0.1:8000/metrics")
        self.assertEqual(
            normalize_metrics_url("http://127.0.0.1:8082/custom_metrics"),
            "http://127.0.0.1:8082/custom_metrics",
        )

    @patch("metrics_monitor.requests.get", return_value=FakeResponse())
    def test_monitor_writes_phase_samples_and_summary(self, _mock_get):
        with tempfile.TemporaryDirectory() as temp_dir:
            monitor = MetricsMonitor(
                targets=[
                    MetricsTarget(
                        name="p0-dp0",
                        role="prefill",
                        kind="vllm",
                        url="http://127.0.0.1:8000/metrics",
                    )
                ],
                output_root=temp_dir,
                interval_seconds=0.02,
                timeout_seconds=0.1,
            )
            monitor.start("normal_round_1")
            time.sleep(0.05)
            monitor.stop()
            output_dir = monitor.output_dir
            monitor.close()

            with open(os.path.join(output_dir, "metrics.csv"), newline="", encoding="utf-8") as source:
                rows = list(csv.DictReader(source))
            self.assertGreaterEqual(len(rows), 8)
            self.assertTrue(all(row["phase"] == "normal_round_1" for row in rows))
            self.assertTrue(all(row["target"] == "p0-dp0" for row in rows))
            self.assertNotIn("python_gc_objects_collected_total", {row["metric"] for row in rows})

            with open(os.path.join(output_dir, "summary.csv"), newline="", encoding="utf-8") as source:
                summary = list(csv.DictReader(source))
            prefix_rows = [row for row in summary if row["metric"] == "vllm:prefix_cache_hits_total"]
            self.assertEqual(len(prefix_rows), 1)
            self.assertEqual(float(prefix_rows[0]["delta"]), 0.0)

            with open(
                os.path.join(output_dir, "prefix_cache_hit_rate.csv"), newline="", encoding="utf-8"
            ) as source:
                hit_rates = list(csv.DictReader(source))
            self.assertEqual(len(hit_rates), 1)
            self.assertEqual(hit_rates[0]["valid"], "false")

            with open(os.path.join(output_dir, "metadata.json"), encoding="utf-8") as source:
                metadata = json.load(source)
            self.assertEqual(metadata["status"], "complete")
            self.assertGreaterEqual(metadata["sample_cycles"], 2)
            self.assertEqual(len(metadata["phase_boundaries"]), 1)
            self.assertEqual(metadata["phase_boundaries"][0]["phase"], "normal_round_1")
            self.assertIsNotNone(metadata["phase_boundaries"][0]["end_time_ns"])
            self.assertIsNotNone(metadata["phase_boundaries"][0]["start_monotonic_ns"])
            self.assertIsNotNone(metadata["phase_boundaries"][0]["end_monotonic_ns"])
            self.assertTrue(os.path.exists(os.path.join(output_dir, "monitor_report.html")))
            self.assertTrue(os.path.exists(os.path.join(output_dir, "performance_analysis.json")))


if __name__ == "__main__":
    unittest.main()
