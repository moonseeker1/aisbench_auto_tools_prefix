import csv
import json
import os
import tempfile
import unittest

from monitor_report import build_analysis, generate_html_report


METRIC_FIELDS = (
    "timestamp_utc", "elapsed_seconds", "phase", "target", "role",
    "kind", "endpoint", "metric", "labels", "value",
)


class MonitorReportTest(unittest.TestCase):
    def _write_csv(self, path, fields, rows):
        with open(path, "w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    def test_analysis_combines_metrics_batch_prefix_and_aisbench(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            metric_rows = []
            for elapsed, running, waiting, kv in ((0, 2, 0, 0.2), (1, 8, 5, 0.75), (2, 6, 3, 0.6)):
                for metric, value, labels in (
                    ("vllm:num_requests_running", running, "{}"),
                    ("vllm:num_requests_waiting", waiting, "{}"),
                    ("vllm:num_requests_waiting_by_reason", waiting, '{"reason":"deferred"}'),
                    ("vllm:kv_cache_usage_perc", kv, "{}"),
                ):
                    metric_rows.append({"timestamp_utc": "", "elapsed_seconds": elapsed,
                                        "phase": "normal_round_1", "target": "d0-dp0",
                                        "role": "decode", "kind": "vllm", "endpoint": "metrics",
                                        "metric": metric, "labels": labels, "value": value})
            self._write_csv(os.path.join(temp_dir, "metrics.csv"), METRIC_FIELDS, metric_rows)

            batch_fields = ("phase", "source", "role", "timestamp_ns", "hostname", "pid",
                            "data_parallel_rank", "data_parallel_rank_local", "step_index", "is_dummy",
                            "model_wait_elapsed_ms", "num_requests", "total_scheduled_tokens",
                            "context_requests", "context_tokens", "generation_requests", "generation_tokens",
                            "running_queue_size", "waiting_queue_size", "skipped_waiting_queue_size",
                            "requests_truncated")
            batch_rows = []
            for index, wait in enumerate((1, 2, 10, 20)):
                batch_rows.append({"phase": "normal_round_1", "source": "d0-dp0", "role": "decode",
                                   "timestamp_ns": 1_000_000_000 + index, "hostname": "host", "pid": 1,
                                   "data_parallel_rank": 0, "data_parallel_rank_local": 0, "step_index": index,
                                   "is_dummy": 0, "model_wait_elapsed_ms": wait, "num_requests": index + 1,
                                   "total_scheduled_tokens": (index + 1) * 64, "context_requests": 1,
                                   "context_tokens": 63, "generation_requests": index,
                                   "generation_tokens": index, "running_queue_size": index + 1,
                                   "waiting_queue_size": index, "skipped_waiting_queue_size": 0,
                                   "requests_truncated": 0})
            self._write_csv(os.path.join(temp_dir, "batch_steps.csv"), batch_fields, batch_rows)
            self._write_csv(os.path.join(temp_dir, "batch_requests.csv"), ("request_id",),
                            ({"request_id": "a"}, {"request_id": "b"}))
            prefix_fields = ("phase", "target", "role", "kind", "scope", "labels",
                             "queries_delta", "hits_delta", "hit_rate", "valid")
            self._write_csv(os.path.join(temp_dir, "prefix_cache_hit_rate.csv"), prefix_fields, ({
                "phase": "normal_round_1", "target": "d0-dp0", "role": "decode", "kind": "vllm",
                "scope": "hbm", "labels": "{}", "queries_delta": 100, "hits_delta": 80,
                "hit_rate": 0.8, "valid": "true",
            },))
            self._write_csv(os.path.join(temp_dir, "scrape_errors.csv"), ("phase", "target"), ())
            with open(os.path.join(temp_dir, "metadata.json"), "w", encoding="utf-8") as output:
                json.dump({"sample_cycles": 3, "phase_boundaries": [{"phase": "normal_round_1",
                           "start_time_ns": 1_000_000_000, "end_time_ns": 4_000_000_000}]}, output)
            self._write_csv(os.path.join(temp_dir, "aisbench_result.csv"), ("qps", "TTFT avg"),
                            ({"qps": 12.3, "TTFT avg": 45.6},))

            analysis = build_analysis(temp_dir)
            summary = analysis["summaries"][0]
            self.assertEqual(summary["waiting_max"], 5)
            self.assertEqual(summary["deferred_max"], 5)
            self.assertEqual(summary["prefix"]["hbm"]["rate"], 0.8)
            self.assertGreater(summary["step_wait_p99"], 19)
            self.assertEqual(analysis["overview"]["batch_requests"], 2)
            self.assertEqual(len(analysis["distributions"]), 3)
            self.assertEqual(analysis["aisbench"]["rows"][0]["qps"], "12.3")

            report_path = os.path.join(temp_dir, "monitor_report.html")
            generate_html_report(temp_dir, report_path)
            self.assertTrue(os.path.exists(os.path.join(temp_dir, "performance_analysis.json")))
            with open(report_path, encoding="utf-8") as source:
                report = source.read()
            self.assertIn("性能分析仪表盘", report)
            self.assertIn("阻塞热点", report)
            self.assertIn("d0-dp0", report)


if __name__ == "__main__":
    unittest.main()
