import csv
import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest

from aisbench_html_report import (
    BEGIN_MARKER,
    find_performance_plots,
    integrate_plot,
    latest_exp_folder,
)


METRIC_FIELDS = (
    "timestamp_utc", "elapsed_seconds", "phase", "target", "role",
    "kind", "endpoint", "metric", "labels", "value",
)


class AISBenchHtmlReportTest(unittest.TestCase):
    def _monitor_fixture(self, directory):
        with open(os.path.join(directory, "metrics.csv"), "w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=METRIC_FIELDS)
            writer.writeheader()
            for phase, value in (("normal_round_1", 4), ("normal_round_2", 99)):
                writer.writerow({"timestamp_utc": "", "elapsed_seconds": 0.5, "phase": phase,
                                 "target": "d0-dp0", "role": "decode", "kind": "vllm",
                                 "endpoint": "metrics", "metric": "vllm:num_requests_waiting",
                                 "labels": "{}", "value": value})
        with open(os.path.join(directory, "metadata.json"), "w", encoding="utf-8") as output:
            json.dump({"phase_boundaries": [{"phase": "normal_round_1",
                       "start_monotonic_ns": 1_000_000_000_000}]}, output)

    def test_latest_exp_folder_uses_last_entry_and_strips_ansi(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            log_path = os.path.join(temp_dir, "aisbench.log")
            with open(log_path, "w", encoding="utf-8") as output:
                output.write("Current exp folder: /data/old\n")
                output.write("\x1b[32mCurrent exp folder: /data/new\x1b[0m\n")
            self.assertEqual(latest_exp_folder(log_path), "/data/new")
            offset = len("Current exp folder: /data/old\n".encode())
            self.assertEqual(latest_exp_folder(log_path, offset), "/data/new")

    def test_integrates_monitor_section_and_preserves_original_plot(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            self._monitor_fixture(temp_dir)
            plot_path = os.path.join(temp_dir, "syntheticdataset_plot.html")
            with open(plot_path, "w", encoding="utf-8") as output:
                output.write("<html><body><div><div class='plotly-graph-div'>AISBench plot</div></div></body></html>")
            with open(os.path.join(temp_dir, "syntheticdataset_details.jsonl"), "w", encoding="utf-8") as output:
                output.write(json.dumps({"time_points": [1000.25, 1000.5]}) + "\n")
            result = integrate_plot(plot_path, temp_dir, "normal_round_1")
            with open(result, encoding="utf-8") as source:
                document = source.read()
            self.assertIn("AISBench plot", document)
            self.assertIn("AISBench 服务端性能采集", document)
            self.assertIn("normal_round_1", document)
            self.assertNotIn('"phase":"normal_round_2"', document)
            self.assertIn('"mode":"first_request"', document)
            self.assertIn('"points":[[0.25,4.0]]', document)
            self.assertEqual(document.count(BEGIN_MARKER), 1)
            node = shutil.which("node")
            if node:
                script = re.search(r"<script>([\s\S]+)</script>", document).group(1)
                syntax_check = subprocess.run(
                    [node, "--check", "-"], input=script, text=True,
                    capture_output=True, check=False,
                )
                self.assertEqual(syntax_check.returncode, 0, syntax_check.stderr)

    def test_plot_discovery_skips_traffic_and_generated_monitor_reports(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            for name in ("demo_plot.html", "demo_plot_monitor.html", "demo_rps_distribution_plot.html"):
                open(os.path.join(temp_dir, name), "w", encoding="utf-8").close()
            plots = find_performance_plots(temp_dir)
            self.assertEqual([path.name for path in plots], ["demo_plot.html"])


if __name__ == "__main__":
    unittest.main()
