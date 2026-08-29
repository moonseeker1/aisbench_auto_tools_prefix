import csv
import json
import os
import sys
import tempfile
import types
import unittest
from contextlib import contextmanager
from unittest.mock import patch

from aisbench_vllm_batch_trace import build_step_record, register
from batch_trace_report import build_report


class FakeRequestData:
    def __init__(self, req_id):
        self.req_id = req_id


class FakeCachedRequests:
    def __init__(self, context_ids):
        self.context_ids = set(context_ids)

    def is_context_phase(self, req_id):
        return req_id in self.context_ids


class FakeSchedulerOutput:
    scheduled_new_reqs = [FakeRequestData("new-request")]
    scheduled_cached_reqs = FakeCachedRequests({"chunked-request"})
    num_scheduled_tokens = {
        "new-request": 128,
        "chunked-request": 64,
        "decode-request": 1,
    }
    total_num_scheduled_tokens = 193
    scheduled_spec_decode_tokens = {"decode-request": [10, 11]}


class FakeParallelConfig:
    data_parallel_rank = 2
    data_parallel_rank_local = 1


class FakeConfig:
    parallel_config = FakeParallelConfig()


class FakeScheduler:
    running = [1, 2, 3]
    waiting = [4, 5]
    skipped_waiting = [6]


class FakeEngineCore:
    vllm_config = FakeConfig()
    scheduler = FakeScheduler()


class BatchTraceTest(unittest.TestCase):
    @patch.dict(os.environ, {"AISBENCH_BATCH_TRACE_REQUEST_ID_MODE": "hash"}, clear=False)
    def test_build_step_record_contains_real_batch_composition(self):
        record = build_step_record(FakeEngineCore(), FakeSchedulerOutput(), 7, 12.3456)
        self.assertEqual(record["step_index"], 7)
        self.assertFalse(record["is_dummy"])
        self.assertEqual(record["num_requests"], 3)
        self.assertEqual(record["context_requests"], 2)
        self.assertEqual(record["context_tokens"], 192)
        self.assertEqual(record["generation_requests"], 1)
        self.assertEqual(record["generation_tokens"], 1)
        self.assertEqual(record["data_parallel_rank"], 2)
        self.assertEqual(record["requests"][2]["speculative_tokens"], 2)
        self.assertNotEqual(record["requests"][0]["request_id"], "new-request")

    def test_build_dummy_step_record(self):
        record = build_step_record(FakeEngineCore(), None, 8, 3.2)
        self.assertTrue(record["is_dummy"])
        self.assertEqual(record["num_requests"], 0)
        self.assertEqual(record["requests"], [])

    def test_general_plugin_wraps_engine_core(self):
        class FakeWriter:
            def __init__(self):
                self.records = []

            def submit(self, record):
                self.records.append(record)

        class PluginEngineCore(FakeEngineCore):
            @contextmanager
            def capture_iteration_details(self, _scheduler_output):
                yield None

        core_module = types.ModuleType("vllm.v1.engine.core")
        core_module.EngineCore = PluginEngineCore
        fake_writer = FakeWriter()
        fake_modules = {
            "vllm": types.ModuleType("vllm"),
            "vllm.v1": types.ModuleType("vllm.v1"),
            "vllm.v1.engine": types.ModuleType("vllm.v1.engine"),
            "vllm.v1.engine.core": core_module,
        }
        with (
            patch.dict(sys.modules, fake_modules),
            patch.dict(os.environ, {"AISBENCH_BATCH_TRACE_DIR": "unused"}, clear=False),
            patch("aisbench_vllm_batch_trace._get_writer", return_value=fake_writer),
        ):
            register()
            engine_core = PluginEngineCore()
            with engine_core.capture_iteration_details(FakeSchedulerOutput()):
                pass
        self.assertEqual(len(fake_writer.records), 1)
        self.assertEqual(fake_writer.records[0]["num_requests"], 3)

    def test_trace_failure_does_not_escape_engine_loop(self):
        class PluginEngineCore(FakeEngineCore):
            @contextmanager
            def capture_iteration_details(self, _scheduler_output):
                yield None

        core_module = types.ModuleType("vllm.v1.engine.core")
        core_module.EngineCore = PluginEngineCore
        fake_modules = {
            "vllm": types.ModuleType("vllm"),
            "vllm.v1": types.ModuleType("vllm.v1"),
            "vllm.v1.engine": types.ModuleType("vllm.v1.engine"),
            "vllm.v1.engine.core": core_module,
        }
        with (
            patch.dict(sys.modules, fake_modules),
            patch.dict(os.environ, {"AISBENCH_BATCH_TRACE_DIR": "unused"}, clear=False),
            patch("aisbench_vllm_batch_trace._get_writer", side_effect=OSError("read-only")),
            patch("aisbench_vllm_batch_trace._log_trace_error_once") as log_error,
        ):
            register()
            engine_core = PluginEngineCore()
            with engine_core.capture_iteration_details(FakeSchedulerOutput()):
                pass
        log_error.assert_called_once()

    def test_report_aligns_steps_and_requests_to_aisbench_phase(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            metadata_path = os.path.join(temp_dir, "metadata.json")
            trace_path = os.path.join(temp_dir, "trace.jsonl")
            with open(metadata_path, "w", encoding="utf-8") as output:
                json.dump(
                    {
                        "phase_boundaries": [
                            {
                                "phase": "normal_round_1",
                                "start_time_ns": 1_000_000_000,
                                "end_time_ns": 2_000_000_000,
                            }
                        ]
                    },
                    output,
                )
            base_record = build_step_record(FakeEngineCore(), FakeSchedulerOutput(), 7, 12.3456)
            with open(trace_path, "w", encoding="utf-8") as output:
                output.write(json.dumps({**base_record, "timestamp_ns": 1_500_000_000}) + "\n")
                output.write(json.dumps({**base_record, "timestamp_ns": 2_500_000_000}) + "\n")
                output.write(
                    json.dumps(
                        {
                            "schema_version": 1,
                            "record_type": "writer_summary",
                            "timestamp_ns": 3_000_000_000,
                            "dropped_records": 0,
                        }
                    )
                    + "\n"
                )

            manifest = build_report(
                metadata_path,
                [f"prefill/p0-dp0={trace_path}"],
                temp_dir,
            )
            self.assertEqual(manifest["matched_steps"], 1)
            self.assertEqual(manifest["unmatched_steps"], 1)
            with open(os.path.join(temp_dir, "batch_steps.csv"), newline="", encoding="utf-8") as source:
                steps = list(csv.DictReader(source))
            self.assertEqual(len(steps), 1)
            self.assertEqual(steps[0]["phase"], "normal_round_1")
            self.assertEqual(steps[0]["source"], "p0-dp0")
            with open(os.path.join(temp_dir, "batch_requests.csv"), newline="", encoding="utf-8") as source:
                requests = list(csv.DictReader(source))
            self.assertEqual(len(requests), 3)
            self.assertTrue(os.path.exists(os.path.join(temp_dir, "batch_report.html")))


if __name__ == "__main__":
    unittest.main()
