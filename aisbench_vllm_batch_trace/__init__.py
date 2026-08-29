"""Optional vLLM general plugin for per-engine-step batch tracing.

The plugin is inert unless ``AISBENCH_BATCH_TRACE_DIR`` is set.  When enabled,
it wraps EngineCore's existing iteration-details context and sends compact step
records to a background JSONL writer.  No device tensor is inspected and no
NPU synchronization is introduced.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import logging
import os
import queue
import socket
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any


LOGGER = logging.getLogger(__name__)
TRACE_DIR_ENV = "AISBENCH_BATCH_TRACE_DIR"
REQUEST_ID_MODE_ENV = "AISBENCH_BATCH_TRACE_REQUEST_ID_MODE"
REQUEST_ID_SALT_ENV = "AISBENCH_BATCH_TRACE_REQUEST_ID_SALT"
SAMPLE_EVERY_N_ENV = "AISBENCH_BATCH_TRACE_SAMPLE_EVERY_N"
QUEUE_SIZE_ENV = "AISBENCH_BATCH_TRACE_QUEUE_SIZE"
FLUSH_EVERY_N_ENV = "AISBENCH_BATCH_TRACE_FLUSH_EVERY_N"
MAX_REQUESTS_ENV = "AISBENCH_BATCH_TRACE_MAX_REQUESTS_PER_STEP"

_WRITER = None
_WRITER_LOCK = threading.Lock()
_TRACE_ERROR_LOGGED = False


def _positive_int_env(name: str, default: int) -> int:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    value = int(raw_value)
    if value <= 0:
        raise ValueError(f"{name} must be greater than zero, got {value}")
    return value


class AsyncJsonlWriter:
    def __init__(self, output_dir: str) -> None:
        path = Path(output_dir).expanduser().resolve()
        path.mkdir(parents=True, exist_ok=True)
        hostname = socket.gethostname().replace(os.sep, "_")
        self.path = path / f"batch_trace_{hostname}_{os.getpid()}.jsonl"
        self.queue = queue.Queue(maxsize=_positive_int_env(QUEUE_SIZE_ENV, 8192))
        self.flush_every_n = _positive_int_env(FLUSH_EVERY_N_ENV, 100)
        self.dropped_records = 0
        self._closed = False
        self._thread = threading.Thread(
            target=self._write_loop,
            name="aisbench-batch-trace-writer",
            daemon=True,
        )
        self._thread.start()
        atexit.register(self.close)
        LOGGER.info("AISBench batch trace enabled: %s", self.path)

    def submit(self, record: dict[str, Any]) -> None:
        if self._closed:
            return
        try:
            self.queue.put_nowait(record)
        except queue.Full:
            self.dropped_records += 1
            if self.dropped_records == 1 or self.dropped_records % 1000 == 0:
                LOGGER.warning(
                    "AISBench batch trace queue full; dropped records=%d",
                    self.dropped_records,
                )

    def _write_loop(self) -> None:
        pending_since_flush = 0
        with self.path.open("a", encoding="utf-8") as output:
            while not self._closed or not self.queue.empty():
                try:
                    record = self.queue.get(timeout=0.2)
                except queue.Empty:
                    if pending_since_flush:
                        output.flush()
                        pending_since_flush = 0
                    continue
                output.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
                output.write("\n")
                self.queue.task_done()
                pending_since_flush += 1
                if pending_since_flush >= self.flush_every_n:
                    output.flush()
                    pending_since_flush = 0
            output.write(
                json.dumps(
                    {
                        "schema_version": 1,
                        "record_type": "writer_summary",
                        "timestamp_ns": time.time_ns(),
                        "dropped_records": self.dropped_records,
                    },
                    separators=(",", ":"),
                )
            )
            output.write("\n")
            output.flush()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._thread.join(timeout=5.0)
        if self._thread.is_alive():
            LOGGER.warning("AISBench batch trace writer did not drain before shutdown")


def _get_writer() -> AsyncJsonlWriter:
    global _WRITER
    if _WRITER is None:
        with _WRITER_LOCK:
            if _WRITER is None:
                _WRITER = AsyncJsonlWriter(os.environ[TRACE_DIR_ENV])
    return _WRITER


def _log_trace_error_once(error: Exception) -> None:
    global _TRACE_ERROR_LOGGED
    if _TRACE_ERROR_LOGGED:
        return
    _TRACE_ERROR_LOGGED = True
    LOGGER.exception(
        "AISBench batch tracing failed and has been disabled for this process: %s",
        error,
    )


def _request_id(request_id: str, mode: str) -> str | None:
    if mode == "omit":
        return None
    if mode == "raw":
        return request_id
    if mode != "hash":
        raise ValueError(
            f"{REQUEST_ID_MODE_ENV} must be one of hash/raw/omit, got {mode!r}"
        )
    salt = os.getenv(REQUEST_ID_SALT_ENV, "")
    return hashlib.sha256((salt + request_id).encode("utf-8")).hexdigest()[:16]


def _parallel_identity(engine_core: Any) -> dict[str, Any]:
    parallel_config = getattr(getattr(engine_core, "vllm_config", None), "parallel_config", None)
    return {
        "data_parallel_rank": getattr(parallel_config, "data_parallel_rank", None),
        "data_parallel_rank_local": getattr(parallel_config, "data_parallel_rank_local", None),
    }


def _queue_size(scheduler: Any, name: str) -> int:
    value = getattr(scheduler, name, ())
    try:
        return len(value)
    except TypeError:
        return 0


def build_step_record(
    engine_core: Any,
    scheduler_output: Any,
    step_index: int,
    model_wait_elapsed_ms: float,
) -> dict[str, Any]:
    request_id_mode = os.getenv(REQUEST_ID_MODE_ENV, "hash").lower()
    max_requests = _positive_int_env(MAX_REQUESTS_ENV, 4096)
    is_dummy = scheduler_output is None
    new_request_ids = {
        request.req_id for request in getattr(scheduler_output, "scheduled_new_reqs", ())
    }
    cached_requests = getattr(scheduler_output, "scheduled_cached_reqs", None)
    spec_tokens = getattr(scheduler_output, "scheduled_spec_decode_tokens", {})

    requests = []
    context_requests = 0
    context_tokens = 0
    generation_requests = 0
    generation_tokens = 0
    truncated_requests = 0
    scheduled_tokens = getattr(scheduler_output, "num_scheduled_tokens", {})
    for index, (req_id, num_tokens) in enumerate(scheduled_tokens.items()):
        is_context = req_id in new_request_ids
        if not is_context and cached_requests is not None:
            is_context = bool(cached_requests.is_context_phase(req_id))
        phase = "context" if is_context else "generation"
        if is_context:
            context_requests += 1
            context_tokens += num_tokens
        else:
            generation_requests += 1
            generation_tokens += num_tokens

        if index >= max_requests:
            truncated_requests += 1
            continue
        request_record = {
            "phase": phase,
            "scheduled_tokens": num_tokens,
            "speculative_tokens": len(spec_tokens.get(req_id, ())),
        }
        transformed_id = _request_id(req_id, request_id_mode)
        if transformed_id is not None:
            request_record["request_id"] = transformed_id
        requests.append(request_record)

    scheduler = getattr(engine_core, "scheduler", None)
    record = {
        "schema_version": 1,
        "record_type": "engine_step",
        "timestamp_ns": time.time_ns(),
        "monotonic_ns": time.monotonic_ns(),
        "hostname": socket.gethostname(),
        "pid": os.getpid(),
        "step_index": step_index,
        "is_dummy": is_dummy,
        "model_wait_elapsed_ms": round(model_wait_elapsed_ms, 6),
        "num_requests": len(scheduled_tokens),
        "total_scheduled_tokens": getattr(
            scheduler_output, "total_num_scheduled_tokens", sum(scheduled_tokens.values())
        ),
        "context_requests": context_requests,
        "context_tokens": context_tokens,
        "generation_requests": generation_requests,
        "generation_tokens": generation_tokens,
        "running_queue_size": _queue_size(scheduler, "running"),
        "waiting_queue_size": _queue_size(scheduler, "waiting"),
        "skipped_waiting_queue_size": _queue_size(scheduler, "skipped_waiting"),
        "request_id_mode": request_id_mode,
        "requests_truncated": truncated_requests,
        "requests": requests,
        **_parallel_identity(engine_core),
    }
    return record


def register() -> None:
    """vLLM ``general_plugins`` entry point."""
    if not os.getenv(TRACE_DIR_ENV):
        return

    from vllm.v1.engine.core import EngineCore

    if getattr(EngineCore, "_aisbench_batch_trace_installed", False):
        return

    original_capture = EngineCore.capture_iteration_details
    sample_every_n = _positive_int_env(SAMPLE_EVERY_N_ENV, 1)

    @contextmanager
    def capture_iteration_details_with_batch_trace(self, scheduler_output):
        started_ns = time.perf_counter_ns()
        with original_capture(self, scheduler_output) as iteration_details:
            yield iteration_details
        step_index = getattr(self, "_aisbench_batch_trace_step_index", 0)
        self._aisbench_batch_trace_step_index = step_index + 1
        if step_index % sample_every_n:
            return
        elapsed_ms = (time.perf_counter_ns() - started_ns) / 1_000_000
        try:
            _get_writer().submit(
                build_step_record(self, scheduler_output, step_index, elapsed_ms)
            )
        except Exception as error:
            # Observability must never fail the inference engine's hot path.
            _log_trace_error_once(error)

    EngineCore.capture_iteration_details = capture_iteration_details_with_batch_trace
    EngineCore._aisbench_batch_trace_installed = True
