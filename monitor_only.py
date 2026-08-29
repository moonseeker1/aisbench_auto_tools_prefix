"""Run the metrics collector without launching AISBench."""

import argparse
import logging
import time

from metrics_monitor import MetricsMonitor, parse_target_spec


def parse_arguments():
    parser = argparse.ArgumentParser(description="Sample vLLM/NPU metrics and generate an HTML report")
    parser.add_argument("--target", action="append", default=[], metavar="ROLE/NAME=URL", required=True)
    parser.add_argument("--npu-target", action="append", default=[], metavar="NAME=URL")
    parser.add_argument("--duration", type=float, default=60.0, help="monitor duration in seconds")
    parser.add_argument("--interval", type=float, default=1.0, help="sample interval in seconds")
    parser.add_argument("--timeout", type=float, default=5.0, help="HTTP timeout in seconds")
    parser.add_argument("--output", default="./monitor_outputs", help="output root directory")
    parser.add_argument("--metric", action="append", default=[], metavar="PATTERN")
    parser.add_argument("--all-metrics", action="store_true", default=False)
    return parser.parse_args()


def main():
    args = parse_arguments()
    if args.duration <= 0:
        raise ValueError("duration must be greater than zero")
    targets = [parse_target_spec(spec, kind="vllm") for spec in args.target]
    targets.extend(parse_target_spec(spec, kind="npu") for spec in args.npu_target)
    monitor = MetricsMonitor(
        targets=targets,
        output_root=args.output,
        interval_seconds=args.interval,
        timeout_seconds=args.timeout,
        metric_patterns=args.metric,
        collect_all=args.all_metrics,
    )
    deadline = time.monotonic() + args.duration
    try:
        monitor.start("monitor_only")
        while time.monotonic() < deadline:
            time.sleep(min(0.5, max(0.0, deadline - time.monotonic())))
    except KeyboardInterrupt:
        logging.info("monitor interrupted by user")
    finally:
        monitor.close()
    print(f"Monitoring output: {monitor.output_dir}")
    print(f"HTML report: {monitor.output_dir}/monitor_report.html")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    main()
