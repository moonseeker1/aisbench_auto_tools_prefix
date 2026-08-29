# 数据集文件夹路径，需可访问(请使用绝对路径)
DATASET_PATH = "/home/dataset"

# aisbench 工作路径, 为 git clone aisbench 后得到的 benchmark 目录的绝对路径
# 可通过命令 `pip show ais-bench-benchmark` 查询location
WORK_PATH = "/home/benchmark"

# 服务化配置的模型名称
MODEL_NAME = "ds"
# 模型权重路径, 用于读取 tokenizer
MODEL_PATH = "/home/weights/model_weights"
# 请求目的 IP
HOST_IP = "141.xx.xx.xx"
# 请求目的端口
HOST_PORT = "8004"

## 鉴权信息
API_KEY = ""

# 如果使用稳态测试请将该字段设置为 "stable_stage"
DEFAULT_PERFORMANCE_TEST = "default_perf"

# aisbench输出日志保存路径
OUTPUT_DIR = "./outputs/default"

# 各节点信息，格式为 ["{ip}:{port}"]
# 用于查询vllm metrics计算各个dp域的prefix cache命中率，不配置默认为HOST_IP:HOST_PORT
# PD分离场景请填写各个节点的IP和对应dp域的port
# POD_INFO = ["141.xx.xx.11:8000","141.xx.xx.12:8000"]
POD_INFO = []

# 压测期间持续采集配置。命令行传入 --monitor-target 时会覆盖 MONITOR_TARGETS。
# role 建议在 PD 分离场景填写为 prefill/decode，name 在同一 kind 下必须唯一。
# MONITOR_TARGETS = [
#     {"name": "p0-dp0", "role": "prefill", "url": "http://141.xx.xx.11:8000/metrics"},
#     {"name": "d0-dp0", "role": "decode", "url": "http://141.xx.xx.12:8000/metrics"},
# ]
MONITOR_TARGETS = []

# Ascend NPU Exporter endpoints，例如 http://141.xx.xx.11:8082/metrics。
# NPU_MONITOR_TARGETS = [
#     {"name": "node0", "role": "device", "url": "http://141.xx.xx.11:8082/metrics"},
# ]
NPU_MONITOR_TARGETS = []

MONITOR_INTERVAL_SECONDS = 1.0
MONITOR_TIMEOUT_SECONDS = 5.0
MONITOR_OUTPUT_DIR = "./monitor_outputs"

# 留空时使用 metrics_monitor.py 中针对 vLLM/NPU 的默认指标白名单。
# 这里支持 shell 风格通配符，例如 ["vllm:*", "npu_chip_info_*"]。
MONITOR_METRICS = []
