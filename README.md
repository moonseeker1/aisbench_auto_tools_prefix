# aisbench_auto_tools_prefix

pr合入联系张睿滢

# 最新更新（2026/8/14）
1、并发获取vllm metrics信息
2、优化prefix cache命中率计算和日志存储
3、优化前缀数据集测试逻辑

# 适用场景

1、模型性能测试

2、prefix cache性能测试

3、指定gsm8k格式数据集的性能测试，如medium2

4、指定gsm8k格式数据集的精度测试

5、利用本工具生成数据集

# 使用方法

进入带[aisbench](https://github.com/AISBench/benchmark)的环境，下载本工具（mindie/vllm镜像均已打包aisbench） -> 修改本工具的config.py -> 运行python命令

## 一、修改config.py

**注：脚本会自动生成数据集，需先创建存放生成数据集的文件夹，eg：mkdir /mnt/path_to_store_dataset**

```
# 数据集文件夹路径，需可访问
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

# 如果使用稳态测试请将该字段设置为 "stable_stage"
DEFAULT_PERFORMANCE_TEST = "default_perf"

# aisbench输出日志保存路径
OUTPUT_DIR = "./outputs/default"

# 各节点信息，格式为 ["{ip}:{port}"]
# 用于查询vllm metrics计算各个dp域的prefix cache命中率，不配置默认为HOST_IP:HOST_PORT
# PD分离场景请填写各个节点的IP和对应dp域的port
# POD_INFO = ["141.xx.xx.11:8000","141.xx.xx.12:8000"]
POD_INFO = []
```

## 二、参数详解

`python3 aisbench_test.py --help`可查看所有参数

| 参数名| type |释义 |
| --- | --- | --- |
| --input_len | int|输入长度|
| --output_len | int|输出长度 |
| --data_num | int | 数据集条数 |
| --concurrency | int |系统最大并发数 |
| --request_rate | int |请求频率，默认0  |
| --test_type | str |text or stream，测试流式or非流式，默认流式即stream |
| --dataset | str | 数据集路径，可指定测试数据集，仅限gsm8k格式 |
| --repeat | int | 单条命令的测试次数，默认值1，注：数据采集功能只能采集最后一次测试数据 |
| --enable_think | bool | DeepSeek V3.1模型开启think功能，默认值false |
| --test_accuracy | bool | 测试精度，仅支持gsm8k数据集，默认值false |
| --npu_num | int | npu卡数，用于计算单卡吞吐，默认值1 |
| --dataset_type| str | normal or prefix_cache，一般数据集or带前缀数据集，默认值normal|
| --prefix_num | int | 前缀个数，默认值1 |
| --repeat_rate| str | 数据集前缀重复率，默认值0.5，支持格式：百分比如 "50%" 或小数如 "0.5" |
| --prefix_test| bool | 是否在全量数据集测试前，先测试一遍前缀，默认值false|
| --seed| int | 随机种子，仅适用生成带前缀数据集，不同seed生成的随机token不重复，默认值1 |
| --dp| int | dp域数量，默认值1 ，保证模型推理时前缀会预热到每个dp域上|
| --length_mean | int|输入长度均值|
| --length_std | int|输入长度标准差|
| --length_min | int|输入长度最小值|
| --length_max | int|输入长度最大值|

### ※ 数据集生成逻辑

前缀：随机挑选一条未使用的GSM8K数据，重复/截取到输入长度input_len

后缀：随机挑选一条GSM8K数据（可能重复），重复/截取到固定长度

完整数据集 = 前缀 + 3个随机token（--seed控制） + 后缀

### ※ 前缀数据集结构说明

1、前缀重复率50%：指每条请求的前50%能在kv cache中命中

```
# 数据集示例
abc123
abc456
abc789
...
```

2、前缀个数：指前缀种类

```
# 前缀重复率50%，2个前缀数据集示例
abc123
def456
abc789
def!@#
...
```

3、随机种子seed：seed不同则生成的随机token不同

```
# 前缀重复率50%，前缀个数1，不同seed的数据集示例

# seed=1
${prefix_data1}qwe${suffix_data1}
${prefix_data1}rty${suffix_data2}
...

# seed=2
${prefix_data2}!@#${suffix_data1}
${prefix_data2}%^&${suffix_data2}
...
```

## 三、命令示例

**注：测试prefix cache功能需先预热前缀，保证跑完整数据集时存在命中**

1、测试2k/2k不带前缀的gsm8k数据集性能

`
python3 aisbench_test.py --input_len 2048 --output_len 2048 --data_num 160 --concurrency 40 --request_rate 10
`

2、测试2k/2k不带前缀的gsm8k数据集性能，开启**思考模式**

`
python3 aisbench_test.py --input_len 2048 --output_len 2048 --data_num 160 --concurrency 40 --request_rate 10 --enable_think
`

3、测试2k/2k带前缀的gsm8k数据集性能，前缀个数1，数据集前缀重复率50%，dp 2，**先预热前缀**

`
python3 aisbench_test.py --input_len 2048 --output_len 2048 --data_num 160 --concurrency 40 --request_rate 10 --dataset_type prefix_cache --repeat_rate 0.5 --prefix_test --dp 2
`

4、测试2k/2k带前缀的gsm8k数据集性能，前缀个数3，数据集前缀重复率73%，不预热前缀直接跑完整数据集

`
python3 aisbench_test.py --input_len 2048 --output_len 2048 --data_num 160 --concurrency 40 --request_rate 10 --dataset_type prefix_cache --repeat_rate 73% --seed 200 --prefix_num 3
`

5、测试8k~128k**不定长**，平均32k，带前缀的gsm8k数据集性能，数据集前缀重复率90%，dp 2，**先预热前缀**

`
python3 aisbench_test.py --input_len 32768 --output_len 300 --data_num 32 --concurrency 8 --request_rate 0 --dataset_type prefix_cache --repeat_rate 90% --prefix_test --dp 2 --length_mean 32768 --length_std 49152 --length_min 8192 --length_max 131072
`

6、测试指定数据集性能（仅限**gsm8k**格式）

`
python3 aisbench_test.py --dataset "/mnt/path_to_dataset/medium2.jsonl" --output_len 20 --concurrency 1024
`

7、测试指定数据集精度（仅限**gsm8k**格式）

`
python3 aisbench_test.py --dataset "/mnt/path_to_dataset/precision_dataset.jsonl" --output_len 1024 --concurrency 64 --request_rate 4 --test_accuracy
`

## 四、结果获取

1、性能结果获取（暂未支持精度结果获取，需在日志中查看）：
`aisbench_result.csv`

2、当前命令aisbench日志：
`aisbench.log`

3、已运行命令的aisbench日志：
`aisbench_all.log` 或者 `outputs/default/时间戳/aisbench.log`

4、命中率获取：
见打屏日志

# FAQ（常见问题）

## 1、出现ERROR日志：生成数据集失败，请清空picked ids

解决方案：删除picked_ids.txt文件

## 2、加载tokenizer报错

解决方案：检查当前transformers版本是否适配模型，如GLM5需更新mindie/vllm镜像内transformers版本

## 3、ais_bench: error: unrecognized arguments: --num-warmups

解决方案：修改aisbench_test.py，搜索并删除 `--num-warmups 0`

※ `--num-warmups`参数为aisbench最新版本功能，使用时需配置为0，详情参考[aisbench github](https://github.com/AISBench/benchmark)官网，文档路径：docs/source_zh_cn/base_tutorials/all_params/cli_args.md

## 4、常用shell固定并发测试脚本

```
bs=(1 8 16 24 32 40 48 56)
for i in ${bs[@]}
do
        python3 aisbench_test.py --input_len 8192 --output_len 1 --data_num $(($i * 4)) --concurrency $i --request_rate 0 --dataset_type prefix_cache --repeat_rate 0.5  --seed $i --prefix_num 1 --prefix_test
done
```

## 5、打屏不显示prefix cache命中率信息

只有开启--prefix_test才会打印命中率信息，其余情况可参考【2）b.发送curl命令】在测试前后分别发送curl命令获取metrics信息，自行计算命中率，计算公式如下：

hit rate = (第二次查询prefix_cache_hits - 第一次查询prefix_cache_hits) / (第二次查询prefix_cache_queries - 第一次查询prefix_cache_queries)

------------解决方案分界线------------

1）检查config.py里的POD_INFO是否配置正确。

PD混部：配置主节点的IP和PORT。

PD分离：单开prefix cache时，配置P节点的IP和对应DP域的PORT；开启池化时，配置每个节点的IP和对应DP域的PORT

2）按照以下步骤手动验证是否能正确获取vllm metrics信息

a. 关闭proxy代理
```
unset http_proxy
unset https_proxy
```
b. 发送curl命令
```
curl -s http://{ip_address}:{port}/metrics | grep prefix
```
正常情况返回vllm:prefix_cache_queries和vllm:prefix_cache_hits信息

# 五、压测期间持续监控（监控增强版）

本版本可以在每一轮 AISBench 执行前、执行中和执行后采集 Prometheus 指标。多个 endpoint 并发抓取，单个 endpoint 每个采样周期只请求一次 `/metrics`。

## 1、安装依赖

```bash
pip3 install -r requirements.txt
```

## 2、最小试跑

不指定 `--monitor-target` 时，优先使用 `config.py` 的 `MONITOR_TARGETS`，其次复用 `POD_INFO`，最后使用 `HOST_IP:HOST_PORT`。

先不运行 AISBench，仅采集 30 秒查看 HTML 监控效果：

```bash
python3 monitor_only.py \
  --target 'prefill/p0-dp0=http://10.0.0.11:8000/metrics' \
  --target 'decode/d0-dp0=http://10.0.0.21:8000/metrics' \
  --duration 30 \
  --interval 1
```

结束后打开命令输出目录中的 `monitor_report.html`。

确认采集正常后，在 AISBench 命令上增加 `--monitor`：

```bash
python3 aisbench_test.py \
  --input_len 1024 \
  --output_len 128 \
  --data_num 32 \
  --concurrency 8 \
  --monitor \
  --monitor-interval 1
```

## 3、PD 分离、多 DP 和 NPU Exporter

目标格式是 `ROLE/NAME=URL`。请配置每个 P/D 服务进程实际暴露 `/metrics` 的地址，不要只配置负载均衡器 VIP。

```bash
python3 aisbench_test.py \
  --input_len 4096 \
  --output_len 512 \
  --data_num 256 \
  --concurrency 64 \
  --monitor \
  --monitor-interval 1 \
  --monitor-target 'prefill/p0-dp0=http://10.0.0.11:8000/metrics' \
  --monitor-target 'prefill/p0-dp1=http://10.0.0.11:8001/metrics' \
  --monitor-target 'decode/d0-dp0=http://10.0.0.21:8000/metrics' \
  --monitor-target 'decode/d0-dp1=http://10.0.0.21:8001/metrics' \
  --npu-monitor-target 'node-p0=http://10.0.0.11:8082/metrics' \
  --npu-monitor-target 'node-d0=http://10.0.0.21:8082/metrics'
```

也可以在 `config.py` 中持久配置：

```python
MONITOR_TARGETS = [
    {"name": "p0-dp0", "role": "prefill", "url": "http://10.0.0.11:8000/metrics"},
    {"name": "d0-dp0", "role": "decode", "url": "http://10.0.0.21:8000/metrics"},
]

NPU_MONITOR_TARGETS = [
    {"name": "node-p0", "role": "device", "url": "http://10.0.0.11:8082/metrics"},
    {"name": "node-d0", "role": "device", "url": "http://10.0.0.21:8082/metrics"},
]
```

## 4、输出文件

每次执行会生成独立目录：`monitor_outputs/monitor_YYYYMMDD_HHMMSS_microseconds/`。

| 文件 | 内容 |
| --- | --- |
| `metrics.csv` | 完整时间序列，包含 phase、target、role、engine 等标签 |
| `summary.csv` | 每个阶段/目标/指标的 first、last、delta、min、max、reset 次数 |
| `prefix_cache_hit_rate.csv` | 各阶段、P/D、DP engine 的本地/外部 Prefix Cache 命中率 |
| `metadata.json` | 采样配置、目标列表、采样周期数和失败次数 |
| `scrape_errors.csv` | endpoint 超时、连接失败等采集错误 |
| `monitor_report.html` | 无外部依赖的性能分析仪表盘，联查 phase、P/D、DP、队列、KV、Batch 和 NPU 指标 |
| `performance_analysis.json` | 从上述 CSV 解析出的结构化统计、分位数、热点和观察结果，便于二次分析 |
| `aisbench_integrated_reports.json` | 每个 AISBench phase 对应的原生 Plotly 集成报告路径 |

`phase` 会区分 `normal_round_1`、`normal_round_2`、`prefix_warmup`、`prefix_full` 等测试阶段。

报告会在监控结束时自动生成。页面提供：

- phase、P/D 角色和单个 DP 实例三级筛选；
- running / waiting / deferred、KV Cache、Batch 构成、Step token 与等待时间的联动趋势；
- Batch size、调度 token 和 model wait 的 P50/P90/P99 分布；
- 多 DP 对比表、Prefix Cache 命中率、采集错误和阻塞热点；
- NPU Exporter 指标选择器、任意 Prometheus 指标探索器；
- 自动读取附近的 `aisbench_result.csv` 并在同一页面展示压测结果。

同时，脚本会定位 AISBench 本轮输出目录中的 `*_plot.html`，保留 AISBench 原有的“请求时间线 + 客户端并发”Plotly 图，在同一页面下方追加服务端采集视图，并生成：

```text
<dataset>_plot_monitor.html
```

追加部分使用与 AISBench 原报告一致的 Plotly 缩放、平移、悬停和图片下载交互。工具会读取 AISBench `*_details.jsonl` 的首请求单调时钟，与监控 phase 的单调时钟边界自动对齐；请求图与调度队列、KV Cache、Batch、Step wait、NPU 图因此使用同一相对时间轴。缩放一个图时会同步其他图，便于定位“某批请求变慢时服务端发生了什么”。旧数据缺少时间锚点时，报告会明确标记为从 phase 启动时刻计时。每轮 AISBench 与集成报告的对应关系记录在监控目录的 `aisbench_integrated_reports.json`。

已有采集目录也可以离线重新解析，不需要重新压测：

```bash
python3 monitor_report.py monitor_outputs/monitor_20260829_120000_000000

# aisbench_result.csv 不在监控目录附近时显式指定
python3 monitor_report.py monitor_outputs/monitor_20260829_120000_000000 \
  --aisbench-result /data/results/aisbench_result.csv
```

安装 wheel 后等价命令为 `aisbench-performance-report <monitor目录>`。

也可以手工把已有监控目录嵌入 AISBench 原生报告：

```bash
aisbench-integrate-report \
  --plot outputs/default/<timestamp>/performances/<model>/<dataset>_plot.html \
  --monitor-dir monitor_outputs/monitor_<timestamp> \
  --phase normal_round_1
```

该命令不会覆盖 AISBench 原始 HTML，而是生成同目录的 `*_plot_monitor.html`。

默认只保存调度队列、KV Cache、Prefix Cache、请求时延、KV connector 和常用 NPU 指标。采集指定指标：

```bash
python3 aisbench_test.py ... --monitor \
  --monitor-metric 'vllm:num_requests_*' \
  --monitor-metric 'vllm:kv_cache_usage_perc' \
  --monitor-metric 'npu_chip_info_*'
```

调试时可使用 `--monitor-all-metrics` 保存 endpoint 暴露的全部指标；生产压测不建议长期使用，以免输出文件过大。

# 六、查看每个 engine step 中的具体请求

这一能力通过独立的 vLLM `general_plugins` 插件实现，不修改 vLLM 或 vLLM-Ascend 核心源码。插件默认不工作，只有设置 `AISBENCH_BATCH_TRACE_DIR` 后才开始记录。

## 1、在每个 vLLM/vLLM-Ascend 服务容器安装插件

将本目录放入服务容器，然后执行：

```bash
pip3 install -e /path/to/aisbench_auto_tools_monitor
```

也可以只复制构建好的 wheel 到服务容器：

```bash
pip3 install aisbench_auto_tools_monitor-0.3.0-py3-none-any.whl
```

启动服务前配置：

```bash
export AISBENCH_BATCH_TRACE_DIR=/var/log/vllm-batch-trace
export AISBENCH_BATCH_TRACE_REQUEST_ID_MODE=hash

vllm serve ...
```

如果已经显式设置 `VLLM_PLUGINS`，需要把 `aisbench_batch_trace` 追加到原有逗号分隔列表中；没有设置时不需要配置。

```bash
export VLLM_PLUGINS="${VLLM_PLUGINS:+${VLLM_PLUGINS},}aisbench_batch_trace"
```

每个 EngineCore 进程生成独立文件：

```text
/var/log/vllm-batch-trace/batch_trace_<hostname>_<pid>.jsonl
```

每个 step 包含：

- DP rank、step index、模型等待时间
- context/prefill 请求数与 token 数
- generation/decode 请求数与 token 数
- running/waiting/skipped-waiting 队列大小
- 每个请求的 ID、阶段、本 step 调度 token 数、speculative token 数
- DP dummy iteration

request ID 默认保存 16 位 SHA-256 摘要。调试环境需要原始 ID 时可配置：

```bash
export AISBENCH_BATCH_TRACE_REQUEST_ID_MODE=raw
```

`raw` 可能包含业务请求标识，不建议在共享或生产环境使用。也可以设置为 `omit` 完全不保存 ID。

## 2、和 AISBench 测试阶段对齐

监控版会在 `metadata.json` 保存每轮 AISBench 的纳秒级开始/结束时间。压测完成后，将各服务节点 JSONL 拷到分析机：

```bash
python3 batch_trace_report.py \
  --metadata monitor_outputs/monitor_20260829_120000_000000/metadata.json \
  --trace 'prefill/p0-dp0=/data/traces/p0-dp0/*.jsonl' \
  --trace 'decode/d0-dp0=/data/traces/d0-dp0/*.jsonl'
```

如果 trace 目录通过共享存储挂载到 AISBench 节点，也可以在压测命令中直接配置，测试结束后会自动生成 batch 报告：

```bash
python3 aisbench_test.py ... \
  --monitor \
  --monitor-target 'prefill/p0-dp0=http://10.0.0.11:8000/metrics' \
  --batch-trace 'prefill/p0-dp0=/shared/traces/p0-dp0/*.jsonl' \
  --batch-trace 'decode/d0-dp0=/shared/traces/d0-dp0/*.jsonl'
```

确保 AISBench 节点与服务节点通过 NTP/chrony 同步时钟，否则跨机器时间窗口可能错位。

生成：

| 文件 | 内容 |
| --- | --- |
| `batch_steps.csv` | 每个 engine step 的 batch 规模、耗时和队列状态 |
| `batch_requests.csv` | 每个 step 内的逐请求明细 |
| `batch_metrics.csv` | 可视化使用的 batch 时间序列 |
| `batch_report.html` | Batch 专项性能仪表盘；同时会刷新主 `monitor_report.html`，加入 step 级分析 |
| `batch_trace_manifest.json` | 匹配/未匹配 step、解析错误及丢弃记录数 |

## 3、控制性能开销

插件不会读取设备 Tensor，不会触发 NPU→CPU 同步；JSON 序列化和文件写入在后台线程执行。Scheduler 热路径仍需构造请求明细，高并发长测时可降低采样率：

```bash
# 每 5 个 engine step 记录一次
export AISBENCH_BATCH_TRACE_SAMPLE_EVERY_N=5

# 每个 step 最多写 1024 个请求，超出部分只计入聚合值
export AISBENCH_BATCH_TRACE_MAX_REQUESTS_PER_STEP=1024

# 后台队列容量
export AISBENCH_BATCH_TRACE_QUEUE_SIZE=8192
```

性能对比时建议先用 `SAMPLE_EVERY_N=5` 观察，再用短时间 `SAMPLE_EVERY_N=1` 捕获完整 batch。最终报告会显示后台队列是否丢弃过记录。
