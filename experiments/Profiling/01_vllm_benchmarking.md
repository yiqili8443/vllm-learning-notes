# 01-vLLM Benchmarking

## Table of Contents

* [0-Hardware and Software Information](#0-hardware-and-software-information)
* [1-Start vLLM Service](#1-start-vllm-service)
* [2-Run vLLM Benchmark](#2-run-vllm-benchmark)
* [3-Compare Qwen3-0.6B-GPTQ-Int8 with Qwen3-0.6B](#3-compare-qwen3-0.6b-gptq-int8-with-qwen3-0.6b)

## 0. Hardware and Software Information

* Hardware info:
```
CPU: AMD Ryzen 7 5800H with Radeon Graphics, 16 cores, X86_64
GPU: NVIDIA GeForce RTX 3060 Laptop GPU, 6GB GDDR6
Memory: 16GB DDR4-3200
```

* Software info:
```
OS: Ubuntu 22.04.3 LTS
vLLM version: 0.10.2rc2.dev113+g305a1cc0d.cu125
Python version: 3.13.2
```

## 1. Start vLLM Service

```bash
#!/bin/bash

# 默认参数
DEFAULT_MODEL="/mnt/d/workspace/models/Qwen3-0.6B-GPTQ-Int8"
DEFAULT_PORT=8000
DEFAULT_MAX_LEN=4096
DEFAULT_GPU_UTIL=0.8

# 解析参数
while [[ $# -gt 0 ]]; do
    case $1 in
        -m|--model)
            MODEL_PATH="$2"
            shift 2
            ;;
        -p|--port)
            PORT="$2"
            shift 2
            ;;
        -l|--max-len)
            MAX_LEN="$2"
            shift 2
            ;;
        -g|--gpu-util)
            GPU_UTIL="$2"
            shift 2
            ;;
        *)
            # 未知参数，当作模型路径处理
            if [[ -z "$MODEL_PATH" ]]; then
                MODEL_PATH="$1"
            fi
            shift
            ;;
    esac
done

# 设置默认值
MODEL_PATH=${MODEL_PATH:-$DEFAULT_MODEL}
PORT=${PORT:-$DEFAULT_PORT}
MAX_LEN=${MAX_LEN:-$DEFAULT_MAX_LEN}
GPU_UTIL=${GPU_UTIL:-$DEFAULT_GPU_UTIL}

echo "启动 VLLM 服务:"
echo "模型路径: $MODEL_PATH"
echo "端口: $PORT"
echo "最大长度: $MAX_LEN"
echo "GPU利用率: $GPU_UTIL"

vllm serve $MODEL_PATH \
        --trust-remote-code \
        --max-model-len $MAX_LEN \
        --gpu_memory_utilization $GPU_UTIL \
        --port $PORT
```

> Note: use quantized model so that it can be loaded on GPU memory.

* log: 
```
(APIServer pid=18361) INFO 11-02 11:36:38 [api_server.py:2021] Starting vLLM API server 0 on http://0.0.0.0:8000
(APIServer pid=18361) INFO 11-02 11:36:38 [launcher.py:38] Available routes are:
(APIServer pid=18361) INFO 11-02 11:36:38 [launcher.py:46] Route: /openapi.json, Methods: GET, HEAD
(APIServer pid=18361) INFO 11-02 11:36:38 [launcher.py:46] Route: /docs, Methods: GET, HEAD
(APIServer pid=18361) INFO 11-02 11:36:38 [launcher.py:46] Route: /docs/oauth2-redirect, Methods: GET, HEAD
(APIServer pid=18361) INFO 11-02 11:36:38 [launcher.py:46] Route: /redoc, Methods: GET, HEAD
(APIServer pid=18361) INFO 11-02 11:36:38 [launcher.py:46] Route: /health, Methods: GET
(APIServer pid=18361) INFO 11-02 11:36:38 [launcher.py:46] Route: /load, Methods: GET
(APIServer pid=18361) INFO 11-02 11:36:38 [launcher.py:46] Route: /ping, Methods: POST
(APIServer pid=18361) INFO 11-02 11:36:38 [launcher.py:46] Route: /ping, Methods: GET
(APIServer pid=18361) INFO 11-02 11:36:38 [launcher.py:46] Route: /tokenize, Methods: POST
(APIServer pid=18361) INFO 11-02 11:36:38 [launcher.py:46] Route: /detokenize, Methods: POST
(APIServer pid=18361) INFO 11-02 11:36:38 [launcher.py:46] Route: /v1/models, Methods: GET
(APIServer pid=18361) INFO 11-02 11:36:38 [launcher.py:46] Route: /version, Methods: GET
(APIServer pid=18361) INFO 11-02 11:36:38 [launcher.py:46] Route: /v1/responses, Methods: POST
(APIServer pid=18361) INFO 11-02 11:36:38 [launcher.py:46] Route: /v1/responses/{response_id}, Methods: GET
(APIServer pid=18361) INFO 11-02 11:36:38 [launcher.py:46] Route: /v1/responses/{response_id}/cancel, Methods: POST
(APIServer pid=18361) INFO 11-02 11:36:38 [launcher.py:46] Route: /v1/messages, Methods: POST
(APIServer pid=18361) INFO 11-02 11:36:38 [launcher.py:46] Route: /v1/chat/completions, Methods: POST
(APIServer pid=18361) INFO 11-02 11:36:38 [launcher.py:46] Route: /v1/completions, Methods: POST
(APIServer pid=18361) INFO 11-02 11:36:38 [launcher.py:46] Route: /v1/embeddings, Methods: POST
(APIServer pid=18361) INFO 11-02 11:36:38 [launcher.py:46] Route: /pooling, Methods: POST
(APIServer pid=18361) INFO 11-02 11:36:38 [launcher.py:46] Route: /classify, Methods: POST
(APIServer pid=18361) INFO 11-02 11:36:38 [launcher.py:46] Route: /score, Methods: POST
(APIServer pid=18361) INFO 11-02 11:36:38 [launcher.py:46] Route: /v1/score, Methods: POST
(APIServer pid=18361) INFO 11-02 11:36:38 [launcher.py:46] Route: /v1/audio/transcriptions, Methods: POST
(APIServer pid=18361) INFO 11-02 11:36:38 [launcher.py:46] Route: /v1/audio/translations, Methods: POST
(APIServer pid=18361) INFO 11-02 11:36:38 [launcher.py:46] Route: /rerank, Methods: POST
(APIServer pid=18361) INFO 11-02 11:36:38 [launcher.py:46] Route: /v1/rerank, Methods: POST
(APIServer pid=18361) INFO 11-02 11:36:38 [launcher.py:46] Route: /v2/rerank, Methods: POST
(APIServer pid=18361) INFO 11-02 11:36:38 [launcher.py:46] Route: /scale_elastic_ep, Methods: POST
(APIServer pid=18361) INFO 11-02 11:36:38 [launcher.py:46] Route: /is_scaling_elastic_ep, Methods: POST
(APIServer pid=18361) INFO 11-02 11:36:38 [launcher.py:46] Route: /invocations, Methods: POST
(APIServer pid=18361) INFO 11-02 11:36:38 [launcher.py:46] Route: /metrics, Methods: GET
(APIServer pid=18361) INFO:     Started server process [18361]
(APIServer pid=18361) INFO:     Waiting for application startup.
(APIServer pid=18361) INFO:     Application startup complete.
```

## 2. Run vLLM Benchmark

vLLM has benchmark CLI tool for profiling. Details can be found in [vLLM Benchmark](https://docs.vllm.ai/en/latest/cli/bench/serve.html).

```bash
        -p|--port)
            PORT="$2"
            shift 2
            ;;
        --help)
            usage
            exit 0
            ;;
        *)
            echo "未知参数: $1"
            usage
            exit 1
            ;;
    esac
done

# 显示配置信息
echo "=== VLLM 基准测试配置 ==="
echo "模型路径: $MODEL_PATH"
echo "主机地址: $HOST"
echo "端口号: $PORT"
echo "=========================="
echo ""

# 检查模型路径是否存在
if [[ ! -d "$MODEL_PATH" ]]; then
    echo "警告: 模型路径 '$MODEL_PATH' 不存在或不可访问"
    read -p "是否继续? [y/N] " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# 运行基准测试
echo "启动 VLLM 基准测试..."

vllm bench serve \
        --backend vllm \
        --model "$MODEL_PATH" \
        --host "$HOST" \
        --trust-remote-code \
        --port "$PORT" \
        --endpoint /v1/completions \
        --dataset-name random \
        --random-input-len 2048 \
        --random-output-len 1024 \
        --random-prefix-len 0 \
        --ignore-eos \
        --max-concurrency 16 \
        --num-prompts 32
```

* vLLM log:

```
(APIServer pid=18361) INFO:     127.0.0.1:41640 - "POST /v1/completions HTTP/1.1" 200 OK
(APIServer pid=18361) INFO 11-02 11:43:19 [loggers.py:215] Engine 000: Avg prompt throughput: 204.8 tokens/s, Avg generation throughput: 70.1 tokens/s, Running: 1 reqs, Waiting: 0 reqs, GPU KV cache usage: 11.2%, Prefix cache hit rate: 0.0%
(APIServer pid=18361) INFO:     127.0.0.1:41640 - "POST /v1/completions HTTP/1.1" 200 OK
(APIServer pid=18361) INFO:     127.0.0.1:60732 - "POST /v1/completions HTTP/1.1" 200 OK
(APIServer pid=18361) INFO:     127.0.0.1:60746 - "POST /v1/completions HTTP/1.1" 200 OK
(APIServer pid=18361) INFO:     127.0.0.1:60758 - "POST /v1/completions HTTP/1.1" 200 OK
(APIServer pid=18361) INFO:     127.0.0.1:60762 - "POST /v1/completions HTTP/1.1" 200 OK
(APIServer pid=18361) INFO:     127.0.0.1:60776 - "POST /v1/completions HTTP/1.1" 200 OK
(APIServer pid=18361) INFO:     127.0.0.1:60780 - "POST /v1/completions HTTP/1.1" 200 OK
(APIServer pid=18361) INFO:     127.0.0.1:60786 - "POST /v1/completions HTTP/1.1" 200 OK
(APIServer pid=18361) INFO:     127.0.0.1:60792 - "POST /v1/completions HTTP/1.1" 200 OK
(APIServer pid=18361) INFO:     127.0.0.1:60798 - "POST /v1/completions HTTP/1.1" 200 OK
(APIServer pid=18361) INFO:     127.0.0.1:60810 - "POST /v1/completions HTTP/1.1" 200 OK
(APIServer pid=18361) INFO:     127.0.0.1:60816 - "POST /v1/completions HTTP/1.1" 200 OK
(APIServer pid=18361) INFO:     127.0.0.1:60820 - "POST /v1/completions HTTP/1.1" 200 OK
(APIServer pid=18361) INFO:     127.0.0.1:60834 - "POST /v1/completions HTTP/1.1" 200 OK
(APIServer pid=18361) INFO:     127.0.0.1:60850 - "POST /v1/completions HTTP/1.1" 200 OK
(APIServer pid=18361) INFO:     127.0.0.1:60862 - "POST /v1/completions HTTP/1.1" 200 OK
(APIServer pid=18361) INFO 11-02 11:43:29 [loggers.py:215] Engine 000: Avg prompt throughput: 2252.5 tokens/s, Avg generation throughput: 373.3 tokens/s, Running: 10 reqs, Waiting: 6 reqs, GPU KV cache usage: 96.4%, Prefix cache hit rate: 0.5%
(APIServer pid=18361) INFO 11-02 11:43:39 [loggers.py:215] Engine 000: Avg prompt throughput: 0.0 tokens/s, Avg generation throughput: 436.1 tokens/s, Running: 8 reqs, Waiting: 8 reqs, GPU KV cache usage: 92.9%, Prefix cache hit rate: 0.5%
(APIServer pid=18361) INFO:     127.0.0.1:41640 - "POST /v1/completions HTTP/1.1" 200 OK
(APIServer pid=18361) INFO:     127.0.0.1:60732 - "POST /v1/completions HTTP/1.1" 200 OK
(APIServer pid=18361) INFO:     127.0.0.1:60746 - "POST /v1/completions HTTP/1.1" 200 OK
(APIServer pid=18361) INFO:     127.0.0.1:60758 - "POST /v1/completions HTTP/1.1" 200 OK
(APIServer pid=18361) INFO:     127.0.0.1:60762 - "POST /v1/completions HTTP/1.1" 200 OK
(APIServer pid=18361) INFO:     127.0.0.1:60776 - "POST /v1/completions HTTP/1.1" 200 OK
(APIServer pid=18361) INFO:     127.0.0.1:60780 - "POST /v1/completions HTTP/1.1" 200 OK
(APIServer pid=18361) INFO:     127.0.0.1:60786 - "POST /v1/completions HTTP/1.1" 200 OK
(APIServer pid=18361) INFO 11-02 11:43:49 [loggers.py:215] Engine 000: Avg prompt throughput: 1638.2 tokens/s, Avg generation throughput: 370.9 tokens/s, Running: 10 reqs, Waiting: 6 reqs, GPU KV cache usage: 96.3%, Prefix cache hit rate: 0.4%
(APIServer pid=18361) INFO:     127.0.0.1:60792 - "POST /v1/completions HTTP/1.1" 200 OK
(APIServer pid=18361) INFO:     127.0.0.1:60798 - "POST /v1/completions HTTP/1.1" 200 OK
(APIServer pid=18361) INFO 11-02 11:43:59 [loggers.py:215] Engine 000: Avg prompt throughput: 0.0 tokens/s, Avg generation throughput: 445.4 tokens/s, Running: 9 reqs, Waiting: 7 reqs, GPU KV cache usage: 98.0%, Prefix cache hit rate: 0.3%
(APIServer pid=18361) INFO:     127.0.0.1:60810 - "POST /v1/completions HTTP/1.1" 200 OK
(APIServer pid=18361) INFO:     127.0.0.1:60816 - "POST /v1/completions HTTP/1.1" 200 OK
(APIServer pid=18361) INFO:     127.0.0.1:60820 - "POST /v1/completions HTTP/1.1" 200 OK
(APIServer pid=18361) INFO:     127.0.0.1:60834 - "POST /v1/completions HTTP/1.1" 200 OK
(APIServer pid=18361) INFO:     127.0.0.1:60850 - "POST /v1/completions HTTP/1.1" 200 OK
(APIServer pid=18361) INFO:     127.0.0.1:60862 - "POST /v1/completions HTTP/1.1" 200 OK
(APIServer pid=18361) INFO 11-02 11:44:09 [loggers.py:215] Engine 000: Avg prompt throughput: 2047.7 tokens/s, Avg generation throughput: 345.1 tokens/s, Running: 11 reqs, Waiting: 3 reqs, GPU KV cache usage: 95.6%, Prefix cache hit rate: 0.3%
(APIServer pid=18361) INFO 11-02 11:44:19 [loggers.py:215] Engine 000: Avg prompt throughput: 0.0 tokens/s, Avg generation throughput: 495.0 tokens/s, Running: 9 reqs, Waiting: 5 reqs, GPU KV cache usage: 96.9%, Prefix cache hit rate: 0.2%
(APIServer pid=18361) INFO 11-02 11:44:29 [loggers.py:215] Engine 000: Avg prompt throughput: 0.0 tokens/s, Avg generation throughput: 387.9 tokens/s, Running: 7 reqs, Waiting: 4 reqs, GPU KV cache usage: 85.0%, Prefix cache hit rate: 0.2%
(APIServer pid=18361) INFO 11-02 11:44:39 [loggers.py:215] Engine 000: Avg prompt throughput: 614.4 tokens/s, Avg generation throughput: 318.1 tokens/s, Running: 4 reqs, Waiting: 0 reqs, GPU KV cache usage: 44.3%, Prefix cache hit rate: 0.2%
(APIServer pid=18361) INFO 11-02 11:44:49 [loggers.py:215] Engine 000: Avg prompt throughput: 0.0 tokens/s, Avg generation throughput: 137.0 tokens/s, Running: 0 reqs, Waiting: 0 reqs, GPU KV cache usage: 0.0%, Prefix cache hit rate: 0.2%
(APIServer pid=18361) INFO 11-02 11:44:59 [loggers.py:215] Engine 000: Avg prompt throughput: 0.0 tokens/s, Avg generation throughput: 0.0 tokens/s, Running: 0 reqs, Waiting: 0 reqs, GPU KV cache usage: 0.0%, Prefix cache hit rate: 0.2%
```

* Benchmark result summary:

```
============ Serving Benchmark Result ============
Successful requests:                     32
Failed requests:                         0
Maximum request concurrency:             16
Benchmark duration (s):                  82.17
Total input tokens:                      65536
Total generated tokens:                  32768
Request throughput (req/s):              0.39
Output token throughput (tok/s):         398.77
Peak output token throughput (tok/s):    605.00
Peak concurrent requests:                22.00
Total Token throughput (tok/s):          1196.31
---------------Time to First Token----------------
Mean TTFT (ms):                          10694.96
Median TTFT (ms):                        3879.00
P99 TTFT (ms):                           23338.04
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          23.02
Median TPOT (ms):                        21.58
P99 TPOT (ms):                           36.98
---------------Inter-token Latency----------------
Mean ITL (ms):                           23.02
Median ITL (ms):                         19.83
P99 ITL (ms):                            31.43
==================================================
```

## 3. Compare Qwen3-0.6B-GPTQ-Int8 with Qwen3-0.6B

* Qwen3-0.6B Benchmark result summary:

```
============ Serving Benchmark Result ============
Successful requests:                     32
Failed requests:                         0
Maximum request concurrency:             16
Benchmark duration (s):                  84.80
Total input tokens:                      65536
Total generated tokens:                  32768
Request throughput (req/s):              0.38
Output token throughput (tok/s):         386.41
Peak output token throughput (tok/s):    531.00
Peak concurrent requests:                22.00
Total Token throughput (tok/s):          1159.24
---------------Time to First Token----------------
Mean TTFT (ms):                          13642.78
Median TTFT (ms):                        19915.30
P99 TTFT (ms):                           23833.33
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          20.73
Median TPOT (ms):                        18.82
P99 TPOT (ms):                           34.70
---------------Inter-token Latency----------------
Mean ITL (ms):                           20.73
Median ITL (ms):                         17.98
P99 ITL (ms):                            22.86
==================================================
```

* Comparison:

| | Qwen3-0.6B | Qwen3-0.6B-GPTQ-Int8 | Diff |
| --- | --- | --- | --- |
| Output token throughput (tok/s) | 386.41 | 398.77 | +3.20% |
| Peak output token throughput (tok/s) | 531.00 | 605.00 | +13.94% |
| Total Token throughput (tok/s) | 1159.24 | 1196.31 | +3.20% |
| Mean TTFT (ms) | 13642.78 | 10694.96 | +21.61% |
| Median TTFT (ms) | 19915.30 | 3879.00 | +80.52% |
| P99 TTFT (ms) | 23833.33 | 23338.04 | +2.08% |
| Mean TPOT (ms) | 20.73 | 23.02 | -11.05% |
| Median TPOT (ms) | 18.82 | 21.58 | -14.67% |
| P99 TPOT (ms) | 34.70 | 36.98 | -6.57% |
| Mean ITL (ms) | 20.73 | 23.02 | -11.05% |
| Median ITL (ms) | 17.98 | 19.83 | -10.29% |
| P99 ITL (ms) | 22.86 | 31.43 | -37.49% |

The quantized model (Qwen3-0.6B-GPTQ-Int8) has higher output/peak/total token throughput (tok/s) and smalleer TTFT (Time to First Token). The original model (Qwen3-0.6B) has smaller TPOT(Time per Output Token) and ITL(Inter-token Latency). GPTQ-Int8 has far better Median TTFT, which means the quantized  model has faster initial response time for most of the requests.

**Explaination:**

1. Better TTFT with GPTQ-Int8 model:

GPTQ-Int8 transfers the model parameters format from bfloat16 to int8, which reduces 50% of the memory usage and bandwidth consumption. As a result, the  model loading and first token generation speed are improved significantly.

2. Better TPOT with original model:

GPTQ-Int8 need quantization and dequantization operations during inference, which introduces extra computation overhead for each output token generation. Therefore, the original model has smaller TPOT and ITL.

TODO: Where did the quantization and dequantization operated in vLLM inference pipeline?

**Application preferences:**

1. Scenarios should use GPTQ-Int8 model:

* Real-time applications that require low latency for initial response, such as chatbots and interactive assistants.
* Scenarios with limited GPU memory resources, where quantized models can fit better.
* High-throughput scenarios, where the model needs to generate a large number of tokens quickly.
* High parallelism scenarios, where the model needs to generate tokens in parallel.

2. Scenarios should use original model:

* Long text generation scenarios, where the model needs to generate long sequences of text.
* Scenarios with high accuracy requirements, where the original model provides higher quality output.
* Enought GPU memory resources are available, allowing the use of the original model without memory constraints.
* Batch processing scenarios, where multiple requests can be processed together to amortize the overhead of token generation.

**Optimization suggestions:**

1. Mixed-precision inference: use bfloat16 for key layers while quantizing other layers to int8.
2. Dynamic quantization: adjust quantization levels based on input characteristics.
3. Hardware acceleration: leverage specialized hardware for int8 quantization.
4. Model architecture optimization: design models that are more quantization-friendly.