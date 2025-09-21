# Setup and build

> This tutorial is running based on wsl2 ubuntu 20.04.

## Table of Contents
- [Prerequisites](#prerequisites)
- [Build from source](#build-from-source)
- [Run vLLM](#run-vllm)
- [Setup debug environment](#setup-debug-environment)
- [Common issues](#common-issues)
- [Some tips for wsl](#some-tips-for-wsl)

## Prerequisites

1. Install NVIDIA driver and CUDA toolkit.

Verify NVIDIA driver:

```bash
root@yiqi:/mnt/d/workspace# nvidia-smi
Sat May  3 14:55:12 2025
+---------------------------------------------------------------------------------------+
| NVIDIA-SMI 545.35                 Driver Version: 546.30       CUDA Version: 12.3     |
|-----------------------------------------+----------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id        Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |         Memory-Usage | GPU-Util  Compute M. |
|                                         |                      |               MIG M. |
|=========================================+======================+======================|
|   0  NVIDIA GeForce RTX 3060 ...    On  | 00000000:01:00.0  On |                  N/A |
| N/A   45C    P8              20W /  95W |   1302MiB /  6144MiB |      9%      Default |
|                                         |                      |                  N/A |
+-----------------------------------------+----------------------+----------------------+

+---------------------------------------------------------------------------------------+
| Processes:                                                                            |
|  GPU   GI   CI        PID   Type   Process name                            GPU Memory |
|        ID   ID                                                             Usage      |
|=======================================================================================|
|  No running processes found                                                           |
+---------------------------------------------------------------------------------------+
```

Install CUDA toolkit(>=12) in wsl:

```bash
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2004/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update
sudo apt-get -y install cuda-toolkit-12-5
```

After installation, add `export PATH="/usr/local/cuda/bin:$PATH"` to ~/.bashrc and source it:

```bash
source ~/.bashrc
```

Verification:

```
root@yiqi:/mnt/d/workspace/CUDA# nvcc --version
nvcc: NVIDIA (R) Cuda compiler driver
Copyright (c) 2005-2024 NVIDIA Corporation
Built on Thu_Jun__6_02:18:23_PDT_2024
Cuda compilation tools, release 12.5, V12.5.82
Build cuda_12.5.r12.5/compiler.34385749_0
```

2. Install cmake

```bash
# Download cmake from https://cmake.org/download/

sudo sh cmake-3.31.7-linux-x86_64.sh --prefix=/usr/local/ --exclude-subdir
```


## Build from source

1. Create conda:

```bash
conda create -n vllm python=3.12 -y
conda activate vllm
```

2. Download source code and build:

```bash
git clone https://github.com/vllm-project/vllm.git
cd vllm

pip install -e . --verbose

#  use cache to speed up the installation
CCACHE_NOHASHDIR="true" pip install -e . --verbose
```

3. Fetch updates:

```bash
git pull origin main
git submodule update --init --recursive
```

4. Update vllm

```bash
# 1. Clear cache
rm -rf CMakeCache.txt CMakeFiles build .deps

# 2. Update pytorch
# vllm 0.8.5 requires torch==2.7.0 while vllm 0.10.0 and above requires torch>=2.7.1
pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1
sudo apt-get install ninja-build

# 3. Rebuild (python only)
VLLM_USE_PRECOMPILED=1 pip install -e . --verbose

# 4. Rebuild (uninstall and recompile)
pip uninstall vllm
rm vllm/_C* vllm/_moe_C.*

pip install -e . --verbose

```

## Run vLLM

1. Verify installation:

```bash
(vllm) root@yiqi:/mnt/d/workspace/vllm# which vllm
/root/miniconda3/envs/vllm/bin/vllm
```

2. Check vLLM version:

v0.8.5:

```bash
(vllm) root@yiqi:/mnt/d/workspace/vllm# vllm --version
INFO 08-17 10:09:38 [__init__.py:239] Automatically detected platform cuda.
0.8.5.dev455+gd6484ef3c
```

v0.10.2:
```bash
(base) root@yiqi:/mnt/d/workspace/vllm# vllm --version
INFO 09-07 18:10:26 [__init__.py:241] Automatically detected platform cuda.
0.10.2rc2.dev113+g305a1cc0d.cu125
```

3. Run inference:

```bash
vllm serve /mnt/d/workspace/models/Qwen3-0.6B --trust-remote-code --max-model-len 4096 --gpu_memory_utilization 0.9
```

4. Test inference:

In other terminal

```bash
# Check health
curl http://127.0.0.1:8000/health

# Check model list
(base) root@yiqi:/mnt/c/Users/liyiq# curl http://127.0.0.1:8000/v1/models
{"object":"list","data":[{"id":"/mnt/d/workspace/models/Qwen3-0.6B","object":"model","created":1757246656,"owned_by":"vllm","root":"/mnt/d/workspace/models/Qwen3-0.6B","parent":null,"max_model_len":4096,"permission":[{"id":"modelperm-a02d21c18bbc4b6dbc171eabc7ea76f3","object":"model_permission","created":1757246656,"allow_create_engine":false,"allow_sampling":true,"allow_logprobs":true,"allow_search_indices":false,"allow_view":true,"allow_fine_tuning":false,"organization":"*","group":null,"is_blocking":false}]}]}

# Check completions
curl http://127.0.0.1:8000/v1/completions -H "Content-Type: application/json" -d '{"model": "/mnt/d/workspace/models/Qwen3-0.6B", "prompt": "San Francisco is a", "max_tokens": 7, "temperature": 0}'

{"id":"cmpl-565e4b9d696b4c14b40f7495f3f8a060","object":"text_completion","created":1758423953,"model":"/mnt/d/workspace/models/Qwen3-0.6B","choices":[{"index":0,"text":" city in California, USA, and","logprobs":null,"finish_reason":"length","stop_reason":null,"token_ids":null,"prompt_logprobs":null,"prompt_token_ids":null}],"service_tier":null,"system_fingerprint":null,"usage":{"prompt_tokens":4,"total_tokens":11,"completion_tokens":7,"prompt_tokens_details":null},"kv_transfer_params":null}
```

## Setup debug environment

Create `.vscode/launch.json` in workspace:

```json
{
{
    "version": "0.2.0",
    "configurations": [
        {
            "name": "vLLM: Debug API Server",
            "type": "python",
            "request": "launch",
            "module": "vllm.entrypoints.api_server",
            "args": [
                "--model", "/mnt/d/workspace/models/Qwen3-0.6B", // Your own model path
                "--port", "8000",
                "--max_model_len", "4096",
                "--gpu_memory_utilization", "0.8"
                // Add other args as needed
            ],
            "python": "/root/miniconda3/envs/vllm/bin/python", // Python executable path, ensure the code is running in the conda environment
            "env": {
                "VLLM_LOG_LEVEL": "DEBUG",
                "VLLM_SKIP_ENV_OVERRIDE": "1",
                "LD_LIBRARY_PATH": "/root/miniconda3/envs/vllm/lib:${env:LD_LIBRARY_PATH}"
                // "CUDA_LAUNCH_BLOCKING": "1"
            },
            "console": "integratedTerminal",
            "justMyCode": false, // Allow stepping into library code
            "subProcess": true   // Handle subprocesses (like torch.distributed.launch
        }
    ]
}
}
```

Create `.vscode/settings.json` in workspace:

```json
{
    "terminal.integrated.env.linux": {
        "LD_LIBRARY_PATH": "/root/miniconda3/envs/vllm/lib:${env:LD_LIBRARY_PATH}"
    }
}
```

## Common issues

### 1. cmake error 137

```bash
make[3]: *** [vllm-flash-attn/CMakeFiles/_vllm_fa3_C.dir/build.make:438: vllm-flash-attn/CMakeFiles/_vllm_fa3_C.dir/hopper/instantiations/flash_fwd_hdim128_bf16_paged_sm80.cu.o] Error 137
```

This problem is due to no enough resources. Set MAX_JOBS=1 when building to reduce the number of parallel jobs:

```bash
MAX_JOBS=1 pip install -e . --verbose
```

To monitor memory usage, run the following command:

```bash
watch -n 1 'free -h'
```

To monitor GPU usage, run the following command:

```bash
watch -n 1 'nvidia-smi'
```

### 2. Unable to pull cutlass/flash-mla/flash-attention repositories during compilation

Clone the repositories manually and place them in the corresponding directories or let the build program knows where to find them:

```bash
# 1. cutlass
git clone git@github.com:nvidia/cutlass.git
export VLLM_CUTLASS_SRC_DIR=/mnt/d/workspace/cutlass

# 2. flash-mla/flash-attention
git clone https://github.com/flash-mla/flash-mla.git
cd flash-mla
git submodule update --init --recursive

git clone git@github.com:vllm-project/flash-attention.git

cp -r FlashMLA /mnt/d/workspace/vllm/.deps/flashmla-src
cp -r flash-attention/ /mnt/d/workspace/vllm/.deps/vllm-flash-attn-src/

# 3. build vllm
pip install -e . --verbose
```

### 3. Forgot to use correct conda environment

e.g. use base environment instead of vllm environment.

Solution: clone the base environment and create a new environment based on it.

```bash
conda env remove --name vllm
conda create --name vllm --clone base
conda activate vllm
python -c "import vllm; print(vllm.__version__)"
```

### 4. vllm serve error due to max_model_len

When running `vllm serve` using default max_model_len, you may encounter the following error:

```bash
(EngineCore_0 pid=329) ValueError: To serve at least one request with the models's max seq len (40960), (4.38 GiB KV cache is needed, which is larger than the available KV cache memory (1.67 GiB). Based on the available memory, the estimated maximum model length is 15664. Try increasing `gpu_memory_utilization` or decreasing `max_model_len` when initializing the engine.
```

This is due to the default value of `max_model_len` is 40960, and there is not enough memory to hold KV Cache. Lower the value to solve the problem.

## Some tips for wsl

Start and stop wsl:

```
wsl             # start the default distro
wsl -d xxx      # start a specific distro
wsl --shutdown  # stop all distros
```

wsl network proxy configuration:

1. Update wsl:

```
wsl --update
```

2. Edit `%USERPROFILE%\.wslconfig`:

```
[wsl2]
# networkingMode=mirrored        # mirror mode
networkingMode=nat               # nat mode
localhostForwarding=true
```

If you are using mirror mode, windows system and wsl share the same network interface, localhost and 127.0.0.1 in wsl will point to windows system. localhostForwarding set is invalid in mirror mode.

If you are using nat mode, wsl will have its own network interface, localhost and 127.0.0.1 in wsl will point to wsl. localhostForwarding set is valid in nat mode.

3. Restart wsl:

```
wsl --shutdown
wsl
```