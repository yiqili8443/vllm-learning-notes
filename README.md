# vllm-learning-notes

**A curated collection of notes, code snippets, and experiments on [vLLM](https://github.com/vllm-project/vllm)**

## Overview

This repository documents my exploration of vLLM, including:

- **Core concepts**: architecture, scheduling, PagedAttention;
- **Installation && environment setup**: build from source, setup debug environment;
- **API usage**(to-be implemented) – inference, serving, batch processing
- **Performance tuning**(to-be implemented) – profiling, GPU memory optimization
- **Troubleshooting**(to-be implemented) – common issues and solutions
- **Hands-on experiments** – running models, benchmarking, extending vLLM;

## Repository Structure

```
vllm-learning-notes
    ├── docs/                # Concept explanations, architecture diagrams
    ├── tutorials/           # Step-by-step guides, example workflows
    ├── experiments/         # Benchmark scripts, custom tests
    ├── troubleshooting/     # Notes on build/runtime issues
    └── README.md
```

## Quick Start

1. Clone and explore:

```
git clone https://github.com/yiqili8443/vllm-learning-notes.git
cd  vllm-learning-notes
```

## To-do List

- [x] Basics:
    - [x] Model inference process.
    - [x] System architecture and module interactions.
    - [x] Class diagrams and key data structures.
- [ ] Key Components Dive Deep:
    - [x] Scheduling
    - [ ] KV Cache and KV Cache Management
    - [ ] Worker and Model Execution
- [ ] Key Features:
    - [ ] Paged Attention
    - [ ] Continuous batching
    - [ ] PD disaggregation
    - [ ] Flash attention
    - [ ] Flash Decoding
    - [ ] KV Cache Compression
    - [ ] FlashInfer & Multi-head Latent Attention
- [ ] Model Inference Infrastructure:
    - [ ] Communication logic (RPC/Ray)
- [ ] Advanced Topics:
    - [ ] vLLM operator/kernel implementation
    - [ ] vLLM PR detailed analysis 

## Connect with Me

If you find this useful or want to discuss LLM infrastructure, please feel free to reach out to me at [yiqili8443@gmail.com](mailto:yiqili8443@gmail.com).
