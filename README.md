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

## Learning Path

The items below are organized as a **top-down learning path**. Follow the order — each level builds on the one above it.
Items marked `[x]` are already documented in this repo. Items marked `[ ]` are pending.
Items marked `[~]` are partially covered.

### Phase 1 — Entry Point & Request Flow (What happens when a request arrives)

> Goal: Trace a complete request from HTTP call → token output. You should be able to explain every hop.

- [x] 1.1 Model startup: platform detection (`__getattr__` lazy init), `init_app`, `UsageContext`, FastAPI binding
    - File: `experiments/Runtime_trace/00_Model_start.md`
- [x] 1.2 API entrypoint: `vllm serve` / OpenAI API server → `AsyncLLMEngine` creation
    - File: `experiments/Runtime_trace/00_Model_start.md`
- [x] 1.3 Request processing: `Processor` → tokenization → `EngineCoreRequest` → `OutputProcessor` → detokenizer
    - File: `experiments/Runtime_trace/01_Model_inference.md`
- [x] 1.4 EngineCore client communication: `InprocClient` / `SyncMPClient` / `AsyncMPClient` via ZMQ
    - File: `docs/01-System_architecture.md` (v1/engine section)
- [ ] 1.5 `LLM` class (Python API) vs `AsyncLLMEngine` — when to use which
- [ ] 1.6 Streaming response: how `AsyncLLM.generate` yields tokens one by one
- [ ] 1.7 OpenAI-compatible API endpoints: `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings` — request/response mapping

### Phase 2 — Scheduling (What runs when)

> Goal: Understand how vLLM decides which requests to execute in each step, how it manages memory pressure, and how it handles different request types.

- [x] 2.1 Prefill vs Decode: why they have different resource profiles (compute-bound vs memory-bound)
    - File: `docs/02-Scheduler.md` §1
- [x] 2.2 Scheduler parameters: `max_num_seqs`, `max_num_batched_tokens`, `max_model_len`, FCFS vs priority policy
    - File: `docs/02-Scheduler.md` §2.2
- [x] 2.3 `schedule()` — running queue processing: token budget, num_new_tokens, encoder inputs
    - File: `docs/02-Scheduler.md` §2.3 (running queue code analysis)
- [x] 2.4 `schedule()` — waiting queue processing: prefix cache lookup, KV connector, chunked prefill
    - File: `docs/02-Scheduler.md` §2.3 (waiting queue code analysis)
- [x] 2.5 Preemption: when and how requests are preempted, RECOMPUTE vs SWAP
    - File: `docs/02-Scheduler.md` §2.3 (preemption code analysis)
- [x] 2.6 Request state machine: WAITING → RUNNING → PREEMPTED → FINISHED
    - File: `docs/02-Scheduler.md` §2.4
- [x] 2.7 `SchedulerOutput` data class: what the scheduler passes to the executor
    - File: `docs/02-Scheduler.md` §2.3 (SchedulerOutput code analysis)
- [ ] 2.8 Speculative decoding scheduling: how draft tokens are scheduled and verified
- [ ] 2.9 Long prefill chunking: `long_prefill_token_threshold` and its impact on latency/throughput
- [ ] 2.10 Scheduler tuning: how to set `max_num_seqs` / `max_num_batched_tokens` for your workload

### Phase 3 — KV Cache Management (Where tokens live)

> Goal: Understand how vLLM manages GPU memory for KV caches, how prefix caching works, and how KV blocks are allocated/reused.

- [x] 3.1 KVCacheManager overview: local vs remote cache, coordinator pattern
    - File: `docs/03-KVCacheManager_and_KVcache.md`
- [x] 3.2 `allocate_slots` flow: block count calculation, availability check, block allocation
    - File: `docs/03-KVCacheManager_and_KVcache.md`
- [x] 3.3 `BlockPool`: free block queue, block recycling, hash-based prefix cache
- [x] 3.4 Prefix caching: hit detection, block sharing across requests, eviction policy
- [x] 3.5 `KVCacheCoordinator`: how allocation decisions are coordinated across KV cache groups
- [ ] 3.6 Encoder cache management: multimodal encoder output caching
- [x] 3.7 Memory accounting: `num_gpu_blocks`, `num_cpu_blocks`, KV cache memory calculation
- [ ] 3.8 KV Cache lifecycle: allocation → use → release → reuse in a complete request cycle

### Phase 4 — PagedAttention & Memory Layout (How attention works)

> Goal: Understand the core innovation of vLLM — PagedAttention — and how it enables non-contiguous KV cache management.

- [x] 4.1 PagedAttention concept: analogy to OS virtual memory and paging
    - File: `docs/04-PagedAttention.md` §1
- [x] 4.2 Block table: mapping logical token positions to physical KV cache blocks
    - File: `docs/04-PagedAttention.md` §2.3 (KV Cache块映射关系)
- [x] 4.3 `block_size` parameter: why 16 is default, tradeoffs of different sizes
    - File: `docs/04-PagedAttention.md` §1 (block_size=16)
- [x] 4.4 PagedAttention kernel: CUDA implementation overview (read from non-contiguous blocks)
    - File: `docs/04-PagedAttention.md` §2.3 (reshape_and_cache_kernel 完整代码分析)
- [~] 4.5 PagedAttention v1 vs v2: what changed and why
    - File: `docs/04-PagedAttention.md` §2.2 (binding 层提及 v1/v2/rocm 变体)
- [~] 4.6 Prefix cache + PagedAttention: how shared prefix blocks are handled during attention
    - File: `docs/04-PagedAttention.md` §1 (prefix caching 概念提及)
- [ ] 4.7 Sliding window attention: how it works and when it's used
- [ ] 4.8 Cross-attention: encoder-decoder models (e.g., Whisper)

### Phase 5 — Worker & Model Execution (How inference runs)

> Goal: Understand how the worker process executes the model, how inputs are prepared, and how outputs are sampled.

- [ ] 5.1 `Worker` lifecycle: init → KV cache setup → model loading → execution loop
- [ ] 5.2 `GPUModelRunner.execute_model()`: `_update_states` → `_prepare_inputs` → forward → `compute_logits` → `sample`
    - File: `experiments/Runtime_trace/01_Model_inference.md` (partial, covers high-level flow)
- [ ] 5.3 `BlockTable` on worker: how scheduler's block allocation is transferred to the worker
- [ ] 5.4 Attention backend system: registry, selection, FlashAttention/FlashInfer/Triton backends
- [ ] 5.5 `_prepare_inputs`: how input tensors are assembled from scattered KV cache blocks
- [ ] 5.6 `ForwardContext`: how the forward pass context (slot mapping, block tables) is set up
- [ ] 5.7 Sampling: `Sampler.forward`, temperature/top_p/top_k, logit processors
- [ ] 5.8 `ModelRunnerOutput`: structure and how it flows back to the scheduler
- [ ] 5.9 Other hardware workers: `CPUWorker`, `TPUWorker`, `XPUWorker` — platform abstraction patterns

### Phase 6 — Model Internals (What the model does)

> Goal: Understand how vLLM wraps and executes transformer models, and how model-specific components integrate.

- [ ] 6.1 Model registry: how models are registered and discovered (`registry.py`)
- [ ] 6.2 Model loading: weight loading, HuggingFace integration, `model_loader/` module
- [x] 6.3 Model forward flow (Qwen3 example): embedding → decoder layers → attention → MLP → RMSNorm
    - File: `experiments/Runtime_trace/01_Model_inference.md` §Qwen3 Model Inference Process
- [ ] 6.4 Attention layer in vLLM: `Qwen3Attention.forward` → attention backend → output projection
- [ ] 6.5 MoE (Mixture of Experts): how MoE models are structured and executed in vLLM
- [ ] 6.6 Multi-modal models: vision encoder integration, image processing, placeholder tokens
- [ ] 6.7 `compute_logits`: tensor parallel gather, embedding matrix multiplication
- [ ] 6.8 Pooling models: embedding, classification, reranking — different output types

### Phase 7 — Compilation & Optimization (How vLLM makes things fast)

> Goal: Understand vLLM's compilation pipeline and runtime optimizations.

- [ ] 7.1 `torch.compile` integration: how vLLM integrates with PyTorch 2.x compilation
- [ ] 7.2 CUDA Graph: capture, warmup, replay — why and how it speeds up inference
- [ ] 7.3 `CUDAGraphWrapper`: implementation details and edge cases
- [ ] 7.4 Micro-batching: `UBatchWrapper` and its role in throughput optimization
- [ ] 7.5 `CompilationConfig`: what gets compiled, compilation levels, caching compiled artifacts
- [ ] 7.6 Attention optimization: FlashAttention, FlashInfer, Flash Decoding — when each is used
- [ ] 7.7 Profiling tools: `vllm bench serve`, `vllm bench throughput`, interpreting results
    - File: `experiments/Profiling/01_vllm_benchmarking.md` (partial, covers serving benchmark)

### Phase 8 — Distributed Inference (How vLLM scales)

> Goal: Understand how vLLM distributes work across GPUs and nodes.

- [ ] 8.1 Tensor Parallelism: how model layers are split across GPUs (`parallel_state.py`)
- [ ] 8.2 Pipeline Parallelism: stage assignment, micro-batching, bubble reduction
- [ ] 8.3 Data Parallelism: request distribution across replica, KV cache isolation
- [ ] 8.4 Expert Parallelism: MoE routing across devices
- [ ] 8.5 Communication: NCCL collectives, all-reduce, all-gather in `custom_all_reduce.cu`
- [ ] 8.6 Ray integration: `RayDistributedExecutor`, worker management
- [ ] 8.7 `MultiprocExecutor`: multiprocessing for single-node multi-GPU
- [ ] 8.8 KV Connector: cross-node KV cache sharing architecture
- [ ] 8.9 P/D Disaggregation: separate prefill and decode workers, KV transfer protocol

### Phase 9 — Quantization (How vLLM runs smaller models)

> Goal: Understand how vLLM supports quantized models and the performance tradeoffs.

- [x] 9.1 Quantization benchmark: GPTQ-Int8 vs BF16 — TTFT/TPOT/throughput comparison
    - File: `experiments/Profiling/01_vllm_benchmarking.md` §3
- [ ] 9.2 Quantization framework: `QuantizationConfig`, quant method registry
- [ ] 9.3 GPTQ/GPTQ-Marlin: weight-only quantization, Marlin kernel optimization
- [ ] 9.4 AWQ: activation-aware quantization, how it differs from GPTQ
- [ ] 9.5 FP8 quantization: FP8 E4M3/E5M2, hybrid quantization schemes
- [ ] 9.6 Quantized attention: how attention kernels handle quantized KV cache
- [ ] 9.7 Mixed precision: which layers stay in BF16, which can be quantized
- [~] 9.8 Quantization/dequantization in the inference pipeline: where does it happen?
    - File: `experiments/Profiling/01_vllm_benchmarking.md` (TODO item, needs follow-up)

### Phase 10 — Advanced Features

> Goal: Understand vLLM's advanced features and extensibility.

- [ ] 10.1 Structured Output: JSON schema / regex constrained generation, FSM compilation
- [ ] 10.2 `StructuredOutputManager`: integration with scheduler and executor
- [ ] 10.3 Speculative Decoding: draft model, verification, eagle/ngram proposers
- [ ] 10.4 Prompt caching API: how to leverage prefix caching in applications
- [ ] 10.5 vLLM Plugins: out-of-tree platform plugins, custom model registration
- [ ] 10.6 LoRA: multi-LoRA serving, `max_loras`, LoRA adapter loading
- [ ] 10.7 Metrics & monitoring: Prometheus metrics, logging, KV cache events
- [ ] 10.8 Elastic EP: dynamic expert parallelism scaling
- [ ] 10.9 Sleep/wake: GPU memory offloading, model hibernation

### Phase 11 — v0 vs v1 Engine (Historical context)

> Goal: Understand the architectural differences between v0 and v1 engines.

- [ ] 11.1 Why v1 was built: bottlenecks in v0
- [ ] 11.2 v1 architecture overview: multiprocessing, ZMQ communication, async design
- [ ] 11.3 v0 engine remnants: what's still used from v0
- [ ] 11.4 Migration guide: what changed for users and plugin authors

## To-do List (Summary Checklist)

- [x] Basics:
    - [x] Model inference process.
    - [x] System architecture and module interactions.
    - [x] Class diagrams and key data structures.
    - [x] Model startup flow and platform detection.
    - [x] UsageContext and its impact on engine behavior.
- [x] Scheduling (Core — well documented):
    - [x] Prefill vs Decode resource profiles.
    - [x] Scheduler parameters and constraints.
    - [x] `schedule()` — running queue and waiting queue.
    - [x] Preemption logic and request state machine.
    - [x] `SchedulerOutput` data class.
- [~] KV Cache Management (Partially started):
    - [x] KVCacheManager vs KVConnector overview.
    - [x] `allocate_slots` high-level flow.
    - [x] BlockPool implementation details.
    - [x] Prefix caching mechanism.
    - [x] KVCacheCoordinator.
    - [ ] Memory accounting and block lifecycle.
- [~] PagedAttention (In progress — core content documented):
    - [x] Core concept and OS analogy.
    - [x] Block table and physical mapping.
    - [x] Kernel implementation (reshape_and_cache_kernel, vectorized writes).
    - [~] PagedAttention v1 vs v2 comparison.
    - [~] Interaction with prefix caching.
    - [ ] Sliding window and cross-attention.
- [ ] Worker & Model Execution (Partially started):
    - [x] High-level execution flow.
    - [x] Qwen3 model forward process.
    - [ ] Worker lifecycle and GPUModelRunner details.
    - [ ] Attention backend system.
    - [ ] Input preparation and sampling.
- [ ] Model Internals:
    - [ ] Model registry and loading.
    - [ ] Attention layer integration.
    - [ ] MoE and multi-modal support.
    - [ ] Pooling models (embedding/rerank).
- [ ] Compilation & Optimization:
    - [ ] torch.compile integration.
    - [ ] CUDA Graph.
    - [ ] Micro-batching.
    - [x] Serving benchmark methodology.
- [ ] Distributed Inference:
    - [ ] Tensor/Pipeline/Data/Expert parallelism.
    - [ ] NCCL communication.
    - [ ] Ray and multiprocessing.
    - [ ] KV Connector and PD Disaggregation.
- [ ] Quantization:
    - [x] GPTQ-Int8 benchmark comparison.
    - [ ] Quantization framework and methods.
    - [ ] Quantization in inference pipeline (TODO from benchmark notes).
- [ ] Advanced Features:
    - [ ] Structured Output.
    - [ ] Speculative Decoding.
    - [ ] LoRA, plugins, metrics.
    - [ ] v0 vs v1 engine comparison. 

## Connect with Me

If you find this useful or want to discuss LLM infrastructure, please feel free to reach out to me at [yiqili8443@gmail.com](mailto:yiqili8443@gmail.com).
