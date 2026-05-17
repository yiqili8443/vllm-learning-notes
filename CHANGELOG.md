# CHANGELOG

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased] - 2026-05-17

* [Added] - Finish `docs/04-PagedAttention.md`: core concepts (OS analogy, block table, copy-on-write), Python interface (`paged_attn.py`), CUDA kernel (`reshape_and_cache_kernel`), memory layout analysis (Key cache interleaved vs Value cache standard), vectorized write (`vectorize_with_alignment`).

## [Unreleased] - 2026-05-05

* [Added] - Finish `docs/03_KVCacheManager_and_KVcache.md`: KVCacheManager/BlockPool/KVCacheCoordinator architecture, `allocate_slots()` code walkthrough, `FreeKVCacheBlockQueue` (O(1) removal, LRU eviction), 5 attention-specific cache managers, prefix caching mechanism.

## [Unreleased] - 2025-11-15

* [Added] - Finish `docs/02_Scheduler.md`(Ananlysis of vLLM Scheduler and scheduling process).

## [Unreleased] - 2025-10-27
- [Added] - Finish `docs/01_System_architecture.md`(System architecture and module interactions).

## [Unreleased] - 2025-09-29
- [Added] - Finish experiment notes on model inference process in `experiments/Runtime_trace/02_Model_inference.md`(Detailed worker process).

## [Unreleased] - 2025-09-22
- [Added] - Experiment notes on model inference process in `experiments/Runtime_trace/01_Model_inference.md`(main thread, unfinished).

## [Unreleased] - 2025-09-21
- [Added] - Initial commit of repository with README and structure.
- [Added] - Setup and build instructions in `tutorials/00-Setup_and_build.md`.
- [Added] - Experiment notes on vLLM server startup in `experiments/Runtime_trace/00_Model_start.md`.

