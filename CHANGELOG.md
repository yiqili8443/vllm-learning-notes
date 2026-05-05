# CHANGELOG

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased] - 2026-05-05

* [Added] - Finish `docs/03_KVCacheManager_and_KVcache.md`:
    - Module layout and relationship diagrams (KVCacheManager, BlockPool, KVCacheCoordinator, PagedAttention backends).
    - Memory management flow: block allocation, metadata building, cache access, hardware acceleration.
    - `allocate_slots()` full code walkthrough.
    - `FreeKVCacheBlockQueue` data structure analysis (O(1) removal, LRU eviction).
    - `SingleTypeKVCacheManager` and its 5 attention-specific implementations (Full, SlidingWindow, ChunkedLocal, Mamba, CrossAttention).
    - `BlockPool` member variables, `get_new_blocks`, `touch`, `free_blocks`, `cache_full_blocks`, `get_cached_block`.
    - `KVCacheCoordinator` delegation pattern.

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

