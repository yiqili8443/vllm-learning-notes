# 01-System Architecture

## Table of Contents

## Main Modules and Classes

`vllm/v1` is the v1 version of vLLM engine. The main components of vLLM v1 engine are `engine`, `core`, `executor` and `worker`.

The architecture is layered as follows:

XXX: Double-check

```mermaid
graph TD

A["Frontend Layer<br>(API server, OpenAI-<br>compatible endpoints, etc.)"] --> B["Engine Layer(v1/engine)<br>(Manages scheduling, <br>batching, async requests)"]
B --> C["Core Layer(v1/core)<br>(Handles GPU compute, <br>cache, and execution)"]
C --> D["Worker/Exectuor<br>(Actually load the model <br>and run inference)"]
```

### v1/engine

The `engine` module is responsible for the orchestration of inference tasks. It takes user requests and coordinates how and when they are executed.

* Key responsibilities:
    * Received requests (prompts, generation params)
    * Manages request lifecycle (queued --> batched --> executed)
    * Performs dynamic batching to maximize GPU utilization
    * Communicates with the `core` module to run actual model execution
    * Supports asynchronous APIs via `AsyncLLMEngine`

* Core classes:
    * `AsyncLLMEngine`: Asynchronous wrapper for `LLMEngine`, which receive requests from clients and generate texts from the LLM
    * `AsyncLLM`: is the alias of `AsyncLLMEngine` in vLLM V1. When `VLLM_USE_V1` is `True`, `AsyncLLMEngine.from_engine_args` interface calls `AsyncLLM.from_vllm_config` to create an `AsyncLLM` instance.
    TODO: `LLMEngine`

* An `AsyncLLM` or `LLMEngine` instance is composed of the following components:
    ```mermaid
    graph
        A[AsyncLLM] --> B[tokenizer]
        A --> C[processor]
        A --> D[engine_core]
        A --> E[output_processor]
    ```
    * tokenizer: `TokenizerGroup`(vllm/tokenizer_group.py), converts input texts to token ids
    * processor: `Processor`(vllm/v1/engine/processor.py), converts input to `EngineCoreRequests`
    * engine_core: `EngineCoreClient`(vllm/v1/engine/core_client.py), starts the engine in background process
    * output_processor: `OutputProcessor`(vllm/v1/engine/output_processor.py), converts `EngineCoreOutputs` to `RequestOutput`

TODO: `EngineCoreClient`, `EngineCore`, `coordinator` module
TODO: relationship of modules

### v1/core

The `core` module implements the scheduling and memory management logic for vLLM. 

* Key responsibilities:
    * Manages KV cache pages (implements the Paged Attention mechanism)
    * Controls GPU memory allocation and tensor layout

* Core classes:
    TODO: `Scheduler`
    TODO: `KVCacheManager`

TODO: relationship of modules

### v1/executor

The `executor` module is the core interface that the engine calls to actually run a batch on GPU.

* Key responsibilities:
    * Accepts `ExecuteModelRequest` from `engine`
    XXX: is it true? Verify.
    * Converts it into model tensors
    XXX: which function?
    * Runs model forward pass
    XXX: which function?
    * Returns `ExecuteModelResponse` with generated logits/tokens
    XXX: verify

* Core classes:
    * `Executor`

TODO: relationship of modules

TODO: work process


### v1/worker

The `worker` module is the runtime process that manages GPUs and actually performs computation. In multi-GPU or distributed setups, each worker handles a shard of the model or a subset of requests.

XXX: Each worker represents a GPU?

* Key responsibilities:
    * Initializes model weights
    * Listen for tasks from the engine (via RPC or Ray)
    * Launch an `Executor` instance locally
    XXX: is it true?
    * Return results to the engine
    XXX: verify the relationship

* Core classes:
    TODO: `Worker`
    TODO: `InputBatch`
    TODO: `GPUModelRunner`
    TODO: `BlockTable`

TODO: relationship of modules

TODO: work process

## Data Flow Process

The main data flow process is shown in the diagram below:

```mermaid
graph LR
    %% 输入和配置
    A[requests in]
    D[vLLM config]
    
    %% LLM 引擎主容器
    subgraph LLMEngine[LLM engine]
        %% 处理器
        B[input processor]
        %% 引擎核心客户端
        subgraph EngineCoreClient[engine core client]
            %% 引擎核心
            subgraph EngineCore[engine core]
                %% 模型执行器
                G[model executor]
                
                %% 调度器
                subgraph Scheduler[scheduler]
                    H1[waiting]
                    H2[running]
                    I[KV cache manager]
                end

                J[structured output manager]
            end
        end
        
        %% 输出处理器
        K[output processor]
    end
    
    %% 输出
    L[result out]
    
    %% 数据流向
    A --> B
    B --> EngineCoreClient
    D -->|configures LLM engine| EngineCoreClient
    EngineCoreClient --> K
    K --> L
    
    %% 样式定义
    classDef input fill:#e3f2fd,stroke:#2196f3,stroke-width:2px
    classDef config fill:#fff3e0,stroke:#ff9800,stroke-width:2px
    classDef process fill:#f3e5f5,stroke:#9c27b0,stroke-width:2px
    classDef client fill:#e8f5e8,stroke:#4caf50,stroke-width:2px
    classDef core fill:#fff8e1,stroke:#ffc107,stroke-width:2px
    classDef scheduler fill:#fce4ec,stroke:#e91e63,stroke-width:2px
    classDef output fill:#e1f5fe,stroke:#03a9f4,stroke-width:2px
    
    %% 应用样式
    class A,L input,output
    class B,K process
    class D config
    class EngineCoreClient client
    class EngineCore core
    class Scheduler scheduler
```

1. The requests are sent to the LLM engine, then processed by the engine's input processor. 
2. The processed requests are sent to the engine core client, where the scheduler decides which requests to go to the next engine step and the model executor manages the worker objects (do the calculation, manages the KV cache on the workers and generates the output) and collects the outputs. 
3. The outputs from the engine core are then sent to the output processor to decode and generate the final meaningful outputs. 
