# 01-System Architecture

## Table of Contents

## Main Modules and Classes

`vllm/v1` is the v1 version of vLLM engine. The main components of vLLM v1 engine are `engine`, `core`, `executor` and `worker`.

The architecture is layered as follows:

```mermaid
graph TD

subgraph engine[engine]
    A["v1/engine<br>LLMEngine"]
    B["v1/engine/core<br>EngineCore"]
    C["v1/engine<br>Processor"]
    D["v1/engine<br>EngineCoreClient"]
    E["v1/engine<br>OutputProcessor"]
end

subgraph core[core]
    F["v1/core/sched<br>Scheduler"]
    I["v1/core<br>KVCacheManager etc."]
end

subgraph executor[executor]
    G["v1/executor<br>Executor"]
end

subgraph worker[worker]
    J["v1/worker<br>WorkerBase"]
end

H["v1/structured_output<br>StructuredOutputManager"]

A --> C
A --> D
A --> E

D --> |communication| B

B --> F
B --> G
B --> H

G --> |communication| J
F --> I

```

### v1/engine

`v1/engine` module is the top orchestration layer of vLLM v1 engine. 

* Key responsibilities:
    * Receive requests and transfer to inner data structures
    * Manage scheduler, executor and worker
    * Manage request inference lifecyle (queued --> batched --> executed)
    * Process multimodal inputs and outputs

* Key modules:
    * `llm_engine.py` - `LLMEngine` - API interface
        * Provide backward compatible API interfaces, process requests and initialize the engine
    * `core.py` - `EngineCore` - Core engine
        * Inner cycle of model execution, manage scheduler and executor
        * Key methods:
            * `step()`
            * `add_request()`
            * `abort_request()`
    * `core_client.py` - `EngineCoreClient` - Client interface
        * Provide communication interface with the engine core(`EngineCore`), support synchronous and asynchronous APIs
    * `processor.py` - `Processor` - Inpur processor
        * Handle multimodal inputs, tokenization and input preprocessing
    * `output_processor.py` - `OutputProcessor` - Output processor
        * Process and format model outputs
    * `async_llm.py` - `AsyncLLM` - Asynchronous wrapper for `LLMEngine`

* Key classes:
    * `LLMEngine` - API interface
    ```python
    class LLMEngine:
    """Legacy LLMEngine for backwards compatibility."""
    
    def __init__(self, vllm_config, executor_class, log_stats):
        # initialize processor
        self.processor = Processor(self.vllm_config, tokenizer)
        
        # initialize output processor
        self.output_processor = OutputProcessor(self.tokenizer, log_stats)
        
        # initialize engine core client
        self.engine_core = EngineCoreClient.make_client(...)
    ```

    * `EngineCore` - Core orchestration class
    ```python
    class EngineCore:
    """Inner loop of vLLM's Engine."""
    
    def __init__(self, vllm_config, executor_class, log_stats):
        # initialize model executor
        self.model_executor = executor_class(vllm_config)
        
        # initialize kv caches
        self._initialize_kv_caches(vllm_config)
        
        # initialize scheduler
        self.scheduler = Scheduler(vllm_config, kv_cache_config, ...)
        
        # initialize structured output manager
        self.structured_output_manager = StructuredOutputManager(vllm_config)
    ```

    * `EngineCoreClient` - Client interface for `EngineCore`
        * Data transfer process:
            * `LLMEngine` calls `EngineCoreClient.make_client()` to create a client
            * `LLMEngine` calls `EngineCoreClient.add_request()` to send a request to the client, while `EngineCoreClient` passes it to `EngineCore`
            * `EngineCoreClient` get the output from `EngineCore` and pass it to `OutputProcessor`
        * Communication with `EngineCore`:
            * `InprocClient` - client for in-process `EngineCore`, it calls `EngineCore` methods directly
            * `SyncMPClient` - client for multi-process `EngineCore`, it communicates with `EngineCore` through ZMQ
            * `AsyncMPClient` - client for async multi-process `EngineCore`, it communicates with `EngineCore` through ZMQ + asyncio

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
