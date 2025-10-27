# 01-System Architecture

## Table of Contents

* [Main Modules and Classes](#main-modules-and-classes)
    * [v1/engine](#v1/engine)
    * [v1/core](#v1/core)
    * [v1/executor](#v1/executor)
    * [v1/worker](#v1/worker)
* [Data Flow Process](#data-flow-process)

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

The `core` module implements the **KV cache management, requests scheduling and memory block management** logic for vLLM. It connects the frontend request input to the backend model inference process.

* Key modules:
    * KV cache management:
        * `kv_cache_manager.py`
        * `kv_cache_coordinator.py`
        * `encoder_cache_manager.py`
    * Scheduler(`sched/`):
        * `interface.py` - define the scheduler interface
        * `scheduler.py` - implement the scheduler
        * `request_queue.py` - manage the request queue
        * `output.py` - process the scheduler output
    * Memory block management:
        * `memory_block_manager.py` - memory pool management

* Key classes:
    * `KVCacheManager`
        * Manage the allocation and release of KV cache, as well as the prefix cache
        * Initialize KV cache config and block size
        * Manage the prefix cache statistics
        * Find cache hits through the coordinator
        * Support spec decode proposers such as eagle
    * `Scheduler`: decides which requests to process during each cycle
        * Implement FCFS and priority scheduling strategies
        * Manage the running and waiting queue
        * Process KV connector for distributed KV values transfer
        * Manage encoder cache and speculate decoding
    * `BlockPool`: manages the allocate and release of GPU memory blocks
        * Maintain a free block list
        * Implement hash map to map block hash to block
        * Supports prefix cache and block recycling

* Request process process:

```mermaid
graph TD

A["Scheduler"]
B["KVCacheManager"]
C["BlockPool"]
D["Model inference"]

A --> |new request| B
B --> |allocate block| C
B --> |cache status| D
```

* Cache management process:

```mermaid
graph TD

A["KVCacheManager"]
B["BlockPool"]

A --> |prefix cache hit| B
```

* Memory management process:

```mermaid
graph TD

A["BlockPool"]
B["KVCacheManager"]
C["KVCacheManager<br>coordinator"]

B --> |allocate block| A
B --> |free block| A

C --> |monitor| A
```     

### v1/executor

The `executor` module is the distributed executor for vLLM inference engine, and is responsible for managing the worker process, coordinating the distributed calculation, processing model execution requests. It connects the sheduler and the worker that actually performs the model execution.

* Key modules:
    * `abstract.py` - define the abstract interface of executor and factory methods
    * `multiproc_executor.py` - implement the multi-process executor
    * `ray_distributed_executor.py` - implement the distributed executor with Ray

* Key classes:
    * `Executor` - abstract base class for executor, define the interface
        * Provides executor's factory methods
        * Define methods for KV cache initialization
        * Supports model execution in synchronous and asynchronous modes
        * Handle failure callbacks
    * `MultiprocExecutor` - model executor based on multiprocessing
        * Create and manage worker process using Python's multiprocessing module
        * Communicate using message queue
        * Supports tensor parallel (tp) and pipeline parallel (pp)
        * Implements worker process health monitoring and failure recovery
    * `RayDistributedExecutor` - distributed model executor based on Ray framework
        * Utilize Ray's distributed computing capabilities
        * Supports compiled DAG optimization
        * Provides KV connector output aggregation for all workers
        * Supports dynamic distributed environment reconfiguration
    * `WorkerProc` - Wrapper for worker process
        * Create and manage single worker process
        * Hanlde communication and synchronization between worker processes
        * Manage worker process lifecycle

* Class relationship

```mermaid
classDiagram

    class Executor{
        + get_class(cls, backend: str) -> Executor
        + collective_rpc(method: str, args: List[Any]) -> List[Any]
    }
    class MultiprocExecutor{}
    class RayDistributedExecutor{}

    Executor <|-- MultiprocExecutor
    Executor <|-- RayDistributedExecutor
```

* Data flow:

```mermaid
graph TD

A["Scheduler"]
B["Executor"]
C["Worker"]

A --> |SchedulerOutput| B
B --> C
C --> |WorkerOutput| B
```

* Some key points:
    * `Executor` calls `collective_rpc` to call the functions of the `Worker`

### v1/worker

The `worker` module is responsible for actually running the model inference on different target hardware. It implements device-irrelated abstract interfaces and supports hardware platforms such as GPU, CPU, and TPU, provides a unified executing environment for distributed inference.

* Key classes:
    * `WorkerBase`: Abstract class for worker
    * `WorkerWrapperBase`: Wrap the working process, responsible for the lazy loading and lifecycle management of the worker

```mermaid
classDiagram

class WorkerBase{}
class WorkerWrapperBase{}
class Worker{}
class CPUWorker{}
class TPUWorker{}
class XPUWorker{}

class GPUModelRunner{}
class CPUModelRunner{}
class TPUModelRunner{}
class XPUModelRunner{}

WorkerBase <|-- Worker
Worker <|-- CPUWorker
Worker <|-- XPUWorker
WorkerWrapperBase --> WorkerBase
Worker --> GPUModelRunner
CPUWorker --> CPUModelRunner
TPUWorker --> TPUModelRunner
XPUWorker --> XPUModelRunner

CPUModelRunner --|> GPUModelRunner

```
p.s. TPUWorker and TPUModelRunner are implemented separately

* GPU Worker(`Worker`) has the following functionalities:
    * Sleep/wake_up technique to manage memory usage
    * Capture CUDA graph and optimization to speed up inference
    * Manage GPU memory through `cuMemAllocator`
    * Initialize distributed model inference environment and support model parallel (mp) and data parallel (dp)

* GPU Model Runner(`GPUModelRunner`) is the actual class that executes the model inference on GPU. It supports:
    * Support multiple attention backends
    * Micro-batching through `UBatchWrapper`
    * Use `CUDAGraphWrapper` to optimize inference speed
    * Support multi-modal inputs (e.g., images, audio)

* Inner coorperations:
    * `Worker` manages `ModelRunner` while `ModelRunner` do the actual model inference.
    * `ModelRunner` uses `BlockTable` to manage KV cache

* Distribution coordinating:
    * Initialize distributed communication using `init_distributed_environment()`
    * Supports model parallel (mp), data parallel (dp) and pipeline parallel (pp)
    * Support cross-node KV cache sharing through KV connector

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
