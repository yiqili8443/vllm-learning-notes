# vLLM Runtime Trace - Model Start

## Table of Contents

- [Command](#command)
- [Before main](#before-main)
- [vllm.entrypoints.api_server](#vllmentrypointsapi_server)

## Command

The command used to start the vLLM server here is:

```bash
python -m vllm.entrypoints.api_server --model /mnt/d/workspace/models/Qwen3-0.6B --port 8000 --max_model_len 4096 --gpu_memory_utilization 0.8 
```

## Before main

Before the program enters the main function of vllm.entrypoints.api_server, there is already one line of print:

```
INFO 09-21 10:58:50 [__init__.py:241] Automatically detected platform cuda.
```

I was wondering why it was printed so I tracked the process before it enters main.

```mermaid
flowchart TD
    A["runpy.py<br> _run_module_as_main"] --> B["entrypoints/api_server.py<br> import"]
    B --> C["engine/arg_utils.py<br> import"]
    C --> D["config import"]
    D --> E["config/parallel.py <br> import"]
    E --> F["from vllm.platforms <br>import current_platform"]
    F --> G["platforms/\_\_init\_\_.py<br> \_\_getattr\_\_"]
```

So `__getattr__` is executed when importing `vllm.platforms`, but according to the source code:

```python
# vllm/platforms/__init__.py line 257 - 270
def __getattr__(name: str):
    if name == 'current_platform':
        # lazy init current_platform.
        # 1. out-of-tree platform plugins need `from vllm.platforms import
        #    Platform` so that they can inherit `Platform` class. Therefore,
        #    we cannot resolve `current_platform` during the import of
        #    `vllm.platforms`.
        # 2. when users use out-of-tree platform plugins, they might run
        #    `import vllm`, some vllm internal code might access
        #    `current_platform` during the import, and we need to make sure
        #    `current_platform` is only resolved after the plugins are loaded
        #    (we have tests for this, if any developer violate this, they will
        #    see the test failures).
        global _current_platform
        ...
```

Although it says `lazy init`, this function is still executed when importing `vllm.platforms`. This is because when Python execute `from module import attribute`, it will do:

1. Import the module.
2. Get the attribute from the module (`current_platform` in this case).
3. Assign the attribute to the current namespace.

In step 2, Python will call `__getattr__` to get the attribute, which triggers the platform detection and prints the log.

## vllm.entrypoints.api_server

The main start flow works as follows:

```mermaid
flowchart TD
    R["start"] --> A
    A["entrypoints/api_server.py<br> main()"] --> B["entrypoints/api_server.py<br> run_server()"]
    B --> C["entrypoints/api_server.py<br> init_app()"]
    subgraph run_server
        C --> D["build_app() <br> return global variable app"]
        subgraph init_app
            D --> E["AsyncEngineArgs.from_cli_args<br>Create engine_args"]
            E --> F["AsyncLLMEngine.from_engine_args<br>Create AsyncLLMEngine instance"]
            subgraph AsyncLLMEngine.from_engine_args
                F --> G["AsyncEngineArgs.<br> create_engine_config<br> Create VllmConfig"]
                subgraph Create_VllmConfig
                    G --> H["Initialize multiple config instances"]
                    H --> I["Set default values"]
                    I --> J["Ray initialization if needed"]
                end
                J --> K["AsyncLLM.from_vllm_config<br> Create AsyncLLM"]
                subgraph Create_AsyncLLM
                    K --> L["Initialize TokenizerGroup <br> Mangage tokenizers"]
                    L --> M["Initialize Processor<br> Used to convert input to <br>EngineCoreRequests"]
                    M --> N["Initialize OutputProcessor<br> convert EngineCoreOutputs <br>to RequestOutput"]
                    N --> O["Initialize EngineCoreClient<br> Start background process"]
                end
            end
            O --> P["Bind engine to FastAPI app"]
        end
        C --> Q["entrypoints/launcher.py<br> serve_http()<br> Start a FastAPI app using <br> uvicorn"]
        Q --> S["end"]
    end
```

Detailed explanation of some important functions:

### init_app

- Input parameters:
    - args: command line arguments
    - llm_engine: Optional, AsyncLLMEngine instance, default None
- Return: FastAPI instance

The `init_app` function is used to initialize an AsyncLLMEngine instance and bind it with FastAPI app. This involves the following steps: 

1. Create VllmConfig instance, initialize the parameters.
2. Create the AsyncLLMEngine instance, which includes the instance of tokenizer, input processor and output processor.
3. The FastAPI app is a global variable, bind the engine to the app.

### UsageContext

UsageContext is a parameter that will be passed to the AsyncLLMEngine while creating it. It is used to indicate the scenario where the engine is used.

In vllm/usage/usage_lib.py, the UsageContext is defined as follows:

```python
class UsageContext(str, Enum):
    UNKNOWN_CONTEXT = "UNKNOWN_CONTEXT"
    LLM_CLASS = "LLM_CLASS"                     
    API_SERVER = "API_SERVER"                     
    OPENAI_API_SERVER = "OPENAI_API_SERVER"
    OPENAI_BATCH_RUNNER = "OPENAI_BATCH_RUNNER"  # offline batch processing
    ENGINE_CONTEXT = "ENGINE_CONTEXT"            # Python API
```

Depends on the usage context, different configurations will be applied:

| Context | Engine loop | Error handling | Metrics & Monitoring | Initialization Behavior | Feature toggles | 
| --- | --- | --- | --- | --- | --- |
| API_SERVER | start engine loop in background, continuously process requests. | Catch execeptions and return HTTP error code. | Enable Prometheus metrics, tag with `usage_context` | Full initialization and model warm-up. | Health checks, graceful shutdown, Ray cluster integration, multi-tenant support. |
| OPENAI_API_SERVER | Similar to API_SERVER, but with OpenAI-compatible endpoints. | Similar to API_SERVER. | Similar to API_SERVER. | Similar to API_SERVER. | Similar to API_SERVER. |
| OPENAI_BATCH_RUNNER | One-time run, shuts down after completion. | Write errors to batch result or raise directly. | Record overall throughput and total runtime. | On-demand initialization, may optimize for batch size. | No HTTP server started. |
| ENGINE_CONTEXT | Does not auto-start, must be manually controlled. | Raise exceptions directly (good for debugging). | Record local logs, no monitoring export. | Load on demand, no warm-up required. | No health checks, no multi-tenant control, no Ray cluster. |

### Started

After started, there will be multiple threads running:

![model_start](images/model_start_01.png)