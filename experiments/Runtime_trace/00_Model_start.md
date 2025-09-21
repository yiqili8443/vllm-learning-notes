# vLLM Runtime Trace - Model Start

## Table of Contents

- [Command](#command)
- [Before main](#before-main)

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


