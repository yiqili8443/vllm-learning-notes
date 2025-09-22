# vLLM Runtime Trace - Model Inference

## Table of Contents

- [Command](#command)
- [Main Thread](#main-thread)
 - [Worker Thread (Subprocess 11986)](#worker-thread-subprocess-11986)

## Command

The command used to trigger the model inference here is:

```bash
curl http://127.0.0.1:8000/v1/completions -H "Content-Type: application/json" -d '{"model": "/mnt/d/workspace/models/Qwen3-0.6B", "prompt": "San Francisco is a", "max_tokens": 7, "temperature": 0}'
```

## Main Thread

The main thread started at `entrypoints.openai.api_server.create_completions()` since I'm using the OpenAI API. The diagram is as follows:

```mermaid
    flowchart TD
        A["entrypoints.openai.api_server<br>create_completions"] --> B["handler.create_completion<br>Create completion task"]
        subgraph create_completions
            B --> D["OpenAIServingCompletion<br>create_completion"]
            subgraph handler.create_completion
                D --> E["check model"]
                subgraph OpenAIServingCompletion
                    E --> F["check engine"]
                    F --> G["get tokenizer<br>CachedQwen2TokenizerFast"]
                    G --> H["preprocess prompts"]
                    H --> I["get sampling params"]
                    I --> J["generate result<br>AsyncLLM.generate"]
                    J --> K["add request to input <br>processor and do the process<br>Processor.process_inputs"]
                    subgraph AsyncLLM.generate
                        K --> L["add request to output processor<br>OutputProcessor.add_request"]
                        L --> M["Wait for other thread to<br>finish"]
                    end
                end
            end
            B --> C["StreamingResponse"<br>Streaming response to client]
        end
```

The main thread do the following things:

1. Get tokenizer.

The Qwen3-0.6B model using CachedQwen2TokenizerFast tokenizer. Some parameters are as follows:

```python
vocab_size = 151643
model_max_length = 131072
...
```

2. Preprocess input prompts by parsing, batching and normalizing them into `request_prompts` and `engine_prompts`. After preprocessing, the value of these variables are as follows:

```python
request_prompts: [{'prompt': 'San Francisco is a', 'prompt_token_ids': [23729, 12879, 374, 264]}] 
engine_prompt = {'prompt_token_ids': [23729, 12879, 374, 264]}
```

3. Get inference parameters, such as `input_length`(which is the length of the input prompts(`engine_prompt` here)), `max_tokens`(7 here), sampling parameters(such as `repitition_penalty`, `temperature`, `top_p`, `top_k`, ...).

4. Call `AsyncLLM.generate()` function to do the inference. It calls `add_request()` asynchronously and do the following things:
    
    1. Call `Prosessor.process_inputs()` to convert input to requests(`EngineCoreRequest`) and add the request.

    2. Call `OutputProcessor.add_request()` to add the request to the output processor, which contains a detokenizer(`FastIncrementalDetokenizer` here).

    3. Call `self.engine_core.add_request_async()` method to add the `EngineCoreRequest` to the `EngineCore` and send the event. The event is sent by `AsyncMPClient` (`v1/engine/core_client.py`).

    4. Wait for the `EngineCore` to finish the inference.

## Worker Thread (Subprocess 11986)