# vLLM Runtime Trace - Model Inference

## Table of Contents

- [Command](#command)
- [Main Thread](#main-thread)
- [Worker Thread (Subprocess 11986)](#worker-thread-subprocess-11986)
- [Finished](#finished)
- [Qwen3 Model Inference Process](#qwen3-model-inference-process)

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

The worker thread started at the `EngineCoreProc`'s `run_engine_core` interface. It maintains a running loop until a SIGINT or SIGTERM signal is received.

This loop processes the input queue, executes the model and gets the output, and put the output to the output queue. It basically handles the whole inference process.

The diagram is as follows:

```mermaid
    flowchart TD
        A["EngineCoreProc<br>run_engine_core"] --> B["EngineCore.step<br>Schedule, execute and <br>make output"]
        B --> C["EngineCore.scheduler<br>schedule"]
        C --> D["Executor.execute_model"]
        D --> E["Worker.execute_model"]
        E --> F["EngineCore.scheduler<br>update_from_output"]
```

`Worker.execute_model` is the function that actually executes the model. Inside this function, the process works as follows:

```mermaid
    flowchart TD
        subgraph Worker.execute_model
            A["GPUModelRunner<br>execute_model"] --> B["GPUModelRunner<br>_update_states"]
            subgraph GPUModelRunner.execute_model
                B --> C["GPUModelRunner<br>_prepare_inputs"]
                C --> D["forward_context<br>set_forward_context"]
                subgraph run_model
                    D --> E["Qwen3ForCausalLM<br>forward"]
                    E --> F["Internal inference process"]
                    F --> G["Get hidden_states tensors"]
                end
                G --> H["GPUModelRunner<br>model.compute_logits"]
                H --> I["LogitsProcessor<br>forward"]
                I --> J["quant_method.apply"]
                subgraph compute_logits
                    J --> K["Gather logits for tp"]
                end
                K --> L["Sampler.forward"]
                L --> M["ModelRunnerOutput"]
                M --> N["Return output"]
            end
        end
```

## Finished

The `AsyncLLM.generate` function in the main thread waits to get `out.finished == True`. The `out` variable is an object of `RequestOutput` class and its content is as follows:

```python
out = RequestOutput(
    request_id=cmpl-96ff4ebfa6f3413b990f82a86ed8d77b-0, 
    prompt=None, 
    prompt_token_ids=[23729, 12879, 374, 264], 
    encoder_prompt=None, 
    encoder_prompt_token_ids=None, 
    prompt_logprobs=None, 
    outputs=[CompletionOutput(
                index=0, 
                text=' city in California, USA, and', 
                token_ids=[3283, 304, 7043, 11, 7279, 11, 323], 
                cumulative_logprob=None, 
                logprobs=None, 
                finish_reason=length, 
                stop_reason=None
                )
            ], 
    finished=True, 
    metrics=None, 
    lora_request=None, 
    num_cached_tokens=0, 
    multi_modal_placeholders={}
    )
```

After `AsyncLLM.generate` received the "finish" signal, the main thread calls `OpenAIServingCompletion.create_completion` function to create a `CompletionResponse` object and return it to the client.

A simple model inference process is hence completed.

## Qwen3 Model Inference Process

This parts provides some details about the internal inference process of Qwen3 model, which corresponds to the `Qwen3ForCausalLM.forward` in the diagram above.

The goal of the this process is to get the `hidden_states` tensor, which is then used to compute logits.

The diagram is as follows:

```mermaid
    flowchart TD
        A["hidden_states =<br> Qwen3ForCausalLM.model"] --> B["Qwen2Model.forward"]
        B --> C["get_input_embeddings"]
        subgraph Qwen2Model.forward
            C --> D["enumerate layers"]
            subgraph get_input_embeddings
                C --> G["VocabParallelEmbedding<br>forward"]
            end
            subgraph for_each_layer
                D --> E["hidden_states, layer<br>= layer(...)"]
                E --> H["Qwen3DecoderLayer<br>forward"]
                H --> I["Qwen3DecoderLayer<br>input_layernorm"]
                subgraph Qwen3DecoderLayer.forward
                    I --> J["Qwen3Attention<br>forward"]
                    J --> K["Qwen3DecoderLayer<br>post_attention_<br>layer_norm"]
                    K --> L["Qwen2MLP<br>forward"]
                end
            end
            L --> F["hidden_states = <br>RMSNorm.forward_cuda"]
        end
```

The `forward` functions ended up calling communication ops, torch ops, and all the way down to the low-level C code(I think it's the CUDA kernels).
