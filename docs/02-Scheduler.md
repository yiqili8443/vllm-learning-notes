# 02-Scheduler

## 目录

* [1. 调度过程简述](#1-调度过程简述)
* [2. Scheduler类与schedule接口](#2-scheduler类与schedule接口)
    * [2.1. 串行调度与并行执行](#21-串行调度与并行执行)
    * [2.2. 调度器的参数](#22-调度器的参数)
    * [2.3. Schedule接口](#23-schedule接口)

## 1. 调度过程简述

调度过程中会有两种类型的请求输入：

1. 填充请求（Prefill）：前向处理所有输入的prompt tokens，此时算力会成为瓶颈；

2. 解码请求（Decode）：只前向处理最近的token，所有之前的KV向量在此时都被缓存，需要加载所有的大模型权重和KV缓存以计算下一个token，此时内存会成为瓶颈。

> 因此，PD分离会作为一个优化策略提出。

vLLM V1引擎的调度器可以混合处理这两种请求，但V0引擎的的调度器只能处理单类型的请求。本文仅对V1引擎的调度器进行分析。

调度器会优先处理解码（Decode）请求（在`running`队列中），对于这种请求，每次调度器都会：

1. 计算需要生成的新的token数；
2. 调用KV cache管理器的allocate_slots函数；
3. 更新token预算。

之后，调度器会处理填充（Prefill）请求（在`waiting`队列中）：

1. 获取计算的Block数（如果禁用了prefix caching则为0）；
2. 调用KV cache管理器的allocate_slots函数；
3. 将请求从waiting队列移到running队列；
4. 更新token预算；

> Waiting队列中的请求为新进入系统的请求，需要为整个提示词序列和可能的生成内容分配KV缓存空间，因此需要获取Block数，而Running队列中的请求已经完成了初始的KV缓存分配和前缀处理。这些请求已经拥有了必要的block资源，只需要为新生成的token分配少量slot即可。

> 此外，解码阶段每次只生成一个新token（或固定数量的token），因此所需的slot数量是可预测的，不需要重新计算整个请求所需的block数，所以调度器可以直接调用allocate_slots为新token分配空间，而不需要重新计算整个请求的block需求。

KV Cache Manager的分析将在`03-BlockManager_and_KVcache.md`中进行。

## 2. Scheduler类与schedule接口

### 2.1. 串行调度与并行执行

调度器类`Scheduler`调用`schedule`函数对请求进行调度，它只输出一个数据类`SchedulerOutput`，决定哪些请求可以执行。vLLM内部的调度是串行的，即每次只调度一个请求，但可以通过多线程并行执行多个请求。

* `LLMEngine`的`step`接口：
```python
    def step(self) -> tuple[dict[int, EngineCoreOutputs], bool]:
        # 检查是否有请求需要处理
        if not self.scheduler.has_requests():
            return {}, False
        # 1. 串行调度阶段：决定哪些请求可以执行
        scheduler_output = self.scheduler.schedule()
        # 2. 并行执行阶段：非阻塞方式执行模型
        future = self.model_executor.execute_model(scheduler_output, non_block=True)
        grammar_output = self.scheduler.get_grammar_bitmask(scheduler_output)
        # 等待模型执行完成
        with self.log_error_detail(scheduler_output):
            model_output = future.result()
            if model_output is None:
                model_output = self.model_executor.sample_tokens(grammar_output)
        # 3. 结果处理阶段：更新请求状态
        engine_core_outputs = self.scheduler.update_from_output(
            scheduler_output, model_output
        )
        return engine_core_outputs, scheduler_output.total_num_scheduled_tokens > 0
```

* `SchedulerOutput`类：

```python
class SchedulerOutput:
    # list of the requests that are scheduled for the first time / 新调度请求数据
    # We cache the request's data in each worker process, so that we don't
    # need to re-send it every scheduling step.
    scheduled_new_reqs: list[NewRequestData]
    # list of the requests that have been scheduled before. / 缓存请求数据
    # Since the request's data is already cached in the worker processes,
    # we only send the diff to minimize the communication cost.
    scheduled_cached_reqs: CachedRequestData

    # req_id -> num_scheduled_tokens
    # Number of tokens scheduled for each request. / 每个请求调度的令牌数
    num_scheduled_tokens: dict[str, int]
    # Total number of tokens scheduled for all requests. / 总调度令牌数
    # Equal to sum(num_scheduled_tokens.values())
    total_num_scheduled_tokens: int
    # req_id -> spec_token_ids
    # 每个请求的推测解码令牌
    # If a request does not have any spec decode tokens, it will not be
    # included in the dictionary.
    scheduled_spec_decode_tokens: dict[str, list[int]]
    # req_id -> encoder input indices that need processing.
    # 编码器输入调度信息
    # E.g., if a request has [0, 1], it could mean the vision encoder needs
    # to process that the request's 0-th and 1-th images in the current step.
    scheduled_encoder_inputs: dict[str, list[int]]
    # Number of common prefix blocks for all requests in each KV cache group. / 每个KV缓存组的公共前缀块数（级联注意力优化）
    # This can be used for cascade attention.
    num_common_prefix_blocks: list[int]

    # Request IDs that are finished in between the previous and the current
    # steps. This is used to notify the workers about the finished requests
    # so that they can free the cached states for those requests. / 已完成请求ID
    finished_req_ids: set[str]
    # list of mm_hash strings associated with the encoder outputs to be
    # freed from the encoder cache. / 要从编码器缓存中释放的mm_hash字符串列表   
    free_encoder_mm_hashes: list[str]

    # Whether the scheduled requests have all the output tokens they
    # need to perform grammar bitmask computation.
    pending_structured_output_tokens: bool = False

    # KV Cache Connector metadata. / KV缓存连接器元数据
    kv_connector_metadata: KVConnectorMetadata | None = None
```

### 2.2. 调度器的参数

```python
# Scheduling constraints.
    # 单个迭代中能够同时运行的最大请求（序列）数量，控制系统的并发处理能力，防止过多请求同时运行导致资源耗尽
    self.max_num_running_reqs = self.scheduler_config.max_num_seqs
    # 单个迭代中能够处理的最大令牌数量，控制每个批处理的总工作量，平衡吞吐量和延迟
    # 根据是否启用分块预填充（chunked prefill）动态设置，通常为 DEFAULT_MAX_NUM_BATCHED_TOKENS 或 max_model_len 的较大值
    self.max_num_scheduled_tokens = self.scheduler_config.max_num_batched_tokens
    # 单个序列（包括提示词和生成的文本）的最大长度限制，防止单个请求消耗过多资源，限制模型可以处理的最大上下文长度
    self.max_model_len = self.scheduler_config.max_model_len
    # 控制是否启用 KV 缓存事件的标志，启用后可以监控和记录 KV 缓存的使用情况和事件
    self.enable_kv_cache_events = (
        self.kv_events_config is not None
        and self.kv_events_config.enable_kv_cache_events
    )
    
    # 存储管理所有活跃请求
    self.requests: dict[str, Request] = {}
    # 调度策略
    self.policy = SchedulingPolicy(self.scheduler_config.policy)
    # Priority queues for requests.
    # 等待队列（Prefill阶段）
    self.waiting = create_request_queue(self.policy)
    # 运行队列（Decode阶段）
    self.running: list[Request] = []
```

### 2.3. Schedule接口

vLLM V1引擎的调度器采用了统一的调度模型，不明确区分预填充（prefill）和解码（decoding）阶段，而是通过`num_computed_tokens`和`num_tokens_with_spec`两个指标来跟踪和管理请求进度。
调度器维护了几个关键的数据结构来跟踪不同状态的请求：

```python
scheduled_new_reqs: list[Request] = []       # 新调度的请求
scheduled_resumed_reqs: list[Request] = []   # 恢复的请求（之前被抢占）
scheduled_running_reqs: list[Request] = []   # 当前调度周期中已被成功调度的请求
preempted_reqs: list[Request] = []           # 被抢占的请求

req_to_new_blocks: dict[str, KVCacheBlocks] = {}  # 请求到新分配块的映射
num_scheduled_tokens: dict[str, int] = {}         # 请求到调度令牌数的映射
```

使用`running`和`waiting`队列来管理请求的生命周期，队列操作流程：

1. 通过`add_request`方法将新的请求添加到等待队列中；
2. 按先`running`再`waiting`的顺序调度请求；
3. 使用一个临时队列来处理需要跳过的请求，并在适当的时候将它们放回等待队列头部。

对代码的逐行分析：

* 优先处理运行中的请求：

```python
        req_index = 0 # 请求计数
        # 只处理running队列中的请求，或token_budget用完就不处理了
        # token_budget = self.max_num_scheduled_tokens = self.scheduler_config.max_num_batched_tokens
        # 定义了单次模型推理批量处理的最大令牌数，具体取决于硬件和模型，每次调用schedule()
        while req_index < len(self.running) and token_budget > 0:
            # 拿running队列中的一个请求
            request = self.running[req_index]
            # 本次需要的新token数
            # num_tokens_with_spec: 请求的token数，len(self._all_token_ids)(请求的所有令牌数量)+len(self.spec_token_ids)(推测解码，speculative decoding，使用的令牌数)
            # num_output_placeholders: 输出的placeholder
            # num_computed_tokens: 已计算的token数，计算完会更新
            num_new_tokens = (
                request.num_tokens_with_spec
                + request.num_output_placeholders
                - request.num_computed_tokens
            )
            if 0 < self.scheduler_config.long_prefill_token_threshold < num_new_tokens:
                """For chunked prefill, a request is considered long if the prompt is
longer than this (long_prefill_token_threshold) number of tokens."""
                # 当请求过长时，分多次处理，避免单个长请求垄断计算资源，保证系统能同时处理多个请求，提高系统吞吐量
                # 系统将长请求拆为多个小批次处理，优先处理decode请求，然后利用剩余token预算处理prefill请求，每个批次处理一部分token，直至整个请求完成
                num_new_tokens = self.scheduler_config.long_prefill_token_threshold
            # 本次将要生成的new token数
            num_new_tokens = min(num_new_tokens, token_budget)

            # Make sure the input position does not exceed the max model len.
            # This is necessary when using spec decoding.(TODO: why?)
            num_new_tokens = min(
                num_new_tokens, self.max_model_len - 1 - request.num_computed_tokens
            )

            # Schedule encoder inputs.
            # 负责处理带有编码器输入的请求（如多模态模型或Encoder-Decoder模型的请求）
            # 在以下场景中特别重要：多模态模型、Encoder-Decoder模型（如T5、BART等架构）、资源受限环境（当Encoder预算或缓存空间不足时，确保系统能够调整调度策略）
            # Encoder-Decoder模型会设置is_encoder_decoder=True
            encoder_inputs_to_schedule = None
            new_encoder_compute_budget = encoder_compute_budget
            if request.has_encoder_inputs:
                (
                    encoder_inputs_to_schedule,
                    num_new_tokens,
                    new_encoder_compute_budget,
                ) = self._try_schedule_encoder_inputs(
                    request,
                    request.num_computed_tokens,
                    num_new_tokens,
                    encoder_compute_budget,
                )
            # 新增token为0，不处理此请求
            if num_new_tokens == 0:
                # The request cannot be scheduled because one of the following
                # reasons:
                # 1. No new tokens to schedule. This may happen when
                #    (1) PP>1 and we have already scheduled all prompt tokens
                #    but they are not finished yet.
                #    (2) Async scheduling and the request has reached to either
                #    its max_total_tokens or max_model_len.
                # 2. The encoder budget is exhausted.
                # 3. The encoder cache is exhausted.
                # NOTE(woosuk): Here, by doing `continue` instead of `break`,
                # we do not strictly follow the FCFS scheduling policy and
                # allow the lower-priority requests to be scheduled.
                req_index += 1
                continue

            # Schedule newly needed KV blocks for the request.
            # 为这个请求分配其需要的KV blocks
            # 循环，直至分配到new_blocks或没有请求可被抢占了
            while True:
                new_blocks = self.kv_cache_manager.allocate_slots(
                    request,
                    num_new_tokens,
                    num_lookahead_tokens=self.num_lookahead_tokens,
                )

                if new_blocks is not None:
                    # The request can be scheduled.
                    # 分配成功，跳出循环，开始处理请求
                    break

                # The request cannot be scheduled.
                # Preempt the lowest-priority request.
                # 分配失败，抢占低优先级的KV Block
                if self.policy == SchedulingPolicy.PRIORITY:
                    # 如果调度策略为按优先级
                    # 首先将running队列中的请求按优先级排序，值越大，优先级越低，优先级相同时，按到达时间排序，到达越晚，优先级越低
                    # 优先级最低的请求为待被抢占的请求
                    preempted_req = max(
                        self.running,
                        key=lambda r: (r.priority, r.arrival_time),
                    )
                    # 从running队列中移出
                    self.running.remove(preempted_req)
                    # 如果被抢占的请求为本次调度期间正在运行的请求
                    if preempted_req in scheduled_running_reqs:
                        # 从正在运行的列表中移除该请求
                        scheduled_running_reqs.remove(preempted_req)
                        # 将该请求申请的token返回给token预算
                        token_budget += num_scheduled_tokens[preempted_req.request_id]
                        # 将该请求与block的对应解除
                        req_to_new_blocks.pop(preempted_req.request_id)
                        # 将该请求申请的token解除
                        num_scheduled_tokens.pop(preempted_req.request_id)
                        # 由于为本次调度期间正在运行的请求被抢占，将req_index减少，避免漏掉请求
                        req_index -= 1
                else:
                    # 调度策略为FCFS，移除running队列末尾的请求即可
                    # 此时该请求可能存在两种情况：
                    # 1. 该请求尚未进行调度，则下面的kv_cache_manager.free不会释放出任何kv blocks
                    # 2. 该请求已经进行了部分调度，则kv_cache_manager.free会释放这些已分配的块
                    preempted_req = self.running.pop()
                
                # 释放被抢占的请求已分配的kv blocks
                self.kv_cache_manager.free(preempted_req)
                # encoder相关
                self.encoder_cache_manager.free(preempted_req)
                # 将请求的状态设为PREEMPTED
                preempted_req.status = RequestStatus.PREEMPTED
                # 该请求被抢占，所有已计算的token均被清空
                preempted_req.num_computed_tokens = 0
                # 被抢占次数+1
                # num_preemptions - 性能监控和调试指标，高抢占率说明内存压力大
                # 在V1引擎中，默认的抢占模式是RECOMPUTE(重新计算)而不是SWAP(交换到磁盘)，因为在V1架构中，重新计算的开销更低
                preempted_req.num_preemptions += 1
                # 日志相关
                if self.log_stats:
                    preempted_req.record_event(
                        EngineCoreEventType.PREEMPTED, scheduled_timestamp
                    )
                # 将被抢占的请求（完全未处理）加到waiting队列最前面，以便能最先处理
                self.waiting.prepend_request(preempted_req)
                # 把请求加入被抢占的请求列表
                # 该列表用于管理请求的生命周期
                preempted_reqs.append(preempted_req)
                if preempted_req == request:
                    # No more request to preempt. Cannot schedule this request.
                    break

            if new_blocks is None:
                # Cannot schedule this request.
                break

            # Schedule the request.
            # 把此请求加入本次调度期间正在运行的请求列表
            scheduled_running_reqs.append(request)
            # 添加此请求与其KV块对应的映射
            req_to_new_blocks[request.request_id] = new_blocks
            # 添加该请求的token数映射
            num_scheduled_tokens[request.request_id] = num_new_tokens
            # 从token_budget中去掉此请求的token数
            token_budget -= num_new_tokens
            # 移动req_index
            req_index += 1

            # Speculative decode related.
            if request.spec_token_ids:
                num_scheduled_spec_tokens = (
                    num_new_tokens + request.num_computed_tokens - request.num_tokens
                )
                if num_scheduled_spec_tokens > 0:
                    # Trim spec_token_ids list to num_scheduled_spec_tokens.
                    del request.spec_token_ids[num_scheduled_spec_tokens:]
                    scheduled_spec_decode_tokens[request.request_id] = (
                        request.spec_token_ids
                    )

            # Encoder-related.
            if encoder_inputs_to_schedule:
                scheduled_encoder_inputs[request.request_id] = (
                    encoder_inputs_to_schedule
                )
                # Allocate the encoder cache.
                for i in encoder_inputs_to_schedule:
                    self.encoder_cache_manager.allocate(request, i)
                encoder_compute_budget = new_encoder_compute_budget
```

* 创建一个队列，收集当前调度周期中需要被跳过的请求，后续这些请求将会放回等待队列的头部：

```python
        # Use a temporary RequestQueue to collect requests that need to be
        # skipped and put back at the head of the waiting queue later
        skipped_waiting_requests = create_request_queue(self.policy)
        # 使用与主队列相同的优先级策略
        
        ...
        
        # Put back any skipped requests at the head of the waiting queue
        if skipped_waiting_requests:
            self.waiting.prepend_requests(skipped_waiting_requests)
```

* 接下来处理Waiting队列中的请求：

```python
        # preempted_reqs列表为空（即优先处理被抢占的请求，因为被抢占的请求都是running队列里的）
        # 发生抢占时，说明系统资源处于调整状态，则跳过waiting队列的调度，等待下一个调度周期
        if not preempted_reqs:
            # 当waiting队列不为空且token还有预算
            while self.waiting and token_budget > 0:
                # 如果running队列的长度等于本次迭代能处理的最大请求数，则本次迭代的请求数已耗尽，这里直接跳出，不再处理新的waiting队列的请求
                if len(self.running) == self.max_num_running_reqs:
                    break
                # Peek at the request at the front of the queue without removing it.
                request = self.waiting.peek_request()

                # KVTransfer: skip request if still waiting for remote kvs.
                # 如果此请求处于请求remote kv的状态
                if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                    is_ready = self._update_waiting_for_remote_kv(request)
                    if is_ready:
                        # 当remote_kv准备好了，将请求的状态改为WAITING
                        request.status = RequestStatus.WAITING
                    else:
                        logger.debug(
                            "%s is still in WAITING_FOR_REMOTE_KVS state.",
                            request.request_id,
                        )
                        # 没有准备好，将请求从waiting队列移出，移入skipped_waiting_requests最前端（跳过此请求，但下次调度时具有高优先级）
                        self.waiting.pop_request()
                        skipped_waiting_requests.prepend_request(request)
                        continue

                # Skip request if the structured output request is still waiting
                # for FSM compilation.
                # 请求正在等待有限状态机(FSM)编译完成，主要用于处理结构化输出请求
                if request.status == RequestStatus.WAITING_FOR_FSM:
                    structured_output_req = request.structured_output_request
                    # 当FSM（编译语法规则）编译完成，才将状态转为WAITING
                    if structured_output_req and structured_output_req.grammar:
                        request.status = RequestStatus.WAITING
                    else:
                        # 否则将请求从waiting队列移出，并放到skipped_waiting_requests队列最前端
                        self.waiting.pop_request()
                        skipped_waiting_requests.prepend_request(request)
                        continue

                # Check that adding the request still respects the max_loras
                # constraint.
                # lora相关
                if (
                    self.lora_config
                    and request.lora_request
                    and (
                        len(scheduled_loras) == self.lora_config.max_loras
                        and request.lora_request.lora_int_id not in scheduled_loras
                    )
                ):
                    # Scheduling would exceed max_loras, skip.
                    self.waiting.pop_request()
                    skipped_waiting_requests.prepend_request(request)
                    continue
                
                # 从外部缓存（通过KVConnector）获取的已计算token数量
                num_external_computed_tokens = 0
                # 系统是否正在异步加载远程KV缓存
                load_kv_async = False

                # Get already-cached tokens.
                # 获取已缓存的token
                if request.num_computed_tokens == 0:
                    # 首次调度的请求：获取本地和外部缓存的token
                    # Get locally-cached tokens.
                    new_computed_blocks, num_new_local_computed_tokens = (
                        self.kv_cache_manager.get_computed_blocks(request)
                    )

                    # Get externally-cached tokens if using a KVConnector.
                    # 如果使用KVConnector，获取外部缓存的token
                    if self.connector is not None:
                        ext_tokens, load_kv_async = (
                            self.connector.get_num_new_matched_tokens(
                                request, num_new_local_computed_tokens
                            )
                        )
                        # ext_tokens为None的场景：
                        # 多连接器（MultiConnector）- 如果任何一个子连接器仍在进行匹配项查找，系统会立即返回 (None, False) - 最常见的原因
                        # 异步查找过程：当 KVConnector 需要执行异步操作来确定可加载的 token 数量
                        if ext_tokens is None:
                            # The request cannot be scheduled because
                            # the KVConnector couldn't determine
                            # the number of matched tokens.
                            # KVConnector 暂时无法确定可以从外部缓存加载的 token 数量，需要更多时间来完成查找过程
                            # 临时性状态，设计为非阻塞模式，以便继续处理其他请求
                            # 此请求被跳过，且放在跳过队列的最前面
                            self.waiting.pop_request()
                            skipped_waiting_requests.prepend_request(request)
                            continue
                        # 更新外部token数目
                        num_external_computed_tokens = ext_tokens

                    # Total computed tokens (local + external).
                    num_computed_tokens = (
                        num_new_local_computed_tokens + num_external_computed_tokens
                    )
                # KVTransfer: WAITING reqs have num_computed_tokens > 0
                # after async KV recvs are completed.
                else:
                    # 已部分处理的请求：直接使用已记录的已计算的token数量
                    # 新增的已计算的kv block数量
                    new_computed_blocks = self.kv_cache_manager.empty_kv_cache_blocks
                    # 新增的本地已计算的token数量
                    num_new_local_computed_tokens = 0
                    # 已计算的token数
                    num_computed_tokens = request.num_computed_tokens
                
                # encoder相关
                encoder_inputs_to_schedule = None
                new_encoder_compute_budget = encoder_compute_budget

                # KVTransfer: loading remote KV, do not allocate for new work.
                if load_kv_async:
                    # 正在加载远程KV，则此次不分配
                    assert num_external_computed_tokens > 0
                    num_new_tokens = 0
                # Number of tokens to be scheduled.
                else:
                    # We use `request.num_tokens` instead of
                    # `request.num_prompt_tokens` to consider the resumed
                    # requests, which have output tokens.
                    # 将要分配的新token数为request.num_tokens(输入+输出) - 已计算的token数
                    num_new_tokens = request.num_tokens - num_computed_tokens
                    # 新token数不超过阈值
                    threshold = self.scheduler_config.long_prefill_token_threshold
                    if 0 < threshold < num_new_tokens:
                        num_new_tokens = threshold 

                    # chunked prefill has to be enabled explicitly to allow
                    # pooling requests to be chunked
                    # 请求池化：将多个请求汇集到一个批次中进行处理
                    if (
                        not self.scheduler_config.chunked_prefill_enabled
                        and num_new_tokens > token_budget
                    ):
                        # 如果未启用chunked_prefill且new_token数目超过了预算
                        # 将这个请求推送至跳过队列
                        self.waiting.pop_request()
                        skipped_waiting_requests.prepend_request(request)
                        continue
                    
                    # 如果启用了chunked_prefill，则只生成token_budget数目的token
                    num_new_tokens = min(num_new_tokens, token_budget)
                    assert num_new_tokens > 0

                    # Schedule encoder inputs.
                    # encoder相关
                    if request.has_encoder_inputs:
                        (
                            encoder_inputs_to_schedule,
                            num_new_tokens,
                            new_encoder_compute_budget,
                        ) = self._try_schedule_encoder_inputs(
                            request,
                            num_computed_tokens,
                            num_new_tokens,
                            encoder_compute_budget,
                        )
                        if num_new_tokens == 0:
                            # The request cannot be scheduled.
                            break

                # Handles an edge case when P/D Disaggregation
                # is used with Spec Decoding where an
                # extra block gets allocated which
                # creates a mismatch between the number
                # of local and remote blocks.
                effective_lookahead_tokens = (
                    0 if request.num_computed_tokens == 0 else self.num_lookahead_tokens
                )
                
                # encoder相关
                # Determine if we need to allocate cross-attention blocks.
                if self.is_encoder_decoder and request.has_encoder_inputs:
                    # TODO(russellb): For Whisper, we know that the input is
                    # always padded to the maximum length. If we support other
                    # encoder-decoder models, this will need to be updated if we
                    # want to only allocate what is needed.
                    num_encoder_tokens = (
                        self.scheduler_config.max_num_encoder_input_tokens
                    )
                else:
                    num_encoder_tokens = 0
                
                # 分配kv blocks
                new_blocks = self.kv_cache_manager.allocate_slots(
                    request,
                    num_new_tokens + num_external_computed_tokens,
                    num_new_local_computed_tokens,
                    new_computed_blocks,
                    num_lookahead_tokens=effective_lookahead_tokens,
                    delay_cache_blocks=load_kv_async,
                    num_encoder_tokens=num_encoder_tokens,
                )

                if new_blocks is None:
                    # The request cannot be scheduled.
                    break

                # KVTransfer: the connector uses this info to determine
                # if a load is needed. Note that
                # This information is used to determine if a load is
                # needed for this request.
                if self.connector is not None:
                    # 在 KV 缓存块分配完成后，更新 KV 连接器的内部状态，为后续可能的外部 KV 缓存加载做准备，request：当前正在处理的请求对象；new_computed_blocks + new_blocks：为请求分配的所有 KV 缓存块；num_external_computed_tokens：需要从外部加载的令牌数量
                    self.connector.update_state_after_alloc(
                        request,
                        new_computed_blocks + new_blocks,
                        num_external_computed_tokens,
                    )
                    # 记录从外部缓存加载的令牌统计信息
                    self._update_connector_prefix_cache_stats(
                        request, num_external_computed_tokens
                    )

                # Request was already popped from self.waiting
                # unless it was re-added above due to new_blocks being None.
                # 将请求从waiting队列中移除
                request = self.waiting.pop_request()
                if load_kv_async:
                    # If loading async, allocate memory and put request
                    # into the WAITING_FOR_REMOTE_KV state.
                    # 如果从外部加载kv缓存，将请求状态设置为WAITING_FOR_REMOTE_KVS，然后跳过
                    skipped_waiting_requests.prepend_request(request)
                    request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
                    continue
                
                # 将请求移入running队列
                req_index += 1
                self.running.append(request)
                if self.log_stats:
                    request.record_event(
                        EngineCoreEventType.SCHEDULED, scheduled_timestamp
                    )
                if request.status == RequestStatus.WAITING:
                    # 请求在WAITING状态，新调度的请求+1
                    scheduled_new_reqs.append(request)
                elif request.status == RequestStatus.PREEMPTED:
                    # 请求在PREEMPTED状态，恢复的请求+1
                    scheduled_resumed_reqs.append(request)
                else:
                    raise RuntimeError(f"Invalid request status: {request.status}")
                
                # lora相关
                if self.lora_config and request.lora_request:
                    scheduled_loras.add(request.lora_request.lora_int_id)
                req_to_new_blocks[request.request_id] = (
                    self.kv_cache_manager.get_blocks(request.request_id)
                )
                # 设置该请求的token数映射
                num_scheduled_tokens[request.request_id] = num_new_tokens
                # 减少token预算
                token_budget -= num_new_tokens
                # 请求状态设置为RUNNING
                request.status = RequestStatus.RUNNING
                # 请求已计算的token数
                request.num_computed_tokens = num_computed_tokens
                # Count the number of prefix cached tokens.
                if request.num_cached_tokens < 0:
                    request.num_cached_tokens = num_computed_tokens
                # Encoder-related.
                if encoder_inputs_to_schedule:
                    scheduled_encoder_inputs[request.request_id] = (
                        encoder_inputs_to_schedule
                    )
                    # Allocate the encoder cache.
                    for i in encoder_inputs_to_schedule:
                        self.encoder_cache_manager.allocate(request, i)
                    encoder_compute_budget = new_encoder_compute_budget
```

* 最后创建`Scheduler`的输出数据`SchedulerOutput`：

```python
        # Check if the scheduling constraints are satisfied.
        # 本轮调度请求的token总数
        total_num_scheduled_tokens = sum(num_scheduled_tokens.values())
        # 保证本轮调度请求的token总数小于可调度的最大token数
        assert total_num_scheduled_tokens <= self.max_num_scheduled_tokens
        # 保证token预算大于0
        assert token_budget >= 0
        # 保证running队列中的请求数≤允许的最大同时运行的请求数
        assert len(self.running) <= self.max_num_running_reqs
        # Since some requests in the RUNNING queue may not be scheduled in
        # this step, the total number of scheduled requests can be smaller than
        # len(self.running).
        # 新调度的请求数 + 恢复运行的请求数 + 已在运行的请求数 应≤running队列的请求书 
        assert len(scheduled_new_reqs) + len(scheduled_resumed_reqs) + len(
            scheduled_running_reqs
        ) <= len(self.running)

        # Get the longest common prefix among all requests in the running queue.
        # This can be potentially used for cascade attention.
        # 为每个KV缓存组分别存储公共前缀块数量，为后续的级联注意力优化提供必要的元数据
        num_common_prefix_blocks = [0] * len(self.kv_cache_config.kv_cache_groups)
        if self.running:
            any_request = self.running[0]
            num_common_prefix_blocks = (
                self.kv_cache_manager.get_num_common_prefix_blocks(
                    any_request.request_id
                )
            )

        # Construct the scheduler output.
        # 创建调度器的输出数据
        # 将所有新调度的请求（scheduled_new_reqs）转换为NewRequestData对象，包含请求信息和新分配的KV缓存块ID。这部分数据用于后续模型执行时加载新请求的必要信息。
        new_reqs_data = [
            NewRequestData.from_request(
                req, req_to_new_blocks[req.request_id].get_block_ids()
            )
            for req in scheduled_new_reqs
        ]
        # 构建缓存请求数据：持续运行的请求、从抢占状态恢复的请求
        cached_reqs_data = self._make_cached_request_data(
            scheduled_running_reqs,
            scheduled_resumed_reqs,
            num_scheduled_tokens,
            scheduled_spec_decode_tokens,
            req_to_new_blocks,
        )

        # Record the request ids that were scheduled in this step.
        # 更新上一步调度的请求ID集合，用于跟踪调度历史和状态。
        self.prev_step_scheduled_req_ids.clear()
        self.prev_step_scheduled_req_ids.update(num_scheduled_tokens.keys())
        
        # 创建SchedulerOutput对象作为Scheduler的输出
        # 将调度决策转化为结构化的输出数据，作为模型执行引擎的输入
        scheduler_output = SchedulerOutput(
            scheduled_new_reqs=new_reqs_data,                                # 新调度请求数据
            scheduled_cached_reqs=cached_reqs_data,                          # 缓存请求数据
            num_scheduled_tokens=num_scheduled_tokens,                       # 每个请求调度的令牌数
            total_num_scheduled_tokens=total_num_scheduled_tokens,           # 总调度令牌数
            scheduled_spec_decode_tokens=scheduled_spec_decode_tokens,       # 推测解码令牌
            scheduled_encoder_inputs=scheduled_encoder_inputs,               # 编码器输入调度信息
            num_common_prefix_blocks=num_common_prefix_blocks,               # 公共前缀块数量（用于级联注意力优化）
            # finished_req_ids is an existing state in the scheduler,
            # instead of being newly scheduled in this step.
            # It contains the request IDs that are finished in between
            # the previous and the current steps.
            finished_req_ids=self.finished_req_ids,                          # 完成的请求ID
            free_encoder_mm_hashes=self.encoder_cache_manager.get_freed_mm_hashes(),    # 释放的编码器缓存哈希
        )

        # NOTE(Kuntai): this function is designed for multiple purposes:
        # 1. Plan the KV cache store
        # 2. Wrap up all the KV cache load / save ops into an opaque object
        # 3. Clear the internal states of the connector
        # 构建连接器元数据：如果启用了KV连接器，构建并附加连接器元数据，用于跨设备/跨节点KV缓存管理。
        if self.connector is not None:
            meta = self.connector.build_connector_meta(scheduler_output)
            scheduler_output.kv_connector_metadata = meta
        # 进行调度后的状态更新，主要用于更新计算令牌数等内部状态
        self._update_after_schedule(scheduler_output)
        return scheduler_output
```

### 2.4. Request状态分析

```mermaid
graph LR
  A[WAITING]
  B[WAITING_FOR_FSM]
  C[WAITING_FOR_REMOTE_KVS]
  D[RUNNING]
  E[PREEMPTED]
  F[FINISHED_STOPPED]
  G[FINISHED_LENGTH_CAPPED]
  H[FINISHED_ABORTED]
  I[FINISHED_IGNORED]

Start --> |初始状态| A

A --> |请求需要结构化输出且语法未编译| B
B --> |语法编译完成| A
A --> |请求需要从远程加载KV缓存| C
A --> |Scheduler分配资源成功| D

D --> |请求遇到停止标记（如EOS）正常完成| F
D --> |请求达到最大长度限制而完成| G
D --> |请求被用户或系统中止| H
D --> |请求被忽略（通常是因为提示长度超过模型限制）| I

D --> |资源不足被抢占| E
E --> |恢复资源| D
E --> |长时间无法恢复| 结束状态

C --> |KV缓存加载完成| A

subgraph 初始状态[初始状态]
A
B
end

subgraph 中间状态[中间状态]
D
E
C
end

subgraph 结束状态[结束状态]
F
G
H
I
end
```