# 03-KVCacheManager and KV Cache

## 1. 实现位置

```mermaid
graph LR

A[kv_cache_manager.py]
B[block_pool.py]
C[kv_cache_interface.py]

A -->|物理块管理| B
A -->|接口定义| C

subgraph KVCacheManagement[KVCacheManagement]
A
B
C
end

D[paged_attn.py]
E[_custom_ops.py]
F[chunked_prefill_paged_decode.py]

B -->|注意力机制的内存管理实现| D
B -->|分块预填充和分页解码实现| F
D -->|PagedAttention底层实现| E

subgraph PagedAttention[PagedAttention]
D
E
F
end

G[Scheduler]

G -->|分配与释放KV Cache资源| A

subgraph vLLM Engine[vLLM_Engine]
KVCacheManagement
PagedAttention
G
end
```

## 2. 模块关系

```mermaid
graph TD

A[Scheduler]

B[KVCacheBlocks]
C[KVCacheBlock]
D[KVCacheManager]

D -->|create_kv_cache_blocks| B
B -->|管理| C

A -->|get_block_ids| B
A -->|create| D
```

## 3. 内存管理过程

### 3.1. 层级关系

```mermaid
graph TD

A[BlockPool]
B[SingleTypeKVCacheManager]
C[AttentionMetadataBuilder]
D[PagedAttention]
E[底层硬件加速操作]

A --> |块分配/释放/缓存管理| B
B --> |块表管理、请求跟踪| C
C --> |元数据构建| D
D --> |缓存访问/注意力计算| E
```

1. 块分配与管理流程
BlockPool作为块管理的核心，负责：
- 维护KV缓存块的分配与释放
- 管理空闲块队列(free_block_queue)
- 支持前缀缓存机制(cached_block_hash_to_block)
SingleTypeKVCacheManager作为中间层，负责：
- 为每个请求跟踪分配的块(req_to_blocks)
- 计算所需块数量(get_num_blocks_to_allocate)
- 处理前缀缓存命中(find_longest_cache_hit)
- 释放请求完成后的块(free)

2. 元数据构建与传递
AttentionMetadataBuilder构建关键元数据：
- block_table: 映射请求序列到KV缓存块
- slot_mapping: 映射每个token到缓存中的具体位置
- seq_lens: 每个请求的序列长度
- query_start_loc: 查询起始位置
这些元数据从Block管理系统传递到PagedAttention，为注意力计算提供必要的上下文信息。

3. 缓存访问与注意力计算
PagedAttention作为硬件加速的接口层，提供两个核心方法：
- split_kv_cache - KV缓存分割，将原始KV缓存张量重塑为适合PagedAttention计算的格式
- write_to_paged_cache - 缓存写入
  - 将生成的key和value张量写入分页缓存
  - 使用slot_mapping确定每个token在缓存中的位置
  - 支持KV缓存量化(通过k_scale和v_scale)

4. 底层硬件加速
PagedAttention通过调用底层硬件加速操作实现高性能计算：
- ops.reshape_and_cache: 执行缓存写入操作
- ops.paged_attention_v1/v2: 执行分页注意力计算
- chunked_prefill_paged_decode: 处理预填充和 decode 阶段的注意力计算
这些操作直接与GPU内存交互，利用块表机制实现高效的非连续内存访问

### 3.2. 实施流程说明

KVCacheManager只做内存块的管理、分配，PagedAttention的具体实施在计算执行阶段进行：
1. 预填充阶段(Prefill)：当处理新的提示或序列开始时，需要将计算出的key和value写入KV缓存
2. 解码阶段(Decode)：在生成每个新token时，使用当前token的query与缓存的key-value对计算注意力
PagedAttention的计算执行阶段遵循以下流程：
1. 初始化阶段：
  - 根据注意力类型选择合适的后端实现（CPU、Triton、ROCm等）
  - KVCacheManager负责管理块分配和释放
2. 预填充阶段：
  - 计算初始提示的key和value
  - 通过write_to_paged_cache将它们写入KV缓存
  - KVCacheManager维护block_tables和slot_mapping
3. 解码阶段：
  - 对每个生成的token，计算其query向量
  - 调用相应后端的注意力计算函数（如paged_attention_v1、unified_attention等）
  - 这些函数利用block_table定位所需的KV缓存块，并执行注意力计算

### 3.3. 调用位置

- CPU平台：在vllm/vllm/v1/attention/backends/cpu_attn.py中，_PagedAttention.forward_decode方法调用ops.paged_attention_v1
- ROCm平台：使用chunked_prefill_paged_decode而非直接调用paged_attention_v1/v2
- Triton后端：使用Triton内核实现注意力计算，不直接调用这些函数，vLLM在CUDA平台上主要使用基于Triton内核的unified_attention实现分页注意力，而不是直接调用paged_attention_v1/v2函数
  - 核心文件：vllm/vllm/attention/ops/triton_unified_attention.py - 包含Triton内核实现
  - 关键组件：
    - kernel_unified_attention_2d：用于处理预填充（prefill）阶段的注意力计算
    - kernel_unified_attention_3d：用于处理解码（decode）阶段的注意力计算
    - unified_attention：Python接口函数，根据输入条件选择调用哪个内核

## 4. KV Cache管理

### 4.1. KVCacheManager/KVConnector

```mermaid
graph TD

A[Scheduler]
B[KVConnector]
C[Worker]
D[KVCacheManager]

A --> |Contains| B
A --> |Contains| D

B --> |bind_connector_metadata| C
C --> |_update_from_kv_xfer_finished| B
```

- KVCacheManager
  - 本地缓存管理器：负责管理本地 GPU/CPU 上的 KV 缓存块分配、释放和复用
  - 核心职责：维护 KV 缓存的块级分配状态，处理缓存命中逻辑，支持前缀缓存功能
  - 直接与模型交互：为模型运行时提供实际的 KV 缓存存储空间
- KVConnector
  - 远程缓存传输器：负责在调度器和工作器之间进行远程 KV 缓存的传输与管理
  - 核心职责：支持预填充/解码(P/D)和 KV 缓存卸载功能，实现跨设备/节点的缓存共享
  - 双角色设计：调度器端和工作器端各有一个对应实例，通过元数据交换实现协作

```mermaid
sequenceDiagram
  KVCacheManager->>KVCacheManager: 检查本地缓存
  activate KVCacheManager
  KVCacheManager->>KVConnector: 检查远程缓存
  activate KVConnector  
  KVCacheManager->>KVConnector: 提供请求占用的块ID信息
  KVConnector->>Worker: 发起远程KV Cache加载请求
  activate Worker
  Worker->>KVConnector: 加载远程KV Cache
  deactivate Worker
  KVConnector-->>KVCacheManager: 将远程缓存集成到本地管理系统
  deactivate KVCacheManager
  deactivate KVConnector
  
  KVCacheManager-->>KVConnector: 提供已完成请求的缓存信息
  activate KVCacheManager
  activate KVConnector
  KVConnector-->>Worker: 将缓存保存到远程存储
  KVConnector-->>KVCacheManager: 释放本地缓存
  deactivate KVCacheManager
  deactivate KVConnector
```

### 4.2. 调度过程

```
# 等待remote_kv
self._update_waiting_for_remote_kv(request)

# 首次调度的请求：获取本地和外部缓存的token
new_computed_blocks, num_new_local_computed_tokens = (
    self.kv_cache_manager.get_computed_blocks(request)
)

# 如果使用KVConnector，获取外部缓存的token
ext_tokens, load_kv_async = (
    self.connector.get_num_new_matched_tokens(
    request, num_new_local_computed_tokens
    )
)

# 已部分处理的请求：直接使用已记录的已计算token数量
new_computed_blocks = self.kv_cache_manager.empty_kv_cache_blocks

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
```

### 4.3. kv_cache_manager/kv_cache_utils

> KVCacheManager
Scheduler._update_waiting_for_remote_kv
KVCacheManager.get_computed_blocks
KVCacheManager.empty_kv_cache_blocks
KVCacheManager.allocate_slots

#### KVCacheBlocks

- KVCacheBlocks是KVCacheManager的分配结果，作为KVCacheManager与Scheduler之间的接口，将KVCacheManager中的内部数据结构实现隐藏起来，不被Scheduler感知
- 核心属性是blocks：

```
    blocks: tuple[Sequence[KVCacheBlock], ...]
    """
    blocks中的每个元素代表一个kv_cache_group，kv_cache_group中的每个元素是一个kv_cache_block(KVCacheBlock)
    KVCacheBlock在kv_cache_utils.py中实现
    通过i、j双重索引，可以访问特定缓存组中的特定块
    现阶段，假设每个kv_cache_groups有同样多的blocks
```

- 提供多个方法：
  - __add__：合并两个KVCacheBlocks实例
  - get_block_ids：获取块ID的嵌套结构
  - get_unhashed_block_ids：获取未哈希块的ID
  - new_empty：创建空的KVCacheBlocks实例

#### KVCacheBlock

- 单个缓存块的具体实现：

```
class KVCacheBlock:
    """KV-cache block metadata."""

    # Block ID, ranging from 0 to num_gpu_blocks - 1.
    # 块标识符
    block_id: int
    # Reference count.
    # 块引用计数
    ref_cnt: int = 0
    # The hash key (block hash + group id) of the block, only available
    # when the block is full and cached.
    # 块hash值，主要用于支持前缀缓存机制（Prefix Caching）
    _block_hash: BlockHashWithGroupId | None = None

    # Used to construct a doubly linked list for free blocks.
    # These two attributes should only be manipulated by FreeKVCacheBlockQueue.
    # 双向链表，用于对空闲块进行管理
    prev_free_block: "KVCacheBlock | None" = None
    next_free_block: "KVCacheBlock | None" = None

    # Whether the block is a null block that should never be cached.
    # 当此块为NULL时，不应该被缓存
    is_null: bool = False
```

#### FreeKVCacheBlockQueue

> vllm/v1/core/kv_cache_utils.py

FreeKVCacheBlockQueue 是 vLLM 中实现的一个自定义双向链表数据结构，专门用于高效管理空闲的 KV 缓存块，它将KVCacheBlock对象组织成一个双向链表，主要解决以下问题：
1. 支持 O(1) 时间复杂度的中间元素移除 - 与 Python 内置的 deque 相比，该实现允许在不遍历整个队列的情况下，直接从队列中间移除指定块；
2. 性能优化 - 通过直接操作块对象自身的属性（prev_free_block 和 next_free_block），避免在链表操作时分配额外的 Python 对象，从而缩小与 C++ 实现的 deque 的性能差距。
队列的排序遵循特定的驱逐顺序策略：
1. 初始状态 - 按块 ID 排序
2. 释放后的排序 - 按照 LRU（最近最少使用）原则：
  - 最久未使用的块位于队列前端（优先被驱逐）
  - 如果两个块具有相同的最后访问时间（由同一会话分配），则哈希令牌较多的块（块链的尾部）位于前端
这种顺序是通过在释放请求的块时反转块顺序来维护的，而这个操作在该类外部执行。

##### init

```
    def __init__(self, blocks: list[KVCacheBlock]) -> None:
        self.num_free_blocks = len(blocks)

        # Initialize doubly links of consecutive blocks
        # 按块ID来初始化双向链表
        for i in range(self.num_free_blocks):
            if i > 0:
                blocks[i].prev_free_block = blocks[i - 1]
            if i < self.num_free_blocks - 1:
                blocks[i].next_free_block = blocks[i + 1]

        # Create a fake head and a tail block for the doubly linked list to
        # reduce branching in the code
        #
        # The implementation guaranteed that the fake head and tail
        # are NEVER got popped, so we could safely assume each real blocks
        # in the queue has prev and next blocks.
        # 创建头尾两个哨兵节点，用来减少处理链表头尾产生的分支
        self.fake_free_list_head = KVCacheBlock(block_id=-1)
        self.fake_free_list_tail = KVCacheBlock(block_id=-1)
        if self.num_free_blocks > 0:
            # Connect fake_head and fake_tail to the first and last block
            # respectively.
            self.fake_free_list_head.next_free_block = blocks[0]
            blocks[0].prev_free_block = self.fake_free_list_head
            self.fake_free_list_tail.prev_free_block = blocks[-1]
            blocks[-1].next_free_block = self.fake_free_list_tail
        else:
            # For empty list, simply connect the fake head and tail.
            self.fake_free_list_head.next_free_block = self.fake_free_list_tail
            self.fake_free_list_tail.prev_free_block = self.fake_free_list_head
```

##### popleft

> 弹出队列最前的空闲块

```
    def popleft(self) -> KVCacheBlock:
        """Pop the first free block and reduce num_free_blocks by 1.

        Returns:
            The first free block.
        """
        # 没有空闲块
        if (
            self.fake_free_list_head.next_free_block is self.fake_free_list_tail
            or self.fake_free_list_head.next_free_block is None
        ):
            assert self.num_free_blocks == 0, (
                f"num_free_blocks ({self.num_free_blocks}) is out of sync "
                "with the free list."
            )
            raise ValueError("No free blocks available")
        # 待被弹出的第一个空闲块
        first_block: KVCacheBlock = self.fake_free_list_head.next_free_block
        # 如果第一个空闲块后没有空闲块了（说明有问题）
        if first_block.next_free_block is None:
            # This should not happen if the block is from the free list.
            # It indicates a bug in the caller's logic.
            raise RuntimeError(
                "Invalid block found in popleft() "
                "which doesn't have a valid next_free_block"
            )

        # Connect fake_head and the next block of first_block (i.e. second block
        # or fake tail).
        # 将头节点与第一个空闲块的下一个节点相连
        self.fake_free_list_head.next_free_block = first_block.next_free_block
        first_block.next_free_block.prev_free_block = self.fake_free_list_head
        
        # Remove the block from the linked list.
        # 将第一个空闲块从队列移出
        first_block.prev_free_block = first_block.next_free_block = None
        # 计数减一
        self.num_free_blocks -= 1
        return first_block
```

#### KVCacheManager

> vllm/v1/core/kv_cache_manager.py

KV Cache资源管理：

```mermaid
graph TD

A[KVCacheManager]
B[KVCacheCoordinator]
C[KVCacheConfig]
D[BlockPool]
E[single_type_managers]

A --> B
A --> C
A -->|通过KVCacheCoordinator| D
B --> D
B --> E
```

##### get_computed_blocks

```
    def get_computed_blocks(self, request: Request) -> tuple[KVCacheBlocks, int]:
    # 获取某个请求已经缓存了的KVCacheBlock数
        """Get the computed (cached) blocks for the request.
        Note that the computed blocks must be full.

        Args:
            request: The request to get the computed blocks.

        Returns:
            A tuple containing:
                - A list of blocks that are computed for the request.
                - The number of computed tokens.
        """
        # Prefix caching is disabled or
        # When the request requires prompt logprobs, we skip prefix caching.
        # 判断何时禁用前缀缓存
        if not self.enable_caching or (
            request.sampling_params is not None
            and request.sampling_params.prompt_logprobs is not None
        ):
            return self.empty_kv_cache_blocks, 0

        # NOTE: When all tokens hit the cache, we must recompute the last token
        # to obtain logits. Thus, set max_cache_hit_length to prompt_length - 1.
        # This can trigger recomputation of an entire block, rather than just
        # the single last token, because allocate_slots() requires
        # num_computed_tokens to be block-size aligned. Removing this limitation
        # could slightly improve performance in the future.
        # 设置缓存命中长度限制
        max_cache_hit_length = request.num_tokens - 1
        # 查找最长已缓存的token前缀，避免重复计算
        # 具体的实现依赖不同类型的KV Coordinator
        # KVCacheCoordinatorNoPrefixCache: 禁用Prefix Cache时使用，始终返回空
        # UnitaryKVCacheCoordinator: 只有一种KV缓存类型的模型使用
        # HybridKVCacheCoordinator: 混合多种注意力机制的模型使用，如同时使用全注意力和滑动窗口注意力
        computed_blocks, num_new_computed_tokens = (
            self.coordinator.find_longest_cache_hit(
                request.block_hashes, max_cache_hit_length
            )
        )

        if self.log_stats:
            assert self.prefix_cache_stats is not None
            self.prefix_cache_stats.record(
                num_tokens=request.num_tokens,
                num_hits=num_new_computed_tokens,
                preempted=request.num_preemptions > 0,
            )
        # 如果computed_blocks非空，创建KVCacheBlocks
        return self.create_kv_cache_blocks(computed_blocks), num_new_computed_tokens
```

##### allocate_slots

为一个请求分配新的KVCacheBlocks，函数定义：

```
def allocate_slots(
    self,
    request: Request,                    # 要分配缓存的请求
    num_new_tokens: int,                  # 需要分配的新令牌数量
    num_new_computed_tokens: int = 0,     # 前缀缓存命中的新计算令牌
    new_computed_blocks: KVCacheBlocks | None = None,  # 前缀缓存块
    num_lookahead_tokens: int = 0,        # 推测解码的前瞻令牌数
    delay_cache_blocks: bool = False,      # 是否延迟缓存块（用于分布式KV传输）
    num_encoder_tokens: int = 0,          # 编码器令牌数（多模态模型）
) -> KVCacheBlocks | None:               # 返回新分配的块或None（分配失败）
```

```
        if num_new_tokens == 0:
            raise ValueError("num_new_tokens must be greater than 0")

        if new_computed_blocks is not None:
            new_computed_block_list = new_computed_blocks.blocks
        else:
            new_computed_block_list = self.empty_kv_cache_blocks.blocks
        
        # Free the blocks that are skipped during the attention computation
        # (e.g., tokens outside the sliding window).
        # We can do this even if we cannot schedule this request due to
        # insufficient free blocks.
        # Should call this function before allocating new blocks to reduce
        # the number of evicted blocks.
        # 去除要跳过的KV Blocks
        # 跳过的逻辑判断在SingleTypeKVCacheManager.remove_skipped_blocks中实现
        # 在注意力计算中判断需要跳过的块的数目，不同注意力类型有不同的跳过策略
        # SlidingWindow: 跳过滑动窗口之前的token
        # ChunkedLocalAttention: 跳过当前chunk之前的所有chunk
        # FullAttention: 不跳过
        # 在注意力计算前，由KVCacheManager自动调用
        self.coordinator.remove_skipped_blocks(
            request.request_id, request.num_computed_tokens
        )

        # The number of computed tokens is the number of computed tokens plus
        # the new prefix caching hits
        # 计算本地已经计算了的token数，包括此请求已经计算的token数 + 前缀缓存命中的已计算token数
        num_computed_tokens = request.num_computed_tokens + num_new_computed_tokens
        # 需要分配空间的token总数为：
        # 已计算的token总数 + 此请求需要分配的token数 + 推测解码的前瞻token数
        # 模型支持的最长token数（max_model_len）
        # 中较小的一个
        num_tokens_need_slot = min(
            num_computed_tokens + num_new_tokens + num_lookahead_tokens,
            self.max_model_len,
        )
        
        # 计算需要分配的KV缓存块
        # 具体的计算在SingleTypeKVCacheManager.get_num_blocks_to_allocate中
        # 需要的总块数 = ceil(需要的总token数 / 块大小)
        # 减去新命中缓存块、已分配块、可驱逐块
        num_blocks_to_allocate = self.coordinator.get_num_blocks_to_allocate(
            request_id=request.request_id,
            num_tokens=num_tokens_need_slot,
            new_computed_blocks=new_computed_block_list,
            num_encoder_tokens=num_encoder_tokens,
        )
        # 如果需要的KV块大于block_pool中的空闲块数目，则无法分配
        if num_blocks_to_allocate > self.block_pool.get_num_free_blocks():
            # Cannot allocate new blocks
            return None

        # Touch the computed blocks to make sure they won't be evicted.
        if self.enable_caching:
            # 给该KV块计数加一，避免被驱逐
            self.block_pool.touch(new_computed_block_list)
        else:
            assert not any(new_computed_block_list), (
                "Computed blocks should be empty when prefix caching is disabled"
            )
        
        # 将新的计算块保存到块请求列表中，确保后续分配操作不会因为块列表不完整而失败，并保证请求的块列表始终包含所有已计算块，避免状态不一致问题
        # 用于：
        # 前缀缓存命中：当请求的前缀在缓存中命中，新计算块需要被正确地添加到请求的块列表中
        # 请求初始化：新请求首次分配块时，需要建立完整的块列表
        # 内存管理：确保所有已计算块都被正确管理
        # save_new_computed_blocks不处理已在self.num_cached_block中的请求，认为这类请求属于运行中的请求，不应有新计算块
        if new_computed_block_list is not self.empty_kv_cache_blocks.blocks:
            # Append the new computed blocks to the request blocks until now to
            # avoid the case where the new blocks cannot be allocated.
            self.coordinator.save_new_computed_blocks(
                request.request_id, new_computed_block_list
            )
        # 请求分配新的KV块
        # 这里使用num_tokens_need_slot，是因为token数量可适用于不同注意力类型的缓存管理器，允许内部实现对块分配做更精细的控制和优化
        # num_blocks_to_allocate是保守的估计，总是大于或等于实际分配的块数
        # coordinator中调用各kv_cache_manager实现的allocate_new_blocks
        # single_type_kv_cache_manager.py中，根据不同的attention机制，做了不同的kv_cache_manager的实现
        new_blocks = self.coordinator.allocate_new_blocks(
            request.request_id, num_tokens_need_slot, num_encoder_tokens
        )

        # P/D: delay caching blocks if we have to recv from
        # remote. Update state for locally cached blocks.
        # 如果禁用了KV缓存功能或者要求延迟缓存，则创建KVCacheBlocks对象，并提前返回
        if not self.enable_caching or delay_cache_blocks:
            return self.create_kv_cache_blocks(new_blocks)

        # NOTE(woosuk): We want to commit (cache) up to num_computed_tokens +
        # num_new_tokens, but must exclude "non-committable" tokens (e.g.,
        # draft tokens that could be rejected). Therefore, we cap the number
        # at `request.num_tokens`, ensuring only "finalized" tokens are cached.
        # 计算需要缓存的token数
        num_tokens_to_cache = min(
            num_computed_tokens + num_new_tokens, request.num_tokens
        )
        # coordinator调用各manager实现的cache_blocks功能
        # 缓存内存块
        self.coordinator.cache_blocks(request, num_tokens_to_cache)
        
        # 创建KVCacheBlock对象
        return self.create_kv_cache_blocks(new_blocks)
```

#### 不同类型的KVCacheManager

> vllm/v1/core/single_type_kv_cache_manager.py

```mermaid
classDiagram
SingleTypeKVCacheManager <|-- FullAttentionManager
SingleTypeKVCacheManager <|-- SlidingWindowManager
SingleTypeKVCacheManager <|-- ChunkedLocalAttentionManager
SingleTypeKVCacheManager <|-- MambaManager
SingleTypeKVCacheManager <|-- CrossAttentionManager

  class SingleTypeKVCacheManager {
      +get_num_blocks_to_allocate()
      +save_new_computed_blocks()
      +allocate_new_blocks()
      +cache_blocks()
      +free()
      +get_num_common_prefix_blocks()
      +find_longest_cache_hit()
      +remove_skipped_blocks()
      +get_num_skipped_tokens()
  }
  class FullAttentionManager{
      +find_longest_cache_hit()
      +get_num_common_prefix_blocks()
  }
  class SlidingWindowManager{
      +find_longest_cache_hit()
      +get_num_skipped_tokens()
      +get_num_common_prefix_blocks()
  }
  class ChunkedLocalAttentionManager{
      +find_longest_cache_hit()
      +get_num_skipped_tokens()
      +get_num_common_prefix_blocks()      
  }

class MambaManager{
      +find_longest_cache_hit()
      +get_num_skipped_tokens()
      +get_num_common_prefix_blocks() 
+allocate_new_blocks()
}

class CrossAttentionManager{
+save_new_computed_blocks()
+cache_blocks()
+get_num_common_prefix_blocks() 
+find_longest_cache_hit()
}
```

##### SingleTypeKVCacheManager

- 成员变量：

```
def __init__(
        self,
        kv_cache_spec: KVCacheSpec,
        block_pool: BlockPool,
        kv_cache_group_id: int,
        dcp_world_size: int = 1,
        pcp_world_size: int = 1,
    ) -> None:
        """
        Initializes the SingleTypeKVCacheManager.
        Args:
            kv_cache_spec: The kv_cache_spec for this manager.
            block_pool: The block pool.
            kv_cache_group_id: The id of the kv cache group of this manager.
        """
        # 单个KV缓存块的大小，由kv_cache_spec指定
        self.block_size = kv_cache_spec.block_size
        # 数据并行世界大小
        self.dcp_world_size = dcp_world_size
        # 流水线并行世界大小
        self.pcp_world_size = pcp_world_size
        # 如果存在并行处理，调整块大小以适应并行计算
        if dcp_world_size * pcp_world_size > 1:
            self.block_size *= dcp_world_size * pcp_world_size
        # KV缓存规格对象，包含缓存配置信息
        self.kv_cache_spec = kv_cache_spec
        # 块内存池对象，负责管理可用的KV缓存块资源
        self.block_pool = block_pool
        # 请求ID到分配块列表的映射，用于跟踪每个请求分配的块
        # 当请求完成时，通过此映射可以释放相关的所有块
        self.req_to_blocks: defaultdict[str, list[KVCacheBlock]] = defaultdict(list)
        # 记录每个正在运行的请求当前缓存的块数量
        # 仅用于跟踪正在运行的请求，不跟踪被抢占的请求数据
        self.num_cached_block: dict[str, int] = {}
        # 此管理器所属的KV缓存组ID，用于在多组缓存之间进行区分
        self.kv_cache_group_id = kv_cache_group_id
        # 空块引用，指向block_pool中的空块对象，用于标记无效或占位的块位置
        self._null_block = block_pool.null_block
```

- get_num_blocks_to_allocate()：获取本次请求需要分配的缓存块数

```
        # 计算存储num_tokens个token所需的最小块数量。由于每个块的大小是self.block_size，即使token数量不能完全填满一个块，也需要分配一整个块。
        num_required_blocks = cdiv(num_tokens, self.block_size)
        # 需要新分配的块数 = 总需求块数 - 前缀缓存命中块（new_computed_blocks中的块已经存在，可以直接使用） - 已分配块
        num_new_blocks = (
            num_required_blocks
            - len(new_computed_blocks)
            - len(self.req_to_blocks[request_id])
        )
        # If a computed block of a request is an eviction candidate (in the
        # free queue and ref_cnt == 0), it will be changed from a free block
        # to a computed block when the request is allocated, so we also count
        # it as needed to be allocated.
        # 某些计算块虽然在new_computed_blocks中，但它们可能处于可被回收的状态（引用计数为0，且不是空块）。这些块当前可能在空闲队列中，但当请求被分配时，它们需要从空闲块转变为计算块，因此也需要被计算在内。
        num_evictable_computed_blocks = sum(
            blk.ref_cnt == 0 and not blk.is_null for blk in new_computed_blocks
        )
        # 最终返回需要分配的总块数，包括全新分配的块和从可回收状态转变的块。
        return num_new_blocks + num_evictable_computed_blocks
```

- save_new_computed_blocks()：将新的计算块（new_computed_blocks）保存到块请求列表（self.req_to_blocks[request_id]）中，new_computed_blocks`包含一组KVCacheBlock对象；
- allocate_new_blocks()：通过block_pool.get_new_blocks()来分配新的内存块，分配到的内存块保存到self.req_to_blocks[request_id]列表中
- cache_blocks()：缓存模型计算过程中生成的KV对（建立逻辑引用关系，而不是数据复制），在 BlockPool 的 cached_block_hash_to_block 映射中记录块的哈希值与块对象的关联
  1. 缓存过程详解：
    - 当调用 cache_blocks 方法时，系统计算请求中完全填满的块（full blocks）的哈希值
    - 这些哈希值与对应块对象的引用被存储在 cached_block_hash_to_block 映射中
    - 每个块的哈希值通过 make_block_hash_with_group_id 函数与KV缓存组ID关联，形成唯一标识符
  2. 引用机制：
    - 当有新请求到来且与某个缓存块的前缀匹配时，系统使用 touch 方法增加该块的引用计数
    - 引用计数增加会自动将块从空闲队列中移除，防止被回收
    - 当所有引用该块的请求完成时，引用计数归零，块被放回空闲队列，等待重用
  3. 数据复用流程：
    - 当新请求命中缓存前缀时，系统直接引用已存在的GPU内存块，避免重新计算KV值
    - 这种机制在有相似前缀的请求之间实现了高效的数据复用，大幅减少了内存消耗和计算量
- free()：调用block_pool.free_blocks
- get_num_common_prefix_blocks()：识别并返回所有当前活动请求共享的公共前缀块数量。这是级联注意力（cascade attention）计算的关键支持机制；
该函数的主要职责是：
1. 识别公共前缀块：找到所有已分配KV缓存的请求都共享的前缀块
2. 计算共享块数量：返回这些公共前缀块的总数
3. 支持级联注意力：为级联注意力计算提供基础，实现公共前缀的一次计算、多次复用
公共前缀块的识别基于引用计数机制：
- 每个KV缓存块都有一个引用计数（ref_cnt），记录当前引用该块的请求数量
- 如果一个块的引用计数等于当前活动请求的总数（len(self.req_to_blocks)），则说明该块被所有请求共享
- 函数从左到右遍历请求的块列表，统计连续的共享块数量，直到遇到非共享块
- find_longest_cache_hit()：查找请求前缀在KV Cache中的最长匹配，是前缀缓存机制的关键实现；
该方法的主要职责是：
1. 查找最长缓存前缀：从请求的块哈希列表中，查找最长的连续缓存命中前缀，长度不超过 max_length
2. 多组缓存协调：确保找到的前缀对所有指定的KV缓存组都有效（共同前缀）
3. Eagle Drafting 支持：当启用Eagle时，会丢弃最后一个匹配块，强制重新计算以获取Eagle Drafting Head所需的隐藏状态
4. 注意力类型适配：需要根据不同注意力类型（如Full Attention、Sliding Window Attention等）进行定制实现
不同注意力机制的实现方式：
- FullAttentionManager (全注意力)
  - 实现方式：从左到右顺序扫描块哈希列表
  - 终止条件：遇到第一个未缓存的块或达到最大长度
  - 特点：适合全注意力模型，所有历史token都参与注意力计算
- ChunkedLocalAttentionManager (分块局部注意力)
  - 实现方式：考虑局部注意力窗口，仅处理窗口内的块
  - 特点：对超出局部窗口的块标记为null，优化内存使用
- MambaManager (Mamba模型注意力)
  - 实现方式：从右到左逆向搜索，找到第一个匹配块即停止
  - 特点：利用Mamba模型只需要最新状态的特性，实现早期终止优化
- CrossAttentionManager (交叉注意力)
  - 实现方式：直接返回空列表，不支持前缀缓存
  - 特点：交叉注意力块包含请求特定的编码器状态，无法在请求间共享
- remove_skipped_blocks()：移除和释放不再需要用于注意力计算的KV缓存块，调用get_num_skipped_tokens获取需要跳过的token数量（该方法针对不同注意力类型有不同实现）
- get_num_skipped_tokens()：不同注意力类型的差异实现：
  - FullAttentionManager：不跳过任何块，实现为空
  - SlidingWindowAttentionManager：跳过滑动窗口之外的历史块
  - ChunkedLocalAttentionManager：跳过当前注意力块左侧的块
  - MambaManager：目前不跳过任何块（待实现）
  - CrossAttentionManager：不跳过任何块，因为编码器状态在整个解码过程中都需要

##### 比较/差异

这些KVCacheManager类都继承自SingleTypeKVCacheManager抽象基类，用于管理不同注意力机制的KV缓存。它们的主要区别在于缓存管理策略和适用的注意力类型：

|KVCacheManager类型|注意力类型|特点|应用场景|
|---|---|---|---|
|SingleTypeKVCacheManager||基类，提供了KV缓存管理的通用功能，包括：管理请求ID到块的映射、计算所需分配的块数量、保存新计算的块、分配新块、缓存块。||
|FullAttentionManager|完整注意力|实现FullAttention的缓存管理，不会移除任务历史块，支持计算请求间的公共前缀块数|标准Transformer模型的完整注意力层，需要保持所有历史token用于注意力计算的场景|
|SlidingWindowManager|滑动窗口注意力|实现滑动窗口注意力机制，只保留最近sliding_window大小的token，会移除超出滑动窗口的块以节省内存，缓存查找策略考虑了滑动窗口大小|长文本处理模型（如Llama、GPT-4等），需要限制注意力范围以提高效率和降低内存使用的场景，处理超过模型上下文窗口的序列|
|ChunkedLocalAttentionManager|分块局部注意力|实现分块局部注意力机制，将输入分块，基于attention_chunk_size将输入分块，只在块内进行注意力计算，缓存策略区分窗口内和窗口外的块，不支持Eagle和DCP功能|需要在局部窗口内进行高效注意力计算的场景，如某些特定的Transformer变体，适合特定的注意力模式，如块级别的局部注意力|
|MambaManager|Mamba模型的线性注意力|专为Mamba模型（状态空间模型）设计，从右向左搜索缓存命中，只需要最后一个匹配块，支持额外分配推测解码块（num_speculative_blocks），不支持级联注意力，不支持DCP功能|Mamba类模型（使用线性注意力而非自注意力），需要线性时间复杂度的序列处理任务，结合推测解码（MTP/EAGLE）的Mamba模型|
|CrossAttentionManager|交叉注意力|专为编码器-解码器模型的交叉注意力设计，不进行块的共享缓存（save_new_computed_blocks和cache_blocks为空或抛出异常），不支持缓存命中查找，不计算公共前缀块数|多模态模型（处理不同类型输入如文本和图像），编码器-解码器架构（如T5、Whisper等），每个请求有唯一编码器状态的场景|

#### KVCacheCoordinator

通过self.single_type_managers关联到具体的KVCacheManager的实现，get_num_blocks_to_allocate、save_new_computed_blocks、allocate_new_blocks、cache_blocks、free、get_num_common_prefix_blocks、remove_skipped_blocks均调用具体的KVCacheManager实现的接口。

### 4.4. block_pool

BlockPool类提供分配、释放、缓存kv cache blocks的接口，是实际用于管理KVCacheBlocks的类，free_block_queue队列按被驱逐的顺序存储空闲块，以实现分配、释放与缓存驱逐，cached_block_hash_to_block将block hash与缓存块映射起来，以支持通过hash值找到缓存的块。

#### 成员变量与成员函数

- 输入参数：
  - num_gpu_blocks：内存池中的gpu块；
  - enable_caching：是否启用前缀缓存；
  - hash_block_size：计算block hash时使用的块大小，一般情况下block_size == hash_block_size，当不同KV缓存组（kv_cache_group）使用不同的块大小时，实际块大小是hash_block_size的整数倍；
  - enable_kv_cache_events：是否启用KV缓存事件，调试过程中，可以将kv_cache_events设置为true，监控和管理kv cache状态变化；

```mermaid
graph TD

A[BlockPool]
B[KVCacheBlock list]
C[FreeKVCacheBlockQueue]
D[KVCacheEvent queue]

A --> B
A --> C
A --> D
```

- get_cached_block：根据块哈希和KV缓存组ID列表查找并获取对应的缓存块，前缀缓存（Prefix Caching）机制的关键组成部分；
- cache_full_blocks：将完整的KV缓存块添加到前缀缓存系统。它是vLLM前缀缓存（Prefix Caching）机制的关键组成部分，负责将计算完成的完整块标记为可缓存状态，并更新相关元数据；
  - 计算KV Cache Block的hash
  - 更新元数据
  - 注册前缀缓存
- get_new_blocks：从空闲内存块池中获取新的块

```
    def get_new_blocks(self, num_blocks: int) -> list[KVCacheBlock]:
        """Get new blocks from the free block pool.

        Note that we do not check block cache in this function.

        Args:
            num_blocks: The number of blocks to allocate.

        Returns:
            A list of new block.
        """
        # 如果待获取的内存块数大于空闲内存块数
        if num_blocks > self.get_num_free_blocks():
            raise ValueError(f"Cannot get {num_blocks} free blocks from the pool")
        
        # 从空闲内存块队列从弹出最左侧的num_blocks块内存块
        ret: list[KVCacheBlock] = self.free_block_queue.popleft_n(num_blocks)

        # In order to only iterate the list once, we duplicated code a bit
        if self.enable_caching:
        # 如果启用前缀缓存（Prefix caching）
            for block in ret:
                # 缓存驱逐检查，如果该块在前缀缓存中，则移除块映射
                # 确保重新分配的块不再保留之前的缓存状态
                self._maybe_evict_cached_block(block)
                # 断言引用计数为0，确保它确实来自于空闲块
                assert block.ref_cnt == 0
                # 增加块的引用计数
                block.ref_cnt += 1
                if self.metrics_collector:
                    self.metrics_collector.on_block_allocated(block)
        else:
            for block in ret:
                assert block.ref_cnt == 0
                block.ref_cnt += 1
                if self.metrics_collector:
                    self.metrics_collector.on_block_allocated(block)
        return ret
```

- touch：处理前缀缓存命中时的块状态管理，标记块被使用，通过增加引用计数并可能从空闲队列中移除块，确保块不会被错误回收，同时支持前缀缓存复用
- free_blocks：引用计数-1，如果引用计数为0，将此块添加到空闲块列表中
- evict_blocks：根据块ID，将内存块从前缀缓存中驱逐

#### 内存块管理方式

```mermaid
graph LR

A[FreeKVCacheBlockQueue]

A --> |创建| B[BlockPool.__init__]
A --> |移除空闲块| C[BlockPool.get_new_blocks]
A --> |移除空闲块| D[BlockPool.touch]
A --> |返回空闲块| E[BlockPool.free_blocks]
A --> |获取空闲块数| F[BlockPool.get_num_free_blocks]
```