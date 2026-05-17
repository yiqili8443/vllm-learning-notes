# 04-PagedAttention

## 1. PagedAttention基本概念

### 核心原理

PagedAttention将请求的KV Cache切分成不同的block，每个block中包含特定数目token的注意力键值对（在具体的实现里，block_size=16，也就是说，一个block包含16个token的kv值），这些block不一定存储在连续的内存空间中，而是通过像操作系统中的虚拟内存那样，使用页表进行管理：

| OS概念 | PagedAttention |
| --- | --- |
| 进程 | 一个序列（sequence）|
| 虚拟页 | 逻辑KV Block |
| 物理页 | 物理KV Block |
| 页表 | block table |
| Copy-on-write | beam/sampling分叉 |

* 按block进行小内存分配，且按需分配 ==> 减少内部碎片
* Block size相同 ==> 减少外部碎片
* 实现block层级的跨序列/跨请求内存共享

### 具体实现

1. 一个请求的KV Cache由一系列逻辑上的KV Block代表，在新token生成时，按从左到右的顺序，依次在KV Block中填充它们的KV Cache；
2. 2. 一个块管理器（Block manager）将从GPU DRAM分配一块连续的段，并切分成物理上的KV Blocks（同样的事情在CPU RAM上也会进行，也会有块管理器，用于在GPU显存不够时进行换出；

```
GPU worker

GPU DRAM
┌──────────────────────────────┐
│  big contiguous KV arena     │
│  ┌────┬────┬────┬────┐      │
│  │ B0 │ B1 │ B2 │ B3 │ ...  │  ← physical KV blocks
│  └────┴────┴────┴────┘      │
└──────────────────────────────┘
          ▲
          │ block table 映射
          ▼
   logical KV blocks
   (per sequence)

CPU RAM（swap 用）
┌──────────────────────────────┐
│  big contiguous KV arena     │
│  ┌────┬────┬────┬────┐      │
│  │ C0 │ C1 │ C2 │ C3 │ ...  │
│  └────┴────┴────┴────┘      │
└──────────────────────────────┘
```

3. KV Block Manager还维护一张block table，用于映射逻辑与物理KV块，每个表项记录物理块号、逻辑块号和填充的token数；
4. 在LLM的decoding阶段，vLLM通过PagedAttention kernel以逻辑上的KV块的形式访问之前生成的KV Cache，并将新生成的KV Cache存储至物理KV块中；
    * 将多个token存储至一个KV块中（当block_size > 1时，默认为16），使用PagedAttention kernel并行处理多个位置的KV Cache，从而提高硬件利用率、减少延迟；
5. 对于并行采样来说，即并行使用相同的prompt，生成不同的output，vllm使用copy-on-write机制，即使用refcnt统计对当前KV Block引用的采样数目，若生成了新的output时，refcnt大于1，则为这次生成分配新的物理块，并将之前的信息拷贝过来，减小refcnt；==> 可用于长上下文情景；
6. Beam search：选择top k个生成结果；
7. Prefix caching ==> 公用长prompt场景。

### CUDA Kernel

按照论文所述，他们实现了如下几种GPU Kernel：

1. Fused reshape and block write：用于transformer层中，将新的KV Cache拆分成block，并变形为优化后的memory layout形式，并按照block table中指定的物理位置存储；
2. Fusing block read and attention：使用FasterTransformer (https://github.com/NVIDIA/FasterTransformer)根据block table读取KV Cache，并同时执行attention操作，为了保证内存访问的合并性，为每个内存块分配一个GPU线程束（warp）进行读取。同时，还实现了对同一请求批次中不同序列长度的支持；
3. Fused block copy：在copy-on-write时进行block copy，如果使用原始的cudaMemcpyAsync（只能复制连续的内存区域），会触发很多小数据搬动，每次API调用都会有核函数启动开销，造成严重的性能损失，因此开发了一个专用的内核函数，在内核中接收多个复制任务的信息（源地址、目标地址、大小），在单次内核启动中完成所有块的复制操作，在内核内部处理内存访问的复杂性；

## 2. PagedAttention实现

1. Python接口层：
- paged_attn.py - 定义了PagedAttention类的Python接口，提供了split_kv_cache和write_to_paged_cache等方法。
  - split_kv_cache: 将KV缓存分割为key_cache和value_cache
  - write_to_paged_cache: 将计算好的key和value写入KV缓存
2. 底层CUDA实现：
- cache_kernels.cu - 包含了PagedAttention的核心CUDA实现，主要有两个关键内核：
  - reshape_and_cache_kernel - 标准PagedAttention实现，处理页式KV缓存的组织
  - reshape_and_cache_flash_kernel - 针对Flash Attention优化的版本
3. 绑定接口：
- _custom_ops.py - 提供了Python到CUDA内核的绑定

PagedAttention的核心思想是将计算好的key和value按照页式存储方式组织到KV缓存中，通过slot_mapping来管理逻辑token位置到物理块的映射关系。这实现了论文中描述的高效内存管理，避免了连续内存分配的限制。

### 2.1. Python接口层

> vllm/attention/ops/paged_attn.py

PagedAttention类实现了两个静态方法：split_kv_cache与write_to_paged_cache：

```python
# 通过将缓存重塑为适合PagedAttention内核的格式，提高GPU内存访问效率
# 作为PagedAttention操作的前置处理步骤，连接高层KV缓存管理与底层GPU内核
    def split_kv_cache(
        kv_cache: torch.Tensor,          # 输入的KV缓存张量，形状为(2, num_blocks, block_size * num_kv_heads * head_size)
        num_kv_heads: int,               # KV注意力头的数量
        head_size: int,                  # 注意力头的维度大小
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # 计算每个16字节块中包含的元素数量，确保内存访问对齐
        # 如：float16(2字节) --> x = 8，float32(4字节) --> x = 4
        x = 16 // kv_cache.element_size()
        # 从输入张量中提取KV缓存块数量
        num_blocks = kv_cache.shape[1]
        
        # 提取第一部分作为key的缓存
        key_cache = kv_cache[0]
        # 重塑为5维张量，最后一维x用于内存对齐优化
        key_cache = key_cache.view(num_blocks, num_kv_heads, head_size // x, -1, x)
        # 提取第二部分作为value的缓存
        value_cache = kv_cache[1]
        value_cache = value_cache.view(num_blocks, num_kv_heads, head_size, -1)
        return key_cache, value_cache
```

```python
    def write_to_paged_cache(
        key: torch.Tensor,            # 注意力机制生成的键张量，形状通常为[num_tokens, num_heads, head_size]
        value: torch.Tensor,          # 注意力机制生成的值张量，形状通常为 [num_tokens, num_heads, head_size]
        key_cache: torch.Tensor,      # 用于存储键的分页缓存张量，形状通常为 [num_blocks, block_size, num_heads, head_size]
        value_cache: torch.Tensor,    # 用于存储值的分页缓存张量，形状通常为 [num_blocks, block_size, num_heads, head_size]
        slot_mapping: torch.Tensor,   # 映射张量，用于确定每个 token 应该写入缓存的哪个位置
        kv_cache_dtype: str,          # KV 缓存的数据类型，支持 "auto" 和 FP8 量化类型
        k_scale: torch.Tensor,        # 键的缩放因子张量，用于 FP8 量化场景
        v_scale: torch.Tensor,        # 值的缩放因子张量，用于 FP8 量化场景
    ) -> None:
        ops.reshape_and_cache(        # 调用底层算子操作
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping.flatten(),
            kv_cache_dtype,
            k_scale,
            v_scale,
        )
```

### 2.2. 接口绑定

paged_attention_v1 --> torch.ops._C.paged_attention_v1
paged_attention_v2 --> torch.ops._C.paged_attention_v2
paged_attention_rocm --> torch.ops._rocm_C.paged_attention
mla_decode_kvcache_cpu --> torch.ops._C_cpu.mla_decode_kvcache
merge_attn_states --> torch.ops._C.merge_attn_states
awq_dequantize --> awq_dequantize_triton / torch.ops._C.awq_dequantize
awq_gemm --> awq_gemm_triton / torch.ops._C.awq_gemm
gptq_gemm --> torch.ops._C.gptq_gemm

- 调用方法：
1. Python 层：_custom_ops.py 中的 paged_attention_v1 函数调用 torch.ops._C.paged_attention_v1
2. Torch 扩展绑定：通过 torch_bindings.cpp 中的 TORCH_LIBRARY_EXPAND 注册，将 Python 调用绑定到 C++ 函数 paged_attention_v1
3. C++ 实现层：paged_attention_v1 根据参数选择合适的模板实例化并调用 paged_attention_v1_launcher
4. CUDA 内核启动：paged_attention_v1_launcher 根据 head_size 启动 paged_attention_v1_kernel CUDA 内核
5. 核心实现：paged_attention_v1_kernel 调用通用的 paged_attention_kernel 模板函数执行 Page Attention 算法

### 2.3. CUDA内核实现

#### reshape_and_cache_kernel

本接口的功能是将模型刚计算出的 key/value 张量，从 [num_tokens, num_heads, head_size] 的连续布局，写入到 KV cache 的块状(blocked)布局中，同时也可以做FP8量化转换。

##### 接口声明

```cpp
// scalar_t: 模型输出的数据类型，如float、bfloat16、half等
// cache_t: KV Cache存储的数据类型，可能是scalar_t，也可能是uint8_t(FP8量化时）
// kv_dt - FP8 KV Cache数据类型美剧，kAuto=不量化，kFp8E4M3/kFp8E5M2-FP8的格式
template <typename scalar_t, typename cache_t, Fp8KVCacheDataType kv_dt>
__global__ void reshape_and_cache_kernel(
    // 模型刚刚计算好的K/V张量
    // 形状：[num_tokens, num_heads, head_size]
    // 连续存储，行主序
    // __restrict__标记，不与其他指针别名，方便编译器做激进优化
    const scalar_t* __restrict__ key,    // [num_tokens, num_heads, head_size]
    const scalar_t* __restrict__ value,  // [num_tokens, num_heads, head_size]
    // 目标KV_Cache
    // 预分配的KV Cache缓冲区
    // key cache使用交错布局，x在最里层，与block_size交错，为FlashInfer attention做优化
    cache_t* __restrict__ key_cache,     // [num_blocks, num_heads, head_size/x,
                                         // block_size, x]
    cache_t* __restrict__ value_cache,   // [num_blocks, num_heads, head_size,
                                         // block_size]
    // token到cache位置的映射
    // 每个元素对应token应写入的cache_slot索引，负值表示该token是padding，跳过写入
    const int64_t* __restrict__ slot_mapping,  // [num_tokens]
    const int key_stride,         // token维度步长，num_heads * head_size
    const int value_stride,       // token维度步长，同上
    const int num_heads,          // 注意力头数量（对于GQA：KV head数，非Q head数）
    const int head_size,          // 注意力头的维度，通常为128
    const int block_size,         // 每个KV Cache Block能容纳的token数，通常为16或32
    const int x,                  // Key cache的交错粒度
    const float* k_scale,         // Key的FP8量化缩放因子指针，逐token共享
    const float* v_scale          // Value的FP8量化缩放因子指针，逐token共享
    ) 
```

##### 存储方式

Key/Value/Key_cache/Value_cache这四个指针全部指向GPU的全局内存（Global Memory/HBM）：

```
key, value          →  GPU HBM  (模型刚计算的 K/V 输出张量)
key_cache, value_cache →  GPU HBM  (预分配的 PagedAttention KV cache 缓冲区)
slot_mapping        →  GPU HBM  (scheduler 提前算好的 slot 映射表)
k_scale, v_scale    →  GPU HBM  (FP8 量化缩放因子)
```

* key / value 是上一个算子的输出。在 vLLM 的推理流水线中，模型 forward（attention projection）由 PyTorch 调用 cuBLAS 等库完成，输出天然落在 GPU 全局内存中；
* key_cache / value_cache 是推理开始前通过 torch.empty() 预分配的大块 GPU 显存；
* 整个 kernel 做的是 设备端内存拷贝 + 布局转换（可能附带 FP8 量化），不涉及 CPU 内存，不经过 PCIe。中间没有使用 shared memory，因为每个线程只访问连续的一小段数据（x 个元素），直接走 L2 cache 即可。

##### 内存交错布局说明

假设：head_size=8, block_size=4, x=4（所以 h_block_count=2）。

* Value Cache采用标准布局：（[head_size, block_size]）

```
内存：    ┌───────── offset=0 ────────┬───────── offset=1 ────────┬───
元素：    │ h0  h1  h2  h3  h4  h5  h6  h7 │ h0  h1  h2  h3  h4  h5  h6  h7 │ ...
内存段：  ├──── 一个 token 的完整 head_size ┤
```

- 相邻元素 → 同一个 token 的相邻 head 维度
- 一个 token 的完整 head_size=8 个元素是连续的
- 要读 "所有 token 在 head 维度 h0 上的值" → 间隔=8，非连续 

* Key Cache采用交错布局：（`[head_size / x, block_size, x]`）

```
h_block=0 (head维度 0~3)               h_block=1 (head维度 4~7)
┌── off=0 ──┬── off=1 ──┬── off=2 ──┬── off=3 ──┐ ┌── off=0 ──┬── off=1 ──┬── off=2 ──┬── off=3 ──┐
│h0 h1 h2 h3│h0 h1 h2 h3│h0 h1 h2 h3│h0 h1 h2 h3│ │h4 h5 h6 h7│h4 h5 h6 h7│h4 h5 h6 h7│h4 h5 h6 h7│
└───────────┴───────────┴───────────┴───────────┘ └───────────┴───────────┴───────────┴───────────┘
├────────────── 16 个连续元素 ──────────────────┤ ├────────────── 16 个连续元素 ──────────────────┤
  = x × block_size = 4 × 4 = 16                  = x × block_size = 4 × 4 = 16
```

- 相邻元素 → 不同 token 但同一段 head 维度
- "所有 4 个 token 在 head 维度 0~3 上的值" → 16 个连续元素 ✓

* FlashInfer 做 attention 时，会按 x 个 head 维度为一组来迭代计算：

```
FlashInfer 做 QK^T 时，对于一个 KV block：

  Q [num_heads, head_size]  ×  K^T [num_heads, head_size, block_size]

FlashInfer 会按 head_size 维度的段来迭代：

  for h_block in 0..head_size/x:         ← 将 head_size 切成段
      加载 Q 的 x 个元素（连续读取）
      加载 K 的 block_size 个 token 在同一个 h_block 上的 x 个元素
      做外积累加

关键：第二步加载 K 时，需要一口气读 block_size 个 token 在同一段上的数据
```
即：
```
迭代 1 (h_block=0): 处理 head 维度 0~3
  - 从 Q 读 head 0~3 的值
  - 从 K 读 所有 token 在 head 0~3 上的值  ← 一次读 16 个连续元素！
  - 做部分点积累加

迭代 2 (h_block=1): 处理 head 维度 4~7
  - 从 Q 读 head 4~7 的值  
  - 从 K 读 所有 token 在 head 4~7 上的值  ← 一次读 16 个连续元素！
  - 做部分点积累加
```
对比标准布局做同样的事：
```
迭代 1: 处理 head 维度 0~3
  - 读 head 0 在 4 个 token 上的值 → 4 个元素，不连续（间隔=8）
  - 读 head 1 在 4 个 token 上的值 → 4 个元素，不连续
  - 读 head 2 在 4 个 token 上的值 → 4 个元素，不连续  
  - 读 head 3 在 4 个 token 上的值 → 4 个元素，不连续
  - 共 4 次小读取，每次只能读 block_size=4 个元素
```
交错布局：1 次大读取，x × block_size = 16 个连续元素，带宽利用率高得多。

而Value 的计算是：weight × V，是按 head 逐个累加的：
```
对于每个 head:
  累加 value[head][:] * attention_weight  → 需要同一 head 跨 token 的值连续
```
标准布局 `[head_size, block_size]` 正好满足这个需求——同一 head 的不同 token 是连续存放的。

##### KV Cache块映射关系及逻辑和物理块层级说明

> 一个 CUDA block 搬运一个 token 的 KV 数据，搬到哪里由 slot_mapping[token_idx] 决定——这个 slot 值除以 block_size 就是目标 KV cache block 的编号，模 block_size 就是块内位置。

```
逻辑 KV block 序列  ──block table──→  物理 KV block 序列  ──slot_mapping──→  连续 slot 编号
                                                                              │
                                                              ┌───────────────┘
                                                              │  / block_size
                                                              ▼
                                                        block_idx + block_offset
```

层级说明：

```
                 一个 CUDA block（GPU 硬件）
                        │
                        │ blockIdx.x = token_idx  ← 这个 block 只处理这一个 token
                        │
                        ▼
              ┌─────────────────────┐
              │  token_idx = 5      │
              │  (模型刚算出的       │
              │   token 5 的 K/V)   │
              └──────────┬──────────┘
                         │
                         │ slot_mapping[5] = 35   ← scheduler 告诉你去哪个 slot
                         ▼
                   slot_idx = 35
                         │
            ┌────────────┼────────────┐
            │ / block_size            │ % block_size
            │ (35 / 16 = 2)           │ (35 % 16 = 3)
            ▼                         ▼
       block_idx = 2             block_offset = 3
            │                         │
            │   "第 2 号               │   "该 block 的第 3 个位置"
            │    KV cache block"       │
            ▼                         ▼
   ┌─────────────────────────────────────────┐
   │            key_cache / value_cache       │
   │                                          │
   │  Block 0   Block 1   Block 2   Block 3  │
   │  ┌────┐   ┌────┐   ┌────┐   ┌────┐     │
   │  │····│   │····│   │····│   │    │     │
   │  │····│   │····│   │····│   │    │     │
   │  │····│   │····│   │·●·│←── token 5 就写在这里
   │  │····│   │····│   │····│     block_offset=3
   │  └────┘   └────┘   └────┘   └────┘     │
   │                                          │
   │  GPU HBM (预分配的一大块显存)             │
   └─────────────────────────────────────────┘
```

##### 具体实现

```cpp
  // 每个block处理一个token
  const int64_t token_idx = blockIdx.x;
  // token对应的slot号
  const int64_t slot_idx = slot_mapping[token_idx];
  // slot < 0，直接return
  if (slot_idx < 0) {
    return;
  }
  
  // PagedAttention将cache划分为固定大小的block，因此需要对应到block_id与block_offset
  // 第几个KV Cache块
  const int64_t block_idx = slot_idx / block_size;
  // 块内偏移(0~block_size - 1)
  const int64_t block_offset = slot_idx % block_size;
  
  // 每个head被分为多少段
  const int h_block_count = head_size / x;  //  head_size//x
    
  // 每个线程处理一个h_block(head中的一段，大小为x)
  // 一共需要num_heads * (head_size / x)个线程，超出的线程直接return
  const int h_block_idx = threadIdx.x;
  if (h_block_idx >= num_heads * h_block_count) {
    return;
  }

  // 当前线程负责的head
  const int head_idx = h_block_idx / h_block_count;
  // 当前线程负责的head的第几段
  const int h_block = h_block_idx % h_block_count;

  // 源地址计算：key的起始地址+token_id * stride+head_id * head_size+head段 * x（head段大小）
  const scalar_t* __restrict__ key_src =
      key + token_idx * key_stride + head_idx * head_size + h_block * x;
  // 源地址计算
  const int64_t src_value_start =
      token_idx * value_stride + head_idx * head_size + h_block * x;
  
  // 目标地址计算
  // key cache采用了交错布局（block-cyclic）
  // block_stride = num_heads * h_block_count * block_size * x
  // head_stride = h_block_count * block_size * x
  // h_block_stride = block_size * x
  // offset_stride = x
  cache_t* __restrict__ key_dst =
      key_cache + block_idx * num_heads * h_block_count * block_size * x +
      head_idx * h_block_count * block_size * x + h_block * block_size * x +
      block_offset * x;
  // value cache采用标准布局
  // block_stride = num_heads * h_block_count * block_size
  // head_stride = h_block_count * block_size
  // h_block_stride = block_size
  // offset_stride = 1
  const int64_t tgt_value_start =
      block_idx * num_heads * h_block_count * x * block_size +
      head_idx * h_block_count * x * block_size + h_block * x * block_size +
      block_offset;
  
  // bf16/fp16:  8 × 2 bytes = 16 bytes  ──→  128-bit 向量化读写
  // fp32:       4 × 4 bytes = 16 bytes  ──→  128-bit 向量化读写
  // GPU 全局内存的最佳访问粒度是 128-bit（也是 L2 cache line 的大小）。VEC_SIZE 保证每次向量操作搬运 16 bytes = 128 bit。
  constexpr int VEC_SIZE = (sizeof(scalar_t) == 2) ? 8 : 4;
  
  // 根据kv_dt判断是否需要进行量化
  // struct CopyWithScaleOp - 按需转换
  // kAuto - 不量化，bf16->bf16或fp32->fp32
  // kFp8E4M3/kFp8E5M2 - bf16->uint8_t，src * scale -> fp8
  float k_scale_val = (kv_dt == Fp8KVCacheDataType::kAuto) ? 0.f : *k_scale;
  CopyWithScaleOp<cache_t, scalar_t, kv_dt> k_op{k_scale_val};
  float v_scale_val = (kv_dt == Fp8KVCacheDataType::kAuto) ? 0.f : *v_scale;
  CopyWithScaleOp<cache_t, scalar_t, kv_dt> v_op{v_scale_val};
  
  // 向量化写入key
  // 参数：
  // key_src/key_dst: 源/目标指针
  // x: 写x个元素
  // 0: tid，当前线程在stride中的起始位置为0
  // stride：只有1个线程处理所有x个元素
  // k_op: functor，逐元素cast/量化
  // Key cache 的最内层是 x，x 个元素在内存中连续存放，因此可以向量化写入
  vectorize_with_alignment<VEC_SIZE>(key_src, key_dst, x, 0, 1, k_op);
  
  // 手动写入value
  // Value cache 是最内层是 block_size，x 个元素在内存中不连续
  const scalar_t* __restrict__ value_src = value + src_value_start;
  cache_t* __restrict__ value_dst = value_cache + tgt_value_start;
#pragma unroll
  for (int i = 0; i < x; i++) {
    v_op(value_dst[i * block_size], value_src[i]);
  }
```

##### 向量化写入

> 把 len 个元素从 in 搬到 out，同时做类型转换。核心策略：尽量用向量化指令（一次 16 bytes），不能对齐的部分才用标量兜底。

```cpp
template <int VEC_SIZE, typename InT, typename OutT, typename VecOp,
          typename ScaOp>
__device__ inline void vectorize_with_alignment(
    const InT* in, OutT* out, int len, int tid, int stride,
    VecOp&& vec_op,       // vec_n_t<InT,16> -> vec_n_t<OutT,16>
    ScaOp&& scalar_op) {  // InT -> OutT
  static_assert(VEC_SIZE > 0 && (VEC_SIZE & (VEC_SIZE - 1)) == 0,
                "VEC_SIZE must be a positive power-of-two");
  // 向量化宽度，VEC_SIZE=8、InT=bf16（2 bytes）时，WIDTH=16bytes(128 bits)
  constexpr int WIDTH = VEC_SIZE * sizeof(InT);  // eg: 64 B
  // in的起始地址
  uintptr_t addr = reinterpret_cast<uintptr_t>(in);

  // fast path when the whole region is already aligned
  // Note: currently the output is guaranteed to be same as the input, so we
  // don't check it here, comments here just for future reference.
  // 快速路径判断：地址对齐且长度整除
  bool can_vec = ((addr & (WIDTH - 1)) == 0) && ((len & (VEC_SIZE - 1)) == 0);
  if (can_vec) {
    // 如果走快速路径，直接使用vec_n_t指针强行转换，一次load VEC_SIZE个元素->转换->一次store VEC_SIZE个元素
    // reshape_and_cache的调用中，x通常为8（2的次幂），地址也是对齐的，几乎总是走快速路径
    int num_vec = len / VEC_SIZE;

    using vin_t = vec_n_t<InT, VEC_SIZE>;
    using vout_t = vec_n_t<OutT, VEC_SIZE>;
    auto* v_in = reinterpret_cast<const vin_t*>(in);
    auto* v_out = reinterpret_cast<vout_t*>(out);

    for (int i = tid; i < num_vec; i += stride) {
      vout_t tmp;
      // Make a local copy of the entire pack
      vin_t src = v_in[i];  // <- encourages a single vector ld
      vec_op(tmp, src);
      v_out[i] = tmp;  // <- encourages a single vector st
    }
    return;
  }
  // 慢速路径-三段式处理
  
  /*
  以 addr=0x1002, len=5, InT=bf16 为例：
  字节地址:  0x1002    0x1004     0x1006    0x1008     0x100A
  内容:      [elem0]   [elem1]    [elem2]   [elem3]    [elem4]
             ↑
          从 0x1002 开始，不满足 16-byte 对齐

   对齐边界:    0x1000          0x1010
             ├───────────────┤  ← 16 bytes, VEC_SIZE=8 个 bf16
                  ↑
              0x1002 在中间，前面有 2 个字节的 "缺口"
  */
  // 计算prefill数量
  int misalignment_offset = addr & (WIDTH - 1);       // addr % 64
  int alignment_bytes = WIDTH - misalignment_offset;  // 64 - (addr % 64)
  int prefix_elems = alignment_bytes & (WIDTH - 1);   // handle 64
  prefix_elems /= sizeof(InT);
  prefix_elems = min(prefix_elems, len);  // 0 ≤ prefix < 16

  // 1. prefill the when it is unsafe to vectorize
  // 按标量处理prefix元素：逐个搬运
  for (int i = tid; i < prefix_elems; i += stride) {
    scalar_op(out[i], in[i]);
  }

  in += prefix_elems;
  out += prefix_elems;
  len -= prefix_elems;
  
  // 向量化处理中间段（去除了prefix部分）
  int num_vec = len / VEC_SIZE;
  using vin_t = vec_n_t<InT, VEC_SIZE>;
  using vout_t = vec_n_t<OutT, VEC_SIZE>;
  auto* v_in = reinterpret_cast<const vin_t*>(in);
  auto* v_out = reinterpret_cast<vout_t*>(out);

  // 2. vectorize the main part
  for (int i = tid; i < num_vec; i += stride) {
    vout_t tmp;
    // Make a local copy of the entire pack
    vin_t src = v_in[i];  // <- encourages a single vector ld
    vec_op(tmp, src);
    v_out[i] = tmp;  // <- encourages a single vector st
  }

  // 3. handle the tail
  // 标量处理尾部
  int tail_start = num_vec * VEC_SIZE;
  for (int i = tid + tail_start; i < len; i += stride) {
    scalar_op(out[i], in[i]);
  }
}
```