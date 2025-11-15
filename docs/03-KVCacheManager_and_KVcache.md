# 03-KVCacheManager and KV Cache

## 目录

## 1. vLLM KV Cache Manager概述

## 2. 关键类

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

- `KVCacheManager`
  - 本地缓存管理器：负责管理本地 GPU/CPU 上的 KV 缓存块分配、释放和复用
  - 核心职责：维护 KV 缓存的块级分配状态，处理缓存命中逻辑，支持前缀缓存功能
  - 直接与模型交互：为模型运行时提供实际的 KV 缓存存储空间
- `KVConnector`
  - 远程缓存传输器：负责在调度器和工作器之间进行远程 KV 缓存的传输与管理
  - 核心职责：支持预填充/解码(P/D)和 KV 缓存卸载功能，实现跨设备/节点的缓存共享
  - 双角色设计：调度器端和工作器端各有一个对应实例，通过元数据交换实现协作

## 3. KV Cache分配流程解析

### KV Cache分配过程简述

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

### 3.1. `allocate_slots`接口

对于KV cache管理器的allocate_slots函数，它做如下几件事：

1. 计算block数：确定需要分配多少新的KV cache block。每个block默认存储16个token；

> 为什么是每个block 16 tokens？
>  1. 一个token的KV cache通常包含多个浮点数：`hidden_size * 2(K & V) * 2(float16, 2 bytes)`，如果hidden_size = 4096，则一个token的KV cache大小约为16384 bytes；
>  2. vLLM的PagedAttention机制将KV cache划分为固定大小的页（block），每个block存储固定数量的token数（默认为16），这样可以：
      1. 非连续分配：不同请求的 KV 缓存可以分散在显存中，避免传统方法中必须连续分配大片显存；
      2. 高效复用：对于有相同前缀的多个请求（如多轮对话），可以共享部分block；
      3. 减少显存碎片：固定大小的block更容易用内存池管理；
> 3. 论文中说明，通过实验发现，block_size = 16在多种模型下表现良好，但可以通过block_size参数修改。

2. 检查可用性：KV manager的block池中是否有足够可用的block，取决于请求类型，引擎可能会试图抢占在用的块；

3. 分配block：通过KV Cache manager的coordinator从块池(free_block_queue)中分配块(在req_to_blocks中将req与block对应)。