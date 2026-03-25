## 1. Amdahl & Gustafson

* **10** (1/0.1)
* **9.1** ()

## 2. OpenMP

* **B** (存在数据竞争，`sum` 变量在各线程间共享且无保护)

## 3. 低精度

* **8**, **7** (BF16 与 FP32 指数位相同)
* **2**, **1** (NVFP4/E2M1 格式)

## 4. MPI 通信

### 4.1 基本原语

```c
MPI_Allgather(&local_val,1,MPI_INT,recv_buf,1,MPI_INT,MPI_COMM_WORLD);
```

### 4.2 通信器

```c
MPI_Cart_create(MPI_COMM_WORLD,2,dims,periods,0,&comm_cart);
```

## 5. NCCL 延迟

* **0.55** (NCCL 2.28 默认常量 `HW_LAT [NVLINK][TREE][LL]`)

## 6. 高性能网络

* **AEF**

## 7. GPU

* **ABDEF**

## 8. LLM

* **1.5**, **0.375**, **1.125**

> **简要计算过程（以 GB 为单位）：**
> * **参数量**: 。
> * **DP**: All-Reduce 梯度。梯度  (Ring)，但此处通常指每张卡单次传输量：。
> * **PP**: 传输 Activation/Gradient ()。
> * **TP**: 每一层 4 次 All-Reduce (Forward 2, Backward 2)。
> 
> 

## 9. UB 互联

* **24** (Level 1: )
* **42** (每个平面 6 个 L2，共 7 个平面)
* **16128** ( 或  全双工)

## 10. Cache 行为分析

### 10.1

* **D** (B 矩阵 Stride 为  Bytes，映射到 Set 索引差为 8。由于  刚好是 Cache 的一倍，导致  与  等映射到同一个 Set。在 Loop 3 中虽然映射分散，但当  变化时发生抖动)

### 10.2

* **C** (分块后，子块内的 8 个元素对应的内存地址跨度在 Cache 容纳范围内，且映射到不同 Set，避免了冲突)




Q1.1: Amdahl 定律最大加速比	5/5	✅
Q1.2: Gustafson 定律加速比	5/5	✅
Q2: OpenMP 数据竞争	10/10	✅
Q3.1: BF16 指数位	3/3	✅
Q3.2: BF16 尾数位	2/2	✅
Q3.3: NVFP4 指数位	3/3	✅
Q3.4: NVFP4 尾数位	2/2	✅
Q4.1: MPI 1	5/5	✅
Q4.2: MPI 2	5/5	✅
Q5: NCCL 延迟	0/10	❌
Q6: 高性能网络	10/10	✅
Q7: GPU/TMA	0/10	❌
Q8.1: 数据并行通信量	0/3	❌
Q8.2: 流水并行通信量	0/3	❌
Q8.3: 张量并行通信量	0/4	❌
Q9.1: Level 1 UB Switch 数量	0/3	❌
Q9.2: Level 2 UB Switch 数量	0/3	❌
Q9.3: 系统聚合带宽	0/4	❌
Q10.1: Cache Thrashing	5/5	✅
Q10.2: 分块优化	5/5	✅
总分	60/100	

