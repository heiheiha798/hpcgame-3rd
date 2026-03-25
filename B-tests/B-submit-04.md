## 1. Amdahl & Gustafson
10
9.1

## 2. OpenMP
B

## 3. 低精度
8, 7
2, 1

## 4. MPI 通信

### 4.1 基本原语
MPI_Allgather(&local_val,1,MPI_INT,recv_buf,1,MPI_INT,MPI_COMM_WORLD);

### 4.2 通信器
MPI_Cart_create(MPI_COMM_WORLD,2,dims,periods,0,&comm_cart);

## 5. NCCL 延迟
0.6

## 6. 高性能网络
AEF

## 7. GPU
BDEF

## 8. LLM
19.33
1.07
103.08

## 9. UB 互联
336
112
150528

## 10. Cache 行为分析
D
C

Q1.1: Amdahl 定律最大加速比	5/5	✅
Q1.2: Gustafson 定律加速比	5/5	✅
Q2: OpenMP 数据竞争	10/10	✅
Q3.1: BF16 指数位	3/3	✅
Q3.2: BF16 尾数位	2/2	✅
Q3.3: NVFP4 指数位	3/3	✅
Q3.4: NVFP4 尾数位	2/2	✅
Q4.1: MPI 1	5/5	✅
Q4.2: MPI 2	5/5	✅
Q5: NCCL 延迟	10/10	✅
Q6: 高性能网络	10/10	✅
Q7: GPU/TMA	10/10	✅
Q8.1: 数据并行通信量	0/3	❌
Q8.2: 流水并行通信量	0/3	❌
Q8.3: 张量并行通信量	0/4	❌
Q9.1: Level 1 UB Switch 数量	3/3	✅
Q9.2: Level 2 UB Switch 数量	3/3	✅
Q9.3: 系统聚合带宽	4/4	✅
Q10.1: Cache Thrashing	5/5	✅
Q10.2: 分块优化	5/5	✅
总分	90/100	
