import kdt
from typing import Dict


def calculate_num_jobs_task1(task_args: Dict[str, int]) -> int:
    return 1


@kdt.kernel(num_jobs_calculator=calculate_num_jobs_task1)
def vector_add_kernel(task_args: Dict[str, int], io_tensors: Dict[str, kdt.Tile]):
    N = task_args['N']
    TILE_SIZE = 4096  # 每个tile处理4096个元素
    
    # Double buffering for pipelining: hide memory latency
    a0 = kdt.alloc_spm((TILE_SIZE,), dtype='float32')
    b0 = kdt.alloc_spm((TILE_SIZE,), dtype='float32')
    c0 = kdt.alloc_spm((TILE_SIZE,), dtype='float32')
    a1 = kdt.alloc_spm((TILE_SIZE,), dtype='float32')
    b1 = kdt.alloc_spm((TILE_SIZE,), dtype='float32')
    c1 = kdt.alloc_spm((TILE_SIZE,), dtype='float32')

    num_tiles = N // TILE_SIZE

    # Prologue: load first tile
    kdt.load(io_tensors['a'][0:TILE_SIZE], a0)
    kdt.load(io_tensors['b'][0:TILE_SIZE], b0)

    for i in range(num_tiles - 1):
        idx_curr = i * TILE_SIZE
        idx_next = (i + 1) * TILE_SIZE
        idx_next_end = idx_next + TILE_SIZE

        if i % 2 == 0:
            # Load next tile into buffer 1
            kdt.load(io_tensors['a'][idx_next:idx_next_end], a1)
            kdt.load(io_tensors['b'][idx_next:idx_next_end], b1)
            # Compute on buffer 0
            kdt.add(a0, b0, c0)
            # Store buffer 0
            kdt.store(c0, io_tensors['c'][idx_curr:idx_curr + TILE_SIZE])
        else:
            # Load next tile into buffer 0
            kdt.load(io_tensors['a'][idx_next:idx_next_end], a0)
            kdt.load(io_tensors['b'][idx_next:idx_next_end], b0)
            # Compute on buffer 1
            kdt.add(a1, b1, c1)
            # Store buffer 1
            kdt.store(c1, io_tensors['c'][idx_curr:idx_curr + TILE_SIZE])

    # Epilogue: process last tile
    last_idx = (num_tiles - 1) * TILE_SIZE
    if (num_tiles - 1) % 2 == 0:
        kdt.add(a0, b0, c0)
        kdt.store(c0, io_tensors['c'][last_idx:last_idx + TILE_SIZE])
    else:
        kdt.add(a1, b1, c1)
        kdt.store(c1, io_tensors['c'][last_idx:last_idx + TILE_SIZE])


def get_kernel(task_id: int) -> kdt.KernelFunction:
    if task_id == 1:
        return vector_add_kernel
    elif task_id == 2:
        return matmul_kernel
    else:
        raise ValueError(f"Task {task_id} not implemented yet")


# ==================== 任务2: 矩阵乘法 ====================
def calculate_num_jobs_task2(task_args: Dict[str, int]) -> int:
    M = task_args['M']
    N = task_args['N']
    # 将输出矩阵C分成块，每个job负责一块
    TILE_M = 128
    TILE_N = 128
    num_jobs = (M // TILE_M) * (N // TILE_N)
    return num_jobs


@kdt.kernel(num_jobs_calculator=calculate_num_jobs_task2)
def matmul_kernel(task_args: Dict[str, int], io_tensors: Dict[str, kdt.Tile]):
    M = task_args['M']
    N = task_args['N']
    K = task_args['K']
    
    TILE_M = 128
    TILE_N = 128
    TILE_K = 128  # 沿K维度分块，适配384KB SPM
    
    job_id = kdt.get_job_id()
    num_n_tiles = N // TILE_N
    tile_m_idx = job_id // num_n_tiles
    tile_n_idx = job_id % num_n_tiles
    
    m_start = tile_m_idx * TILE_M
    n_start = tile_n_idx * TILE_N
    
    # 分配SPM缓冲区 - 双缓冲隐藏延迟
    a0 = kdt.alloc_spm((TILE_M, TILE_K), dtype='float32')
    b0 = kdt.alloc_spm((TILE_K, TILE_N), dtype='float32')
    a1 = kdt.alloc_spm((TILE_M, TILE_K), dtype='float32')
    b1 = kdt.alloc_spm((TILE_K, TILE_N), dtype='float32')
    c = kdt.alloc_spm((TILE_M, TILE_N), dtype='float32', init_value=0.0)
    
    num_k_tiles = K // TILE_K
    
    # 预加载第一块
    kdt.load(io_tensors['A'][m_start:m_start+TILE_M, 0:TILE_K], a0)
    kdt.load(io_tensors['B'][0:TILE_K, n_start:n_start+TILE_N], b0)
    
    for k_idx in range(num_k_tiles - 1):
        k_start = k_idx * TILE_K
        k_next = (k_idx + 1) * TILE_K
        
        if k_idx % 2 == 0:
            # 加载下一块到缓冲区1
            kdt.load(io_tensors['A'][m_start:m_start+TILE_M, k_next:k_next+TILE_K], a1)
            kdt.load(io_tensors['B'][k_next:k_next+TILE_K, n_start:n_start+TILE_N], b1)
            # 计算当前块
            kdt.matmul(a0, b0, c, accumulate=True)
        else:
            # 加载下一块到缓冲区0
            kdt.load(io_tensors['A'][m_start:m_start+TILE_M, k_next:k_next+TILE_K], a0)
            kdt.load(io_tensors['B'][k_next:k_next+TILE_K, n_start:n_start+TILE_N], b0)
            # 计算当前块
            kdt.matmul(a1, b1, c, accumulate=True)
    
    # 最后一块
    if (num_k_tiles - 1) % 2 == 0:
        kdt.matmul(a0, b0, c, accumulate=True)
    else:
        kdt.matmul(a1, b1, c, accumulate=True)
    
    # 存储结果
    kdt.store(c, io_tensors['C'][m_start:m_start+TILE_M, n_start:n_start+TILE_N])
