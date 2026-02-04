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
    elif task_id == 3:
        return scaled_matmul_kernel
    elif task_id == 4:
        return flash_attention_kernel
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


# ==================== 任务3: 带细粒度缩放的矩阵乘法 ====================
def calculate_num_jobs_task3(task_args: Dict[str, int]) -> int:
    M = task_args['M']
    N = task_args['N']
    TILE_M = 128
    TILE_N = 128
    num_jobs = (M // TILE_M) * (N // TILE_N)
    return num_jobs


@kdt.kernel(num_jobs_calculator=calculate_num_jobs_task3)
def scaled_matmul_kernel(task_args: Dict[str, int], io_tensors: Dict[str, kdt.Tile]):
    M = task_args['M']
    N = task_args['N']
    K = task_args['K']
    
    TILE_M = 128
    TILE_N = 128
    TILE_K = 128
    
    job_id = kdt.get_job_id()
    num_n_tiles = N // TILE_N
    tile_m_idx = job_id // num_n_tiles
    tile_n_idx = job_id % num_n_tiles
    
    m_start = tile_m_idx * TILE_M
    n_start = tile_n_idx * TILE_N
    
    # 三缓冲: tile i在buf i%3
    # iter i: matmul(buf i%3), scale(buf (i+1)%3), load(buf (i+2)%3 <- tile i+2)
    ab0 = kdt.alloc_spm((TILE_M, TILE_K), dtype='float32')
    bb0 = kdt.alloc_spm((TILE_K, TILE_N), dtype='float32')
    ab1 = kdt.alloc_spm((TILE_M, TILE_K), dtype='float32')
    bb1 = kdt.alloc_spm((TILE_K, TILE_N), dtype='float32')
    ab2 = kdt.alloc_spm((TILE_M, TILE_K), dtype='float32')
    bb2 = kdt.alloc_spm((TILE_K, TILE_N), dtype='float32')
    
    num_scale_cols = K // 64
    as_full = kdt.alloc_spm((TILE_M, num_scale_cols), dtype='float32')
    bs_full = kdt.alloc_spm((num_scale_cols, TILE_N), dtype='float32')
    c = kdt.alloc_spm((TILE_M, TILE_N), dtype='float32', init_value=0.0)
    
    num_k_tiles = K // TILE_K
    
    # 加载scale数据
    kdt.load(io_tensors['As'][m_start:m_start+TILE_M, 0:num_scale_cols], as_full)
    kdt.load(io_tensors['Bs'][0:num_scale_cols, n_start:n_start+TILE_N], bs_full)
    
    # Prologue: load tiles 0,1 into buf0,1; scale tile 0
    kdt.load(io_tensors['Ab'][m_start:m_start+TILE_M, 0:TILE_K], ab0)
    kdt.load(io_tensors['Bb'][0:TILE_K, n_start:n_start+TILE_N], bb0)
    if num_k_tiles > 1:
        kdt.load(io_tensors['Ab'][m_start:m_start+TILE_M, TILE_K:2*TILE_K], ab1)
        kdt.load(io_tensors['Bb'][TILE_K:2*TILE_K, n_start:n_start+TILE_N], bb1)
    
    # scale tile0 (buf0)
    as0 = kdt.broadcast_to(as_full[:, 0:1], 1, 64)
    bs0 = kdt.broadcast_to(bs_full[0:1, :], 0, 64)
    kdt.mul(ab0[:, 0:64], as0, ab0[:, 0:64])
    kdt.mul(bb0[0:64, :], bs0, bb0[0:64, :])
    as1 = kdt.broadcast_to(as_full[:, 1:2], 1, 64)
    bs1 = kdt.broadcast_to(bs_full[1:2, :], 0, 64)
    kdt.mul(ab0[:, 64:128], as1, ab0[:, 64:128])
    kdt.mul(bb0[64:128, :], bs1, bb0[64:128, :])
    
    # 主循环: matmul -> load -> scale
    # load无WAR依赖（因为操作不同buffer），可以立即发射
    # scale依赖load完成（同一buffer）
    for k_idx in range(num_k_tiles - 1):
        buf_mm = k_idx % 3
        buf_sc = (k_idx + 1) % 3
        buf_ld = (k_idx + 2) % 3
        k_load = (k_idx + 2) * TILE_K
        k_scale = (k_idx + 1) * 2
        
        # matmul tile k_idx (buf_mm)
        if buf_mm == 0:
            kdt.matmul(ab0, bb0, c, accumulate=True)
        if buf_mm == 1:
            kdt.matmul(ab1, bb1, c, accumulate=True)
        if buf_mm == 2:
            kdt.matmul(ab2, bb2, c, accumulate=True)
        
        # load tile k_idx+2 (buf_ld) - 先发射load，无WAR
        if k_load < K:
            if buf_ld == 0:
                kdt.load(io_tensors['Ab'][m_start:m_start+TILE_M, k_load:k_load+TILE_K], ab0)
                kdt.load(io_tensors['Bb'][k_load:k_load+TILE_K, n_start:n_start+TILE_N], bb0)
            if buf_ld == 1:
                kdt.load(io_tensors['Ab'][m_start:m_start+TILE_M, k_load:k_load+TILE_K], ab1)
                kdt.load(io_tensors['Bb'][k_load:k_load+TILE_K, n_start:n_start+TILE_N], bb1)
            if buf_ld == 2:
                kdt.load(io_tensors['Ab'][m_start:m_start+TILE_M, k_load:k_load+TILE_K], ab2)
                kdt.load(io_tensors['Bb'][k_load:k_load+TILE_K, n_start:n_start+TILE_N], bb2)
        
        # scale tile k_idx+1 (buf_sc)
        if buf_sc == 0:
            as_s0 = kdt.broadcast_to(as_full[:, k_scale:k_scale+1], 1, 64)
            bs_s0 = kdt.broadcast_to(bs_full[k_scale:k_scale+1, :], 0, 64)
            kdt.mul(ab0[:, 0:64], as_s0, ab0[:, 0:64])
            kdt.mul(bb0[0:64, :], bs_s0, bb0[0:64, :])
            as_s1 = kdt.broadcast_to(as_full[:, k_scale+1:k_scale+2], 1, 64)
            bs_s1 = kdt.broadcast_to(bs_full[k_scale+1:k_scale+2, :], 0, 64)
            kdt.mul(ab0[:, 64:128], as_s1, ab0[:, 64:128])
            kdt.mul(bb0[64:128, :], bs_s1, bb0[64:128, :])
        if buf_sc == 1:
            as_s2 = kdt.broadcast_to(as_full[:, k_scale:k_scale+1], 1, 64)
            bs_s2 = kdt.broadcast_to(bs_full[k_scale:k_scale+1, :], 0, 64)
            kdt.mul(ab1[:, 0:64], as_s2, ab1[:, 0:64])
            kdt.mul(bb1[0:64, :], bs_s2, bb1[0:64, :])
            as_s3 = kdt.broadcast_to(as_full[:, k_scale+1:k_scale+2], 1, 64)
            bs_s3 = kdt.broadcast_to(bs_full[k_scale+1:k_scale+2, :], 0, 64)
            kdt.mul(ab1[:, 64:128], as_s3, ab1[:, 64:128])
            kdt.mul(bb1[64:128, :], bs_s3, bb1[64:128, :])
        if buf_sc == 2:
            as_s4 = kdt.broadcast_to(as_full[:, k_scale:k_scale+1], 1, 64)
            bs_s4 = kdt.broadcast_to(bs_full[k_scale:k_scale+1, :], 0, 64)
            kdt.mul(ab2[:, 0:64], as_s4, ab2[:, 0:64])
            kdt.mul(bb2[0:64, :], bs_s4, bb2[0:64, :])
            as_s5 = kdt.broadcast_to(as_full[:, k_scale+1:k_scale+2], 1, 64)
            bs_s5 = kdt.broadcast_to(bs_full[k_scale+1:k_scale+2, :], 0, 64)
            kdt.mul(ab2[:, 64:128], as_s5, ab2[:, 64:128])
            kdt.mul(bb2[64:128, :], bs_s5, bb2[64:128, :])
    
    # Epilogue
    buf_final = (num_k_tiles - 1) % 3
    if buf_final == 0:
        kdt.matmul(ab0, bb0, c, accumulate=True)
    if buf_final == 1:
        kdt.matmul(ab1, bb1, c, accumulate=True)
    if buf_final == 2:
        kdt.matmul(ab2, bb2, c, accumulate=True)
    
    kdt.store(c, io_tensors['C'][m_start:m_start+TILE_M, n_start:n_start+TILE_N])

# ==================== 任务4: Flash Attention ====================
def calculate_num_jobs_task4(task_args: Dict[str, int]) -> int:
    S_qo = task_args['S_qo']
    TILE_Q = 128
    num_jobs = S_qo // TILE_Q
    return num_jobs


@kdt.kernel(num_jobs_calculator=calculate_num_jobs_task4)
def flash_attention_kernel(task_args: Dict[str, int], io_tensors: Dict[str, kdt.Tile]):
    S_qo = task_args['S_qo']
    S_kv = task_args['S_kv']
    D = task_args['D']
    
    TILE_Q = 128
    TILE_KV = 128
    
    job_id = kdt.get_job_id()
    q_start = job_id * TILE_Q
    
    # Q缓冲区
    q = kdt.alloc_spm((TILE_Q, D), dtype='float32')
    
    # KV双缓冲
    k0 = kdt.alloc_spm((TILE_KV, D), dtype='float32')
    k1 = kdt.alloc_spm((TILE_KV, D), dtype='float32')
    v0 = kdt.alloc_spm((TILE_KV, D), dtype='float32')
    v1 = kdt.alloc_spm((TILE_KV, D), dtype='float32')
    
    # S双缓冲 (存储exp(S-m)，未归一化)
    s0 = kdt.alloc_spm((TILE_Q, TILE_KV), dtype='float32')
    s1 = kdt.alloc_spm((TILE_Q, TILE_KV), dtype='float32')
    
    # online softmax状态
    m_prev = kdt.alloc_spm((TILE_Q, 1), dtype='float32', init_value=-1e30)
    l_prev = kdt.alloc_spm((TILE_Q, 1), dtype='float32', init_value=0.0)
    o_acc = kdt.alloc_spm((TILE_Q, D), dtype='float32', init_value=0.0)
    
    # 临时缓冲区
    m_curr = kdt.alloc_spm((TILE_Q, 1), dtype='float32')
    m_new = kdt.alloc_spm((TILE_Q, 1), dtype='float32')
    l_curr = kdt.alloc_spm((TILE_Q, 1), dtype='float32')
    l_new = kdt.alloc_spm((TILE_Q, 1), dtype='float32')
    exp_diff = kdt.alloc_spm((TILE_Q, 1), dtype='float32')
    pv = kdt.alloc_spm((TILE_Q, D), dtype='float32')
    
    E = 2.7182818284590451
    
    num_kv_tiles = S_kv // TILE_KV
    
    # 加载Q块
    kdt.load(io_tensors['Q'][q_start:q_start+TILE_Q, :], q)
    
    # 预加载前两个KV块
    kdt.load(io_tensors['K'][0:TILE_KV, :], k0)
    kdt.load(io_tensors['V'][0:TILE_KV, :], v0)
    if num_kv_tiles > 1:
        kdt.load(io_tensors['K'][TILE_KV:2*TILE_KV, :], k1)
        kdt.load(io_tensors['V'][TILE_KV:2*TILE_KV, :], v1)
    
    # Prologue: 计算第一块的 S = Q @ K.T
    kdt.matmul(q, kdt.transpose(k0, 0, 1), s0)
    
    for kv_idx in range(num_kv_tiles - 1):
        kv_next = (kv_idx + 2) * TILE_KV
        
        if kv_idx % 2 == 0:
            # VXM Part 1: 计算m_new和exp(s-m_new)
            kdt.reduce(s0, dim=1, op='max', out=kdt.squeeze(m_curr, 1))
            kdt.max(m_prev, m_curr, m_new)
            m_new_bc = kdt.broadcast_to(m_new, 1, TILE_KV)
            kdt.sub(s0, m_new_bc, s0)
            kdt.exp(s0, s0, E)
            
            # VXM Part 2: 更新o_acc = o_acc * exp(m_prev - m_new)
            kdt.sub(m_prev, m_new, exp_diff)
            kdt.exp(exp_diff, exp_diff, E)
            exp_diff_bc = kdt.broadcast_to(exp_diff, 1, D)
            kdt.mul(o_acc, exp_diff_bc, o_acc)
            
            # MXM: P@V 然后 Q@K.T
            kdt.matmul(s0, v0, pv)
            kdt.matmul(q, kdt.transpose(k1, 0, 1), s1)
            
            # VXM Part 3 (与Q@K.T并行): o_acc += pv, 更新l
            kdt.add(o_acc, pv, o_acc)
            kdt.reduce(s0, dim=1, op='sum', out=kdt.squeeze(l_curr, 1))
            kdt.mul(l_prev, exp_diff, l_new)
            kdt.add(l_new, l_curr, l_new)
            kdt.copy(m_new, m_prev)
            kdt.copy(l_new, l_prev)
            
            # 预取下下个KV块
            if kv_next < S_kv:
                kdt.load(io_tensors['K'][kv_next:kv_next+TILE_KV, :], k0)
                kdt.load(io_tensors['V'][kv_next:kv_next+TILE_KV, :], v0)
        else:
            kdt.reduce(s1, dim=1, op='max', out=kdt.squeeze(m_curr, 1))
            kdt.max(m_prev, m_curr, m_new)
            m_new_bc = kdt.broadcast_to(m_new, 1, TILE_KV)
            kdt.sub(s1, m_new_bc, s1)
            kdt.exp(s1, s1, E)
            
            kdt.sub(m_prev, m_new, exp_diff)
            kdt.exp(exp_diff, exp_diff, E)
            exp_diff_bc = kdt.broadcast_to(exp_diff, 1, D)
            kdt.mul(o_acc, exp_diff_bc, o_acc)
            
            kdt.matmul(s1, v1, pv)
            kdt.matmul(q, kdt.transpose(k0, 0, 1), s0)
            
            kdt.add(o_acc, pv, o_acc)
            kdt.reduce(s1, dim=1, op='sum', out=kdt.squeeze(l_curr, 1))
            kdt.mul(l_prev, exp_diff, l_new)
            kdt.add(l_new, l_curr, l_new)
            kdt.copy(m_new, m_prev)
            kdt.copy(l_new, l_prev)
            
            if kv_next < S_kv:
                kdt.load(io_tensors['K'][kv_next:kv_next+TILE_KV, :], k1)
                kdt.load(io_tensors['V'][kv_next:kv_next+TILE_KV, :], v1)
    
    # Epilogue
    if (num_kv_tiles - 1) % 2 == 0:
        kdt.reduce(s0, dim=1, op='max', out=kdt.squeeze(m_curr, 1))
        kdt.max(m_prev, m_curr, m_new)
        m_new_bc = kdt.broadcast_to(m_new, 1, TILE_KV)
        kdt.sub(s0, m_new_bc, s0)
        kdt.exp(s0, s0, E)
        
        kdt.sub(m_prev, m_new, exp_diff)
        kdt.exp(exp_diff, exp_diff, E)
        exp_diff_bc = kdt.broadcast_to(exp_diff, 1, D)
        kdt.mul(o_acc, exp_diff_bc, o_acc)
        
        kdt.matmul(s0, v0, pv)
        kdt.add(o_acc, pv, o_acc)
        
        kdt.reduce(s0, dim=1, op='sum', out=kdt.squeeze(l_curr, 1))
        kdt.mul(l_prev, exp_diff, l_new)
        kdt.add(l_new, l_curr, l_new)
    else:
        kdt.reduce(s1, dim=1, op='max', out=kdt.squeeze(m_curr, 1))
        kdt.max(m_prev, m_curr, m_new)
        m_new_bc = kdt.broadcast_to(m_new, 1, TILE_KV)
        kdt.sub(s1, m_new_bc, s1)
        kdt.exp(s1, s1, E)
        
        kdt.sub(m_prev, m_new, exp_diff)
        kdt.exp(exp_diff, exp_diff, E)
        exp_diff_bc = kdt.broadcast_to(exp_diff, 1, D)
        kdt.mul(o_acc, exp_diff_bc, o_acc)
        
        kdt.matmul(s1, v1, pv)
        kdt.add(o_acc, pv, o_acc)
        
        kdt.reduce(s1, dim=1, op='sum', out=kdt.squeeze(l_curr, 1))
        kdt.mul(l_prev, exp_diff, l_new)
        kdt.add(l_new, l_curr, l_new)
    
    # 最终归一化
    l_new_bc = kdt.broadcast_to(l_new, 1, D)
    kdt.div(o_acc, l_new_bc, o_acc)
    
    kdt.store(o_acc, io_tensors['O'][q_start:q_start+TILE_Q, :])
