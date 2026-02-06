import torch
import triton
import triton.language as tl


@triton.jit
def _sparse_attention_fwd_kernel_v2(
    Q, K, V, Index, Out,
    sm_scale,
    stride_qb, stride_qh, stride_qn, stride_qd,
    stride_kb, stride_kh, stride_km, stride_kd,
    stride_vb, stride_vh, stride_vm, stride_vd,
    stride_ib, stride_ih, stride_in, stride_ik,
    stride_ob, stride_oh, stride_on, stride_od,
    H_Q: tl.constexpr, H_K: tl.constexpr,
    N: tl.constexpr, M: tl.constexpr, D_H: tl.constexpr,
    TOP_K: tl.constexpr, BS: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr,
):
    """
    Optimized sparse attention kernel processing BLOCK_M queries at once.
    Uses tl.dot for efficient matrix multiplication.
    """
    pid_b = tl.program_id(0)
    pid_hq = tl.program_id(1)
    pid_m = tl.program_id(2)
    
    # GQA mapping
    g = H_Q // H_K
    pid_hk = pid_hq // g
    
    # Query range
    q_start = pid_m * BLOCK_M
    q_offs = q_start + tl.arange(0, BLOCK_M)
    q_mask = q_offs < N
    
    # D offsets
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < D_H
    
    # Load Q block: [BLOCK_M, BLOCK_D]
    q_ptrs = Q + pid_b * stride_qb + pid_hq * stride_qh + \
             q_offs[:, None] * stride_qn + d_offs[None, :] * stride_qd
    q_block = tl.load(q_ptrs, mask=q_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
    
    # Online softmax accumulators: [BLOCK_M]
    m_i = tl.full([BLOCK_M], float('-inf'), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)
    
    # KV offsets
    kv_offs = tl.arange(0, BS)
    
    # Loop over TOP_K blocks
    for k_idx in range(TOP_K):
        # Load block indices: [BLOCK_M]
        idx_ptrs = Index + pid_b * stride_ib + pid_hk * stride_ih + \
                   q_offs * stride_in + k_idx * stride_ik
        block_indices = tl.load(idx_ptrs, mask=q_mask, other=-1)
        
        # Process each query position
        for local_q in tl.static_range(BLOCK_M):
            global_q = q_start + local_q
            block_idx = block_indices[local_q]
            
            valid_block = (block_idx >= 0) & (global_q < N)
            kv_start = tl.where(valid_block, block_idx * BS, 0)
            
            # Load K block: [BS, BLOCK_D]
            k_ptrs = K + pid_b * stride_kb + pid_hk * stride_kh + \
                     (kv_start + kv_offs[:, None]) * stride_km + d_offs[None, :] * stride_kd
            k_block = tl.load(k_ptrs, mask=valid_block & d_mask[None, :], other=0.0).to(tl.float32)
            
            # Load V block: [BS, BLOCK_D]
            v_ptrs = V + pid_b * stride_vb + pid_hk * stride_vh + \
                     (kv_start + kv_offs[:, None]) * stride_vm + d_offs[None, :] * stride_vd
            v_block = tl.load(v_ptrs, mask=valid_block & d_mask[None, :], other=0.0).to(tl.float32)
            
            # Get Q vector for this query
            q_vec = q_block[local_q, :]
            
            # QK^T: [BS]
            qk = tl.sum(q_vec[None, :] * k_block, axis=1) * sm_scale
            
            # Causal mask
            kv_positions = kv_start + kv_offs
            causal_mask = (kv_positions <= global_q) & valid_block
            qk = tl.where(causal_mask, qk, float('-inf'))
            
            # Online softmax
            m_curr = tl.max(qk)
            m_prev = m_i[local_q]
            m_new = tl.maximum(m_prev, m_curr)
            
            alpha = tl.exp(m_prev - m_new)
            p = tl.exp(qk - m_new)
            l_curr = tl.sum(p)
            l_new = l_i[local_q] * alpha + l_curr
            
            # p @ V
            pv = tl.sum(p[:, None] * v_block, axis=0)
            
            # Update
            acc[local_q, :] = acc[local_q, :] * alpha + pv
            m_i[local_q] = m_new
            l_i[local_q] = l_new
    
    # Normalize
    acc = acc / tl.maximum(l_i[:, None], 1e-6)
    
    # Store
    out_ptrs = Out + pid_b * stride_ob + pid_hq * stride_oh + \
               q_offs[:, None] * stride_on + d_offs[None, :] * stride_od
    tl.store(out_ptrs, acc.to(Out.dtype.element_ty), mask=q_mask[:, None] & d_mask[None, :])


@triton.jit
def _sparse_attention_fwd_kernel(
    Q, K, V, Index, Out,
    sm_scale,
    stride_qb, stride_qh, stride_qn, stride_qd,
    stride_kb, stride_kh, stride_km, stride_kd,
    stride_vb, stride_vh, stride_vm, stride_vd,
    stride_ib, stride_ih, stride_in, stride_ik,
    stride_ob, stride_oh, stride_on, stride_od,
    H_Q: tl.constexpr, H_K: tl.constexpr,
    N: tl.constexpr, M: tl.constexpr, D_H: tl.constexpr,
    TOP_K: tl.constexpr, BS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Original per-query kernel for fallback."""
    pid_b = tl.program_id(0)
    pid_hq = tl.program_id(1)
    pid_n = tl.program_id(2)
    
    g = H_Q // H_K
    pid_hk = pid_hq // g
    
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < D_H
    
    q_ptrs = Q + pid_b * stride_qb + pid_hq * stride_qh + pid_n * stride_qn + d_offs * stride_qd
    q_vec = tl.load(q_ptrs, mask=d_mask, other=0.0).to(tl.float32)
    
    m_i = tl.full([1], float('-inf'), dtype=tl.float32)
    l_i = tl.zeros([1], dtype=tl.float32)
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)
    
    kv_offs = tl.arange(0, BS)
    
    for k_idx in range(TOP_K):
        idx_ptr = Index + pid_b * stride_ib + pid_hk * stride_ih + pid_n * stride_in + k_idx * stride_ik
        block_idx = tl.load(idx_ptr)
        
        valid_block = block_idx >= 0
        kv_start = tl.where(valid_block, block_idx * BS, 0)
        
        k_ptrs = K + pid_b * stride_kb + pid_hk * stride_kh + \
                 (kv_start + kv_offs[:, None]) * stride_km + d_offs[None, :] * stride_kd
        k_block = tl.load(k_ptrs, mask=valid_block & (d_offs[None, :] < D_H), other=0.0).to(tl.float32)
        
        v_ptrs = V + pid_b * stride_vb + pid_hk * stride_vh + \
                 (kv_start + kv_offs[:, None]) * stride_vm + d_offs[None, :] * stride_vd
        v_block = tl.load(v_ptrs, mask=valid_block & (d_offs[None, :] < D_H), other=0.0).to(tl.float32)
        
        qk = tl.sum(q_vec[None, :] * k_block, axis=1) * sm_scale
        
        kv_positions = kv_start + kv_offs
        causal_mask = kv_positions <= pid_n
        combined_mask = valid_block & causal_mask
        qk = tl.where(combined_mask, qk, float('-inf'))
        
        m_curr = tl.max(qk)
        m_new = tl.maximum(m_i, m_curr)
        
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new)
        l_curr = tl.sum(p)
        l_new = l_i * alpha + l_curr
        
        pv = tl.sum(p[:, None] * v_block, axis=0)
        acc = acc * alpha + pv
        
        m_i = m_new
        l_i = l_new
    
    acc = tl.where(l_i > 0, acc / l_i, acc)
    
    out_ptrs = Out + pid_b * stride_ob + pid_hq * stride_oh + pid_n * stride_on + d_offs * stride_od
    tl.store(out_ptrs, acc.to(Out.dtype.element_ty), mask=d_mask)


def sparse_attention(q, k, v, index, block_size, sm_scale):
    """
    Sparse attention with block-based Top-K selection.
    """
    B, H_Q, N, D_H = q.shape
    _, H_K, M, _ = k.shape
    _, _, _, TOP_K = index.shape
    
    out = torch.empty_like(q)
    BLOCK_D = triton.next_power_of_2(D_H)
    
    # Use batched kernel for larger N
    if N >= 32:
        BLOCK_M = 16
        grid = (B, H_Q, triton.cdiv(N, BLOCK_M))
        _sparse_attention_fwd_kernel_v2[grid](
            q, k, v, index, out,
            sm_scale,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            index.stride(0), index.stride(1), index.stride(2), index.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            H_Q=H_Q, H_K=H_K,
            N=N, M=M, D_H=D_H,
            TOP_K=TOP_K, BS=block_size,
            BLOCK_M=BLOCK_M, BLOCK_D=BLOCK_D,
        )
    else:
        grid = (B, H_Q, N)
        _sparse_attention_fwd_kernel[grid](
            q, k, v, index, out,
            sm_scale,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            index.stride(0), index.stride(1), index.stride(2), index.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            H_Q=H_Q, H_K=H_K,
            N=N, M=M, D_H=D_H,
            TOP_K=TOP_K, BS=block_size,
            BLOCK_D=BLOCK_D,
        )
    
    return out
