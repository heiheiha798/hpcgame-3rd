import torch
import triton
import triton.language as tl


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
    # Each program handles one (batch, q_head, q_position)
    pid_b = tl.program_id(0)
    pid_hq = tl.program_id(1)
    pid_n = tl.program_id(2)
    
    # GQA: map Q head to KV head
    g = H_Q // H_K
    pid_hk = pid_hq // g
    
    # D offsets
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < D_H
    
    # Load Q vector: [BLOCK_D]
    q_ptrs = Q + pid_b * stride_qb + pid_hq * stride_qh + pid_n * stride_qn + d_offs * stride_qd
    q_vec = tl.load(q_ptrs, mask=d_mask, other=0.0).to(tl.float32)
    
    # Initialize accumulators for online softmax
    m_i = tl.full([1], float('-inf'), dtype=tl.float32)
    l_i = tl.zeros([1], dtype=tl.float32)
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)
    
    # KV block offsets
    kv_offs = tl.arange(0, BS)
    
    # Loop over TOP_K blocks
    for k_idx in range(TOP_K):
        # Load block index
        idx_ptr = Index + pid_b * stride_ib + pid_hk * stride_ih + pid_n * stride_in + k_idx * stride_ik
        block_idx = tl.load(idx_ptr)
        
        # Only process valid block indices (>= 0)
        valid_block = block_idx >= 0
        
        # Calculate KV start position
        kv_start = tl.where(valid_block, block_idx * BS, 0)
        
        # Load K block: [BS, D_H]
        k_ptrs = K + pid_b * stride_kb + pid_hk * stride_kh + \
                 (kv_start + kv_offs[:, None]) * stride_km + d_offs[None, :] * stride_kd
        k_block = tl.load(k_ptrs, mask=valid_block & (d_offs[None, :] < D_H), other=0.0).to(tl.float32)
        
        # Load V block: [BS, D_H]
        v_ptrs = V + pid_b * stride_vb + pid_hk * stride_vh + \
                 (kv_start + kv_offs[:, None]) * stride_vm + d_offs[None, :] * stride_vd
        v_block = tl.load(v_ptrs, mask=valid_block & (d_offs[None, :] < D_H), other=0.0).to(tl.float32)
        
        # Compute QK^T: [BS] = q_vec[D_H] @ k_block[BS, D_H].T
        # Equivalent to: sum(q_vec[None, :] * k_block, axis=1)
        qk = tl.sum(q_vec[None, :] * k_block, axis=1) * sm_scale  # [BS]
        
        # Causal mask: only attend to positions <= current query position
        kv_positions = kv_start + kv_offs
        causal_mask = kv_positions <= pid_n
        
        # Combined mask: valid block AND causal
        combined_mask = valid_block & causal_mask
        qk = tl.where(combined_mask, qk, float('-inf'))
        
        # Online softmax update
        m_curr = tl.max(qk)
        m_new = tl.maximum(m_i, m_curr)
        
        # Rescale factor
        alpha = tl.exp(m_i - m_new)
        
        # New probabilities
        p = tl.exp(qk - m_new)
        l_curr = tl.sum(p)
        l_new = l_i * alpha + l_curr
        
        # Update accumulator: acc = alpha * acc + p @ V
        # p is [BS], v_block is [BS, D_H]
        pv = tl.sum(p[:, None] * v_block, axis=0)  # [D_H]
        acc = acc * alpha + pv
        
        m_i = m_new
        l_i = l_new
    
    # Normalize
    acc = tl.where(l_i > 0, acc / l_i, acc)
    
    # Store output
    out_ptrs = Out + pid_b * stride_ob + pid_hq * stride_oh + pid_n * stride_on + d_offs * stride_od
    tl.store(out_ptrs, acc.to(Out.dtype.element_ty), mask=d_mask)


def sparse_attention(q, k, v, index, block_size, sm_scale):
    """
    Sparse attention with block-based Top-K selection.
    
    Args:
        q: [B, H_Q, N, D_H]
        k: [B, H_K, M, D_H]
        v: [B, H_K, M, D_H]
        index: [B, H_K, N, TOP_K]
        block_size: int
        sm_scale: float
    
    Returns:
        out: [B, H_Q, N, D_H]
    """
    B, H_Q, N, D_H = q.shape
    _, H_K, M, _ = k.shape
    _, _, _, TOP_K = index.shape
    
    # Output tensor
    out = torch.empty_like(q)
    
    # Block sizes
    BLOCK_D = triton.next_power_of_2(D_H)
    
    # Grid: one program per (batch, q_head, q_position)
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
