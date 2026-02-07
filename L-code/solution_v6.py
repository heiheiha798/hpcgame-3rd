import torch
import tilelang
from tilelang import language as T


# TileLang implementation
@tilelang.jit(
    out_idx=[-1],
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: False,
    },
)
def tilelang_sparse_attention_kernel(batch, heads_q, heads_kv, seq_len, kv_len, dim, scale, block_size, top_k):
    """
    TileLang sparse attention kernel.
    
    Input shapes:
        Q: [B, H_Q, N, D_H]
        K: [B, H_K, M, D_H]
        V: [B, H_K, M, D_H]
        Index: [B, H_K, N, TOP_K]
    Output:
        O: [B, H_Q, N, D_H]
    """
    tl_scale = scale * 1.44269504  # log2(e) for exp2
    
    groups = heads_q // heads_kv
    
    q_shape = [batch, heads_q, seq_len, dim]
    kv_shape = [batch, heads_kv, kv_len, dim]
    index_shape = [batch, heads_kv, seq_len, top_k]
    
    dtype = T.float16
    accum_dtype = T.float32
    index_dtype = T.int32
    
    BS = block_size
    BK = tilelang.math.next_power_of_2(dim) if dim <= 128 else 128
    BV = BK
    
    num_stages = 3 if (top_k <= 4 and block_size <= 32) else 1
    threads = 64 if (top_k <= 4 or top_k >= 32) else 32
    use_shared_acc = threads >= 64
    
    NV = tilelang.cdiv(dim, BV)
    
    qk_policy = T.GemmWarpPolicy.FullCol if top_k >= 32 else T.GemmWarpPolicy.FullRow
    pv_policy = T.GemmWarpPolicy.FullCol if top_k >= 32 else T.GemmWarpPolicy.FullRow

    @T.prim_func
    def sparse_attn_main(
        Q: T.Tensor(q_shape, dtype),
        K: T.Tensor(kv_shape, dtype),
        V: T.Tensor(kv_shape, dtype),
        BlockIndices: T.Tensor(index_shape, index_dtype),
        Output: T.Tensor(q_shape, dtype),
    ):
        # Grid: (seq_len, NV, batch * heads_kv)
        with T.Kernel(seq_len, NV, batch * heads_kv, threads=threads) as (bx, by, bz):
            Q_shared = T.alloc_shared([groups, BK], dtype)
            K_shared = T.alloc_shared([BS, BK], dtype)
            V_shared = T.alloc_shared([BS, BV], dtype)
            if top_k >= 32:
                O_shared = T.alloc_shared([groups, BV], dtype)
            
            acc_s = T.alloc_fragment([groups, BS], accum_dtype)
            if use_shared_acc:
                acc_s_cast = T.alloc_shared([groups, BS], dtype)
            else:
                acc_s_cast = T.alloc_fragment([groups, BS], dtype)
            acc_o = T.alloc_fragment([groups, BV], accum_dtype)
            scores_max = T.alloc_fragment([groups], accum_dtype)
            scores_max_prev = T.alloc_fragment([groups], accum_dtype)
            scores_scale = T.alloc_fragment([groups], accum_dtype)
            scores_sum = T.alloc_fragment([groups], accum_dtype)
            logsum = T.alloc_fragment([groups], accum_dtype)
            
            i_n = bx  # query position
            i_v = by  # V chunk index
            i_bh = bz
            i_b = i_bh // heads_kv  # batch index
            i_hk = i_bh % heads_kv  # KV head index
            
            # Load Q for all G heads in this group: Q[b, hk*G:(hk+1)*G, n, :]
            T.copy(Q[i_b, i_hk * groups : (i_hk + 1) * groups, i_n, :], Q_shared)
            
            T.fill(acc_o, 0)
            T.fill(logsum, 0)
            T.fill(scores_max, -T.infinity(accum_dtype))
            
            # Loop over top_k blocks
            for i in T.Pipelined(top_k, num_stages=num_stages):
                block_idx = BlockIndices[i_b, i_hk, i_n, i]
                kv_start = block_idx * BS
                
                # Only process valid blocks (block_idx >= 0) and causal (kv_start <= i_n)
                if block_idx >= 0 and kv_start <= i_n:
                    # Load K block: K[b, hk, kv_start:kv_start+BS, :]
                    T.copy(K[i_b, i_hk, kv_start : kv_start + BS, :], K_shared)
                    
                    # Causal mask: full block or only partial for the current block
                    if i_n >= (kv_start + BS - 1):
                        T.fill(acc_s, 0)
                    else:
                        for gi, si in T.Parallel(groups, BS):
                            acc_s[gi, si] = T.if_then_else(
                                i_n >= (kv_start + si), 0, -T.infinity(acc_s.dtype)
                            )
                    
                    # QK^T: [G, BS]
                    T.gemm(Q_shared, K_shared, acc_s, transpose_B=True, policy=qk_policy)
                    
                    # Online softmax (skip rescale on first block)
                    if i == 0:
                        T.fill(scores_max, -T.infinity(accum_dtype))
                        T.reduce_max(acc_s, scores_max, dim=1, clear=True)
                        
                        for gi, si in T.Parallel(groups, BS):
                            acc_s[gi, si] = T.exp2(acc_s[gi, si] * tl_scale - scores_max[gi] * tl_scale)
                        
                        T.reduce_sum(acc_s, scores_sum, dim=1)
                        
                        for gi in T.Parallel(groups):
                            logsum[gi] = scores_sum[gi]
                    else:
                        T.copy(scores_max, scores_max_prev)
                        T.fill(scores_max, -T.infinity(accum_dtype))
                        T.reduce_max(acc_s, scores_max, dim=1, clear=True)
                        
                        for gi in T.Parallel(groups):
                            scores_scale[gi] = T.exp2(scores_max_prev[gi] * tl_scale - scores_max[gi] * tl_scale)
                        
                        for gi, si in T.Parallel(groups, BS):
                            acc_s[gi, si] = T.exp2(acc_s[gi, si] * tl_scale - scores_max[gi] * tl_scale)
                        
                        T.reduce_sum(acc_s, scores_sum, dim=1)
                        
                        for gi in T.Parallel(groups):
                            logsum[gi] = logsum[gi] * scores_scale[gi] + scores_sum[gi]
                        
                        # Rescale previous output
                        for gi, vi in T.Parallel(groups, BV):
                            acc_o[gi, vi] *= scores_scale[gi]
                    
                    if use_shared_acc and top_k <= 4 and BS <= 32:
                        for gi, si in T.Parallel(groups, BS):
                            acc_s_cast[gi, si] = acc_s[gi, si]
                    else:
                        T.copy(acc_s, acc_s_cast)
                    
                    # Load V block: V[b, hk, kv_start:kv_start+BS, v_chunk]
                    T.copy(V[i_b, i_hk, kv_start : kv_start + BS, i_v * BV : (i_v + 1) * BV], V_shared)
                    
                    # P @ V
                    T.gemm(acc_s_cast, V_shared, acc_o, policy=pv_policy)
            
            # Normalize by logsum
            for gi, vi in T.Parallel(groups, BV):
                acc_o[gi, vi] /= logsum[gi]
            
            if top_k >= 32:
                T.copy(acc_o, O_shared)
                T.copy(O_shared, Output[i_b, i_hk * groups : (i_hk + 1) * groups, i_n, i_v * BV : (i_v + 1) * BV])
            else:
                T.copy(acc_o, Output[i_b, i_hk * groups : (i_hk + 1) * groups, i_n, i_v * BV : (i_v + 1) * BV])
    
    return sparse_attn_main


# Cache for compiled kernels
_kernel_cache = {}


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
    
    # Create cache key
    cache_key = (B, H_Q, H_K, N, M, D_H, TOP_K, block_size, sm_scale)
    
    if cache_key not in _kernel_cache:
        kernel = tilelang_sparse_attention_kernel(
            batch=B,
            heads_q=H_Q,
            heads_kv=H_K,
            seq_len=N,
            kv_len=M,
            dim=D_H,
            scale=sm_scale,
            block_size=block_size,
            top_k=TOP_K,
        )
        _kernel_cache[cache_key] = kernel
    else:
        kernel = _kernel_cache[cache_key]
    
    # Ensure index is int32
    if index.dtype != torch.int32:
        index = index.to(torch.int32)
    
    out = kernel(q, k, v, index)
    return out
