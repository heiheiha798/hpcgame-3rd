"""
Sequence Packing + MLP Offloading Prefiller
============================================

优化总结:
---------
本次优化解决了两个关键问题，将运行时间从~19s降低到~14.4s：

1. 序列打包 (Sequence Packing)
   - 原问题: 每层对每个prompt串行计算，导致kernel launch开销巨大
   - 解决方案: 将所有序列拼接成单个[1, Total_Tokens]张量，利用flash attention的varlen模式
   - 关键实现: 
     * 创建cu_seqlens累积长度张量 [0, len1, len1+len2, ...]
     * 构建packed position_ids，每个序列从0开始重新编号
     * 传递cu_seq_lens_q/k和max_length_q/k给FlashAttentionKwargs

2. CUDA Stream同步Bug (Critical!)
   - 原问题: MLP offloading使用ping-pong buffer，原代码用event.wait()同步
   - 错误根因: event.wait()只阻塞CPU host，不阻塞CUDA stream！
     导致transfer stream在default stream还在使用buffer时就开始覆盖写入
   - 解决方案:
     * 用 torch.cuda.current_stream().wait_event(event) 让default stream等待transfer stream
     * 用 transfer_stream.wait_event(compute_done_event) 让transfer stream等待default stream
   - 关键点: stream-to-stream同步必须用stream.wait_event()，而非event.wait()

Debug过程:
----------
1. 实现packing后loss从0.5-2.0跳到8-12（完全错误）
2. 测试发现N<=11(5184 tokens)正确，N>=12(5936 tokens)错误 -> 与数据量相关
3. 单独测试model()直接调用 -> 正确 -> 排除packing逻辑问题  
4. 测试layer-by-layer无MLP offloading -> 正确 -> 问题在offloading
5. 定位到stream同步: 大batch时GPU计算时间长，prefetch覆盖了正在使用的buffer
6. 添加torch.cuda.synchronize()验证 -> 正确但太慢
7. 最终用正确的stream-to-stream同步替代，兼顾正确性和性能
"""

import time
import json
import torch
import argparse
from transformers import AutoTokenizer, Qwen3ForCausalLM

# Import NVTX for profiling (mock if not available)
from torch.cuda import nvtx

parser = argparse.ArgumentParser(description='MLP Pipeline Offloading Prefiller with Batch Support')
parser.add_argument('--model', help='Model Path', required=True)
parser.add_argument('--batch_size', type=int, default=100, help='Batch size for processing')
args = parser.parse_args()

tokenizer = AutoTokenizer.from_pretrained(args.model)

# Load model to CPU first with flash attention 2
model = Qwen3ForCausalLM.from_pretrained(
    args.model,
    use_cache=False,
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
    attn_implementation='flash_attention_2',
).eval()

total_layers = len(model.model.layers)

class MLPPipelineOffloadingManager:
    """
    Full MLP offloading to maximize batch size:
    - All MLP components offloaded: gate_proj, up_proj, down_proj
    - Ping-pong buffers for all 3 components
    - GPU: Only attention + embeddings (~16GB)
    - Available for activations: ~30GB (batch_size up to 44)
    
    PCIe bandwidth: 50.3GB/iteration (1.5x of partial offload, but enables 2x batch size)
    """
    
    def __init__(self, model):
        self.model = model
        self.total_layers = len(model.model.layers)

        # CUDA stream for async transfer
        self.transfer_stream = torch.cuda.Stream()

        # Setup model placement
        self._setup_model_placement()

        # Setup ping-pong buffers
        self._setup_pingpong_buffers()
        
    def _setup_model_placement(self):
        """Place model components on GPU/CPU"""
        
        # Always on GPU: embeddings, norm, lm_head
        self.model.model.embed_tokens.to('cuda')
        self.model.model.norm.to('cuda')
        self.model.lm_head.to('cuda')
        
        total_attn_params = 0
        offload_mlp_params = 0
        
        for layer_idx in range(self.total_layers):
            layer = self.model.model.layers[layer_idx]
            
            # Attention + LayerNorms always on GPU
            layer.self_attn.to('cuda')
            layer.input_layernorm.to('cuda')
            layer.post_attention_layernorm.to('cuda')
            total_attn_params += sum(p.numel() for p in layer.self_attn.parameters())
            
            # MLP: ALL components offloaded (gate, up, down)
            offload_mlp_params += layer.mlp.gate_proj.weight.numel()
            offload_mlp_params += layer.mlp.up_proj.weight.numel()
            offload_mlp_params += layer.mlp.down_proj.weight.numel()

    def _setup_pingpong_buffers(self):
        """Create ping-pong buffers for all MLP components"""
        
        # Template from first layer
        template_mlp = self.model.model.layers[0].mlp
        
        # Ping buffer: gate + up + down
        self.ping_gate = torch.empty_like(template_mlp.gate_proj.weight, device='cuda')
        self.ping_up = torch.empty_like(template_mlp.up_proj.weight, device='cuda')
        self.ping_down = torch.empty_like(template_mlp.down_proj.weight, device='cuda')
        
        # Pong buffer: gate + up + down
        self.pong_gate = torch.empty_like(template_mlp.gate_proj.weight, device='cuda')
        self.pong_up = torch.empty_like(template_mlp.up_proj.weight, device='cuda')
        self.pong_down = torch.empty_like(template_mlp.down_proj.weight, device='cuda')
        
        # CPU pinned memory for all layers
        self.cpu_pinned_gate = []
        self.cpu_pinned_up = []
        self.cpu_pinned_down = []
        
        for layer_idx in range(self.total_layers):
            layer = self.model.model.layers[layer_idx]
            
            # Pin all three components
            pinned_gate = layer.mlp.gate_proj.weight.data.clone().pin_memory()
            pinned_up = layer.mlp.up_proj.weight.data.clone().pin_memory()
            pinned_down = layer.mlp.down_proj.weight.data.clone().pin_memory()
            
            self.cpu_pinned_gate.append(pinned_gate)
            self.cpu_pinned_up.append(pinned_up)
            self.cpu_pinned_down.append(pinned_down)
            
            # Replace immediately to trigger munmap during init
            layer.mlp.gate_proj.weight.data = pinned_gate
            layer.mlp.up_proj.weight.data = pinned_up
            layer.mlp.down_proj.weight.data = pinned_down
        
        component_size = self.ping_gate.numel() * 2 / 1e9
        
        # State tracking
        self.current_buffer = None
        self.prefetch_in_progress = False
        
        # Track which buffer is being transferred to avoid overwrites
        self.ping_event = torch.cuda.Event()
        self.pong_event = torch.cuda.Event()
        
    def _async_load_to_buffer(self, layer_idx, gate_buf, up_buf, down_buf, event):
        """Async load all MLP components from CPU pinned to GPU buffer"""
        with torch.cuda.stream(self.transfer_stream):
            gate_buf.copy_(self.cpu_pinned_gate[layer_idx], non_blocking=True)
            up_buf.copy_(self.cpu_pinned_up[layer_idx], non_blocking=True)
            down_buf.copy_(self.cpu_pinned_down[layer_idx], non_blocking=True)
            event.record(self.transfer_stream)  # Record completion
    
    def prepare_layer(self, layer_idx, prefetch_next_idx=None):
        """
        Prepare MLP for current layer and prefetch next
        
        Improved pipeline:
        1. Start async transfer immediately (non-blocking)
        2. Only wait when we need to use the buffer
        3. Use events to track transfer completion and avoid overwrites
        4. Ensure transfer stream waits for default stream before overwriting buffers
        """
        layer = self.model.model.layers[layer_idx]
        
        if layer_idx == 0:
            # First layer: async load to ping buffer
            self._async_load_to_buffer(layer_idx, self.ping_gate, self.ping_up, self.ping_down, self.ping_event)
            
            # Wait for transfer to complete before using - let default stream wait on transfer stream
            torch.cuda.current_stream().wait_event(self.ping_event)
            
            # Point to buffers
            layer.mlp.gate_proj.weight.data = self.ping_gate
            layer.mlp.up_proj.weight.data = self.ping_up
            layer.mlp.down_proj.weight.data = self.ping_down
            self.current_buffer = 'ping'
            
            # Async prefetch layer 1 to pong (no wait needed as pong is not in use)
            if prefetch_next_idx is not None and prefetch_next_idx < self.total_layers:
                self._async_load_to_buffer(prefetch_next_idx, self.pong_gate, self.pong_up, self.pong_down, self.pong_event)
                self.prefetch_in_progress = True
        else:
            # Record an event on default stream to mark current layer completion
            compute_done_event = torch.cuda.Event()
            compute_done_event.record(torch.cuda.current_stream())
            
            # Switch buffer and wait for the buffer we'll use
            if self.current_buffer == 'ping':
                # Wait for pong transfer to complete - let default stream wait on transfer stream
                if self.prefetch_in_progress:
                    torch.cuda.current_stream().wait_event(self.pong_event)
                
                layer.mlp.gate_proj.weight.data = self.pong_gate
                layer.mlp.up_proj.weight.data = self.pong_up
                layer.mlp.down_proj.weight.data = self.pong_down
                self.current_buffer = 'pong'
                
                # Async prefetch next to ping
                if prefetch_next_idx is not None and prefetch_next_idx < self.total_layers:
                    # Transfer stream must wait for default stream to finish using ping buffer
                    self.transfer_stream.wait_event(compute_done_event)
                    self._async_load_to_buffer(prefetch_next_idx, self.ping_gate, self.ping_up, self.ping_down, self.ping_event)
                    self.prefetch_in_progress = True
                else:
                    self.prefetch_in_progress = False
            else:
                # Wait for ping transfer to complete - let default stream wait on transfer stream
                if self.prefetch_in_progress:
                    torch.cuda.current_stream().wait_event(self.ping_event)
                
                layer.mlp.gate_proj.weight.data = self.ping_gate
                layer.mlp.up_proj.weight.data = self.ping_up
                layer.mlp.down_proj.weight.data = self.ping_down
                self.current_buffer = 'ping'
                
                # Async prefetch next to pong
                if prefetch_next_idx is not None and prefetch_next_idx < self.total_layers:
                    # Transfer stream must wait for default stream to finish using pong buffer
                    self.transfer_stream.wait_event(compute_done_event)
                    self._async_load_to_buffer(prefetch_next_idx, self.pong_gate, self.pong_up, self.pong_down, self.pong_event)
                    self.prefetch_in_progress = True
                else:
                    self.prefetch_in_progress = False

# Initialize MLP offloading manager (full offload for maximum batch size)
mlp_manager = MLPPipelineOffloadingManager(model)

# Move rotary_emb to GPU to avoid CPU computation
model.model.rotary_emb.to('cuda')

# Pre-allocate reusable buffers to avoid allocation overhead
MAX_SEQ_LEN = 2048
position_ids_buffer = torch.arange(MAX_SEQ_LEN, dtype=torch.long, device='cuda').unsqueeze(0)
cache_position_buffer = torch.arange(MAX_SEQ_LEN, device='cuda')

# Warmup: Run forward to warm up CUDA allocations
with torch.no_grad():
    warmup_batch = 50
    warmup_seq = 512
    dummy_ids = torch.randint(0, 1000, (warmup_batch, warmup_seq), device='cuda')
    dummy_pos = position_ids_buffer[:, :warmup_seq].expand(warmup_batch, -1)
    dummy_cache_pos = cache_position_buffer[:warmup_seq]
    dummy_hidden = model.model.embed_tokens(dummy_ids)
    dummy_position_embeddings = model.model.rotary_emb(dummy_hidden, dummy_pos)
    
    for layer_idx in range(total_layers):
        mlp_manager.prepare_layer(layer_idx, layer_idx + 1 if layer_idx + 1 < total_layers else None)
        dummy_hidden = model.model.layers[layer_idx](
            dummy_hidden,
            attention_mask=None,
            position_ids=dummy_pos,
            cache_position=dummy_cache_pos,
            position_embeddings=dummy_position_embeddings
        )
    dummy_hidden = model.model.norm(dummy_hidden)
    dummy_logits = model.lm_head(dummy_hidden[:10])
    del dummy_ids, dummy_pos, dummy_cache_pos, dummy_hidden, dummy_logits, dummy_position_embeddings
    torch.cuda.empty_cache()

torch.cuda.synchronize()

print('ready', flush=True)

text = json.loads(input())

# Packing优化：将所有序列打包成一维，使用flash attention的cu_seqlens
all_ids_list = []
seqlens = []
for t in text:
    input_dict = tokenizer(t, return_tensors="pt")
    ids = input_dict["input_ids"].squeeze(0)  # [seq_len]
    all_ids_list.append(ids)
    seqlens.append(ids.shape[0])

# 拼接成 [1, Total_Tokens]
all_input_ids_flat = torch.cat(all_ids_list, dim=0).unsqueeze(0).cuda()
total_tokens = all_input_ids_flat.shape[1]

# 创建position_ids：每个序列从0开始
position_ids_list = [torch.arange(l, dtype=torch.long) for l in seqlens]
position_ids_flat = torch.cat(position_ids_list, dim=0).unsqueeze(0).cuda()

# cache_position同样拼接
cache_position_flat = torch.cat([torch.arange(l) for l in seqlens]).cuda()

# 创建cu_seqlens用于flash attention varlen (必须传递给FlashAttentionKwargs)
seqlens_tensor = torch.tensor(seqlens, dtype=torch.int32, device='cuda')
cu_seqlens = torch.nn.functional.pad(torch.cumsum(seqlens_tensor, dim=0), (1, 0)).to(torch.int32)
max_seqlen = max(seqlens)

# 重置MLP manager状态
mlp_manager.current_buffer = None
mlp_manager.prefetch_in_progress = False

with torch.no_grad():
    # 预计算embedding和position embeddings
    hidden_states_flat = model.model.embed_tokens(all_input_ids_flat)
    position_embeddings_flat = model.model.rotary_emb(hidden_states_flat, position_ids_flat)

    # 分层处理：每层只调用一次kernel
    for layer_idx in range(total_layers):
        nvtx.range_push(f"Layer {layer_idx}")
        
        next_idx = layer_idx + 1 if layer_idx + 1 < total_layers else None
        mlp_manager.prepare_layer(layer_idx, next_idx)
        
        # 传递cu_seqlens到FlashAttentionKwargs，使flash attention使用varlen模式
        hidden_states_flat = model.model.layers[layer_idx](
            hidden_states_flat,
            attention_mask=None,
            position_ids=position_ids_flat,
            cache_position=cache_position_flat,
            position_embeddings=position_embeddings_flat,
            cu_seq_lens_q=cu_seqlens,
            cu_seq_lens_k=cu_seqlens,
            max_length_q=max_seqlen,
            max_length_k=max_seqlen,
        )
        
        nvtx.range_pop()
    
    # 最终norm和logits计算
    hidden_states_flat = model.model.norm(hidden_states_flat)
    logits_flat = model.lm_head(hidden_states_flat)
    
    # 根据序列边界切分计算loss
    start_ptr = 0
    for i, seq_len in enumerate(seqlens):
        end_ptr = start_ptr + seq_len
        
        seq_logits = logits_flat[0, start_ptr:end_ptr-1, :].contiguous()
        seq_labels = all_input_ids_flat[0, start_ptr+1:end_ptr].contiguous()
        
        loss = torch.nn.functional.cross_entropy(
            seq_logits.float(),
            seq_labels,
            reduction='mean'
        )
        
        print(f"{loss.item()}", flush=True)
        
        start_ptr = end_ptr
