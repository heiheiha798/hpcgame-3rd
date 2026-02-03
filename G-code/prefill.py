import time
import json
import torch
import argparse
from transformers import AutoTokenizer, Qwen3ForCausalLM

# Import NVTX for profiling (mock if not available)
from torch.cuda import nvtx

parser = argparse.ArgumentParser(description='MLP Pipeline Offloading Prefiller with Batch Support')
parser.add_argument('--model', help='Model Path', required=True)
parser.add_argument('--batch_size', type=int, default=32, help='Batch size for processing (max ~44 with full offload)')
args = parser.parse_args()

tokenizer = AutoTokenizer.from_pretrained(args.model)

# Load model to CPU first
model = Qwen3ForCausalLM.from_pretrained(
    args.model,
    use_cache=False,
    dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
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
        """
        layer = self.model.model.layers[layer_idx]
        
        if layer_idx == 0:
            # First layer: async load to ping buffer
            self._async_load_to_buffer(layer_idx, self.ping_gate, self.ping_up, self.ping_down, self.ping_event)
            
            # Wait for transfer to complete before using
            self.ping_event.wait()
            
            # Point to buffers
            layer.mlp.gate_proj.weight.data = self.ping_gate
            layer.mlp.up_proj.weight.data = self.ping_up
            layer.mlp.down_proj.weight.data = self.ping_down
            self.current_buffer = 'ping'
            
            # Async prefetch layer 1 to pong (no wait)
            if prefetch_next_idx is not None and prefetch_next_idx < self.total_layers:
                self._async_load_to_buffer(prefetch_next_idx, self.pong_gate, self.pong_up, self.pong_down, self.pong_event)
                self.prefetch_in_progress = True
        else:
            # Switch buffer and wait for the buffer we'll use
            if self.current_buffer == 'ping':
                # Wait for pong transfer to complete
                if self.prefetch_in_progress:
                    self.pong_event.wait()
                
                layer.mlp.gate_proj.weight.data = self.pong_gate
                layer.mlp.up_proj.weight.data = self.pong_up
                layer.mlp.down_proj.weight.data = self.pong_down
                self.current_buffer = 'pong'
                
                # Async prefetch next to ping (wait for previous ping transfer first to avoid overwrite)
                if prefetch_next_idx is not None and prefetch_next_idx < self.total_layers:
                    self.ping_event.wait()  # Ensure previous ping transfer is done
                    self._async_load_to_buffer(prefetch_next_idx, self.ping_gate, self.ping_up, self.ping_down, self.ping_event)
                    self.prefetch_in_progress = True
                else:
                    self.prefetch_in_progress = False
            else:
                # Wait for ping transfer to complete
                if self.prefetch_in_progress:
                    self.ping_event.wait()
                
                layer.mlp.gate_proj.weight.data = self.ping_gate
                layer.mlp.up_proj.weight.data = self.ping_up
                layer.mlp.down_proj.weight.data = self.ping_down
                self.current_buffer = 'ping'
                
                # Async prefetch next to pong
                if prefetch_next_idx is not None and prefetch_next_idx < self.total_layers:
                    self.pong_event.wait()  # Ensure previous pong transfer is done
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

# Warmup: Run one dummy forward to let CUDA allocator finish initial allocations
with torch.no_grad():
    dummy_ids = torch.tensor([[1, 2]], device='cuda')
    dummy_pos = position_ids_buffer[:, :2]
    dummy_cache_pos = cache_position_buffer[:2]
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
    dummy_logits = model.lm_head(dummy_hidden)
    del dummy_ids, dummy_pos, dummy_cache_pos, dummy_hidden, dummy_logits, dummy_position_embeddings

torch.cuda.synchronize()

print('ready', flush=True)

text = json.loads(input())

# Batch processing
BATCH_SIZE = args.batch_size
num_texts = len(text)
num_batches = (num_texts + BATCH_SIZE - 1) // BATCH_SIZE

for batch_idx in range(num_batches):
    nvtx.range_push(f"Batch {batch_idx}")
    
    # Get batch texts
    start_idx = batch_idx * BATCH_SIZE
    end_idx = min(start_idx + BATCH_SIZE, num_texts)
    batch_texts = text[start_idx:end_idx]
    current_batch_size = len(batch_texts)
    
    # Tokenize batch with padding
    input_dict = tokenizer(
        batch_texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_SEQ_LEN
    )
    input_ids = input_dict["input_ids"].cuda()
    attention_mask = input_dict["attention_mask"].cuda()
    
    with torch.no_grad():
        batch_size, seq_length = input_ids.shape
        
        # Prepare position IDs and cache position
        position_ids = position_ids_buffer[:, :seq_length].expand(batch_size, -1)
        cache_position = cache_position_buffer[:seq_length]
        
        # Start with embeddings
        hidden_states = model.model.embed_tokens(input_ids)
        
        # Compute position embeddings once (only depends on position_ids, not hidden_states content)
        # We pass hidden_states just for shape/dtype/device info
        position_embeddings = model.model.rotary_emb(hidden_states, position_ids)
        
        # Layer-by-layer forward pass
        for layer_idx in range(total_layers):
            next_idx = layer_idx + 1 if layer_idx + 1 < total_layers else None
            mlp_manager.prepare_layer(layer_idx, next_idx)
            hidden_states = model.model.layers[layer_idx](
                hidden_states,
                attention_mask=None,
                position_ids=position_ids,
                cache_position=cache_position,
                position_embeddings=position_embeddings
            )
        
        # Final norm and lm_head
        hidden_states = model.model.norm(hidden_states)
        logits = model.lm_head(hidden_states)
        
        # Calculate loss for each sample in batch
        # First shift logits and labels for next-token prediction
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = input_ids[..., 1:].contiguous()
        
        for i in range(current_batch_size):
            # Get valid tokens (non-padding)
            valid_length = int(attention_mask[i].sum().item())
            
            # Need at least 2 tokens to compute loss (input -> predict next)
            if valid_length < 2:
                print("nan", flush=True)
                continue
            
            # Extract shifted logits and labels for valid tokens only
            sample_shift_logits = shift_logits[i, :valid_length-1, :].contiguous()
            sample_shift_labels = shift_labels[i, :valid_length-1].contiguous()
            
            # Calculate loss with float32 for better precision
            loss = torch.nn.functional.cross_entropy(
                sample_shift_logits.view(-1, sample_shift_logits.size(-1)).float(),
                sample_shift_labels.view(-1),
                reduction='mean'
            )
            
            print(f"{loss.item()}", flush=True)
    
    # Clean up after each batch to prevent memory accumulation
    del input_ids, attention_mask
    del hidden_states, logits
    torch.cuda.empty_cache()
    
    nvtx.range_pop()  # Pop Batch range
