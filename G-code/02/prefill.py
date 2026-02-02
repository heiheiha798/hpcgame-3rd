import time
import json
import torch
import argparse
from transformers import AutoTokenizer, Qwen3ForCausalLM

# Import NVTX for profiling
from torch.cuda import nvtx

parser = argparse.ArgumentParser(description='MLP Pipeline Offloading Prefiller')
parser.add_argument('--model', help='Model Path', required=True)
args = parser.parse_args()

print(f"Loading model from {args.model}...", flush=True)

tokenizer = AutoTokenizer.from_pretrained(args.model)

# Load model to CPU first
model = Qwen3ForCausalLM.from_pretrained(
    args.model,
    use_cache=False,
    dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
).eval()

print(f"Model loaded. Total layers: {len(model.model.layers)}", flush=True)

total_layers = len(model.model.layers)

class MLPPipelineOffloadingManager:
    """
    Pipeline MLP offloading: 
    - down_proj: resident on GPU for all layers
    - gate_proj + up_proj: offloaded, using ping-pong buffers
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
        
        print(f"MLP Pipeline Manager initialized")
        
    def _setup_model_placement(self):
        """Place model components on GPU/CPU"""
        print("Setting up model placement...")
        
        # Always on GPU: embeddings, norm, lm_head
        self.model.model.embed_tokens.to('cuda')
        self.model.model.norm.to('cuda')
        self.model.lm_head.to('cuda')
        
        total_attn_params = 0
        resident_mlp_params = 0
        offload_mlp_params = 0
        
        for layer_idx in range(self.total_layers):
            layer = self.model.model.layers[layer_idx]
            
            # Attention + LayerNorms always on GPU
            layer.self_attn.to('cuda')
            layer.input_layernorm.to('cuda')
            layer.post_attention_layernorm.to('cuda')
            total_attn_params += sum(p.numel() for p in layer.self_attn.parameters())
            
            # MLP: down_proj on GPU, gate_proj+up_proj offloaded
            layer.mlp.down_proj.to('cuda')
            resident_mlp_params += layer.mlp.down_proj.weight.numel()
            
            offload_mlp_params += layer.mlp.gate_proj.weight.numel()
            offload_mlp_params += layer.mlp.up_proj.weight.numel()
        
        print(f"Attention: {total_attn_params/1e6:.1f}M")
        print(f"MLP down_proj (resident): {resident_mlp_params/1e6:.1f}M")
        print(f"MLP gate+up (offload): {offload_mlp_params/1e6:.1f}M")
        
    def _setup_pingpong_buffers(self):
        """Create ping-pong buffers for gate_proj + up_proj"""
        print(f"Creating ping-pong buffers...")
        
        # Template from first layer
        template_mlp = self.model.model.layers[0].mlp
        
        # Ping buffer: gate_proj + up_proj
        self.ping_gate = torch.empty_like(template_mlp.gate_proj.weight, device='cuda')
        self.ping_up = torch.empty_like(template_mlp.up_proj.weight, device='cuda')
        
        # Pong buffer: gate_proj + up_proj  
        self.pong_gate = torch.empty_like(template_mlp.gate_proj.weight, device='cuda')
        self.pong_up = torch.empty_like(template_mlp.up_proj.weight, device='cuda')
        
        # CPU pinned memory for all layers
        self.cpu_pinned_gate = []
        self.cpu_pinned_up = []
        
        print(f"Cloning and pinning offloaded weights to CPU...")
        for layer_idx in range(self.total_layers):
            layer = self.model.model.layers[layer_idx]
            self.cpu_pinned_gate.append(layer.mlp.gate_proj.weight.data.clone().pin_memory())
            self.cpu_pinned_up.append(layer.mlp.up_proj.weight.data.clone().pin_memory())
            
            # IMPORTANT: Replace weight.data immediately to trigger munmap now (not in forward)
            # This avoids 115ms munmap delay on first text
            layer.mlp.gate_proj.weight.data = self.cpu_pinned_gate[-1]
            layer.mlp.up_proj.weight.data = self.cpu_pinned_up[-1]
        
        gate_size = self.ping_gate.numel() * 2 / 1e9
        up_size = self.ping_up.numel() * 2 / 1e9
        print(f"Buffers ready: gate={gate_size:.3f}GB, up={up_size:.3f}GB per buffer")
        
        # State tracking
        self.current_buffer = None
        self.prefetch_in_progress = False
        
    def _async_load_to_buffer(self, layer_idx, gate_buf, up_buf):
        """Async load gate+up from CPU pinned to GPU buffer"""
        with torch.cuda.stream(self.transfer_stream):
            gate_buf.copy_(self.cpu_pinned_gate[layer_idx], non_blocking=True)
            up_buf.copy_(self.cpu_pinned_up[layer_idx], non_blocking=True)
    
    def prepare_layer(self, layer_idx, prefetch_next_idx=None):
        """
        Prepare MLP for current layer and prefetch next
        
        Pipeline:
        1. Wait for current layer's transfer to complete
        2. Point MLP to the ready buffer
        3. Async start loading next layer to the other buffer
        """
        layer = self.model.model.layers[layer_idx]
        
        if layer_idx == 0:
            # First layer: load to ping buffer
            self._async_load_to_buffer(layer_idx, self.ping_gate, self.ping_up)
            torch.cuda.current_stream().wait_stream(self.transfer_stream)
            layer.mlp.gate_proj.weight.data = self.ping_gate
            layer.mlp.up_proj.weight.data = self.ping_up
            self.current_buffer = 'ping'
            
            # Prefetch layer 1 to pong
            if prefetch_next_idx is not None and prefetch_next_idx < self.total_layers:
                self._async_load_to_buffer(prefetch_next_idx, self.pong_gate, self.pong_up)
                self.prefetch_in_progress = True
        else:
            # Wait for prefetch to complete
            if self.prefetch_in_progress:
                torch.cuda.current_stream().wait_stream(self.transfer_stream)
            
            # Switch buffer
            if self.current_buffer == 'ping':
                layer.mlp.gate_proj.weight.data = self.pong_gate
                layer.mlp.up_proj.weight.data = self.pong_up
                self.current_buffer = 'pong'
                next_gate_buf, next_up_buf = self.ping_gate, self.ping_up
            else:
                layer.mlp.gate_proj.weight.data = self.ping_gate
                layer.mlp.up_proj.weight.data = self.ping_up
                self.current_buffer = 'ping'
                next_gate_buf, next_up_buf = self.pong_gate, self.pong_up
            
            # Prefetch next layer to the other buffer
            if prefetch_next_idx is not None and prefetch_next_idx < self.total_layers:
                self._async_load_to_buffer(prefetch_next_idx, next_gate_buf, next_up_buf)
                self.prefetch_in_progress = True
            else:
                self.prefetch_in_progress = False

# Initialize MLP offloading manager
mlp_manager = MLPPipelineOffloadingManager(model)

# Pre-allocate reusable buffers to avoid allocation overhead
MAX_SEQ_LEN = 2048
position_ids_buffer = torch.arange(MAX_SEQ_LEN, dtype=torch.long, device='cuda').unsqueeze(0)
cache_position_buffer = torch.arange(MAX_SEQ_LEN, device='cuda')

# Warmup: Run one dummy forward to let CUDA allocator finish initial allocations
print("Warming up CUDA allocator...", flush=True)
with torch.no_grad():
    dummy_ids = torch.tensor([[1, 2]], device='cuda')
    dummy_pos = position_ids_buffer[:, :2]
    dummy_cache_pos = cache_position_buffer[:2]
    dummy_hidden = model.model.embed_tokens(dummy_ids)
    
    for layer_idx in range(total_layers):
        mlp_manager.prepare_layer(layer_idx, layer_idx + 1 if layer_idx + 1 < total_layers else None)
        dummy_hidden = model.model.layers[layer_idx](
            dummy_hidden,
            attention_mask=None,
            position_ids=dummy_pos,
            cache_position=dummy_cache_pos,
            position_embeddings=model.model.rotary_emb(dummy_hidden, dummy_pos)
        )
    dummy_hidden = model.model.norm(dummy_hidden)
    dummy_logits = model.lm_head(dummy_hidden)
    del dummy_ids, dummy_pos, dummy_cache_pos, dummy_hidden, dummy_logits

torch.cuda.synchronize()
print('ready', flush=True)

# Real decode part - wrapped with NVTX for profiling
nvtx.range_push("Real Decode")

text = json.loads(input())

# Process each text
for t_idx, t in enumerate(text):
    nvtx.range_push(f"Text {t_idx}")

    input_dict = tokenizer(t, return_tensors="pt")
    input_ids = input_dict["input_ids"].cuda()

    start_time = time.time()

    with torch.no_grad():
        batch_size, seq_length = input_ids.shape
        
        # Reuse pre-allocated buffers instead of creating new tensors
        position_ids = position_ids_buffer[:, :seq_length].expand(batch_size, -1)
        cache_position = cache_position_buffer[:seq_length]

        hidden_states = model.model.embed_tokens(input_ids)

        # Forward pass through all layers with pipeline prefetch
        for layer_idx in range(total_layers):
            layer = model.model.layers[layer_idx]
            
            # Pipeline: prepare current layer MLP, prefetch next
            next_idx = layer_idx + 1 if layer_idx + 1 < total_layers else None
            mlp_manager.prepare_layer(layer_idx, next_idx)

            # Call layer - attention and down_proj are resident, gate+up just loaded
            hidden_states = layer(
                hidden_states,
                attention_mask=None,
                position_ids=position_ids, 
                cache_position=cache_position,
                position_embeddings=model.model.rotary_emb(hidden_states, position_ids)
            )

        hidden_states = model.model.norm(hidden_states)
        logits = model.lm_head(hidden_states)

        # Calculate loss
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = input_ids[..., 1:].contiguous()
        loss = torch.nn.functional.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1)
        )

    forward_time = time.time() - start_time

    print(f"{loss.item()}", flush=True)

    # DO NOT call empty_cache() - it forces deallocation and causes reallocation overhead
    # torch.cuda.empty_cache()

    nvtx.range_pop()  # Pop Text t_idx range

nvtx.range_pop()  # Pop Real Decode range
