import time
import json
import torch
import argparse
from transformers import AutoTokenizer, Qwen3ForCausalLM

# Import NVTX for profiling (mock if not available)
from torch.cuda import nvtx

parser = argparse.ArgumentParser(description='MLP Pipeline Offloading Prefiller with Batch Support')
parser.add_argument('--model', help='Model Path', required=True)
parser.add_argument('--batch_size', type=int, default=32, help='Batch size for processing')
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
    Optimized pipeline MLP offloading to maximize GPU memory usage:
    - down_proj: ALL layers resident on GPU (16.78GB)
    - gate_proj: First 52 layers resident, last 12 offloaded (13.71GB resident)
    - up_proj: ALL layers offloaded, using ping-pong buffers (16.78GB offloaded)
    
    Total GPU: ~46GB, PCIe bandwidth: 59.4% of original
    """
    
    def __init__(self, model, gate_resident_layers=52):
        self.model = model
        self.total_layers = len(model.model.layers)
        self.gate_resident_layers = gate_resident_layers
        
        # CUDA stream for async transfer
        self.transfer_stream = torch.cuda.Stream()
        
        # Setup model placement
        self._setup_model_placement()
        
        # Setup ping-pong buffers
        self._setup_pingpong_buffers()
        
        print(f"MLP Pipeline Manager: gate_resident={gate_resident_layers}/{self.total_layers}")
        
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
            
            # MLP placement strategy:
            # 1. down_proj: always on GPU
            layer.mlp.down_proj.to('cuda')
            resident_mlp_params += layer.mlp.down_proj.weight.numel()
            
            # 2. gate_proj: first N layers on GPU, rest offloaded
            if layer_idx < self.gate_resident_layers:
                layer.mlp.gate_proj.to('cuda')
                resident_mlp_params += layer.mlp.gate_proj.weight.numel()
            else:
                offload_mlp_params += layer.mlp.gate_proj.weight.numel()
            
            # 3. up_proj: always offloaded
            offload_mlp_params += layer.mlp.up_proj.weight.numel()
        
        print(f"Attention: {total_attn_params/1e6:.1f}M")
        print(f"MLP resident (down + {self.gate_resident_layers} gate): {resident_mlp_params/1e6:.1f}M")
        print(f"MLP offload ({self.total_layers - self.gate_resident_layers} gate + 64 up): {offload_mlp_params/1e6:.1f}M")
        
    def _setup_pingpong_buffers(self):
        """Create ping-pong buffers for offloaded gate_proj + up_proj"""
        print(f"Creating ping-pong buffers...")
        
        # Template from first layer
        template_mlp = self.model.model.layers[0].mlp
        
        # Ping buffer: gate_proj + up_proj
        self.ping_gate = torch.empty_like(template_mlp.gate_proj.weight, device='cuda')
        self.ping_up = torch.empty_like(template_mlp.up_proj.weight, device='cuda')
        
        # Pong buffer: gate_proj + up_proj  
        self.pong_gate = torch.empty_like(template_mlp.gate_proj.weight, device='cuda')
        self.pong_up = torch.empty_like(template_mlp.up_proj.weight, device='cuda')
        
        # CPU pinned memory for offloaded layers only
        self.cpu_pinned_gate = []
        self.cpu_pinned_up = []
        
        print(f"Cloning and pinning offloaded weights to CPU...")
        for layer_idx in range(self.total_layers):
            layer = self.model.model.layers[layer_idx]
            
            # Gate: only offloaded layers
            if layer_idx >= self.gate_resident_layers:
                pinned_gate = layer.mlp.gate_proj.weight.data.clone().pin_memory()
                self.cpu_pinned_gate.append(pinned_gate)
                # Replace immediately to trigger munmap during init
                layer.mlp.gate_proj.weight.data = pinned_gate
            else:
                self.cpu_pinned_gate.append(None)  # Placeholder for resident layers
            
            # Up: all layers offloaded
            pinned_up = layer.mlp.up_proj.weight.data.clone().pin_memory()
            self.cpu_pinned_up.append(pinned_up)
            layer.mlp.up_proj.weight.data = pinned_up
        
        gate_size = self.ping_gate.numel() * 2 / 1e9
        up_size = self.ping_up.numel() * 2 / 1e9
        offloaded_gate_layers = self.total_layers - self.gate_resident_layers
        print(f"Buffers: gate={gate_size:.3f}GB, up={up_size:.3f}GB per buffer")
        print(f"Offload per iteration: {offloaded_gate_layers*gate_size + self.total_layers*up_size:.2f}GB")
        
        # State tracking
        self.current_buffer = None
        self.prefetch_in_progress = False
        
    def _async_load_to_buffer(self, layer_idx, gate_buf, up_buf):
        """Async load offloaded gate+up from CPU pinned to GPU buffer"""
        with torch.cuda.stream(self.transfer_stream):
            # Gate: only load if offloaded
            if layer_idx >= self.gate_resident_layers:
                gate_buf.copy_(self.cpu_pinned_gate[layer_idx], non_blocking=True)
            # Up: always load (all offloaded)
            up_buf.copy_(self.cpu_pinned_up[layer_idx], non_blocking=True)
    
    def prepare_layer(self, layer_idx, prefetch_next_idx=None):
        """
        Prepare MLP for current layer and prefetch next
        
        Pipeline:
        1. Wait for current layer's transfer to complete
        2. Point MLP to the ready buffer (only if offloaded)
        3. Async start loading next layer to the other buffer
        """
        layer = self.model.model.layers[layer_idx]
        
        if layer_idx == 0:
            # First layer: load to ping buffer
            self._async_load_to_buffer(layer_idx, self.ping_gate, self.ping_up)
            torch.cuda.current_stream().wait_stream(self.transfer_stream)
            
            # Point to buffers (gate only if offloaded)
            if layer_idx >= self.gate_resident_layers:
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
                if layer_idx >= self.gate_resident_layers:
                    layer.mlp.gate_proj.weight.data = self.pong_gate
                layer.mlp.up_proj.weight.data = self.pong_up
                self.current_buffer = 'pong'
                next_gate_buf, next_up_buf = self.ping_gate, self.ping_up
            else:
                if layer_idx >= self.gate_resident_layers:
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

# Initialize MLP offloading manager (1 gate layers resident for ~0.4GB KV cache margin)
mlp_manager = MLPPipelineOffloadingManager(model, gate_resident_layers=1)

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
        
        # Pre-load all MLP layers for this batch
        for layer_idx in range(total_layers):
            next_idx = layer_idx + 1 if layer_idx + 1 < total_layers else None
            mlp_manager.prepare_layer(layer_idx, next_idx)
        
        # Wait for all transfers to complete
        torch.cuda.current_stream().wait_stream(mlp_manager.transfer_stream)
        
        # Forward using model.model() which handles attention mask correctly
        outputs = model.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache_position=cache_position,
            use_cache=False
        )
        
        hidden_states = outputs.last_hidden_state
        logits = model.lm_head(hidden_states)
        
        # Calculate loss for each sample in batch
        for i in range(current_batch_size):
            # Get valid tokens (non-padding)
            valid_length = int(attention_mask[i].sum().item())
            
            # Need at least 2 tokens to compute loss (input -> predict next)
            if valid_length < 2:
                print("nan", flush=True)  # Not enough tokens
                continue
            
            # Extract logits and labels for this sample
            sample_logits = logits[i, :valid_length-1, :]
            sample_labels = input_ids[i, 1:valid_length]
            
            # Calculate loss
            loss = torch.nn.functional.cross_entropy(
                sample_logits,
                sample_labels
            )
            
            print(f"{loss.item()}", flush=True)
    
    nvtx.range_pop()  # Pop Batch range

nvtx.range_pop()  # Pop Real Decode range
