import time
import json
import torch
import argparse
from transformers import AutoTokenizer, Qwen3ForCausalLM

parser = argparse.ArgumentParser(description='Prefiller')
parser.add_argument('--model', help='Model Path', required=True)
parser.add_argument('--gpu_layers', type=int, default=40, help='Number of layers to keep on GPU')
args = parser.parse_args()

print(f"Loading model from {args.model}...", flush=True)

tokenizer = AutoTokenizer.from_pretrained(args.model)

# Load model to CPU first
model = Qwen3ForCausalLM.from_pretrained(
    args.model,
    use_cache=False,
    dtype=torch.bfloat16,
).eval()

print(f"Model loaded. Total layers: {len(model.model.layers)}", flush=True)

total_layers = len(model.model.layers)
gpu_layers = args.gpu_layers

print(f"Strategy: Keep {gpu_layers} layers on GPU, use sliding window", flush=True)

# Move embedding and head to GPU (small, always needed)
model.model.embed_tokens.to('cuda')
model.model.norm.to('cuda')
model.lm_head.to('cuda')

# Pinned Memory Pool Manager for CPU-side layers
class PinnedMemoryPool:
    """Manages pinned memory buffers for CPU-side layers"""
    def __init__(self, num_buffers, layer_template):
        self.num_buffers = num_buffers
        self.layer_template = layer_template
        self.buffers = []

        # Pre-allocate pinned memory buffers
        print(f"Allocating {num_buffers} pinned memory buffers...")
        for i in range(num_buffers):
            buf = {}
            for name, param in layer_template.named_parameters():
                # Allocate pinned buffer with same shape as parameter
                buf[name] = param.data.clone().pin_memory().to('cpu')
            self.buffers.append(buf)
        print(f"Pinned memory pool initialized: {num_buffers} buffers x ~1GB each")

    def get_buffer(self, layer_idx):
        """Get pinned buffer for a layer (round-robin)"""
        buf_idx = layer_idx % self.num_buffers
        return self.buffers[buf_idx]


# GPU Memory Pool Manager
class GPUMemoryPool:
    """Manages GPU memory buffers for layers"""
    def __init__(self, num_buffers, layer_template):
        self.num_buffers = num_buffers
        self.layer_template = layer_template
        self.buffers = []

        # Pre-allocate GPU memory buffers
        print(f"Allocating {num_buffers} GPU memory buffers...")
        for i in range(num_buffers):
            buf = {}
            for name, param in layer_template.named_parameters():
                # Allocate GPU buffer with same shape and dtype as parameter
                buf[name] = torch.empty_like(param.data, device='cuda')
            self.buffers.append(buf)
        print(f"GPU memory pool initialized: {num_buffers} buffers x ~1GB each")

    def get_buffer(self, layer_idx):
        """Get GPU buffer for a layer (round-robin)"""
        buf_idx = layer_idx % self.num_buffers
        return self.buffers[buf_idx]

    def load_layer_to_buffer(self, layer_idx, layer):
        """Load layer parameters to GPU buffer"""
        buf = self.get_buffer(layer_idx)
        for name, param in layer.named_parameters():
            buf[name].copy_(param.data)

# Initialize memory pools
cpu_pinned_layers = 30  # Enough for ~24 CPU layers
gpu_buffer_layers = gpu_layers  # Match the number of GPU layers

pinned_pool = PinnedMemoryPool(cpu_pinned_layers, model.model.layers[0])
gpu_pool = GPUMemoryPool(gpu_buffer_layers, model.model.layers[0])

# Initial setup: use GPU to convert all layers to pinned memory
print(f"Initial setup: Converting all layers to pinned memory via GPU...", flush=True)

# Step 1: Load first gpu_layers to GPU buffers
print(f"  Loading layers 0-{gpu_layers-1} to GPU buffers...", flush=True)
for i in range(gpu_layers):
    gpu_pool.load_layer_to_buffer(i, model.model.layers[i])
    gpu_buf = gpu_pool.get_buffer(i)
    layer = model.model.layers[i]
    for name, param in layer.named_parameters():
        param.data = gpu_buf[name]

# Step 2: Convert remaining layers to pinned memory via GPU
print(f"  Converting layers {gpu_layers}-{total_layers-1} to pinned via GPU...", flush=True)
for i in range(gpu_layers, total_layers):
    layer = model.model.layers[i]
    gpu_buf_idx = i % gpu_buffer_layers

    # Load to GPU buffer
    gpu_pool.load_layer_to_buffer(gpu_buf_idx, layer)

    # Copy from GPU buffer to pinned CPU buffer
    gpu_buf = gpu_pool.get_buffer(gpu_buf_idx)
    pinned_buf = pinned_pool.get_buffer(i)

    for name, param in layer.named_parameters():
        # GPU → Pinned CPU (fast, async-capable)
        pinned_buf[name].copy_(gpu_buf[name])
        # Point layer to pinned buffer
        param.data = pinned_buf[name]

    torch.cuda.synchronize()

print(f"  All {total_layers} layers now using pinned memory!", flush=True)

print('ready', flush=True)

# Cache attention mask creation
_attention_mask_cache = {}

def _get_causal_mask(attention_mask, input_ids):
    """Create causal mask for attention"""
    cache_key = (input_ids.shape[1], input_ids.device)
    if cache_key not in _attention_mask_cache:
        # Create standard causal mask
        seq_len = input_ids.shape[1]
        causal_mask = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=input_ids.device))
        _attention_mask_cache[cache_key] = causal_mask
    return _attention_mask_cache[cache_key]

text = json.loads(input())

# Process each text separately
for t_idx, t in enumerate(text):
    # Reset layer state for each text (circular buffer strategy)
    if t_idx > 0:
        # Move all layers to pinned CPU buffers
        for i in range(total_layers):
            pinned_buf = pinned_pool.get_buffer(i)
            layer = model.model.layers[i]
            for name, param in layer.named_parameters():
                if param.data.device.type == 'cuda':
                    pinned_buf[name].copy_(param.data)
                param.data = pinned_buf[name]

        torch.cuda.empty_cache()
        torch.cuda.synchronize()

        # Load first gpu_layers to GPU buffers
        for i in range(gpu_layers):
            gpu_pool.load_layer_to_buffer(i, model.model.layers[i])
            gpu_buf = gpu_pool.get_buffer(i)
            layer = model.model.layers[i]
            for name, param in layer.named_parameters():
                param.data = gpu_buf[name]

        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    input_dict = tokenizer(t, return_tensors="pt")
    input_ids = input_dict["input_ids"].cuda()
    attention_mask = input_dict.get("attention_mask")

    with torch.no_grad():
        # Manual forward pass with layer device management
        batch_size, seq_length = input_ids.shape
        position_ids = torch.arange(seq_length, dtype=torch.long, device=input_ids.device).unsqueeze(0).expand(batch_size, -1)
        cache_position = torch.arange(seq_length, device=input_ids.device)

        hidden_states = model.model.embed_tokens(input_ids)

        # Process layers in sliding window (treat layers as circular)
        for layer_idx in range(total_layers):
            layer = model.model.layers[layer_idx]

            # Before loading new layer, move old layer to pinned CPU
            old_layer_idx = layer_idx - gpu_layers
            if old_layer_idx >= 0:
                pinned_buf = pinned_pool.get_buffer(old_layer_idx)
                old_layer = model.model.layers[old_layer_idx]
                for name, param in old_layer.named_parameters():
                    if param.data.device.type == 'cuda':
                        # Async copy GPU -> pinned CPU
                        pinned_buf[name].copy_(param.data, non_blocking=True)
                    param.data = pinned_buf[name]

            # Load current layer to GPU buffer if not already there
            if next(layer.parameters()).device.type != 'cuda':
                # Load from pinned CPU to GPU buffer
                pinned_buf = pinned_pool.get_buffer(layer_idx)
                gpu_pool.load_layer_to_buffer(layer_idx, layer)
                gpu_buf = gpu_pool.get_buffer(layer_idx)

                # Point layer parameters to GPU buffer
                for name, param in layer.named_parameters():
                    param.data = gpu_buf[name]

            # Prepare attention mask
            causal_mask = _get_causal_mask(attention_mask, input_ids)

            # Call layer with proper arguments
            hidden_states = layer(
                hidden_states,
                attention_mask=causal_mask,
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

    print(loss.item(), flush=True)

    # Clean up after each sample
    torch.cuda.empty_cache()
