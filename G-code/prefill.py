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

# Initial state: first gpu_layers on GPU, rest on CPU
print(f"Initial setup: Moving layers 0-{gpu_layers-1} to GPU, layers {gpu_layers}-{total_layers-1} to CPU", flush=True)
for i in range(total_layers):
    if i < gpu_layers:
        model.model.layers[i].to('cuda')
    else:
        model.model.layers[i].to('cpu')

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
    # First move ALL layers to CPU to clear GPU
    if t_idx > 0:
        # Move all layers to CPU first
        for i in range(total_layers):
            model.model.layers[i].to('cpu')
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

        # Then move first gpu_layers back to GPU
        for i in range(gpu_layers):
            model.model.layers[i].to('cuda')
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

            # Move old layer to CPU BEFORE loading new one (to free memory)
            # This creates circular behavior: after layer 63, we load layer 0 again
            old_layer_idx = layer_idx - gpu_layers
            if old_layer_idx >= 0:
                model.model.layers[old_layer_idx].to('cpu')
                torch.cuda.empty_cache()  # Force memory cleanup

            # Ensure current layer is on GPU
            if next(layer.parameters()).device.type != 'cuda':
                layer.to('cuda', non_blocking=True)
                torch.cuda.synchronize()  # Wait for transfer to complete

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
