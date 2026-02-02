import time
import json
import torch
import argparse
from transformers import AutoTokenizer, Qwen3ForCausalLM

parser = argparse.ArgumentParser(description='MLP Offloading Optimized Prefiller')
parser.add_argument('--model', help='Model Path', required=True)
parser.add_argument('--mlp_cache_size', type=int, default=4, help='Number of MLP layers to cache on GPU')
parser.add_argument('--prefetch_ahead', type=int, default=1, help='Prefetch MLP layers ahead of time')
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

# Move embedding, norm, and lm_head to GPU (always needed)
model.model.embed_tokens.to('cuda')
model.model.norm.to('cuda')
model.lm_head.to('cuda')

class MLPOffloadingManager:
    """专门针对MLP层的offloading管理器"""
    
    def __init__(self, model, mlp_cache_size=4):
        self.model = model
        self.mlp_cache_size = mlp_cache_size
        self.total_layers = len(model.model.layers)
        
        # 分析并移动attention到GPU
        self._setup_attention_on_gpu()
        
        # 创建MLP缓存
        self._setup_mlp_cache()
        
        # 当前缓存状态
        self.cached_mlp_layers = set()
        self.mlp_cache_queue = []  # LRU queue
        
        print(f"MLP Offloading Manager initialized: cache_size={mlp_cache_size}")
        
    def _setup_attention_on_gpu(self):
        """将所有attention组件移到GPU"""
        print("Moving all attention components to GPU...")
        
        total_attn_params = 0
        total_mlp_params = 0
        
        for layer_idx in range(self.total_layers):
            layer = self.model.model.layers[layer_idx]
            
            # Move attention to GPU
            if hasattr(layer, 'self_attn'):
                layer.self_attn.to('cuda')
                total_attn_params += sum(p.numel() for p in layer.self_attn.parameters())
                
            # Move layer norm to GPU (usually small)
            if hasattr(layer, 'input_layernorm'):
                layer.input_layernorm.to('cuda')
            if hasattr(layer, 'post_attention_layernorm'):
                layer.post_attention_layernorm.to('cuda')
                
            # Count MLP params (will stay on CPU initially)
            if hasattr(layer, 'mlp'):
                total_mlp_params += sum(p.numel() for p in layer.mlp.parameters())
        
        print(f"Attention params: {total_attn_params/1e6:.1f}M ({100*total_attn_params/(total_attn_params+total_mlp_params):.1f}%)")
        print(f"MLP params: {total_mlp_params/1e6:.1f}M ({100*total_mlp_params/(total_attn_params+total_mlp_params):.1f}%)")
        
    def _setup_mlp_cache(self):
        """设置MLP层的GPU缓存"""
        if self.mlp_cache_size == 0:
            return
            
        print(f"Setting up MLP cache for {self.mlp_cache_size} layers...")
        
        # 创建GPU缓存空间
        sample_layer = self.model.model.layers[0]
        if not hasattr(sample_layer, 'mlp'):
            print("Warning: No MLP found in layers")
            return
            
        self.mlp_gpu_cache = []
        for i in range(self.mlp_cache_size):
            cache_dict = {}
            for name, param in sample_layer.mlp.named_parameters():
                cache_dict[name] = torch.empty_like(param, device='cuda')
            self.mlp_gpu_cache.append(cache_dict)
            
        # 创建CPU pinned memory备份
        self.mlp_cpu_backup = []
        for layer_idx in range(self.total_layers):
            layer = self.model.model.layers[layer_idx]
            backup_dict = {}
            if hasattr(layer, 'mlp'):
                for name, param in layer.mlp.named_parameters():
                    backup_dict[name] = param.data.clone().pin_memory()
            self.mlp_cpu_backup.append(backup_dict)
    
    def _load_mlp_to_cache(self, layer_idx, cache_idx):
        """将MLP层加载到GPU缓存"""
        layer = self.model.model.layers[layer_idx]
        if not hasattr(layer, 'mlp'):
            return
            
        cache_dict = self.mlp_gpu_cache[cache_idx]
        backup_dict = self.mlp_cpu_backup[layer_idx]
        
        # Load from pinned CPU to GPU cache
        for name, param in layer.mlp.named_parameters():
            cache_dict[name].copy_(backup_dict[name], non_blocking=True)
            param.data = cache_dict[name]
            
    def _evict_mlp_from_cache(self, layer_idx):
        """将MLP层从GPU缓存驱逐到CPU"""
        layer = self.model.model.layers[layer_idx]
        if not hasattr(layer, 'mlp'):
            return
            
        backup_dict = self.mlp_cpu_backup[layer_idx]
        
        # Save to pinned CPU and point to CPU memory
        for name, param in layer.mlp.named_parameters():
            if param.device.type == 'cuda':
                backup_dict[name].copy_(param.data, non_blocking=True)
            param.data = backup_dict[name]
    
    def ensure_mlp_on_gpu(self, layer_idx):
        """确保指定MLP层在GPU上"""
        if self.mlp_cache_size == 0:
            return
            
        if layer_idx in self.cached_mlp_layers:
            # Move to front of LRU queue
            self.mlp_cache_queue.remove(layer_idx)
            self.mlp_cache_queue.insert(0, layer_idx)
            return
            
        # Need to load this MLP layer
        if len(self.cached_mlp_layers) >= self.mlp_cache_size:
            # Evict LRU layer
            evict_layer_idx = self.mlp_cache_queue.pop()
            self._evict_mlp_from_cache(evict_layer_idx)
            self.cached_mlp_layers.remove(evict_layer_idx)
            
        # Load new layer
        cache_idx = len(self.cached_mlp_layers)
        self._load_mlp_to_cache(layer_idx, cache_idx)
        self.cached_mlp_layers.add(layer_idx)
        self.mlp_cache_queue.insert(0, layer_idx)
        
    def prefetch_mlp(self, layer_indices):
        """预取MLP层"""
        for layer_idx in layer_indices:
            if layer_idx < self.total_layers and layer_idx not in self.cached_mlp_layers:
                self.ensure_mlp_on_gpu(layer_idx)
                
    def get_cache_stats(self):
        """获取缓存统计信息"""
        return {
            'cached_layers': list(self.cached_mlp_layers),
            'cache_queue': self.mlp_cache_queue.copy(),
            'cache_utilization': len(self.cached_mlp_layers) / self.mlp_cache_size if self.mlp_cache_size > 0 else 0
        }

# Initialize MLP offloading manager
mlp_manager = MLPOffloadingManager(model, args.mlp_cache_size)

print('ready', flush=True)

# Cache attention mask creation
_attention_mask_cache = {}

def _get_causal_mask(attention_mask, input_ids):
    """Create causal mask for attention"""
    cache_key = (input_ids.shape[1], input_ids.device)
    if cache_key not in _attention_mask_cache:
        seq_len = input_ids.shape[1]
        causal_mask = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=input_ids.device))
        _attention_mask_cache[cache_key] = causal_mask
    return _attention_mask_cache[cache_key]

text = json.loads(input())

# Process each text
for t_idx, t in enumerate(text):
    
    # Prefetch strategy: load next few MLP layers
    if args.prefetch_ahead > 0:
        prefetch_layers = list(range(min(args.prefetch_ahead, total_layers)))
        mlp_manager.prefetch_mlp(prefetch_layers)
    
    input_dict = tokenizer(t, return_tensors="pt")
    input_ids = input_dict["input_ids"].cuda()
    attention_mask = input_dict.get("attention_mask")

    start_time = time.time()
    
    with torch.no_grad():
        batch_size, seq_length = input_ids.shape
        position_ids = torch.arange(seq_length, dtype=torch.long, device=input_ids.device).unsqueeze(0).expand(batch_size, -1)
        cache_position = torch.arange(seq_length, device=input_ids.device)

        hidden_states = model.model.embed_tokens(input_ids)

        # Forward pass through all layers
        for layer_idx in range(total_layers):
            layer = model.model.layers[layer_idx]
            
            # Ensure current MLP is on GPU
            mlp_manager.ensure_mlp_on_gpu(layer_idx)
            
            # Prefetch next MLP layer(s) in background
            if layer_idx + args.prefetch_ahead < total_layers:
                mlp_manager.prefetch_mlp([layer_idx + args.prefetch_ahead])
            
            # Prepare attention mask
            causal_mask = _get_causal_mask(attention_mask, input_ids)

            # Call layer - attention is always on GPU, MLP cached as needed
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

    forward_time = time.time() - start_time
    cache_stats = mlp_manager.get_cache_stats()
    
    print(f"{loss.item():.6f}", flush=True)
    
    # Optional: print cache stats for debugging
    if t_idx == 0:
        print(f"Cache stats: {cache_stats}", flush=True)
    
    # Clean up
    torch.cuda.empty_cache()