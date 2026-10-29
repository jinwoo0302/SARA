import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from .mapping import get_target_modules

def wsvd(W, lwtv=None, rwtv=None):
    W = W.float()
    device = W.device
    
    if lwtv is not None:
        lwtv = lwtv.to(device).float() + 1e-6
        W = torch.diag(lwtv) @ W
        
    if rwtv is not None:
        rwtv = rwtv.to(device).float() + 1e-6
        W = W @ torch.diag(rwtv)

    U, S, Vh = torch.linalg.svd(W, full_matrices=False)

    if lwtv is not None:
        U = torch.diag(1.0 / lwtv) @ U
    if rwtv is not None:
        Vh = Vh @ torch.diag(1.0 / rwtv)

    return U, S, Vh

def patch_layers(model_or_pipe, max_rank, min_rank, target_modules="auto", cache_path=None, svd_mode="normal", lwtv_dict=None, rwtv_dict=None):
    if target_modules == "auto":
        target_modules = get_target_modules(model_or_pipe)

    model = getattr(model_or_pipe, "unet", getattr(model_or_pipe, "transformer", model_or_pipe))
    device = next(model.parameters()).device
    
    svd_cache = {}
    if cache_path and os.path.exists(cache_path):
        print(f">>> Loading SVD cache from {cache_path}...")
        svd_cache = torch.load(cache_path, map_location=device)
        if svd_cache.get("__max_rank__") != max_rank:
            print(f"!!! Cache max_rank mismatch. Re-calculating...")
            svd_cache = {}

    new_cache = {"__max_rank__": max_rank}
    
    total_linear_layers = 0
    patched_layers_count = 0
    skipped_layers = []

    print(f">>> Patching Linear Layers with Max Rank: {max_rank} (Mode: {svd_mode.upper()})")
    
    for n, m in model.named_modules():
        if isinstance(m, nn.Linear):
            total_linear_layers += 1
            if any(x in n for x in target_modules):
                parent_path = n.rsplit('.', 1)
                parent = model.get_submodule(parent_path[0]) if len(parent_path) > 1 else model
                
                layer_svd_data = svd_cache.get(n)
                layer_lwtv = lwtv_dict.get(n) if lwtv_dict else None
                layer_rwtv = rwtv_dict.get(n) if rwtv_dict else None

                new_layer = DynamicHybridLinear(
                    m, max_rank, min_rank, svd_data=layer_svd_data,
                    svd_mode=svd_mode, lwtv=layer_lwtv, rwtv=layer_rwtv
                ).to(device=m.weight.device, dtype=m.weight.dtype)
                
                if layer_svd_data is None:
                    new_cache[n] = new_layer.get_svd_dict()
                
                setattr(parent, parent_path[-1], new_layer)
                patched_layers_count += 1
            else:
                skipped_layers.append(n)
    
    if cache_path and not os.path.exists(cache_path):
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        print(f">>> Saving SVD cache to {cache_path}...")
        torch.save(new_cache, cache_path)

    print("\n" + "="*50)
    print("SVD PATCHING SUMMARY")
    print("-"*50)
    print(f"Target Keywords:              {target_modules}")
    print(f"Total Linear Layers found:    {total_linear_layers}")
    print(f"Patched Layers (SVD):         {patched_layers_count}")
    print(f"Original Layers (Skipped):    {total_linear_layers - patched_layers_count}")
    print(f"Patching Ratio:               {(patched_layers_count/total_linear_layers)*100:.1f}%")
    
    if skipped_layers:
        print("-"*50)
        print(f"Sample of Unpatched Layers (Non-Target):")
        for s_layer in skipped_layers[:3]:
            print(f" - {s_layer}")
    print("="*50 + "\n")
    
    final_cache = new_cache if len(new_cache) > 1 else svd_cache
    return model_or_pipe, final_cache


class DynamicHybridLinear(nn.Module):
    def __init__(self, original_linear, max_rank_threshold, min_rank, svd_data=None, svd_mode="normal", lwtv=None, rwtv=None):
        super().__init__()
        self.in_features = original_linear.in_features
        self.out_features = original_linear.out_features
        self.max_rank_threshold = max_rank_threshold
        
        layer_dim = min(self.in_features, self.out_features)
        self.structural_min_rank = 1

        self.use_sensitivity_prior = False 

        self.crossover_rank = (self.in_features * self.out_features) // (self.in_features + self.out_features)

        self.weight = nn.Parameter(
            original_linear.weight.data.clone().contiguous(),
            requires_grad=False
        )
        if original_linear.bias is not None:
            self.bias = nn.Parameter(original_linear.bias.data.clone(), requires_grad=False)
        else:
            self.register_parameter('bias', None)

        if svd_data is not None:
            if 'Vh_scaled' in svd_data:
                vh_data = svd_data['Vh_scaled']
            elif 'Vh_T' in svd_data:
                vh_data = svd_data['Vh_T'].t().contiguous()
            else:
                vh_data = svd_data['Vh'][:self.max_rank_threshold, :].contiguous()

            if 'U_scaled_T' in svd_data:
                u_t_data = svd_data['U_scaled_T']
            elif 'U_T' in svd_data:
                u_t_data = svd_data['U_T']
            else:
                u_t_data = svd_data['U'][:, :self.max_rank_threshold].t().contiguous()

            if vh_data.shape[0] != self.max_rank_threshold:
                vh_data = vh_data[:self.max_rank_threshold, :].contiguous()
            if u_t_data.shape[0] != self.max_rank_threshold:
                u_t_data = u_t_data[:self.max_rank_threshold, :].contiguous()

            self.register_buffer("U_scaled_T", u_t_data)
            self.register_buffer("Vh_scaled", vh_data)
            
            if 's_sq_cumsum' in svd_data and 'total_energy' in svd_data:
                self.register_buffer("s_sq_cumsum", svd_data['s_sq_cumsum'])
                self.register_buffer("total_energy", svd_data['total_energy'])
            else:
                self.register_buffer("s_sq_cumsum", torch.zeros(self.max_rank_threshold))
                self.register_buffer("total_energy", torch.tensor(0.0))
        else:
            with torch.no_grad():
                W = original_linear.weight.data.float()
                
                if svd_mode == "ca" or (lwtv is not None or rwtv is not None):
                    U, S, Vh = wsvd(W, lwtv, rwtv)
                else:
                    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
                    
                k = min(self.max_rank_threshold, S.size(0))
                
                U_scaled_T = (U[:, :k] * S[:k].unsqueeze(0)).t().to(original_linear.weight.dtype).contiguous()
                Vh_scaled = Vh[:k, :].to(original_linear.weight.dtype).contiguous()
                
                self.register_buffer("U_scaled_T", U_scaled_T)
                self.register_buffer("Vh_scaled", Vh_scaled)
                
                s_sq = S[:k] ** 2
                self.register_buffer("s_sq_cumsum", torch.cumsum(s_sq, dim=0))
                self.register_buffer("total_energy", torch.sum(S**2))

        self.current_rank = self.max_rank_threshold
        self.use_full_weight = True
        self._U_T_view = self.U_scaled_T
        self._Vh_view = self.Vh_scaled
        self.scaling_factor = 1.0
        
    def set_rank(self, r, mode="ours"):
        if mode == "base":
            self.use_full_weight = True
            self.current_rank = self.max_rank_threshold
        else:
            new_rank = max(self.structural_min_rank, min(int(r), self.max_rank_threshold))
            self.current_rank = new_rank
            
            if self.use_sensitivity_prior and self.total_energy > 0:
                energy_curve = self.s_sq_cumsum / (self.total_energy + 1e-12)

                threshold = 0.4
                k_min = int(torch.searchsorted(energy_curve, threshold).item() + 1)

                if self.current_rank < k_min:
                    print(f"⚠️  {self.current_rank} < {k_min}. Using full weight to preserve performance.")
                    self.use_full_weight = True
                    return
                else:
                    print(f"✅ {self.current_rank} >= {k_min}. Using low-rank approximation.")
                
            self.use_full_weight = (self.current_rank >= self.max_rank_threshold) or (self.current_rank >= self.crossover_rank)

            if not self.use_full_weight:
                self._Vh_view = self.Vh_scaled[:self.current_rank, :]
                self._U_T_view = self.U_scaled_T[:self.current_rank, :]

    def forward(self, x):
        if self.use_full_weight:
            return F.linear(x, self.weight, self.bias)
        
        hidden = F.linear(x, self._Vh_view)
        out = torch.matmul(hidden, self._U_T_view)

        if self.bias is not None:
            out += self.bias
            
        return out

    def get_current_flops(self, batch_size, seq_len):
        if self.use_full_weight:
            return 2 * batch_size * seq_len * self.in_features * self.out_features
        return 2 * batch_size * seq_len * (self.in_features * self.current_rank + self.current_rank * self.out_features)

    def get_svd_dict(self):
        return {
            'U_scaled_T': self.U_scaled_T.cpu().clone(),
            'Vh_scaled': self.Vh_scaled.cpu().clone(),
            's_sq_cumsum': self.s_sq_cumsum.cpu().clone(),
            'total_energy': self.total_energy.cpu().clone()
        }