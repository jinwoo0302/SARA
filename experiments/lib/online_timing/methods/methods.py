import torch
import torch.nn.functional as F
import numpy as np
import math, os
import pandas as pd

import  json

class RankStrategy:
    def __init__(self, min_rank, max_rank):
        self.min_rank = min_rank
        self.max_rank = max_rank
        self.sigma_max = 1

    def get_rank(self, **kwargs):
        raise NotImplementedError


class PrecomputedDPStrategy2(RankStrategy):
    def __init__(
        self, 
        min_rank, 
        max_rank, 
        json_path="./matrices/schedules_dict_stable-audio_steps100.json",
        operator_path="./cache/sara_operators_stable-audio.pt",
        rk_table_path="./cache/sara_dynamic_rk_table_stable-audio.csv",
        target_ratio="0.80",
        **kwargs
    ):
        super().__init__(min_rank, max_rank, **kwargs)
        
        try:
            with open(json_path, 'r') as f:
                all_schedules = json.load(f)

            target_key = f"{float(target_ratio):.2f}"
            
            if target_key not in all_schedules:
                available_keys = list(all_schedules.keys())
                raise ValueError(f"Target ratio '{target_key}' not found in the JSON (available: {available_keys})")
            
            target_data = all_schedules[target_key]
            self.schedule = target_data["schedule"]
            self.total_steps = len(self.schedule)

            flops_ratio = target_data.get('actual_flops_ratio', 0)
            avg_rank = target_data.get('avg_rank', 0)
            print(f">>> ⚡ DP Schedule Loaded! Target FLOPs: {flops_ratio:.2%} / Avg Rank: {avg_rank:.1f}")
        except Exception as e:
            raise FileNotFoundError(f"Cannot load DP schedule file: {json_path}\nError: {e}")
            
        if operator_path and os.path.exists(operator_path):
            self.operators = torch.load(operator_path)
            print(f">>> 🛡️ Operator Bank Loaded from {operator_path}")
        else:
            self.operators = None
            print(">>> ⚠️ Warning: Operator Bank not found. Projection will be bypassed.")

        if rk_table_path and os.path.exists(rk_table_path):
            self.rk_table = pd.read_csv(rk_table_path)
            print(f">>> 📊 Dynamic r_k Table Loaded from {rk_table_path}")
        else:
            self.rk_table = None
            print(">>> ⚠️ Warning: Dynamic r_k Table not found. Projection will be bypassed.")

        self.chunk_len_1d = 32
        self.patch_hw_2d = (4, 4)

    def get_rank(self, noise_pred=None, sigma_t=None, c_val=None, device=None, **kwargs):
        current_step = kwargs.get('current_step', 0)
        
        if current_step >= self.total_steps:
            current_step = self.total_steps - 1
            
        final_rank = self.schedule[current_step]
        if final_rank == "Full":
            final_rank = self.max_rank
        device = device or (noise_pred.device if noise_pred is not None else 'cpu')
        return torch.tensor(final_rank, device=device, dtype=torch.long)

    # ----------------------------------------------------------------------
    # ----------------------------------------------------------------------
    def _flatten(self, x):
        original_shape = x.shape
        if x.dim() == 3:
            B, C, L = x.shape
            w = min(self.chunk_len_1d, L)
            n_chunks = max(L // w, 1)
            truncated_L = n_chunks * w
            x_trunc = x[:, :, :truncated_L].reshape(B, C, n_chunks, w).permute(0, 2, 1, 3).contiguous()
            flat_x = x_trunc.reshape(B * n_chunks, C * w)
            return flat_x, original_shape, truncated_L
        elif x.dim() == 4:
            B, C, H, W = x.shape
            ph, pw = min(self.patch_hw_2d[0], H), min(self.patch_hw_2d[1], W)
            nh, nw = max(H // ph, 1), max(W // pw, 1)
            trunc_H, trunc_W = nh * ph, nw * pw
            x_trunc = x[:, :, :trunc_H, :trunc_W].reshape(B, C, nh, ph, nw, pw).permute(0, 2, 4, 1, 3, 5).contiguous()
            flat_x = x_trunc.reshape(B * nh * nw, C * ph * pw)
            return flat_x, original_shape, (trunc_H, trunc_W)
        else:
            return x.reshape(x.shape[0], -1), original_shape, None

    def _unflatten(self, flat_x, original_shape, trunc_info, original_x):
        if len(original_shape) == 3:
            B, C, L = original_shape
            w = min(self.chunk_len_1d, L)
            n_chunks = max(L // w, 1)
            truncated_L = trunc_info
            x_restored = flat_x.reshape(B, n_chunks, C, w).permute(0, 2, 1, 3).reshape(B, C, truncated_L)
            if truncated_L < L:
                tail = original_x[:, :, truncated_L:]
                x_restored = torch.cat([x_restored, tail], dim=2)
            return x_restored
        elif len(original_shape) == 4:
            B, C, H, W = original_shape
            ph, pw = min(self.patch_hw_2d[0], H), min(self.patch_hw_2d[1], W)
            nh, nw = max(H // ph, 1), max(W // pw, 1)
            trunc_H, trunc_W = trunc_info
            x_restored = flat_x.reshape(B, nh, nw, C, ph, pw).permute(0, 3, 1, 4, 2, 5).reshape(B, C, trunc_H, trunc_W)
            res = original_x.clone()
            res[:, :, :trunc_H, :trunc_W] = x_restored
            return res
        return flat_x.reshape(original_shape)

    def apply_projection(self, output_tensor, step_idx, k_tensor):
        k_val = k_tensor.item() if isinstance(k_tensor, torch.Tensor) else k_tensor
        
        if k_val >= self.max_rank or self.rk_table is None or self.operators is None:
            return output_tensor

        device = output_tensor.device
        dtype = output_tensor.dtype

        r_k_col = f"r_k_{k_val}"
        try:
            r_safe = int(self.rk_table.loc[self.rk_table['step'] == step_idx, r_k_col].values[0])
        except (IndexError, KeyError):
            return output_tensor

        if r_safe <= 0:
            return output_tensor

        op = self.operators.get(step_idx, None)
        if op is None:
            return output_tensor

        mean_t = op["mean"].to(device, dtype=torch.float32)
        V_t = op["V"].to(device, dtype=torch.float32)

        V_r = V_t[:, :r_safe]

        flat_x, orig_shape, trunc_info = self._flatten(output_tensor)
        flat_x = flat_x.to(torch.float32) 
        
        x_centered = flat_x - mean_t
        
        x_proj = (x_centered @ V_r) @ V_r.T + mean_t
        x_proj = x_proj.to(dtype) 
        
        final_output = self._unflatten(x_proj, orig_shape, trunc_info, output_tensor)
        return final_output
    

class PrecomputedDPStrategy(RankStrategy):
    def __init__(self, min_rank, max_rank, json_path="./matrices/single_optimal_schedules_stable-audio_steps100.json", target_ratio="0.70"):
        super().__init__(min_rank, max_rank)
        
        try:
            with open(json_path, 'r') as f:
                schedules = json.load(f)
        except FileNotFoundError:
            raise FileNotFoundError(f"DP schedule file not found: {json_path}")
        
            
            
        self.schedule = schedules["schedule"]
        self.total_steps = len(self.schedule)
        print(f">>> ⚡ DP Schedule Loaded! Target: {schedules['actual_flops_ratio']} / Avg Rank: {schedules['avg_rank']}")

    def get_rank(self, noise_pred=None, sigma_t=None, c_val=None, device=None, **kwargs):
        current_step = kwargs.get('current_step', 0)
        
        if current_step >= self.total_steps:
            current_step = self.total_steps - 1
            
        final_rank = self.schedule[current_step]
        
        device = device or (noise_pred.device if noise_pred is not None else 'cpu')
        return torch.tensor(final_rank, device=device, dtype=torch.long)


class OursStrategy(RankStrategy):
    def __init__(self, min_rank=64, max_rank=128, gamma_tail=1.0, patch_size=2, max_samples=2048):
        super().__init__(min_rank, max_rank)
        
        self.gamma_tail = gamma_tail
        self.patch_size = patch_size
        self.max_samples = max_samples
        
        self.sigma_max = 0.0
        self.s_history = []

    def get_rank(self, noise_pred, sigma_t, c_val, device, **kwargs):
        self.sigma_max = max(self.sigma_max, float(sigma_t))

        if noise_pred.dim() == 4:
            p_h = min(self.patch_size, noise_pred.shape[2])
            p_w = min(self.patch_size, noise_pred.shape[3])
            Z = F.unfold(noise_pred, kernel_size=(p_h, p_w), stride=(p_h, p_w)) # (B, C*p*p, L_patches)
            Z = Z.transpose(1, 2) # (B, L_patches, C*p*p)
        elif noise_pred.dim() == 3:
            p_l = min(self.patch_size, noise_pred.shape[2])
            noise_pred_4d = noise_pred.unsqueeze(2)
            Z = F.unfold(noise_pred_4d, kernel_size=(1, p_l), stride=(1, p_l))
            Z = Z.transpose(1, 2)
        else:
            return torch.tensor(self.max_rank, device=device)

        L_patches = Z.shape[1]

        if L_patches > self.max_samples:
            indices = torch.randperm(L_patches, device=Z.device)[:self.max_samples]
            Z_sub = Z[:, indices, :]
        else:
            Z_sub = Z

        Z_sub = Z_sub - Z_sub.mean(dim=1, keepdim=True)

        B, num_samples, feature_dim = Z_sub.shape
        k_cap = min(num_samples, feature_dim, self.max_rank)

        try:
            S = torch.linalg.svdvals(Z_sub.detach().cpu().float())[:, :k_cap].to(device)
        except Exception:
            return torch.tensor(self.max_rank, device=device)

        s_sq = S ** 2
        total_energy = s_sq.sum(dim=1, keepdim=True) + 1e-12
        cum_energy = torch.cumsum(s_sq, dim=1)

        rel_bias_sq = (total_energy - cum_energy) / total_energy
        rel_bias_sq = rel_bias_sq.clamp_min(1e-12).pow(self.gamma_tail)

        k_range = torch.linspace(0, 1, steps=k_cap, device=device)
        sigma_ratio_sq = (float(sigma_t) / self.sigma_max) ** 2
        rel_variance = c_val * sigma_ratio_sq * k_range

        total_risk = rel_bias_sq + rel_variance.unsqueeze(0)
        best_indices_per_sample = torch.argmin(total_risk, dim=1)
        max_best_idx = torch.max(best_indices_per_sample).item()

        final_rank = (max_best_idx + 1) * (self.max_rank / k_cap)
        
        final_rank = torch.tensor(final_rank, device=device)
        final_rank = torch.clamp(final_rank, self.min_rank, self.max_rank).long()
        
        return final_rank
  
  
class OursStrategy4(RankStrategy):

    def get_rank(self, noise_pred, sigma_t, c_val, device, **kwargs):
        x_t = kwargs.get("x_t", None)
        prediction_type = kwargs.get("prediction_type", "epsilon")

        if x_t is None:
            d_t = noise_pred
            print("fallback noise pred, no d_t")
        else:
            sigma = float(sigma_t)

            if prediction_type == "epsilon":
                denoised = x_t - sigma * noise_pred
            elif prediction_type == "v_prediction":
                denoised = noise_pred * (-sigma / (sigma ** 2 + 1) ** 0.5) + x_t / (sigma ** 2 + 1)
            elif prediction_type == "flow_matching":
                denoised = x_t - sigma * noise_pred
            else:
                denoised = x_t - sigma * noise_pred  # fallback

            if abs(sigma) < 1e-8:
                d_t = noise_pred
            else:
                d_t = (x_t - denoised) / sigma

        if len(d_t.shape) != 3:
            B, C, H, W = d_t.shape
            d_t = d_t.reshape(B, C, H * W)

        B, C, L = d_t.shape
        k_cap = min(C, L, self.max_rank)

        self.sigma_max = max(float(self.sigma_max), float(sigma_t))

        try:
            S = torch.linalg.svdvals(d_t.float())[:, :k_cap]
        except Exception:
            return torch.tensor(self.max_rank, device=device)

        s_sq = S ** 2
        total_energy = s_sq.sum(dim=1, keepdim=True) + 1e-12
        rel_bias_sq = (total_energy - torch.cumsum(s_sq, dim=1)) / total_energy

        k_range = torch.linspace(0, 1, steps=k_cap, device=device)

        sigma_ratio = float(sigma_t) / max(float(self.sigma_max), 1e-12)

        # stable-rank-like complexity
        sr = total_energy / (s_sq[:, :1] + 1e-12)   # (B,1), stable rank
        sr_norm = (sr - 1.0) / max(float(k_cap - 1), 1e-12)
        sr_norm = sr_norm.clamp(0.0, 1.0)

        allowance = 1.0 - sr_norm

        rel_variance = c_val * sigma_ratio * allowance * k_range.unsqueeze(0)

        total_risk = rel_bias_sq + rel_variance

        best_indices_per_sample = torch.argmin(total_risk, dim=1)
        max_best_idx = torch.max(best_indices_per_sample)

        final_rank = (max_best_idx + 1) * (self.max_rank / k_cap)
        final_rank = torch.clamp(final_rank, self.min_rank, self.max_rank).long()

        return final_rank

class OursStrategy2(RankStrategy):
    def get_rank(self, noise_pred, sigma_t, c_val, device, **kwargs):
        if len(noise_pred.shape) != 3:
            B, C, H, W = noise_pred.shape
            noise_pred = noise_pred.reshape(B, C, H * W)
        B, C, L = noise_pred.shape
        k_cap = min(C, L, self.max_rank)

        self.sigma_max = max(self.sigma_max, sigma_t)

        try:
            S = torch.linalg.svdvals(noise_pred.float())[:, :k_cap]
        except Exception:
            return torch.tensor(self.max_rank, device=device)

        s_sq = S ** 2
        total_energy = s_sq.sum(dim=1, keepdim=True) + 1e-12
        rel_bias_sq = (total_energy - torch.cumsum(s_sq, dim=1)) / total_energy

        k_range = torch.linspace(0, 1, steps=k_cap, device=device)
        sigma_ratio_sq = (sigma_t / self.sigma_max)
        rel_variance = c_val * sigma_ratio_sq * k_range

        total_risk = rel_bias_sq + rel_variance.unsqueeze(0)

        best_indices_per_sample = torch.argmin(total_risk, dim=1)
        max_best_idx = torch.max(best_indices_per_sample)
        
  
        final_rank = (max_best_idx + 1) * (self.max_rank / k_cap)
        final_rank = torch.clamp(final_rank, self.min_rank, self.max_rank).long()
        
        return final_rank   
  
  

class OursStrategy2_R_K(RankStrategy):
    def __init__(
        self, 
        min_rank, 
        max_rank, 
        operator_path=None, 
        rk_table_path=None, 
        candidate_ranks=None,
        chunk_len_1d=32, 
        patch_hw_2d=(4, 4), 
        center_input=False,
        gamma_tail=1.0,
        max_samples=2048,
        blend_power=1.0,
        **kwargs
    ):
        super().__init__(min_rank, max_rank)
        self.sigma_max = 1e-12
        self.chunk_len_1d = chunk_len_1d
        self.patch_hw_2d = patch_hw_2d
        self.center_input = center_input
        self.gamma_tail = gamma_tail
        self.max_samples = max_samples
        self.blend_power = blend_power

        if operator_path and os.path.exists(operator_path):
            self.operators = torch.load(operator_path)
            print(f">>> 🛡️ [Ours2_R_K] Operator Bank Loaded from {operator_path}")
        else:
            self.operators = None
            print(">>> ⚠️ Warning: Operator Bank not found. Projection will be bypassed.")
            
        if rk_table_path and os.path.exists(rk_table_path):
            self.rk_table = pd.read_csv(rk_table_path)
            print(f">>> 📊 Dynamic r_k Table Loaded from {rk_table_path}")
        else:
            self.rk_table = None
            print(">>> ⚠️ Warning: Dynamic r_k Table not found. Projection will be bypassed.")

    def get_rank(self, noise_pred, sigma_t, c_val, device, **kwargs):
        self.sigma_max = max(self.sigma_max, float(sigma_t))

        if noise_pred.dim() == 4:
            B, C, H, W = noise_pred.shape
            
            desired_p = math.ceil(math.sqrt(self.max_rank / C))
            p_h = min(desired_p, H)
            p_w = min(desired_p, W)
            
            Z = F.unfold(noise_pred, kernel_size=(p_h, p_w), stride=(p_h, p_w))
            Z = Z.transpose(1, 2)
            
        elif noise_pred.dim() == 3:
            B, C, L = noise_pred.shape
            
            desired_p = math.ceil(self.max_rank / C)
            p_l = min(desired_p, L)
            
            noise_pred_4d = noise_pred.unsqueeze(2)
            Z = F.unfold(noise_pred_4d, kernel_size=(1, p_l), stride=(1, p_l))
            Z = Z.transpose(1, 2)
            
        else:
            return torch.tensor(self.max_rank, device=device)

        L_patches = Z.shape[1]

        if L_patches > self.max_samples:
            indices = torch.randperm(L_patches, device=Z.device)[:self.max_samples]
            Z_sub = Z[:, indices, :]
        else:
            Z_sub = Z

        Z_sub = Z_sub - Z_sub.mean(dim=1, keepdim=True)

        B, num_samples, feature_dim = Z_sub.shape
        k_cap = min(num_samples, feature_dim, self.max_rank)

        try:
            S = torch.linalg.svdvals(Z_sub.detach().cpu().float())[:, :k_cap].to(device)
        except Exception:
            return torch.tensor(self.max_rank, device=device)

        s_sq = S ** 2
        total_energy = s_sq.sum(dim=1, keepdim=True) + 1e-12
        cum_energy = torch.cumsum(s_sq, dim=1)

        rel_bias_sq = (total_energy - cum_energy) / total_energy
        rel_bias_sq = rel_bias_sq.clamp_min(1e-12).pow(self.gamma_tail)

        k_range = torch.linspace(0, 1, steps=k_cap, device=device)
        sigma_ratio_sq = (float(sigma_t) / self.sigma_max) ** 2
        rel_variance = c_val * sigma_ratio_sq * k_range

        total_risk = rel_bias_sq + rel_variance.unsqueeze(0)
        best_indices_per_sample = torch.argmin(total_risk, dim=1)
        max_best_idx = torch.max(best_indices_per_sample).item()

        final_rank = (max_best_idx + 1) * (self.max_rank / k_cap)
        final_rank = torch.tensor(final_rank, device=device)
        final_rank = torch.clamp(final_rank, self.min_rank, self.max_rank).long()
        
        return final_rank   

    # ----------------------------------------------------------------------
    # ----------------------------------------------------------------------
    def _flatten(self, x):
        original_shape = x.shape
        if x.dim() == 3:
            B, C, L = x.shape
            w = min(self.chunk_len_1d, L)
            n_chunks = max(L // w, 1)
            truncated_L = n_chunks * w
            x_trunc = x[:, :, :truncated_L].reshape(B, C, n_chunks, w).permute(0, 2, 1, 3).contiguous()
            flat_x = x_trunc.reshape(B * n_chunks, C * w)
            return flat_x, original_shape, truncated_L
        elif x.dim() == 4:
            B, C, H, W = x.shape
            ph, pw = min(self.patch_hw_2d[0], H), min(self.patch_hw_2d[1], W)
            nh, nw = max(H // ph, 1), max(W // pw, 1)
            trunc_H, trunc_W = nh * ph, nw * pw
            x_trunc = x[:, :, :trunc_H, :trunc_W].reshape(B, C, nh, ph, nw, pw).permute(0, 2, 4, 1, 3, 5).contiguous()
            flat_x = x_trunc.reshape(B * nh * nw, C * ph * pw)
            return flat_x, original_shape, (trunc_H, trunc_W)
        else:
            return x.reshape(x.shape[0], -1), original_shape, None

    def _unflatten(self, flat_x, original_shape, trunc_info, original_x):
        if len(original_shape) == 3:
            B, C, L = original_shape
            w = min(self.chunk_len_1d, L)
            n_chunks = max(L // w, 1)
            truncated_L = trunc_info
            x_restored = flat_x.reshape(B, n_chunks, C, w).permute(0, 2, 1, 3).reshape(B, C, truncated_L)
            if truncated_L < L:
                tail = original_x[:, :, truncated_L:]
                x_restored = torch.cat([x_restored, tail], dim=2)
            return x_restored
        elif len(original_shape) == 4:
            B, C, H, W = original_shape
            ph, pw = min(self.patch_hw_2d[0], H), min(self.patch_hw_2d[1], W)
            nh, nw = max(H // ph, 1), max(W // pw, 1)
            trunc_H, trunc_W = trunc_info
            x_restored = flat_x.reshape(B, nh, nw, C, ph, pw).permute(0, 3, 1, 4, 2, 5).reshape(B, C, trunc_H, trunc_W)
            res = original_x.clone()
            res[:, :, :trunc_H, :trunc_W] = x_restored
            return res
        return flat_x.reshape(original_shape)

    def apply_projection(self, output_tensor, step_idx, k_tensor):
        k_val = k_tensor.item() if isinstance(k_tensor, torch.Tensor) else k_tensor
        
        if k_val >= self.max_rank or self.rk_table is None or self.operators is None:
            return output_tensor

        device = output_tensor.device
        dtype = output_tensor.dtype

        try:
            r_safe = int(self.rk_table.loc[self.rk_table['step'] == step_idx, 'r_o_shared'].values[0])
            
            max_step = self.rk_table['step'].max()
            t_ratio = 1.0 - (step_idx / max_step) if max_step > 0 else 0.0
            
        except (IndexError, KeyError):
            return output_tensor 

        if r_safe <= 0:
            return output_tensor

        op = self.operators.get(step_idx, None)
        if op is None:
            return output_tensor

        mean_t = op["mean"].to(device, dtype=torch.float32)
        V_t = op["V"].to(device, dtype=torch.float32)
        V_r = V_t[:, :r_safe]

        flat_x, orig_shape, trunc_info = self._flatten(output_tensor)
        flat_x = flat_x.to(torch.float32) 
        
        x_centered = flat_x - mean_t
        x_proj = (x_centered @ V_r) @ V_r.T + mean_t
        
        alpha_t = t_ratio ** self.blend_power
        
        x_soft = (alpha_t * x_proj) + ((1.0 - alpha_t) * flat_x)
        
        x_soft = x_soft.to(dtype) 
        final_output = self._unflatten(x_soft, orig_shape, trunc_info, output_tensor)
        
        return final_output
        

class SAROInfoMaxStrategy(RankStrategy):
    def get_rank(self, noise_pred, sigma_t, c_val, device, **kwargs):
        B, C, L = noise_pred.shape
        k_cap = min(C, L, self.max_rank)
        
        self.sigma_max = max(self.sigma_max, sigma_t)

        try:
            S = torch.linalg.svdvals(noise_pred.float())[:, :k_cap]
        except:
            return torch.tensor(self.max_rank, device=device)

        s_sq = S ** 2
        total_energy = s_sq.sum(dim=1, keepdim=True) + 1e-12
        kl_loss = (total_energy - torch.cumsum(s_sq, dim=1)) / total_energy

        k_indices = torch.arange(1, k_cap + 1, device=device).float()
        capacity_penalty = torch.log(k_indices) / math.log(k_cap)

        # 4. Dynamic Weighting (Time-dependent)
        beta_t = c_val * 0.1 * (sigma_t / self.sigma_max)
        
        objective = kl_loss + beta_t * capacity_penalty.unsqueeze(0)

        best_indices = torch.argmin(objective, dim=1)
        max_idx = torch.max(best_indices)
        
        final_rank = (max_idx + 1) * (self.max_rank / k_cap)
        return torch.clamp(final_rank, self.min_rank, self.max_rank).long()

class CyclicSaroStrategy(RankStrategy):
    def __init__(self, min_rank, max_rank, interval=5):
        super().__init__(min_rank, max_rank)
        self.interval = interval
        self.saro = OursStrategy2(min_rank, max_rank)

    def get_rank(self, current_step, **kwargs):
        if current_step % self.interval == 0:
            return self.max_rank
        return self.saro.get_rank(**kwargs)

class SawtoothStrategy(RankStrategy):
    def __init__(self, min_rank, max_rank, interval=2):
        super().__init__(min_rank, max_rank)
        self.interval = interval

    def get_rank(self, current_step, **kwargs):
        step_in_cycle = current_step % self.interval
        half_interval = self.interval / 2
        
        if step_in_cycle <= half_interval:
            fraction = step_in_cycle / half_interval
        else:
            fraction = (self.interval - step_in_cycle) / half_interval
            
        r = self.min_rank + (self.max_rank - self.min_rank) * fraction
        
        return int(round(r))

class LinearDecayStrategy(RankStrategy):
    def get_rank(self, current_step, total_steps, **kwargs):
        r = self.min_rank + (self.max_rank - self.min_rank) * (current_step / total_steps)
        return int(r)

class FixedRankStrategy(RankStrategy):
    def get_rank(self, noise_pred, **kwargs):
        return self.min_rank #, noise_pred

class BaselineStrategy(RankStrategy):
    def get_rank(self, **kwargs):
        return self.max_rank

        
class CosineStrategy(RankStrategy):
    def get_ratio(self, current_step, total_steps, **kwargs):
        t = current_step / total_steps
        
        ratio = 1 - math.cos(t * (math.pi / 2))
        
        min_ratio = self.min_rank / self.max_rank
        return float(max(min_ratio, min(ratio, 1.0)))

    def get_rank(self, current_step, total_steps, **kwargs):
        ratio = self.get_ratio(current_step, total_steps)
        r = self.max_rank * ratio
        return int(torch.clamp(torch.tensor(r), self.min_rank, self.max_rank).item())


class SineRapidStrategy(RankStrategy):
    def get_rank(self, current_step, total_steps, **kwargs):
        # t: 0.0 -> 1.0
        t = current_step / total_steps
        
        # sin(0) = 0, sin(pi/2) = 1.0
        ratio = math.sin(t * (math.pi / 2))
        
        r = self.min_rank + (self.max_rank - self.min_rank) * ratio
        return int(torch.clamp(torch.tensor(r), self.min_rank, self.max_rank).item())

def get_rank_strategy(name, min_r, max_r, model_name=None, num_steps=None):
    """
    - 'ours': Dynamic SARO (Max-Aggregated)
    - 'cyclic': 5-step Periodic SARO
    - 'sawtooth': 5-step Sawtooth Recovery
    - 'linear': Linear Increase
    - 'base': Full Rank
    """
    name = name.lower()
    if name == "ours":
        return OursStrategy(min_r, max_r)
    elif name == "ours2":
        return OursStrategy2(min_r, max_r)
    elif name == "ours3":
        model_name = model_name or "stable-audio"
        num_steps = num_steps or 100

        sensitivity_path = f"./cache/step_sensitivity_{model_name}_steps{num_steps}.json"

        return OursStrategy3(
            min_r,
            max_r,
            sensitivity_path=sensitivity_path,
            sensitivity_key="sensitivity",
            normalize=True,
        )
    elif name == "ours4":
        return OursStrategy4(
            min_r,
            max_r,
        )
    
    elif name == "cyclic":
        return CyclicSaroStrategy(min_r, max_r)
    elif name == "sawtooth":
        return SawtoothStrategy(min_r, max_r)
    elif name == "linear":
        return LinearDecayStrategy(min_r, max_r)
    elif name == "cosine":
        return CosineStrategy(min_r, max_r)
    elif name == "sine":
        return SineRapidStrategy(min_r, max_r)
    elif name == "kl":
        return SAROInfoMaxStrategy(min_r, max_r)
    elif name == "fixed":
        return FixedRankStrategy(min_r, max_r)
    elif name == "maxrank_base":
        return BaselineStrategy(min_r, max_r)

    elif name == "dp_r_k":
        return PrecomputedDPStrategy2(
            min_r, max_r, 
            json_path=f"./matrices/schedules_dict_{model_name}_steps{num_steps}.json", 
            operator_path=f"./cache/sara_operators_{model_name}.pt",
            rk_table_path=f"./cache/sara_dual_basis_{model_name}.csv",
            target_ratio="0.50"
        )
    elif name == "dp":
        return PrecomputedDPStrategy(
            min_r, max_r, 
            json_path=f"./matrices/single_optimal_schedule_{model_name}_steps{num_steps}.json", 
            target_ratio="0.70"
        )
    elif name == "ours2_r_k":
        model_name = model_name or "stable-audio" 
        return OursStrategy2_R_K(
            min_r, max_r,
            candidate_ranks=[16, 32, 64, 96, 112, 128],
            operator_path=f"./cache/sara_operators_{model_name}.pt",
            rk_table_path=f"./cache/sara_dual_basis_{model_name}.csv"
        )
    else:
        print(f"!!! Unknown strategy '{name}'. Falling back to 'base'.")
        return BaselineStrategy(min_r, max_r)
    