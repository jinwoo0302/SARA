import torch


class RankStrategy:
    """Base class for rank-decision algorithms."""
    def __init__(self, min_rank, max_rank):
        self.min_rank = min_rank
        self.max_rank = max_rank
        self.sigma_max = 1

    def get_rank(self, **kwargs):
        raise NotImplementedError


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
            # return as a tensor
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


def get_rank_strategy(name, min_r, max_r, model_name=None, num_steps=None):
    """
    - 'ours2': online rank policy (OursStrategy2, the paper's SARA-Online policy)
    """
    name = name.lower()
    if name == "ours2":
        return OursStrategy2(min_r, max_r)
    else:
        raise ValueError(f"unknown strategy: {name}")
