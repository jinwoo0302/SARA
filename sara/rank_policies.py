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
    """SARA-Online rank policy.

    Computes the squared singular-value spectrum of the model output via a float64
    Gram eigendecomposition; decisions with margins below 1e-6 recompute the spectrum
    directly (torch.linalg.svdvals) for numerical robustness. spectrum='svdvals'
    selects the direct computation everywhere.
    """
    def __init__(self, min_rank, max_rank, spectrum="gram_eigvalsh"):
        super().__init__(min_rank, max_rank)
        self.spectrum = spectrum

    def _risk(self, s_sq, sigma_t, c_val, k_cap, device):
        total_energy = s_sq.sum(dim=1, keepdim=True) + 1e-12
        rel_bias_sq = (total_energy - torch.cumsum(s_sq, dim=1)) / total_energy
        k_range = torch.linspace(0, 1, steps=k_cap, device=device)
        rel_variance = c_val * (sigma_t / self.sigma_max) * k_range
        return rel_bias_sq + rel_variance.unsqueeze(0)

    def get_rank(self, noise_pred, sigma_t, c_val, device, **kwargs):
        if len(noise_pred.shape) != 3:
            B, C, H, W = noise_pred.shape
            noise_pred = noise_pred.reshape(B, C, H * W)
        B, C, L = noise_pred.shape
        k_cap = min(C, L, self.max_rank)

        self.sigma_max = max(self.sigma_max, sigma_t)

        if self.spectrum == "gram_eigvalsh":
            X = noise_pred.double()
            G = torch.bmm(X, X.transpose(1, 2)) if C <= L else torch.bmm(X.transpose(1, 2), X)
            ev = torch.linalg.eigvalsh(G)
            s_sq_fast = ev.flip(-1).clamp_min(0)[:, :k_cap].float()
            total_risk = self._risk(s_sq_fast, sigma_t, c_val, k_cap, device)
            sorted_risk, _ = torch.sort(total_risk, dim=1)
            if float((sorted_risk[:, 1] - sorted_risk[:, 0]).min()) >= 1e-6:
                best_indices_per_sample = torch.argmin(total_risk, dim=1)
                final_rank = (torch.max(best_indices_per_sample) + 1) * (self.max_rank / k_cap)
                return torch.clamp(final_rank, self.min_rank, self.max_rank).long()
            # margin too small: defer to the svdvals path below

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


def get_rank_strategy(name, min_r, max_r, model_name=None, num_steps=None, spectrum=None):
    """
    - 'ours2': online rank policy (OursStrategy2, the paper's SARA-Online policy).
      spectrum: 'gram_eigvalsh' (default) — float64 Gram eigendecomposition with a
      direct svdvals recomputation below a 1e-6 decision margin; 'svdvals' — direct
      computation everywhere. The two yield the same singular values.
    """
    name = name.lower()
    if name == "ours2":
        if spectrum is None:
            spectrum = "gram_eigvalsh"
        return OursStrategy2(min_r, max_r, spectrum=spectrum)
    else:
        raise ValueError(f"unknown strategy: {name}")
