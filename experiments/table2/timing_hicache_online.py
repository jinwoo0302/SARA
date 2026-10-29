"""HiCache + SARA-Online latency (Table 2). Rank decisions are made only on HiCache's fully
computed steps. Ranks [64, 128], HiCache interval 6, order 2, scale 0.5, first 3 steps full,
100 steps, cost-inclusive multi-prompt protocol.
"""
import os, sys, json
import numpy as np
import torch
from diffusers.models.transformers.stable_audio_transformer import StableAudioDiTBlock

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "experiments/lib/dp"))
sys.path.insert(0, os.path.join(REPO, "experiments/lib/online_timing"))
sys.path.insert(0, os.path.join(REPO, "experiments/lib"))
sys.path.insert(0, os.path.join(REPO, "experiments/hicache/online"))

from methods.methods import OursStrategy2
from new_analysis.common import setup_pipeline, get_eval_samples, get_gen_kwargs
from hicache_lib.hicache_hook import HiCacheHook, HiCacheSARAHook


class FastOurs2(OursStrategy2):
    def get_rank(self, noise_pred, sigma_t, c_val, device, **kwargs):
        if len(noise_pred.shape) != 3:
            B, C, H, W = noise_pred.shape
            noise_pred = noise_pred.reshape(B, C, H * W)
        B, C, L = noise_pred.shape
        k_cap = min(C, L, self.max_rank)
        self.sigma_max = max(self.sigma_max, sigma_t)
        X = noise_pred.double()
        G = torch.bmm(X, X.transpose(1, 2)) if C <= L else torch.bmm(X.transpose(1, 2), X)
        ev = torch.linalg.eigvalsh(G)
        s_sq = ev.flip(-1).clamp_min(0)[:, :k_cap].float()
        te = s_sq.sum(dim=1, keepdim=True) + 1e-12
        rb = (te - torch.cumsum(s_sq, dim=1)) / te
        kr = torch.linspace(0, 1, steps=k_cap, device=device)
        tr = rb + (c_val * (sigma_t / self.sigma_max) * kr).unsqueeze(0)
        best = torch.argmin(tr, dim=1)
        sr, _ = torch.sort(tr, dim=1)
        if float((sr[:, 1] - sr[:, 0]).min()) < 1e-6:
            return super().get_rank(noise_pred=noise_pred, sigma_t=sigma_t,
                                    c_val=c_val, device=device, **kwargs)
        fr = (torch.max(best) + 1) * (self.max_rank / k_cap)
        return torch.clamp(fr, self.min_rank, self.max_rank).long()


RUNS = int(os.environ.get("SARA_TIMING_REPS", "100"))  # 100 in the paper
STEPS = 100
CELLS = [(0.3, 1)]
OUT = os.path.join(os.environ.get("SARA_RESULTS", os.path.join(REPO, "results")), "table2_timing_hicache_online")
os.makedirs(OUT, exist_ok=True)

pipe, core, all_targets, _ = setup_pipeline("stable-audio", "cuda", cache_type="svd", max_rank=128)
prompts = [s["caption"] for s in get_eval_samples("stable-audio", 10)]
MK = {"interval": 6, "max_order": 2, "first_enhance": 3, "num_steps": STEPS}


def timed_core(fn):
    evs = []
    def pre_h(m, a, kw):
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        evs.append((s, e)); s.record()
    def post_h(m, a, kw, o):
        if evs: evs[-1][1].record()
    h1 = core.register_forward_pre_hook(pre_h, with_kwargs=True, prepend=True)
    h2 = core.register_forward_hook(post_h, with_kwargs=True)
    try:
        fn(); torch.cuda.synchronize()
        return sum(s.elapsed_time(e) for s, e in evs)
    finally:
        h1.remove(); h2.remove()


def run_full(prompt):
    kw = get_gen_kwargs("stable-audio", prompt, "cuda", 0)
    for m in all_targets:
        m.set_rank(m.max_rank_threshold, mode="base")
    return timed_core(lambda: pipe(**kw))


def run_combo(prompt, run_idx, c_val, num_skip):
    kw = get_gen_kwargs("stable-audio", prompt, "cuda", 0, num_steps=STEPS)
    hic = HiCacheHook(pipe=pipe, method="HiCache", model_kwargs=MK,
                      block_classes=[StableAudioDiTBlock],
                      components_to_wrap=["attn1", "attn2", "ff"],
                      mode="base", verbose=False)
    hic.reset_state(); hic.set_image_idx(run_idx)
    strategy = FastOurs2(64, 128)
    try:
        with HiCacheSARAHook(pipe, strategy, hicache_hook=hic, mode="ours2",
                             num_skip=num_skip, c_val=c_val):
            ms = timed_core(lambda: pipe(**kw))
    finally:
        for m in all_targets:
            m.set_rank(m.max_rank_threshold, mode="base")
    return ms


run_full(prompts[0])
for c_val, num_skip in CELLS:
    label = f"c{c_val}_N{num_skip}_authentic"
    run_combo(prompts[0], 0, c_val, num_skip)  # warmup
    F, O = [], []
    for i in range(RUNS):
        p = prompts[i % 10]
        F.append(run_full(p))
        O.append(run_combo(p, i + 1, c_val, num_skip))
    F, O = np.array(F), np.array(O)
    rng = np.random.default_rng(0)
    boots = [np.median(rng.choice(F, len(F))) / np.median(rng.choice(O, len(O)))
             for _ in range(10000)]
    res = {"model": "stable-audio",
           "cell": f"hicache_i6o2h0.5+online_c{c_val}_N{num_skip}_r64-128_authentic_hook",
           "path": "HiCacheSARAHook (decisions on full steps only) + float64 Gram eigendecomposition spectrum",
           "protocol": f"10 prompts cycled x {RUNS} interleaved runs, inclusive boundary",
           "gpu": torch.cuda.get_device_name(0),
           "full_median_ms": float(np.median(F)), "combo_median_ms": float(np.median(O)),
           "speedup": round(float(np.median(F) / np.median(O)), 4),
           "ci95": [round(float(np.percentile(boots, 2.5)), 4),
                    round(float(np.percentile(boots, 97.5)), 4)],
           "per_run_full": [round(float(x), 1) for x in F],
           "per_run_combo": [round(float(x), 1) for x in O]}
    with open(f"{OUT}/{label}.json", "w") as f:
        json.dump(res, f, indent=1)
    print(label, res["speedup"], res["ci95"], flush=True)
print("done")
