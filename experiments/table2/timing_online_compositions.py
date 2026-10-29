"""Sampler-step reduction (and HiCache) + SARA-Online latency (Table 2).
10 prompts cycled for N interleaved runs, cost-inclusive; the full-rank baseline at the
model's default step count is interleaved in the same session.
"""
import os, sys, json, argparse
import numpy as np
import torch
from diffusers.models.transformers.stable_audio_transformer import StableAudioDiTBlock

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "experiments/lib/dp"))
sys.path.insert(0, os.path.join(REPO, "experiments/lib/online_timing"))
sys.path.insert(0, os.path.join(REPO, "experiments/lib"))
sys.path.insert(0, os.path.join(REPO, "experiments/hicache/online"))
sys.path.insert(0, os.path.join(REPO, "experiments/hicache/online/hicache_lib"))

from hooks.hook import SARAHook
from methods.methods import OursStrategy2
from new_analysis.common import setup_pipeline, get_eval_samples, get_gen_kwargs
from hicache_lib.hicache_hook import HiCacheHook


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


class FastSARAHook(SARAHook):
    def _post_forward(self, module, *hook_args, **hook_kwargs):
        if self.step_idx % self.num_skip != 0:
            try:
                scheduler = self.pipe.scheduler
                if hasattr(scheduler, "sigmas") and self.step_idx < len(scheduler.sigmas):
                    sig = float(scheduler.sigmas[self.step_idx])
                elif hasattr(scheduler, "timesteps"):
                    sig = 1.0 - (self.step_idx / max(len(scheduler.timesteps), 1))
                else:
                    sig = 1.0 - (self.step_idx / 100.0)
            except Exception:
                sig = 1.0 - (self.step_idx / 100.0)
            self.rank_strategy.sigma_max = max(self.rank_strategy.sigma_max, sig)
            self.step_idx += 1
            return hook_args[-1] if hook_args else None
        return super()._post_forward(module, *hook_args, **hook_kwargs)


ap = argparse.ArgumentParser()
ap.add_argument("--model", default="stable-audio")
ap.add_argument("--c_val", type=float, required=True)
ap.add_argument("--num_skip", type=int, required=True)
ap.add_argument("--steps", type=int, required=True)
ap.add_argument("--min_rank", type=int, default=64)
ap.add_argument("--max_rank", type=int, default=128)
ap.add_argument("--hicache", action="store_true")
ap.add_argument("--runs", type=int, default=100)
ap.add_argument("--label", required=True)
args = ap.parse_args()

OUT = os.path.join(os.environ.get("SARA_RESULTS", os.path.join(REPO, "results")), "table2_timing_online")
os.makedirs(OUT, exist_ok=True)
pipe, core, all_targets, _ = setup_pipeline(args.model, "cuda", cache_type="svd",
                                            max_rank=args.max_rank)
prompts = [s["caption"] for s in get_eval_samples(args.model, 10)]
MK = {"interval": 6, "max_order": 2, "first_enhance": 3, "num_steps": args.steps}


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
    kw = get_gen_kwargs(args.model, prompt, "cuda", 0)  # default step count, full rank
    for m in all_targets:
        m.set_rank(m.max_rank_threshold, mode="base")
    return timed_core(lambda: pipe(**kw))


def run_combo(prompt, run_idx):
    kw = get_gen_kwargs(args.model, prompt, "cuda", 0, num_steps=args.steps)
    hic = None
    if args.hicache:
        hic = HiCacheHook(pipe=pipe, method="HiCache", model_kwargs=MK,
                          block_classes=[StableAudioDiTBlock],
                          components_to_wrap=["attn1", "attn2", "ff"],
                          mode="base", verbose=False)
        hic.enable(); hic.reset_state(); hic.set_image_idx(run_idx)
    strategy = FastOurs2(args.min_rank, args.max_rank)
    try:
        with FastSARAHook(pipe, strategy, mode="ours", num_skip=args.num_skip,
                          c_val=args.c_val):
            ms = timed_core(lambda: pipe(**kw))
    finally:
        if hic is not None:
            hic.disable()
        for m in all_targets:
            m.set_rank(m.max_rank_threshold, mode="base")
    return ms

run_full(prompts[0]); run_combo(prompts[0], 0)  # warmup

F, O = [], []
for i in range(args.runs):
    p = prompts[i % 10]
    F.append(run_full(p))
    O.append(run_combo(p, i + 1))
    if i % 10 == 9:
        print(f"run {i+1}/{args.runs}: full {np.median(F):.1f} combo {np.median(O):.1f} "
              f"sp {np.median(F)/np.median(O):.4f}", flush=True)

F, O = np.array(F), np.array(O)
rng = np.random.default_rng(0)
boots = [np.median(rng.choice(F, len(F))) / np.median(rng.choice(O, len(O))) for _ in range(10000)]
cell = (f"hicache_i6o2h0.5+online" if args.hicache else f"steps{args.steps}+online") + \
       f"_c{args.c_val}_N{args.num_skip}_r{args.min_rank}-{args.max_rank}"
res = {"model": args.model, "cell": cell,
       "path": "spectrum: float64 Gram eigendecomposition (direct svdvals recomputation below 1e-6 decision margin)",
       "protocol": f"10 prompts cycled x {args.runs} interleaved runs, inclusive boundary",
       "gpu": torch.cuda.get_device_name(0),
       "full_median_ms": float(np.median(F)), "combo_median_ms": float(np.median(O)),
       "speedup": round(float(np.median(F) / np.median(O)), 4),
       "ci95": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)],
       "per_run_full": [round(float(x), 1) for x in F],
       "per_run_combo": [round(float(x), 1) for x in O]}
with open(f"{OUT}/{args.label}.json", "w") as f:
    json.dump(res, f, indent=1)
print("RESULT", args.label, res["speedup"], res["ci95"])
print("done", args.label)
