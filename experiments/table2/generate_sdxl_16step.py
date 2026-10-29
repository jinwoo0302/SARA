"""SARA-DP on top of DeepCache or of 16 sampler steps on SDXL (Table 2 quality), through
DeepCache's DeepCacheSDHelper on the SVD-patched pipeline. Modes share prompts and seeds:
full_baseline / sara_only / deepcache_only / deepcache_sara (DeepCache) and
sampler16 / sara16 (16 steps).
"""
import os, sys, json, argparse

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
PROJ = os.path.join(REPO, "experiments", "lib", "dp")
sys.path.insert(0, PROJ)
sys.path.insert(0, os.path.join(REPO, 'experiments', 'lib'))

from new_analysis.common import (setup_pipeline, get_eval_samples, get_gen_kwargs,
                                 save_sample)
from final_analysis.exp_b3_generate import (
    group_targets_by_block, apply_rank_map_block, parse_rank_map,
)
from DeepCache import DeepCacheSDHelper

ap = argparse.ArgumentParser()
ap.add_argument("--n_prompt", type=int, default=200)
ap.add_argument("--cache_interval", type=int, default=3)
ap.add_argument("--cache_branch_id", type=int, default=0)
ap.add_argument("--sp_target", type=float, default=1.75)
ap.add_argument("--cost", default="gits_l2_edm")
ap.add_argument("--modes", nargs="+",
                default=["full_baseline", "sara_only", "deepcache_only", "deepcache_sara"])
ap.add_argument("--out", default=(
    os.path.join(os.environ.get("SARA_RESULTS", os.path.join(REPO, "results")), "table2_quality", "sdxl16_sara")))
ap.add_argument('--start',type=int,default=0)
ap.add_argument('--end',type=int,default=5000)
args = ap.parse_args()

SCH = os.path.join(REPO, 'schedules', 'sdxl', 'schedules_svd_step16.json')
S = json.load(open(SCH))
NUM_STEPS = S["num_steps"]
BLOCKS = S["block_indices"]
key = "%s_sp%d" % (args.cost, int(round(args.sp_target * 100)))
rmap = parse_rank_map(S["schedules"][key]["rank_map"], NUM_STEPS, BLOCKS)
print("[deepcache-sara] sched=%s  steps=%d  ci=%d  branch=%d  n=%d"
      % (key, NUM_STEPS, args.cache_interval, args.cache_branch_id, args.n_prompt))

pipe, core, all_targets, _ = setup_pipeline("sdxl", "cuda", cache_type="svd", max_rank=256)
block_groups = group_targets_by_block(all_targets, core)
samples = get_eval_samples("sdxl", args.n_prompt)
sp_tag = "sp%d" % int(round(args.sp_target * 100))


def run_mode(mode):
    use_dc = "deepcache" in mode
    use_sara = "sara" in mode
    tag = ("ci%d_%s_%s" % (args.cache_interval, mode, sp_tag)) if use_dc else \
          ("%s_%s" % (mode, sp_tag))
    out_dir = os.path.join(args.out, "n%d" % len(samples), tag)
    os.makedirs(out_dir, exist_ok=True)
    done = len([f for f in os.listdir(out_dir) if f.endswith(".png")])
    print("\n=== mode=%s -> %s  (%d done)" % (mode, out_dir, done), flush=True)
    if done >= len(samples):
        print("  [skip] complete")
        return

    helper = None
    if use_dc:
        helper = DeepCacheSDHelper(pipe=pipe)
        helper.set_params(cache_interval=args.cache_interval,
                          cache_branch_id=args.cache_branch_id)
        helper.enable()

    st = {"step": 0}

    def pre_hook(module, a, kw):
        if use_sara:
            apply_rank_map_block(rmap.get(st["step"], {}), block_groups, all_targets)
        else:
            for m in all_targets:
                m.use_full_weight = True
        st["step"] += 1

    h = core.register_forward_pre_hook(pre_hook, with_kwargs=True)
    try:
        for i, smp in enumerate(samples):
            if not args.start <= i < args.end: continue
            tagi = str(smp.get("image_id", smp.get("id", i)))
            p = os.path.join(out_dir, tagi + ".png")
            if os.path.isfile(p):
                continue
            st["step"] = 0
            with torch.no_grad():
                kw = get_gen_kwargs("sdxl", smp["caption"], "cuda", i)
                kw['num_inference_steps'] = 16
                out = pipe(**kw)
            save_sample(out, "sdxl", p)
            if (i + 1) % 25 == 0:
                print("    %d/%d" % (i + 1, len(samples)), flush=True)
    finally:
        h.remove()
        if helper is not None:
            helper.disable()
        for m in all_targets:
            m.use_full_weight = True
    print("  done: %s" % out_dir, flush=True)


for m in args.modes:
    run_mode(m)
print("\ndone")
