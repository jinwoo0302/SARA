"""Sampler-step reduction x SARA-DP on Stable Audio Open (Table 2 quality).
For each step count (30/50/80) the schedule solved at that step count is used
(schedules/stable-audio/schedules_svd_step{N}.json), so the noise level of every step
matches the one the schedule was calibrated on.
Output: <SARA_RESULTS>/table2_quality/solver_v2_stable-audio/n{N_prompt}/step{N}_{full,sara_sp{X}}/
"""
import os, sys, json, argparse
import torch
import soundfile as sf
import numpy as np
from tqdm import tqdm

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROJ = os.path.join(REPO, "experiments", "lib", "dp")
RESULTS = os.environ.get("SARA_RESULTS", os.path.join(REPO, "results"))
sys.path.insert(0, PROJ)

from new_analysis.common import get_eval_samples, get_gen_kwargs, setup_pipeline
from final_analysis.exp_b4_sample import (
    group_targets_by_block, parse_rank_map, apply_rank_map_block, FULL_RANK,
)

OUT_ROOT = f"{RESULTS}/table2_quality/solver_v2_stable-audio"


def load_schedule(model_type, n_step, default_n_step, cost, sp_target):
    """Schedule for the given step count: schedules_svd.json at the default step count,
    schedules_svd_step{N}.json otherwise."""
    base = f"{REPO}/schedules/{model_type}"
    if n_step == default_n_step:
        path = f"{base}/schedules_svd.json"
    else:
        path = f"{base}/schedules_svd_step{n_step}.json"
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"No schedule for {n_step} steps: {path}\n"
            f"  run calibrate.py --num_steps {n_step} --output_suffix _step{n_step}, then "
            f"solve_schedule.py --input_suffix _step{n_step} --output_suffix _step{n_step}"
        )
    sched_data = json.load(open(path))
    num_steps_in_file = sched_data['num_steps']
    block_indices = sched_data['block_indices']
    sp_tag = f"sp{int(round(sp_target*100))}"
    sched_key = f"{cost}_{sp_tag}"
    if sched_key not in sched_data['schedules']:
        raise KeyError(f"{sched_key} not in {path}. Available: {list(sched_data['schedules'].keys())[:5]}...")
    rm_dict = sched_data['schedules'][sched_key]['rank_map']
    rm = parse_rank_map(rm_dict, num_steps_in_file, block_indices)
    return rm, num_steps_in_file, sched_data['schedules'][sched_key].get('achieved_flops_speedup', None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_type', default='stable-audio', choices=['stable-audio', 'tangoflux'])
    ap.add_argument('--n_prompt', type=int, default=957)
    ap.add_argument('--n_steps', nargs='+', type=int, default=[30, 50, 80])
    ap.add_argument('--sp_targets', nargs='+', type=float, default=[1.25, 1.35, 1.50])
    ap.add_argument('--cost', default='gits_l2_edm')
    ap.add_argument('--modes', nargs='+', choices=['full', 'sara'], default=['full', 'sara'])
    ap.add_argument('--sample_start', type=int, default=0,
                    help='process prompts[sample_start:sample_end] only (to split across GPUs)')
    ap.add_argument('--sample_end', type=int, default=None,
                    help='default: all prompts')
    args = ap.parse_args()

    device = 'cuda'
    model_type = args.model_type
    default_n_step = 100 if model_type == 'stable-audio' else 50  # SAO=100, TF=50

    pipe, core, all_targets, _ = setup_pipeline(model_type, device, cache_type='svd')
    block_groups = group_targets_by_block(all_targets, core)

    samples_full = get_eval_samples(model_type, args.n_prompt)
    s_end = args.sample_end if args.sample_end is not None else len(samples_full)
    samples = samples_full[args.sample_start:s_end]
    pi_offset = args.sample_start  # seed = 42 + (pi_offset + pi_local) for global consistency
    print(f"[samples] n={len(samples)} (slice [{args.sample_start}:{s_end}] of total {len(samples_full)})")
    print(f"[plan] step options = {args.n_steps}, sp_targets = {args.sp_targets}, modes = {args.modes}")

    for n_step in args.n_steps:
        # full baseline (no schedule) — once per n_step
        if 'full' in args.modes:
            tag = f"step{n_step}_full"
            out_dir = f"{OUT_ROOT}/n{args.n_prompt}/{tag}"
            os.makedirs(out_dir, exist_ok=True)
            done = sum(1 for s in samples if os.path.isfile(f"{out_dir}/{s['id']}.wav"))
            if done >= len(samples):
                print(f"[skip] {tag}: all {done} done")
            else:
                print(f"\n=== {tag} ===")
                step_idx = [0]
                def hook_full(module, args_, kwargs):
                    for m in all_targets: m.use_full_weight = True
                    step_idx[0] += 1
                h = core.register_forward_pre_hook(hook_full, with_kwargs=True)
                try:
                    for pi_local, sample in enumerate(tqdm(samples, desc=tag, ncols=80)):
                        pi = pi_offset + pi_local  # global index for seed consistency
                        out_path = f"{out_dir}/{sample['id']}.wav"
                        if os.path.isfile(out_path): continue
                        step_idx[0] = 0
                        kw = get_gen_kwargs(model_type, sample['caption'], device, pi, num_steps=n_step)
                        with torch.no_grad():
                            output = pipe(**kw)
                        wav = output.audios[0]
                        if hasattr(wav, 'cpu'): wav = wav.cpu().numpy()
                        if wav.dtype == np.float16: wav = wav.astype(np.float32)
                        if wav.ndim == 2: wav = wav.T
                        sf.write(out_path, wav, 44100)
                finally:
                    h.remove()
                    for m in all_targets: m.use_full_weight = True

        # SARA combo per sp
        if 'sara' in args.modes:
            for sp_target in args.sp_targets:
                sp_tag = f"sp{int(round(sp_target*100))}"
                tag = f"step{n_step}_sara_{sp_tag}"
                out_dir = f"{OUT_ROOT}/n{args.n_prompt}/{tag}"
                os.makedirs(out_dir, exist_ok=True)
                done = sum(1 for s in samples if os.path.isfile(f"{out_dir}/{s['id']}.wav"))
                if done >= len(samples):
                    print(f"[skip] {tag}: all {done} done")
                    continue
                # Load step-specific schedule
                rm, sched_n_step, sched_speedup = load_schedule(
                    model_type, n_step, default_n_step, args.cost, sp_target)
                assert sched_n_step == n_step, (
                    f"Schedule num_steps mismatch: file={sched_n_step}, requested={n_step}")
                print(f"\n=== {tag} (FLOPs sp={sched_speedup:.3f}x) ===")

                step_idx = [0]
                def hook_sara(module, args_, kwargs):
                    t = step_idx[0]
                    rm_t = rm.get(t, {})
                    if rm_t:
                        apply_rank_map_block(rm_t, block_groups, all_targets)
                    step_idx[0] += 1
                h = core.register_forward_pre_hook(hook_sara, with_kwargs=True)
                try:
                    for pi_local, sample in enumerate(tqdm(samples, desc=tag, ncols=80)):
                        pi = pi_offset + pi_local  # global index for seed consistency
                        out_path = f"{out_dir}/{sample['id']}.wav"
                        if os.path.isfile(out_path): continue
                        step_idx[0] = 0
                        kw = get_gen_kwargs(model_type, sample['caption'], device, pi, num_steps=n_step)
                        with torch.no_grad():
                            output = pipe(**kw)
                        wav = output.audios[0]
                        if hasattr(wav, 'cpu'): wav = wav.cpu().numpy()
                        if wav.dtype == np.float16: wav = wav.astype(np.float32)
                        if wav.ndim == 2: wav = wav.T
                        sf.write(out_path, wav, 44100)
                finally:
                    h.remove()
                    for m in all_targets: m.use_full_weight = True

    print("\n=== ALL DONE ===")


if __name__ == '__main__':
    main()
