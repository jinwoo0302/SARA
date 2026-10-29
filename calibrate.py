"""Per-(step, block, rank) LRAE calibration (paper Sec. 3.2).

Truncates one block at one step to rank r (everything else full-rank) and measures
the resulting deviation under two cost metrics, averaged over --n_cal calibration prompts
(COCO-2017 train / AudioCaps train captions; 64 in the paper).
Output: RESULTS_DIR/lrae/{model}/sensitivity_{cache_type}{suffix}.json
with sensitivity[cost][block][step][rank] = {mean, std, n, values}.
"""
import os, sys
REPO_ROOT = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, REPO_ROOT)
DATA_DIR = os.environ.get("SARA_DATA", os.path.join(REPO_ROOT, "data"))
CACHE_DIR = os.environ.get("SARA_CACHE", os.path.join(REPO_ROOT, "cache"))
RESULTS_DIR = os.environ.get("SARA_RESULTS", os.path.join(REPO_ROOT, "results"))

import json, argparse, re, time
import torch
import numpy as np
from collections import defaultdict
from tqdm import tqdm

from sara.backbones import (
    FULL_RANK, ACCEL_MODELS, RESULTS_DIR,
    IMAGE_MODELS, LABELS, MODEL_CONFIGS,
    get_prompts, get_gen_kwargs,
    setup_pipeline, get_scheduler_info,
    extract_noise_pred, extract_latent,
    cal_deviation,
    to_edm_tangent,
)
from sara.dynamic_linear import DynamicHybridLinear

SAVE_DIR = os.path.join(RESULTS_DIR, "lrae")
RANKS_TEST = [4, 8, 16, 32, 64, 96, 128, 160, 192, 224, 256]
# cost metrics:
#   edm_l2        : ||d_lr - d_teacher||                  (EDM tangent, dsigma=1)
#   gits_l2_edm   : |dsigma| x ||d_lr - d_teacher||       (EDM tangent + dsigma)
COST_METRICS = ['edm_l2', 'gits_l2_edm']
N_CAL = 64


def group_targets_by_block(all_targets, core):
    name_map = {}
    for name, mod in core.named_modules():
        if isinstance(mod, DynamicHybridLinear):
            name_map[id(mod)] = name
            mod._sara_name = name

    groups = defaultdict(list)
    # SDXL UNet down_blocks.N / mid_block / up_blocks.N share numeric indices,
    # so use a 7-block flat mapping: down=[0..2], mid=3, up=[4..6].
    # DiT models (SD3/TangoFlux/Stable Audio): transformer_blocks.N keeps index N.
    pat = re.compile(
        r'(down_blocks|up_blocks|mid_block|transformer_blocks|'
        r'joint_transformer_blocks|single_transformer_blocks)\.?(\d+)?'
    )
    ungrouped = []
    for m in all_targets:
        name = name_map.get(id(m), '')
        match = pat.search(name)
        if match is None:
            ungrouped.append((name, m)); continue
        btype, idx = match.group(1), match.group(2)
        if btype == 'down_blocks' and idx is not None:
            b_id = int(idx)
        elif btype == 'up_blocks' and idx is not None:
            b_id = int(idx) + 4
        elif btype == 'mid_block':
            b_id = 3
        elif btype == 'single_transformer_blocks' and idx is not None:
            # single-stream blocks share indices with dual-stream -> +100 offset
            b_id = int(idx) + 100
        elif idx is not None:                       # (joint_)transformer_blocks.*
            b_id = int(idx)
        else:
            ungrouped.append((name, m)); continue
        groups[b_id].append(m)

    if ungrouped:
        print("    %d layers outside block groups (always full)" % len(ungrouped))

    return dict(sorted(groups.items())), ungrouped


def get_layer_type(name):
    if 'to_q' in name or 'add_q' in name: return 'attn_q'
    elif 'to_k' in name or 'add_k' in name: return 'attn_k'
    elif 'to_v' in name or 'add_v' in name: return 'attn_v'
    elif 'to_out' in name or 'add_out' in name: return 'attn_o'
    elif 'ff' in name or 'mlp' in name: return 'ff'
    return 'other'


def set_block_lr(all_targets, block_mods, rank):
    block_set = set(id(m) for m in block_mods)
    for m in all_targets:
        if id(m) in block_set:
            rc = max(m.structural_min_rank, min(rank, m.max_rank_threshold))
            m._Vh_view = m.Vh_scaled[:rc, :]
            m._U_T_view = m.U_scaled_T[:rc, :]
            m.current_rank = rc
            m.use_full_weight = False
        else:
            m.use_full_weight = True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_type", type=str, required=True)
    parser.add_argument("--n_cal", type=int, default=N_CAL)
    parser.add_argument("--force", action="store_true", help="ignore existing results and re-run")
    parser.add_argument("--cache_type", choices=["svd"], default="svd",
                        help="SVD cache type, reflected in the output filename suffix (paper setting: svd)")
    parser.add_argument("--prompt_offset", type=int, default=0,
                        help="use prompts[offset:offset+n_cal] only, for shard splitting")
    parser.add_argument("--output_suffix", type=str, default="",
                        help="output filename suffix (e.g. '_shard0' -> sensitivity_svd_shard0.json)")
    parser.add_argument("--num_steps", type=int, default=None,
                        help="inference step override for solver-step combination (e.g. SAO 100->50). "
                             "None uses the model default. scheduler.set_timesteps(N) regenerates the sigma schedule.")
    args = parser.parse_args()

    model_type = args.model_type
    n_cal = args.n_cal
    device = "cuda"

    model_dir = os.path.join(SAVE_DIR, model_type)
    os.makedirs(model_dir, exist_ok=True)
    out_json = os.path.join(model_dir, f"sensitivity_{args.cache_type}{args.output_suffix}.json")

    if os.path.isfile(out_json) and not args.force:
        print(f"{os.path.basename(out_json)} exists: {out_json}")
        print("Use --force to re-run.")
        return

    pipe, core, all_targets, _ = setup_pipeline(model_type, device, cache_type=args.cache_type)
    num_steps = args.num_steps if args.num_steps is not None else MODEL_CONFIGS[model_type]['default_steps']
    if args.num_steps is not None:
        print(f"[solver-step combo] override num_steps = {num_steps} (default = {MODEL_CONFIGS[model_type]['default_steps']})")
    block_groups, ungrouped = group_targets_by_block(all_targets, core)
    block_indices = sorted(block_groups.keys())

    scheduler, sigmas, pred_type, _ = get_scheduler_info(pipe, model_type, device, num_steps=num_steps)

    total_forwards = n_cal * num_steps * len(block_indices) * len(RANKS_TEST)
    print("=" * 60)
    print("  LRAE calibration: %s" % LABELS.get(model_type, model_type))
    print("  %d blocks, %d steps, %d ranks, %d samples, %d costs" % (
        len(block_indices), num_steps, len(RANKS_TEST), n_cal, len(COST_METRICS)))
    print("  pred_type: %s" % pred_type)
    print("  total forwards: %d (teacher %d + LR %d)" % (n_cal + total_forwards, n_cal, total_forwards))
    print("=" * 60)

    # Shard support: with prompt_offset, use the [offset:offset+n_cal] slice
    all_prompts = get_prompts(model_type, args.prompt_offset + n_cal, split='train')
    prompts = all_prompts[args.prompt_offset:args.prompt_offset + n_cal]
    print(f"  prompt_offset={args.prompt_offset}, using prompts[{args.prompt_offset}:{args.prompt_offset+n_cal}]")

    # sensitivity[cost][block][step][rank] = [val_per_sample]
    sensitivity = {
        cost: {b: {t: {r: [] for r in RANKS_TEST} for t in range(num_steps)}
               for b in block_indices}
        for cost in COST_METRICS
    }

    # Resume: load checkpoint if present
    resume_from = 0
    ckpt_path = out_json + '.ckpt'
    if os.path.isfile(ckpt_path) and not args.force:
        try:
            with open(ckpt_path) as f:
                ckpt = json.load(f)
            if (ckpt.get('model_type') == model_type
                    and ckpt.get('num_steps') == num_steps
                    and ckpt.get('block_indices') == block_indices):
                resume_from = ckpt.get('n_samples_done', 0)
                raw = ckpt.get('sensitivity_raw', {})
                for cost in COST_METRICS:
                    for b in block_indices:
                        for t in range(num_steps):
                            for r in RANKS_TEST:
                                sensitivity[cost][b][t][r] = raw.get(cost, {}).get(str(b), {}).get(str(t), {}).get(str(r), [])
                print(f"[resume] loaded {ckpt_path}: {resume_from}/{n_cal} samples restored")
            else:
                print(f"[resume] ckpt schema mismatch, starting from scratch")
        except Exception as e:
            print(f"[resume] ckpt load failed: {e}, starting from scratch")

    total_iters = n_cal * num_steps * len(block_indices) * len(RANKS_TEST)
    pbar = tqdm(total=total_iters, desc=model_type, unit="fwd",
                bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]')

    for si, prompt in enumerate(prompts):
        if si < resume_from:
            # sample already completed in the checkpoint -> skip
            pbar.update(num_steps * len(block_indices) * len(RANKS_TEST))
            continue
        for m in all_targets:
            m.use_full_weight = True

        # Teacher forward — keep everything on GPU as memory allows
        step_data = {}
        step_counter = [0]

        def capture_pre(module, args, kwargs):
            t = step_counter[0]
            # store args/kwargs on CPU (avoids OOM); moved back to GPU for cost evaluation
            step_data[t] = {
                'args_cpu': tuple(a.detach().cpu() if torch.is_tensor(a) else a for a in args),
                'kwargs_cpu': {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in kwargs.items()},
            }
            latent = extract_latent(args, kwargs)
            if latent is not None:
                latent_gpu = latent.detach().float()  # GPU fp32 — for cost evaluation
                step_data[t]['latent_nd_gpu'] = latent_gpu
                step_data[t]['latent_flat_gpu'] = latent_gpu.flatten()

        def capture_post(module, args, kwargs, output):
            t = step_counter[0]
            if t in step_data:
                x = extract_noise_pred(output)
                if torch.is_tensor(x):
                    if x.shape[0] > 1 and x.shape[0] % 2 == 0:
                        x = x.chunk(2)[1]
                    x = x.detach().float()  # GPU fp32
                    lat_nd = step_data[t].get('latent_nd_gpu')
                    if lat_nd is not None and x.dim() >= 2 and lat_nd.dim() >= 2 and x.shape[1] == lat_nd.shape[1] * 2:
                        x, _ = torch.split(x, lat_nd.shape[1], dim=1)
                    step_data[t]['output_nd_gpu'] = x
                    step_data[t]['output_flat_gpu'] = x.flatten()
                if sigmas is not None and t < len(sigmas):
                    step_data[t]['sigma'] = float(sigmas[t])
                else:
                    step_data[t]['sigma'] = 1.0 - t / num_steps
            step_counter[0] += 1

        h1 = core.register_forward_pre_hook(capture_pre, with_kwargs=True)
        h2 = core.register_forward_hook(capture_post, with_kwargs=True)
        kw = get_gen_kwargs(model_type, prompt, device, si, num_steps=num_steps)
        with torch.no_grad():
            _ = pipe(**kw)
        h1.remove()
        h2.remove()

        captured = sum(1 for t in range(num_steps) if t in step_data and 'output_flat_gpu' in step_data[t])
        if captured < num_steps:
            pbar.update(num_steps * len(block_indices) * len(RANKS_TEST))
            continue

        for t in range(num_steps):
            sd = step_data.get(t)
            if sd is None or 'output_flat_gpu' not in sd:
                pbar.update(len(block_indices) * len(RANKS_TEST))
                continue

            teacher_out_flat = sd['output_flat_gpu']       # GPU fp32
            teacher_out_nd = sd['output_nd_gpu']             # GPU fp32 (ND shape)
            teacher_latent = sd.get('latent_flat_gpu')       # GPU fp32
            lat_nd = sd.get('latent_nd_gpu')                 # GPU fp32 (ND shape)
            sigma_t = sd.get('sigma', 1.0)

            if torch.norm(teacher_out_flat).item() < 1e-10:
                pbar.update(len(block_indices) * len(RANKS_TEST))
                continue

            # move args/kwargs to GPU once per step, reused across the block/rank loop
            args_gpu = tuple(a.to(device) if torch.is_tensor(a) else a for a in sd['args_cpu'])
            kwargs_gpu = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in sd['kwargs_cpu'].items()}

            # teacher EDM tangent (computed once)
            d_teacher_flat = None
            if lat_nd is not None and sigma_t > 1e-8:
                try:
                    d_teacher_nd = to_edm_tangent(teacher_out_nd, lat_nd, sigma_t, pred_type)
                    d_teacher_flat = d_teacher_nd.flatten()
                except Exception:
                    d_teacher_flat = None

            # t+1 info (for gits_l2_edm)
            sigma_next_t = None
            if teacher_latent is not None and t + 1 < num_steps:
                sigma_next_t = step_data.get(t + 1, {}).get('sigma')
                if sigma_next_t is None:
                    sigma_next_t = 1.0 - (t + 1) / num_steps
            dsigma = (sigma_next_t - sigma_t) if sigma_next_t is not None else None

            # accumulate cost tensors on GPU (single .cpu() transfer at end of step)
            # shape: (num_blocks, num_ranks) per cost
            num_b = len(block_indices)
            num_r = len(RANKS_TEST)
            cost_tensors = {c: torch.full((num_b, num_r), float('nan'), device=device)
                            for c in COST_METRICS}

            for bi, b_idx in enumerate(block_indices):
                for ri, rank in enumerate(RANKS_TEST):
                    set_block_lr(all_targets, block_groups[b_idx], rank)

                    with torch.no_grad():
                        core_out = core(*args_gpu, **kwargs_gpu)
                    lr_out = extract_noise_pred(core_out)
                    if lr_out.shape[0] > 1 and lr_out.shape[0] % 2 == 0:
                        lr_out = lr_out.chunk(2)[1]
                    lr_out = lr_out.detach().float()
                    if lat_nd is not None and lr_out.dim() >= 2 and lat_nd.dim() >= 2 and lr_out.shape[1] == lat_nd.shape[1] * 2:
                        lr_out, _ = torch.split(lr_out, lat_nd.shape[1], dim=1)
                    lr_out_nd = lr_out

                    # EDM tangent
                    d_lr_flat = None
                    if lat_nd is not None and sigma_t > 1e-8:
                        try:
                            d_lr_nd = to_edm_tangent(lr_out_nd, lat_nd, sigma_t, pred_type)
                            d_lr_flat = d_lr_nd.flatten()
                            if d_teacher_flat is not None:
                                # edm_l2
                                cost_tensors['edm_l2'][bi, ri] = torch.norm(d_lr_flat - d_teacher_flat)
                        except Exception:
                            pass

                    # gits_l2_edm (needs t+1)
                    if teacher_latent is not None and t + 1 < num_steps and dsigma is not None:
                        if d_lr_flat is not None and d_teacher_flat is not None:
                            x_next_lr_edm = teacher_latent + dsigma * d_lr_flat
                            x_next_teacher_edm = teacher_latent + dsigma * d_teacher_flat
                            cost_tensors['gits_l2_edm'][bi, ri] = torch.norm(x_next_lr_edm - x_next_teacher_edm)

                    for m in all_targets:
                        m.use_full_weight = True

                    pbar.update(1)

            # end of step: transfer to CPU once (single sync)
            for c in COST_METRICS:
                vals = cost_tensors[c].detach().cpu().numpy()
                for bi, b_idx in enumerate(block_indices):
                    for ri, rank in enumerate(RANKS_TEST):
                        v = float(vals[bi, ri])
                        if not np.isnan(v):
                            sensitivity[c][b_idx][t][rank].append(v)

            del cost_tensors

        del step_data
        torch.cuda.empty_cache()

        # Intermediate save: checkpoint after each sample so a crash preserves data.
        # On restart, main() reads the checkpoint and processes only remaining samples.
        try:
            ckpt = {
                'model_type': model_type,
                'num_steps': num_steps,
                'block_indices': block_indices,
                'ranks_tested': RANKS_TEST,
                'cost_metrics': COST_METRICS,
                'n_samples_done': si + 1,
                'n_samples_target': n_cal,
                'prediction_type': pred_type,
                'sensitivity_raw': {  # store raw value lists as-is
                    cost: {str(b): {str(t): {str(r): sensitivity[cost][b][t][r]
                                             for r in RANKS_TEST}
                                    for t in range(num_steps)}
                           for b in block_indices}
                    for cost in COST_METRICS
                },
            }
            ckpt_path = out_json + '.ckpt'
            tmp_path = ckpt_path + '.tmp'
            with open(tmp_path, 'w') as f:
                json.dump(ckpt, f)
            os.replace(tmp_path, ckpt_path)  # atomic replace
            print(f"  [ckpt] saved after sample {si+1}/{n_cal} -> {ckpt_path}")
        except Exception as e:
            print(f"  [ckpt] save failed: {e}")

    pbar.close()

    # Save: mean + std + individual values
    block_types = {}
    for b_idx in block_indices:
        types = defaultdict(int)
        for m in block_groups[b_idx]:
            types[get_layer_type(getattr(m, '_sara_name', ''))] += 1
        block_types[str(b_idx)] = dict(types)

    result = {
        'model_type': model_type,
        'num_steps': num_steps,
        'block_indices': block_indices,
        'ranks_tested': RANKS_TEST,
        'cost_metrics': COST_METRICS,
        'n_samples': n_cal,
        'prediction_type': pred_type,
        'block_types': block_types,
        'ungrouped_layers': len(ungrouped),
        'sensitivity': {},  # [cost][block][step][rank] = {mean, std, values}
    }

    for cost in COST_METRICS:
        result['sensitivity'][cost] = {}
        for b_idx in block_indices:
            result['sensitivity'][cost][str(b_idx)] = {}
            for t in range(num_steps):
                result['sensitivity'][cost][str(b_idx)][str(t)] = {}
                for rank in RANKS_TEST:
                    vals = sensitivity[cost][b_idx][t][rank]
                    if vals:
                        result['sensitivity'][cost][str(b_idx)][str(t)][str(rank)] = {
                            'mean': round(float(np.mean(vals)), 6),
                            'std': round(float(np.std(vals)), 6),
                            'n': len(vals),
                            'values': [round(v, 6) for v in vals],
                        }
                    else:
                        result['sensitivity'][cost][str(b_idx)][str(t)][str(rank)] = {
                            'mean': 0, 'std': 0, 'n': 0, 'values': [],
                        }

    with open(out_json, 'w') as f:
        json.dump(result, f, indent=2)
    print("\nSaved: %s" % out_json)

    # ckpt cleanup — remove after final save succeeds
    try:
        if os.path.isfile(ckpt_path):
            os.remove(ckpt_path)
            print(f"[ckpt] cleaned up {ckpt_path}")
    except Exception as e:
        print(f"[ckpt] cleanup skip: {e}")

    # Summary
    print("\n=== Deviation Summary (std/mean) ===")
    for cost in COST_METRICS:
        ratios = []
        for b_idx in block_indices:
            for t in range(num_steps):
                for rank in RANKS_TEST:
                    d = result['sensitivity'][cost][str(b_idx)][str(t)][str(rank)]
                    if d['mean'] > 1e-10 and d['n'] > 1:
                        ratios.append(d['std'] / d['mean'])
        if ratios:
            print("  %s: median(std/mean)=%.3f, p90=%.3f, max=%.3f" % (
                cost, np.median(ratios), np.percentile(ratios, 90), max(ratios)))
        else:
            print("  %s: no valid data" % cost)

    del pipe, core
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
