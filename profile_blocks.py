"""Per-block MACs and latency-saving profiling.

Measures (1) per-step CUDA-event latency with all layers at rank r (step-level),
(2) optional per-block latency with only block b at rank r (block-level), and
(3) analytic MACs (full: MxN, low-rank: r*(M+N)) for every (block, rank).
Outputs: RESULTS_DIR/block_profile/{model}/timing_{gpu}{tag}.json and
block_latency_{gpu}{tag}.json, read by solve_schedule.py.
"""
import os, sys
REPO_ROOT = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, REPO_ROOT)
DATA_DIR = os.environ.get("SARA_DATA", os.path.join(REPO_ROOT, "data"))
CACHE_DIR = os.environ.get("SARA_CACHE", os.path.join(REPO_ROOT, "cache"))
RESULTS_DIR = os.environ.get("SARA_RESULTS", os.path.join(REPO_ROOT, "results"))

import json, argparse, re
import torch
import numpy as np
from collections import defaultdict

from sara.backbones import (
    FULL_RANK, ACCEL_MODELS, RESULTS_DIR,
    IMAGE_MODELS, LABELS, MODEL_CONFIGS,
    TIMING_WARMUP, TIMING_REPEATS,
    setup_pipeline, get_gen_kwargs,
)
from sara.dynamic_linear import DynamicHybridLinear

SAVE_DIR = os.path.join(RESULTS_DIR, "block_profile")

RANK_CANDIDATES = [4, 8, 16, 32, 64, 96, 128, 160, 192, 224, 256]


def get_gpu_name():
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return "unknown"


def group_targets_by_block(all_targets, core):
    name_map = {}
    for name, mod in core.named_modules():
        if isinstance(mod, DynamicHybridLinear):
            name_map[id(mod)] = name
            mod._sara_name = name

    groups = defaultdict(list)
    # 7-block flat mapping (SDXL UNet): down=[0..2], mid=3, up=[4..6].
    # DiT models: transformer_blocks.N keeps index N.
    pat = re.compile(
        r'(down_blocks|up_blocks|mid_block|transformer_blocks|'
        r'joint_transformer_blocks|single_transformer_blocks)\.?(\d+)?'
    )
    for m in all_targets:
        name = name_map.get(id(m), '')
        match = pat.search(name)
        if match is None: continue
        btype, idx = match.group(1), match.group(2)
        if btype == 'down_blocks' and idx is not None:
            b_id = int(idx)
        elif btype == 'up_blocks' and idx is not None:
            b_id = int(idx) + 4
        elif btype == 'mid_block':
            b_id = 3
        elif btype == 'single_transformer_blocks' and idx is not None:
            b_id = int(idx) + 100      # avoid single-stream / dual-stream index collision
        elif idx is not None:
            b_id = int(idx)
        else:
            continue
        groups[b_id].append(m)

    return dict(sorted(groups.items()))


def set_all_rank(all_targets, rank):
    if rank >= FULL_RANK:
        for m in all_targets:
            m.use_full_weight = True
    else:
        for m in all_targets:
            rc = max(m.structural_min_rank, min(rank, m.max_rank_threshold))
            m._Vh_view = m.Vh_scaled[:rc, :]
            m._U_T_view = m.U_scaled_T[:rc, :]
            m.current_rank = rc
            m.use_full_weight = False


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


def measure_latency(pipe, core, all_targets, model_type, device,
                    setup_fn, warmup=TIMING_WARMUP, repeats=TIMING_REPEATS,
                    num_steps_override=None):
    """Measure per-step latency with CUDA events."""
    prompt = ("a photo of a cat sitting on a table" if model_type in IMAGE_MODELS
              else "birds chirping in the morning")

    all_step_times = []
    all_pipe_times = []

    for run_idx in range(warmup + repeats):
        cuda_events = []
        step_counter = [0]

        def make_pre():
            def f(module, args, kwargs):
                setup_fn(step_counter[0])
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                cuda_events.append((s, e))
                s.record()
                step_counter[0] += 1
            return f

        def make_post():
            def f(module, args, kwargs, output):
                if cuda_events:
                    cuda_events[-1][1].record()
            return f

        step_counter[0] = 0
        h_pre = core.register_forward_pre_hook(make_pre(), with_kwargs=True)
        h_post = core.register_forward_hook(make_post(), with_kwargs=True)

        pipe_s = torch.cuda.Event(enable_timing=True)
        pipe_e = torch.cuda.Event(enable_timing=True)

        kw = get_gen_kwargs(model_type, prompt, device, run_idx)
        if num_steps_override is not None:
            kw['num_inference_steps'] = num_steps_override
        pipe_s.record()
        with torch.no_grad():
            _ = pipe(**kw)
        pipe_e.record()
        torch.cuda.synchronize()
        h_pre.remove()
        h_post.remove()

        if run_idx >= warmup:
            step_times = [s.elapsed_time(e) for s, e in cuda_events]
            all_step_times.append(step_times)
            all_pipe_times.append(pipe_s.elapsed_time(pipe_e))

        for m in all_targets:
            m.use_full_weight = True

    min_len = min(len(st) for st in all_step_times)
    arr = np.array([st[:min_len] for st in all_step_times])  # (repeats, steps)
    step_median = np.median(arr, axis=0)
    core_med = float(np.median(arr.sum(axis=1)))
    pipe_med = float(np.median(all_pipe_times))
    # also return per-run values (for reproducibility / convergence analysis)
    per_run_core = arr.sum(axis=1).tolist()  # [run1_core, run2_core, ...]
    per_run_pipe = list(all_pipe_times)
    return core_med, pipe_med, step_median.tolist(), per_run_core, per_run_pipe, arr.tolist()


def compute_flops(all_targets, block_groups, block_indices, rank_candidates):
    """Analytic MACs. full: MxN, LR: r*(M+N). saving = full - lr."""

    # total model MACs
    total_full_flops = 0
    for m in all_targets:
        total_full_flops += m.out_features * m.in_features

    # per-rank total model MACs saving
    step_flops_saving = {}
    for rank in rank_candidates:
        saving = 0
        for m in all_targets:
            M, N = m.out_features, m.in_features
            rc = max(m.structural_min_rank, min(rank, m.max_rank_threshold))
            rc = min(rc, min(M, N))
            saving += (M * N - rc * (M + N))
        step_flops_saving[rank] = saving

    # per-block MACs
    block_full_flops = {}
    block_flops_saving = {}
    for b_idx in block_indices:
        full_f = 0
        saving_per_r = {}
        for m in block_groups[b_idx]:
            M, N = m.out_features, m.in_features
            full_f += M * N
        for rank in rank_candidates:
            saving = 0
            for m in block_groups[b_idx]:
                M, N = m.out_features, m.in_features
                rc = max(m.structural_min_rank, min(rank, m.max_rank_threshold))
                rc = min(rc, min(M, N))
                saving += (M * N - rc * (M + N))
            saving_per_r[rank] = saving
        block_full_flops[b_idx] = full_f
        block_flops_saving[b_idx] = saving_per_r

    return total_full_flops, step_flops_saving, block_full_flops, block_flops_saving


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_type", type=str, required=True)
    parser.add_argument("--block", action="store_true", help="also measure block-level latency")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--num_steps", type=int, default=None, help="num_inference_steps override (for precise measurement)")
    parser.add_argument("--tag", type=str, default="", help="output filename suffix (e.g. precise)")
    args = parser.parse_args()

    model_type = args.model_type
    device = "cuda"
    gpu_name = get_gpu_name()
    gpu_tag = gpu_name.replace(" ", "_").replace("NVIDIA_", "").replace("GeForce_", "")

    model_dir = os.path.join(SAVE_DIR, model_type)
    os.makedirs(model_dir, exist_ok=True)

    suffix = ("_" + args.tag) if args.tag else ""
    out_timing = os.path.join(model_dir, "timing_%s%s.json" % (gpu_tag, suffix))
    out_block = os.path.join(model_dir, "block_latency_%s%s.json" % (gpu_tag, suffix))

    pipe, core, all_targets, _ = setup_pipeline(model_type, device)
    block_groups = group_targets_by_block(all_targets, core)
    block_indices = sorted(block_groups.keys())
    num_steps = args.num_steps if args.num_steps else MODEL_CONFIGS[model_type]['default_steps']

    print("=" * 60)
    print("  Block profile: %s on %s" % (LABELS.get(model_type, model_type), gpu_name))
    print("  %d layers, %d blocks, %d steps" % (len(all_targets), len(block_indices), num_steps))
    print("  ranks: %s" % RANK_CANDIDATES)
    print("  warmup=%d, repeats=%d" % (args.warmup, args.repeats))
    print("  block-level: %s" % args.block)
    print("=" * 60)

    # MACs computation
    total_full_flops, step_flops_saving, block_full_flops, block_flops_saving = \
        compute_flops(all_targets, block_groups, block_indices, RANK_CANDIDATES)

    # ======== Step-level timing ========
    print("\n[Step-level] FULL...")
    def setup_full(step_idx):
        set_all_rank(all_targets, FULL_RANK)
    full_core, full_pipe, full_steps, full_per_run, full_pipe_per_run, full_per_run_steps = measure_latency(
        pipe, core, all_targets, model_type, device, setup_full, args.warmup, args.repeats,
        num_steps_override=args.num_steps)
    print("  core=%.2fms, pipe=%.2fms" % (full_core, full_pipe))

    ranks_data = {}
    for rank in RANK_CANDIDATES:
        print("[Step-level] rank=%d..." % rank, end='', flush=True)
        def setup_rank(step_idx, _r=rank):
            set_all_rank(all_targets, _r)
        core_ms, pipe_ms, step_times, per_run_core, per_run_pipe, per_run_steps = measure_latency(
            pipe, core, all_targets, model_type, device, setup_rank, args.warmup, args.repeats,
            num_steps_override=args.num_steps)
        speedup = full_core / core_ms if core_ms > 0 else 1.0
        saving_per_step = [(full_steps[i] - step_times[i]) for i in range(len(full_steps))]
        per_run_saving = [full_core - x for x in per_run_core]
        ranks_data[str(rank)] = {
            'core_ms': round(core_ms, 2),
            'pipeline_ms': round(pipe_ms, 2),
            'core_speedup': round(speedup, 4),
            'step_times_ms': [round(v, 4) for v in step_times],
            'saving_per_step_ms': [round(v, 4) for v in saving_per_step],
            'total_saving_ms': round(full_core - core_ms, 2),
            'flops_saving_per_step': step_flops_saving[rank],
            # per-run values for reproducibility / convergence analysis
            'per_run_core_ms': [round(v, 4) for v in per_run_core],
            'per_run_pipe_ms': [round(v, 4) for v in per_run_pipe],
            'per_run_saving_ms': [round(v, 4) for v in per_run_saving],
        }
        print(" core=%.2fms (%.3fx), FLOPs saving=%d" % (core_ms, speedup, step_flops_saving[rank]))

    timing_result = {
        'model_type': model_type,
        'gpu': gpu_name,
        'num_steps': num_steps,
        'total_layers': len(all_targets),
        'warmup': args.warmup,
        'repeats': args.repeats,
        'rank_candidates': RANK_CANDIDATES,
        'total_full_flops_per_step': total_full_flops,
        'full': {
            'core_ms': round(full_core, 2),
            'pipeline_ms': round(full_pipe, 2),
            'core_pct': round(100 * full_core / full_pipe, 1) if full_pipe > 0 else 0,
            'step_times_ms': [round(v, 4) for v in full_steps],
            'per_run_core_ms': [round(v, 4) for v in full_per_run],
            'per_run_pipe_ms': [round(v, 4) for v in full_pipe_per_run],
        },
        'ranks': ranks_data,
    }

    with open(out_timing, 'w') as f:
        json.dump(timing_result, f, indent=2)
    print("\nSaved: %s" % out_timing)

    # ======== Block-level timing ========
    if args.block:
        print("\n[Block-level] starting...")
        print("  FULL baseline reused: core=%.2fms" % full_core)

        block_data = {}
        for b_idx in block_indices:
            block_data[str(b_idx)] = {}
            for rank in RANK_CANDIDATES:
                print("  block=%d, rank=%d..." % (b_idx, rank), end='', flush=True)
                def setup_blr(step_idx, _b=b_idx, _r=rank):
                    set_block_lr(all_targets, block_groups[_b], _r)
                core_ms, _, step_times, per_run_core, _, per_run_steps = measure_latency(
                    pipe, core, all_targets, model_type, device, setup_blr, args.warmup, args.repeats,
                    num_steps_override=args.num_steps)
                saving_per_step = [(full_steps[i] - step_times[i]) for i in range(len(full_steps))]
                total_saving = full_core - core_ms
                per_run_saving = [full_core - x for x in per_run_core]
                block_data[str(b_idx)][str(rank)] = {
                    'core_ms': round(core_ms, 2),
                    'total_saving_ms': round(total_saving, 2),
                    'saving_per_step_ms': [round(v, 4) for v in saving_per_step],
                    'step_times_ms': [round(v, 4) for v in step_times],
                    'flops_saving_per_step': block_flops_saving[b_idx].get(rank, 0),
                    # for reproducibility / convergence analysis
                    'per_run_core_ms': [round(v, 4) for v in per_run_core],
                    'per_run_saving_ms': [round(v, 4) for v in per_run_saving],
                }
                print(" saving=%.2fms, FLOPs=%d" % (total_saving, block_flops_saving[b_idx].get(rank, 0)))

        block_result = {
            'model_type': model_type,
            'gpu': gpu_name,
            'num_steps': num_steps,
            'block_indices': block_indices,
            'rank_candidates': RANK_CANDIDATES,
            'warmup': args.warmup,
            'repeats': args.repeats,
            'full_core_ms': round(full_core, 2),
            'full_step_ms': [round(v, 4) for v in full_steps],
            'total_full_flops_per_step': total_full_flops,
            'block_full_flops': {str(k): v for k, v in block_full_flops.items()},
            'block_flops_saving': {str(b): {str(r): v for r, v in rs.items()}
                                   for b, rs in block_flops_saving.items()},
            'block_latency': block_data,
        }

        with open(out_block, 'w') as f:
            json.dump(block_result, f, indent=2)
        print("\nSaved: %s" % out_block)

    # Summary
    print("\n=== Summary ===")
    print("GPU: %s" % gpu_name)
    print("FULL: core=%.2fms (%.1f%% of pipeline)" % (full_core, 100 * full_core / full_pipe))
    print("%-6s  %10s  %8s  %12s" % ("rank", "core_ms", "speedup", "FLOPs_save"))
    for rank in RANK_CANDIDATES:
        d = ranks_data[str(rank)]
        print("r%-5d  %10.2f  %8.4f  %12d" % (rank, d['core_ms'], d['core_speedup'], d['flops_saving_per_step']))

    del pipe, core
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
