"""Generate samples with SARA-DP schedules and measure their latency.

For one model, runs the full-rank baseline and every requested MACs target of the
schedule file (results/schedules/<model>/ if you solved your own, otherwise the
shipped schedules/<model>/), saves a few samples and a latency.json per schedule,
and draws a schedule/sample comparison grid per target.

Usage:
  CUDA_VISIBLE_DEVICES="0" python sample_dp.py --model_type stable-audio
"""
import os, sys
REPO_ROOT = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, REPO_ROOT)
DATA_DIR = os.environ.get("SARA_DATA", os.path.join(REPO_ROOT, "data"))
CACHE_DIR = os.environ.get("SARA_CACHE", os.path.join(REPO_ROOT, "cache"))
RESULTS_DIR = os.environ.get("SARA_RESULTS", os.path.join(REPO_ROOT, "results"))

import json, argparse
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.colors import ListedColormap, BoundaryNorm

from sara.backbones import (
    FULL_RANK, IMAGE_MODELS, LABELS, MODEL_CONFIGS,
    get_viz_prompts_with_gt, get_gen_kwargs,
    setup_pipeline, save_sample,
)
from sara.schedule_utils import (
    group_targets_by_block, apply_rank_map_step, apply_rank_map_block,
    parse_rank_map,
)

SAVE_DIR = os.path.join(RESULTS_DIR, "schedules")

COST_METRICS = ['edm_l2', 'gits_l2_edm']
# Latency-measurement defaults, validated for convergence (max median error 0.35%).
# Do not change: increasing them only costs time.
N_VIZ = 3          # samples to save; the same runs double as latency measurements
N_WARMUP_LAT = 1   # warmup runs before measurement (not saved)


def generate_samples(pipe, core, all_targets, block_groups, model_type, device,
                    schedule_type, schedule, prompts, out_dir):
    """schedule_type: 'full' | 'step' | 'block'
    Behavior:
      1) prompts[0..N_VIZ-1] are saved as samples (and measured)
      2) N_WARMUP_LAT warmup runs (discarded) precede the measured runs -> latency.json
      3) warmup reuses the prompts cyclically (same prompts as the saved samples)
    """
    ext = '.png' if model_type in IMAGE_MODELS else '.wav'
    os.makedirs(out_dir, exist_ok=True)

    existing_samples = len([f for f in os.listdir(out_dir) if f.endswith(ext)]) if os.path.isdir(out_dir) else 0
    lat_json = os.path.join(out_dir, "latency.json")
    has_lat = os.path.isfile(lat_json)
    if existing_samples >= len(prompts) and has_lat:
        return

    def make_hooks():
        cuda_events = []
        step_idx = [0]
        def start_hook(module, args, kwargs):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            cuda_events.append((s, e))
            s.record()
        def rank_hook(module, args, kwargs):
            t = step_idx[0]
            if schedule_type == 'full':
                for m in all_targets:
                    m.use_full_weight = True
            elif schedule_type == 'step':
                r = schedule[min(t, len(schedule)-1)]
                apply_rank_map_step(r, all_targets)
            elif schedule_type == 'block':
                apply_rank_map_block(schedule.get(t, {}), block_groups, all_targets)
            step_idx[0] += 1
        def end_hook(module, args, kwargs, output):
            if cuda_events:
                cuda_events[-1][1].record()
        return start_hook, rank_hook, end_hook, cuda_events

    def run_once(pi, prompt, save=False):
        start_hook, rank_hook, end_hook, cuda_events = make_hooks()
        # Timing boundary: inclusive — rank selection and application are inside the window.
        # The start-event pre-hook is prepended so it fires before the rank-apply
        # pre-hook, and the end-event forward hook is appended last, so all other
        # pre/post hooks fall inside the timed window.
        h_start = core.register_forward_pre_hook(start_hook, with_kwargs=True, prepend=True)
        h_rank = core.register_forward_pre_hook(rank_hook, with_kwargs=True)
        h_end = core.register_forward_hook(end_hook, with_kwargs=True)
        kw = get_gen_kwargs(model_type, prompt, device, pi)
        with torch.no_grad():
            output = pipe(**kw)
        torch.cuda.synchronize()
        step_ms = [s.elapsed_time(e) for s, e in cuda_events]
        h_start.remove()
        h_rank.remove()
        h_end.remove()
        for m in all_targets:
            m.use_full_weight = True
        if save:
            out_path = os.path.join(out_dir, "sample_%d%s" % (pi, ext))
            if not os.path.isfile(out_path):
                save_sample(output, model_type, out_path)
        return step_ms

    # 1) Warmup (not saved, timings discarded)
    for wi in range(N_WARMUP_LAT):
        prompt = prompts[wi % len(prompts)]
        run_once(wi, prompt, save=False)

    # 2) Save samples + measure
    step_times_all = []
    core_ms_all = []
    for pi, prompt in enumerate(prompts):
        step_ms = run_once(pi, prompt, save=True)
        step_times_all.append(step_ms)
        core_ms_all.append(sum(step_ms))

    if step_times_all:
        core_ms_median = float(np.median(core_ms_all))
        lat_data = {
            'n_warmup': N_WARMUP_LAT,
            'n_measure': len(core_ms_all),
            'core_ms_per_run': [round(v, 2) for v in core_ms_all],
            'core_ms_median': round(core_ms_median, 2),
            'step_ms_all': [[round(v, 4) for v in st] for st in step_times_all],
        }
        with open(lat_json, 'w') as f:
            json.dump(lat_data, f, indent=2)


def _first_existing(model_dir, names):
    for n in names:
        p = os.path.join(model_dir, n)
        if os.path.isfile(p):
            return p
    return None


def load_schedules(model_dir):
    """Load the step-DP and block-DP schedule JSONs (suffix-tolerant)."""
    step_path = _first_existing(model_dir, ["step_only_schedules_svd.json",
                                            "step_only_schedules.json"])
    block_path = _first_existing(model_dir, ["schedules_svd.json",
                                             "schedules.json"])
    step_data = None
    block_data = None
    if step_path:
        with open(step_path) as f: step_data = json.load(f)
    if block_path:
        with open(block_path) as f: block_data = json.load(f)
    return step_data, block_data


def get_meta(schedule_key, model_dir, full_core_ms, step_data, block_data, variant):
    """variant: 'step' | 'block'. Returns measured latency + schedule metadata."""
    if variant == 'step' and step_data and schedule_key in step_data['schedules']:
        sd = step_data['schedules'][schedule_key]
        lat_json = os.path.join(model_dir, "samples", f"step_{schedule_key}", "latency.json")
        measured = None
        if os.path.isfile(lat_json) and full_core_ms:
            with open(lat_json) as f:
                measured = full_core_ms / json.load(f)['core_ms_median']
        return {
            'flops_target': sd['target_speedup'],
            'flops_achieved': sd['achieved_flops_speedup'],
            'lat_est': sd.get('latency_estimated_speedup', float('nan')),
            'lat_measured': measured,
            'n_lr': sd['stats']['n_lr_steps'],
            'total': sd['stats']['total_steps'],
            'unit': 'steps',
        }
    if variant == 'block' and block_data and schedule_key in block_data['schedules']:
        sd = block_data['schedules'][schedule_key]
        lat_json = os.path.join(model_dir, "samples", f"block_{schedule_key}", "latency.json")
        measured = None
        if os.path.isfile(lat_json) and full_core_ms:
            with open(lat_json) as f:
                measured = full_core_ms / json.load(f)['core_ms_median']
        return {
            'flops_target': sd['target_speedup'],
            'flops_achieved': sd['achieved_flops_speedup'],
            'lat_est': sd['latency_estimated']['estimated_speedup_upper_bound'],
            'lat_measured': measured,
            'n_lr': sd['stats']['n_lr'],
            'total': sd['stats']['total_cells'],
            'unit': 'cells',
        }
    return None


def plot_comparison(model_type, sp, prompts, gt_paths, model_dir, step_data, block_data):
    """One speedup target: GT + FULL + (costs x {step-only, step+block}) comparison."""
    is_img = model_type in IMAGE_MODELS
    ext = '.png' if is_img else '.wav'
    sp_tag = f"sp{int(round(sp*100))}"

    # FULL measured latency
    full_lat_json = os.path.join(model_dir, "samples", "full", "latency.json")
    full_core_ms = None
    if os.path.isfile(full_lat_json):
        with open(full_lat_json) as f:
            full_core_ms = json.load(f)['core_ms_median']

    # Row definition: (label, type, sample_dir_name, meta)
    rows = [
        ('Ground Truth', 'GT', None, None),
        (f'FULL\ncore={full_core_ms:.0f}ms' if full_core_ms else 'FULL', 'full', 'full', None),
    ]
    for cost in COST_METRICS:
        key = f"{cost}_{sp_tag}"
        meta_step = get_meta(key, model_dir, full_core_ms, step_data, block_data, 'step')
        if meta_step:
            rows.append((f'{cost}\n(step-only)', 'sample', f"step_{key}", meta_step))
        meta_block = get_meta(key, model_dir, full_core_ms, step_data, block_data, 'block')
        if meta_block:
            rows.append((f'{cost}\n(step+block)', 'sample', f"block_{key}", meta_block))

    # Schedule heatmap config
    num_steps = step_data['num_steps'] if step_data else block_data['num_steps']
    common_ranks = step_data['candidate_ranks'] if step_data else block_data['candidate_ranks']
    block_indices = block_data['block_indices'] if block_data else [0]
    candidate_ranks = block_data['candidate_ranks'] if block_data else common_ranks

    # Collect the ranks actually used by the schedules to set the colormap range
    # (reflects the minimum-rank constraint).
    used_ranks = set()
    if block_data:
        for sch in block_data.get('schedules', {}).values():
            for v in sch.get('rank_map', {}).values():
                used_ranks.add(v)
    if step_data:
        for sch in step_data.get('schedules', {}).values():
            for v in sch.get('schedule', []):
                used_ranks.add(v)
    used_ranks.discard(FULL_RANK)
    if used_ranks:
        used_min = min(r for r in used_ranks if r < FULL_RANK)
        used_max = max(r for r in used_ranks if r < FULL_RANK)
    else:
        used_min = min(candidate_ranks)
        used_max = max(candidate_ranks)

    all_ranks = sorted(set(candidate_ranks + common_ranks + [FULL_RANK]))
    cmap_colors = []
    for r in all_ranks:
        if r == FULL_RANK:
            cmap_colors.append('#ffffff')
        elif r < used_min:
            cmap_colors.append('#555555')  # unused (gray)
        else:
            t01 = (r - used_min) / max(1, used_max - used_min)
            cmap_colors.append(plt.cm.RdYlGn(t01))
    cmap = ListedColormap(cmap_colors)
    bounds = [0] + [(all_ranks[i]+all_ranks[i+1])/2 for i in range(len(all_ranks)-1)] + [FULL_RANK+1]
    norm = BoundaryNorm(bounds, cmap.N)

    nrows = len(rows)
    ncols = N_VIZ + 1
    fig = plt.figure(figsize=(3 * ncols, 1.8 * nrows + 0.5))
    gs = GridSpec(nrows, ncols, figure=fig, hspace=0.25, wspace=0.08)

    for i, (label, typ, samp_name, meta) in enumerate(rows):
        # Left: schedule heatmap (1 row for step-only, len(blocks) rows for step+block)
        ax_sch = fig.add_subplot(gs[i, 0])
        if typ == 'sample' and meta is not None:
            if 'step-only' in label:
                sd = step_data['schedules'][f"{label.split(chr(10))[0]}_{sp_tag}"]
                sched = sd['schedule']
                mat = np.full((1, num_steps), FULL_RANK, dtype=float)
                for t in range(num_steps):
                    mat[0, t] = sched[t] if t < len(sched) else FULL_RANK
                ax_sch.imshow(mat, aspect='auto', cmap=cmap, norm=norm, origin='lower', interpolation='nearest')
            else:  # step+block
                sd = block_data['schedules'][f"{label.split(chr(10))[0]}_{sp_tag}"]
                rm = parse_rank_map(sd['rank_map'], num_steps, block_indices)
                mat = np.full((len(block_indices), num_steps), FULL_RANK, dtype=float)
                for t in range(num_steps):
                    for bi, b in enumerate(block_indices):
                        mat[bi, t] = rm[t][b]
                ax_sch.imshow(mat, aspect='auto', cmap=cmap, norm=norm, origin='lower', interpolation='nearest')
        ax_sch.set_xticks([])
        ax_sch.set_yticks([])

        # ylabel: measured / estimated speedups
        if meta:
            meas = f"{meta['lat_measured']:.3f}x" if meta['lat_measured'] else "N/A"
            ylabel = (f"{label}\n"
                      f"FLOPs tgt={meta['flops_target']:.2f}x ach={meta['flops_achieved']:.2f}x\n"
                      f"Lat est~{meta['lat_est']:.2f}x meas={meas}\n"
                      f"{meta['n_lr']}/{meta['total']} LR {meta['unit']}")
        else:
            ylabel = label
        ax_sch.set_ylabel(ylabel, fontsize=6, rotation=0, ha='right', va='center')

        # Right: samples
        for j in range(N_VIZ):
            ax = fig.add_subplot(gs[i, j + 1])
            if typ == 'GT':
                p = gt_paths[j] if j < len(gt_paths) else None
            elif typ == 'full':
                p = os.path.join(model_dir, "samples", "full", f"sample_{j}{ext}")
            else:
                p = os.path.join(model_dir, "samples", samp_name, f"sample_{j}{ext}")

            if p and os.path.isfile(p):
                if is_img:
                    from PIL import Image as PILImage
                    ax.imshow(PILImage.open(p))
                else:
                    try:
                        import soundfile as sf, librosa
                        audio, sr = sf.read(p)
                        if audio.ndim > 1: audio = audio[:, 0]
                        mel = librosa.power_to_db(
                            librosa.feature.melspectrogram(y=audio[:sr*5], sr=sr, n_mels=80), ref=np.max)
                        ax.imshow(mel, aspect='auto', origin='lower', cmap='magma')
                    except Exception:
                        pass
            ax.axis('off')
            if i == 0:
                ax.set_title(prompts[j][:30] + ('...' if len(prompts[j]) > 30 else ''), fontsize=7)

    # Rank colorbar: make explicit which color maps to which rank
    fig.subplots_adjust(bottom=0.08)
    cbar_ax = fig.add_axes([0.15, 0.03, 0.7, 0.015])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, cax=cbar_ax, orientation='horizontal',
                        ticks=all_ranks,
                        boundaries=bounds)
    cbar.ax.set_xticklabels(['FULL' if r == FULL_RANK else f'r{r}' for r in all_ranks],
                             fontsize=7)
    cbar.set_label('Rank (FULL=white, low=red, high=green, unused=gray)', fontsize=8)

    fig.suptitle(f"{LABELS.get(model_type, model_type)} — {sp_tag} (FLOPs target {sp}x) step-only vs step+block",
                 fontsize=11, fontweight='bold')
    plt.tight_layout(rect=[0, 0.06, 1, 0.97])
    plt.savefig(os.path.join(model_dir, f"comparison_{sp_tag}.png"), dpi=130, bbox_inches='tight')
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_type", type=str, required=True)
    parser.add_argument("--targets", type=float, nargs='+', default=None,
                        help="MACs reduction targets; default: every target in the schedule file")
    parser.add_argument("--viz_only", action="store_true")
    parser.add_argument("--in_tag", type=str, default="", help="schedule folder suffix (for minimum-rank sweeps)")
    args = parser.parse_args()

    model_type = args.model_type
    device = "cuda"
    suffix = ("_" + args.in_tag) if args.in_tag else ""
    # Schedule input: freshly solved results first, then the schedules shipped
    # with the repo. Outputs always go under RESULTS_DIR.
    model_dir = os.path.join(SAVE_DIR, model_type + suffix)
    step_data, block_data = load_schedules(model_dir)
    if step_data is None and block_data is None:
        shipped = os.path.join(REPO_ROOT, "schedules",
                               model_type + suffix)
        step_data, block_data = load_schedules(shipped)
    if step_data is None and block_data is None:
        raise FileNotFoundError(
            "No schedules found (looked in %s and the shipped schedules/). "
            "Run solve_schedule.py first."
            % model_dir)
    os.makedirs(model_dir, exist_ok=True)

    if args.targets is None:
        keys = list((block_data or step_data)['schedules'])
        args.targets = sorted({int(k.rsplit('_sp', 1)[1]) / 100 for k in keys})

    num_steps = step_data['num_steps'] if step_data else block_data['num_steps']
    block_indices = block_data['block_indices'] if block_data else []

    viz_data = get_viz_prompts_with_gt(model_type)
    prompts = [p for p, _ in viz_data[:N_VIZ]]
    gt_paths = [g for _, g in viz_data[:N_VIZ]]

    print("=" * 70)
    print(f"  Generate: {LABELS.get(model_type, model_type)}")
    print(f"  steps={num_steps}, blocks={len(block_indices)}, prompts={len(prompts)}")
    print(f"  step_data={step_data is not None}, block_data={block_data is not None}")
    print("=" * 70)

    if not args.viz_only:
        pipe, core, all_targets, _ = setup_pipeline(model_type, device)
        block_groups = group_targets_by_block(all_targets, core)

        # FULL baseline
        print(f"\n  [full]...")
        generate_samples(pipe, core, all_targets, block_groups, model_type, device,
                        'full', None, prompts, os.path.join(model_dir, "samples", "full"))

        for tgt in args.targets:
            sp_tag = f"sp{int(round(tgt*100))}"
            print(f"\n  [target {tgt}x]")
            for cost in COST_METRICS:
                key = f"{cost}_{sp_tag}"

                # step-only
                if step_data and key in step_data['schedules']:
                    sched = step_data['schedules'][key]['schedule']
                    print(f"    step-only {cost}...", end=' ', flush=True)
                    generate_samples(pipe, core, all_targets, block_groups, model_type, device,
                                    'step', sched, prompts,
                                    os.path.join(model_dir, "samples", f"step_{key}"))
                    print("done")

                # step+block
                if block_data and key in block_data['schedules']:
                    rm_dict = block_data['schedules'][key]['rank_map']
                    rm = parse_rank_map(rm_dict, num_steps, block_indices)
                    print(f"    block {cost}...", end=' ', flush=True)
                    generate_samples(pipe, core, all_targets, block_groups, model_type, device,
                                    'block', rm, prompts,
                                    os.path.join(model_dir, "samples", f"block_{key}"))
                    print("done")

        del pipe, core
        torch.cuda.empty_cache()

    # Visualization
    print(f"\n  Plotting comparisons...")
    for tgt in args.targets:
        plot_comparison(model_type, tgt, prompts, gt_paths, model_dir, step_data, block_data)
        sp_tag = f"sp{int(round(tgt*100))}"
        print(f"    comparison_{sp_tag}.png")


if __name__ == "__main__":
    main()
