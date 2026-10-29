import os, sys, json, argparse, re
import torch
import numpy as np
from collections import defaultdict
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from new_analysis.common import (
    FULL_RANK, IMAGE_MODELS, LABELS, MODEL_CONFIGS,
    get_eval_samples, get_gen_kwargs,
    setup_pipeline, save_sample,
)
from hooks.DynamicLinear import DynamicHybridLinear

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
SCHEDULE_DIR = os.path.join(_REPO, "schedules")
# SAVE_DIR depends on --cache_type: exp_b4_sample_{casvd|svd}
_RESULTS_DIR = os.path.join(os.environ.get("SARA_RESULTS", os.path.join(_REPO, "results")), "table1_quality_dp")

COST_METRICS = ['edm_l2', 'gits_l2_edm']


def group_targets_by_block(all_targets, core):
    name_map = {}
    for name, mod in core.named_modules():
        if isinstance(mod, DynamicHybridLinear):
            name_map[id(mod)] = name
            mod._sara_name = name

    groups = defaultdict(list)
    # 7-block flat mapping (SDXL UNet): down=[0..2], mid=3, up=[4..6].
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
            b_id = int(idx) + 100
        elif idx is not None:
            b_id = int(idx)
        else:
            continue
        groups[b_id].append(m)

    return dict(sorted(groups.items()))


def apply_rank_map_block(rank_map_step, block_groups, all_targets):
    for b_idx, mods in block_groups.items():
        r = rank_map_step.get(b_idx, FULL_RANK)
        for m in mods:
            if r >= FULL_RANK:
                m.use_full_weight = True
            else:
                rc = max(m.structural_min_rank, min(r, m.max_rank_threshold))
                m._Vh_view = m.Vh_scaled[:rc, :]
                m._U_T_view = m.U_scaled_T[:rc, :]
                m.current_rank = rc
                m.use_full_weight = False


def apply_rank_step_only(rank_step, all_targets):
    if rank_step >= FULL_RANK:
        for m in all_targets:
            m.use_full_weight = True
    else:
        for m in all_targets:
            rc = max(m.structural_min_rank, min(rank_step, m.max_rank_threshold))
            m._Vh_view = m.Vh_scaled[:rc, :]
            m._U_T_view = m.U_scaled_T[:rc, :]
            m.current_rank = rc
            m.use_full_weight = False


def parse_rank_map(rank_map_dict, num_steps, block_indices):
    """{"t,b": rank} → rank_map[t][b] = rank."""
    rm = {t: {} for t in range(num_steps)}
    for key, r in rank_map_dict.items():
        t, b = key.split(',')
        t = int(t); b = int(b)
        rm[t][b] = int(r)
    for t in range(num_steps):
        for b in block_indices:
            if b not in rm[t]:
                rm[t][b] = FULL_RANK
    return rm


def generate(pipe, core, all_targets, block_groups, model_type, device,
             schedule_type, rank_map, samples, out_dir, pi_offset=0):
    """schedule_type: 'full' | 'block' | 'step_only'.
       rank_map:
         'full'       → None
         'block'      → {t: {b: r}}  (2-axis, per-(step, block))
         'step_only'  → [r_t for t in num_steps]  (list, per-step single rank)
       pi_offset: seed offset when samples is a slice of a larger full set
         (sample-split across GPUs). Seed = 42 + (pi_offset + pi_local).
    """
    ext = '.png' if model_type in IMAGE_MODELS else '.wav'
    os.makedirs(out_dir, exist_ok=True)

    for pi_local, sample in enumerate(samples):
        pi = pi_offset + pi_local   # global index for seed consistency
        sid = sample['id']
        prompt = sample['caption']
        out_path = os.path.join(out_dir, f"{sid}{ext}")
        if os.path.isfile(out_path):
            continue

        step_idx = [0]

        def make_pre():
            def hook(module, args, kwargs):
                t = step_idx[0]
                if schedule_type == 'full':
                    for m in all_targets:
                        m.use_full_weight = True
                elif schedule_type == 'block':
                    apply_rank_map_block(rank_map.get(t, {}), block_groups, all_targets)
                elif schedule_type == 'step_only':
                    r_t = rank_map[t] if t < len(rank_map) else FULL_RANK
                    apply_rank_step_only(r_t, all_targets)
                step_idx[0] += 1
            return hook

        h_pre = core.register_forward_pre_hook(make_pre(), with_kwargs=True)
        kw = get_gen_kwargs(model_type, prompt, device, pi)
        with torch.no_grad():
            output = pipe(**kw)
        h_pre.remove()

        for m in all_targets:
            m.use_full_weight = True

        save_sample(output, model_type, out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_type", type=str, required=True)
    parser.add_argument("--targets", type=float, nargs='+', required=True,
                        help="FLOPs target list (e.g. 1.05 1.10 1.15)")
    parser.add_argument("--n_prompt", type=int, default=100, help="number of prompts")
    parser.add_argument("--cache_type", choices=["casvd", "svd"], default="casvd",
                        help="SVD type, appended to the output folder name")
    parser.add_argument("--skip_eval", action="store_true", help="generate samples only")
    parser.add_argument("--eval_only", action="store_true", help="evaluate existing samples only")
    parser.add_argument("--schedule_mode", choices=["block", "step_only"], default="block",
                        help="'block': step-and-block DP (default); 'step_only': step-axis DP")
    parser.add_argument("--sample_start", type=int, default=0,
                        help="4-GPU sample-split: slice samples[sample_start:sample_end] for generation only.")
    parser.add_argument("--sample_end", type=int, default=None,
                        help="(default = len(samples)). Eval always uses full set.")
    parser.add_argument("--costs", nargs='+', default=None,
                        help="Filter COST_METRICS to this subset (e.g. --costs gits_l2_edm).")
    parser.add_argument("--skip_full", action="store_true",
                        help="Skip the FULL baseline job (already generated).")
    parser.add_argument("--schedule_subdir", type=str, default=None,
                        help="Override schedule dir: SCHEDULE_DIR/{schedule_subdir}/ instead of /{model_type}/. "
                             "Use for minR sweep (e.g. 'sd3_minr64'). Existing behavior unchanged when omitted.")
    parser.add_argument("--out_subdir", type=str, default=None,
                        help="Override output dir tag: results/exp_b4_sample_{cache}/{model}/n{N}_{out_subdir}/. "
                             "Use to avoid clashing with main runs (e.g. 'minr64'). Default: no suffix.")
    args = parser.parse_args()

    model_type = args.model_type
    device = "cuda"
    sch_subdir = args.schedule_subdir if args.schedule_subdir else model_type
    sch_dir = os.path.join(SCHEDULE_DIR, sch_subdir)
    save_dir = os.path.join(_RESULTS_DIR, f"exp_b4_sample_{args.cache_type}")
    out_n_tag = f"n{args.n_prompt}" + (f"_{args.out_subdir}" if args.out_subdir else "")
    out_root = os.path.join(save_dir, model_type, out_n_tag)

    if args.schedule_mode == "step_only":
        sch_candidates = [
            os.path.join(sch_dir, f"step_only_schedules_{args.cache_type}.json"),
        ]
    else:
        sch_candidates = [
            os.path.join(sch_dir, f"schedules_{args.cache_type}.json"),
            os.path.join(sch_dir, "schedules.json"),  # legacy
        ]
    sch_path = next((p for p in sch_candidates if os.path.isfile(p)), None)
    if sch_path is None:
        raise FileNotFoundError(f"schedules not found (tried: {sch_candidates})")
    print(f"Loaded schedules from: {sch_path}")
    with open(sch_path) as f:
        sched_data = json.load(f)

    num_steps = sched_data['num_steps']
    block_indices = sched_data.get('block_indices', [])

    samples_full = get_eval_samples(model_type, args.n_prompt)
    if args.eval_only:
        samples = samples_full
    else:
        s_end = args.sample_end if args.sample_end is not None else len(samples_full)
        samples = samples_full[args.sample_start:s_end]
    print(f"\nLoaded {len(samples)}/{len(samples_full)} eval samples "
          f"(gen slice [{args.sample_start}:{args.sample_end}]) for {model_type}")
    print(f"Output dir: {out_root}")

    out_prefix = "step_" if args.schedule_mode == "step_only" else "block_"
    job_type = "step_only" if args.schedule_mode == "step_only" else "block"

    costs_used = args.costs if args.costs else COST_METRICS

    if args.skip_full:
        jobs = []
    else:
        jobs = [('full', 'full', None, os.path.join(out_root, "full"))]
    for tgt in args.targets:
        sp_tag = f"sp{int(round(tgt*100))}"
        for cost in costs_used:
            key = f"{cost}_{sp_tag}"
            if key not in sched_data['schedules']:
                continue
            entry = sched_data['schedules'][key]
            if args.schedule_mode == "step_only":
                rm = entry['schedule']  # already list
            else:
                rm_dict = entry['rank_map']
                rm = parse_rank_map(rm_dict, num_steps, block_indices)
            jobs.append((job_type, key, rm,
                         os.path.join(out_root, f"{out_prefix}{key}")))

    seen_schedules = {}
    unique_jobs = []
    for jtype, key, rm, out_dir in jobs:
        if jtype == 'full':
            unique_jobs.append((jtype, key, rm, out_dir))
            continue
        if jtype == 'step_only':
            h = hash(tuple(rm))
        else:
            h = hash(tuple(sorted([(k, v) for k, v in rm_to_tuple(rm)])))
        if h in seen_schedules:
            print(f"  skip {key}: same schedule as {seen_schedules[h]}")
            continue
        seen_schedules[h] = key
        unique_jobs.append((jtype, key, rm, out_dir))

    print(f"\nTotal jobs: {len(unique_jobs)} (FULL + {len(unique_jobs)-1} unique schedules)")
    print(f"Expected samples: {len(unique_jobs) * len(samples)}")

    if not args.eval_only:
        pipe, core, all_targets, _ = setup_pipeline(model_type, device, cache_type=args.cache_type)
        block_groups = group_targets_by_block(all_targets, core)

        pbar = tqdm(unique_jobs, desc=f"[{model_type}] generate", unit="job")
        for jtype, key, rm, out_dir in pbar:
            pbar.set_postfix_str(key)
            generate(pipe, core, all_targets, block_groups, model_type, device,
                     jtype, rm, samples, out_dir, pi_offset=args.sample_start)

        del pipe, core
        torch.cuda.empty_cache()

    if args.skip_eval:
        print("\n[skip_eval] evaluation skipped; run again with --eval_only")
        return

    print(f"\n[evaluate] computing metrics for {len(unique_jobs)} jobs...")
    from metrics.evaluate import compute_image_metrics, compute_audio_metrics
    is_img = model_type in IMAGE_MODELS

    if not is_img:
        id2text = {s['id']: s['caption'] for s in samples_full}

    eval_summary = {}
    pbar = tqdm(unique_jobs, desc=f"[{model_type}] evaluate", unit="job")
    for jtype, key, rm, out_dir in pbar:
        pbar.set_postfix_str(key)
        metrics_path = os.path.join(out_dir, "metrics.json")
        if os.path.isfile(metrics_path):
            with open(metrics_path) as f:
                metrics = json.load(f)
        else:
            try:
                if is_img:
                    metrics = compute_image_metrics(out_dir)
                else:
                    metrics = compute_audio_metrics(out_dir, model_type, id2text=id2text)
            except Exception as e:
                print(f"  [eval error] {out_dir}: {e}")
                metrics = {'error': str(e)}
            with open(metrics_path, 'w') as f:
                json.dump(metrics, f, indent=2)

        entry = {'metrics': metrics}
        if jtype != 'full':
            s = sched_data['schedules'].get(key, {})
            entry.update({
                'cost': s.get('cost'),
                'target_speedup': s.get('target_speedup'),
                'achieved_flops_speedup': s.get('achieved_flops_speedup'),
            })

        if jtype == 'full':
            folder_name = "full"
        else:
            folder_name = f"block_{key}"
        lat3090_path = os.path.join(sch_dir, "samples", folder_name, "latency_3090.json")
        if os.path.isfile(lat3090_path):
            try:
                with open(lat3090_path) as f:
                    lat3090 = json.load(f)
                entry['latency_3090_ms'] = lat3090.get('core_ms_median')
            except Exception:
                entry['latency_3090_ms'] = None
        else:
            entry['latency_3090_ms'] = None

        eval_summary[key] = entry

    full_lat_3090 = eval_summary.get('full', {}).get('latency_3090_ms')
    if full_lat_3090 is not None and full_lat_3090 > 0:
        for key, entry in eval_summary.items():
            lat = entry.get('latency_3090_ms')
            if lat is not None and lat > 0:
                entry['latency_speedup_3090'] = round(full_lat_3090 / lat, 4)
            else:
                entry['latency_speedup_3090'] = None

    summary_path = os.path.join(out_root, "eval_summary.json")
    with open(summary_path, 'w') as f:
        json.dump({
            'model_type': model_type,
            'n_prompt': args.n_prompt,
            'targets': args.targets,
            'results': eval_summary,
        }, f, indent=2)
    print(f"\nSaved: {summary_path}")

    print(f"\n=== Eval Summary ({model_type}, n={args.n_prompt}) ===")
    keys = ['FID', 'CLIP'] if is_img else ['FAD', 'CLAP', 'KLD']
    header_extra = f"{'FLOPs_sp':>10}{'Lat3090':>10}{'Lat_sp':>10}"
    print(f"  {'schedule':<30}" + "".join(f"{k:>10}" for k in keys) + header_extra)
    for key, entry in eval_summary.items():
        m = entry['metrics']
        row = f"  {key:<30}"
        for k in keys:
            v = m.get(k, None)
            row += f"{v:>10.4f}" if isinstance(v, (int, float)) else f"{'N/A':>10}"
        flops_sp = entry.get('achieved_flops_speedup')
        lat_ms = entry.get('latency_3090_ms')
        lat_sp = entry.get('latency_speedup_3090')
        row += f"{flops_sp:>10.3f}" if isinstance(flops_sp, (int, float)) else f"{'-':>10}"
        row += f"{lat_ms:>10.1f}" if isinstance(lat_ms, (int, float)) else f"{'-':>10}"
        row += f"{lat_sp:>10.3f}" if isinstance(lat_sp, (int, float)) else f"{'-':>10}"
        print(row)

    plot_metrics(model_type, args.n_prompt, eval_summary, out_root, is_img)


def plot_metrics(model_type, n_prompt, eval_summary, out_root, is_img):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    keys = ['FID', 'CLIP'] if is_img else ['FAD', 'CLAP', 'KLD']
    better = {'FID': '↓', 'CLIP': '↑', 'FAD': '↓', 'CLAP': '↑', 'KLD': '↓'}

    # FULL baseline
    full_m = eval_summary.get('full', {}).get('metrics', {})

    by_cost = {}
    for key, entry in eval_summary.items():
        if key == 'full': continue
        cost = entry.get('cost')
        flops_sp = entry.get('achieved_flops_speedup') or entry.get('target_speedup')
        lat_sp = entry.get('latency_speedup_3090')
        tgt = entry.get('target_speedup')
        if cost is None or flops_sp is None: continue
        by_cost.setdefault(cost, []).append((key, flops_sp, lat_sp, tgt, entry.get('metrics', {})))

    for cost in by_cost:
        by_cost[cost].sort(key=lambda x: x[1])

    from collections import defaultdict
    import numpy as np
    sp_to_data = defaultdict(lambda: {'flops': [], 'lats': {}, 'by_cost_metric': defaultdict(dict)})
    for cost, points in by_cost.items():
        for key, flops_sp, lat_sp, tgt, m in points:
            sp_tag = key.split('_')[-1]
            sp_to_data[sp_tag]['flops'].append(flops_sp)
            if isinstance(lat_sp, (int, float)):
                sp_to_data[sp_tag]['lats'][cost] = lat_sp
            sp_to_data[sp_tag]['by_cost_metric'][cost] = m

    sorted_sps = sorted(sp_to_data.keys(), key=lambda s: int(s.replace('sp', '')))
    sp_x_positions = {sp: float(np.mean(sp_to_data[sp]['flops'])) for sp in sorted_sps}

    fig, axes = plt.subplots(1, len(keys), figsize=(max(9, 0.9 * len(sorted_sps) + 3) * len(keys) / len(keys), 6.5),
                              squeeze=False)
    fig.set_size_inches(max(9, 0.9 * len(sorted_sps) + 3) * len(keys), 6.5)
    colors = {'edm_l2': '#2E86DE', 'gits_l2_edm': '#EE5A6F'}
    offset_y = {'edm_l2': 22, 'gits_l2_edm': -30}

    for i, k in enumerate(keys):
        ax = axes[0][i]
        full_val = full_m.get(k)
        if isinstance(full_val, (int, float)) and full_val != -1.0:
            ax.axhline(full_val, color='k', linestyle='--', linewidth=1.5,
                       label=f'FULL = {full_val:.3f}')

        for cost in by_cost:
            xs, ys, lat_list = [], [], []
            for sp in sorted_sps:
                m = sp_to_data[sp]['by_cost_metric'].get(cost, {})
                y = m.get(k)
                if not isinstance(y, (int, float)) or y == -1.0:
                    continue
                xs.append(sp_x_positions[sp])
                ys.append(y)
                lat_list.append(sp_to_data[sp]['lats'].get(cost))

            if xs:
                ax.plot(xs, ys, 'o-', color=colors.get(cost, 'gray'),
                        label=cost, linewidth=2, markersize=7, alpha=0.85)
                dy = offset_y.get(cost, 15)
                for j, (x, y, lat_sp) in enumerate(zip(xs, ys, lat_list)):
                    if lat_sp is None:
                        continue
                    dx = 12 if j % 2 == 0 else -12
                    ax.annotate(f'{lat_sp:.3f}x',
                                xy=(x, y),
                                xytext=(dx, dy),
                                textcoords='offset points',
                                fontsize=7,
                                color=colors.get(cost, 'gray'),
                                ha='center',
                                arrowprops=dict(arrowstyle='->',
                                                color=colors.get(cost, 'gray'),
                                                alpha=0.55, lw=0.7))

        xt = [sp_x_positions[sp] for sp in sorted_sps]
        xtl = [f'{sp}\n({sp_x_positions[sp]:.2f}x)' for sp in sorted_sps]
        ax.set_xticks(xt)
        ax.set_xticklabels(xtl, fontsize=7, rotation=0)

        ax.set_xlabel('schedule (FLOPs speedup)')
        ax.set_ylabel(f'{k} ({better.get(k, "")})')
        ax.set_title(f'{k}')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9, loc='best')

    fig.suptitle(f"{LABELS.get(model_type, model_type)} — quality vs FLOPs speedup (n={n_prompt})\n"
                 f"(arrows show actual 3090 latency speedup per point)",
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    out_png = os.path.join(out_root, f"metrics_plot.png")
    plt.savefig(out_png, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_png}")


def rm_to_tuple(rm):
    """rank_map dict → sorted list of ('t,b', rank)."""
    return [(f"{t},{b}", r) for t, blocks in rm.items() for b, r in blocks.items()]


if __name__ == "__main__":
    main()
