"""Block-axis DP schedule solver (paper Sec. 3.3, multi-choice knapsack).

For every (cost metric, target speedup) pair, assigns a rank to each (step, block)
cell: minimize the sum of calibrated LRAE costs (calibrate.py) subject to a total MACs-saving
constraint (block profile from profile_blocks.py). Reports an estimated latency by summing per-block savings.
Outputs: RESULTS_DIR/schedules/{model}/schedules_{cache_type}{suffix}.json
plus a rank-schedule heatmap grid PNG.
"""
import os, sys
REPO_ROOT = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, REPO_ROOT)
DATA_DIR = os.environ.get("SARA_DATA", os.path.join(REPO_ROOT, "data"))
CACHE_DIR = os.environ.get("SARA_CACHE", os.path.join(REPO_ROOT, "cache"))
RESULTS_DIR = os.environ.get("SARA_RESULTS", os.path.join(REPO_ROOT, "results"))

import glob, json, argparse, time
import numpy as np
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

from sara.backbones import FULL_RANK, LABELS

SAVE_DIR = os.path.join(RESULTS_DIR, "schedules")


# Input tables: written by calibrate.py and profile_blocks.py (env vars override the location).
def _resolve(sub, env):
    c = os.environ.get(env)
    if c and os.path.isdir(c):
        return c
    return os.path.join(RESULTS_DIR, sub)


A_DIR = _resolve("lrae", "SARA_A_DIR")
B_DIR = _resolve("block_profile", "SARA_B_DIR")

COST_METRICS = ['edm_l2', 'gits_l2_edm']
TARGETS = [1.05, 1.10, 1.15, 1.20, 1.25, 1.35, 1.50, 1.75, 2.00, 2.25, 2.50, 3.00, 4.00, 5.00]
# minR=128 fixed (lower ranks degrade quality too much)
CANDIDATE_RANKS = [128, 160, 192, 224, 256]


def load_data(model_type, cache_type='svd', input_suffix=''):
    """Load the LRAE table and the block profile.
    input_suffix: for solver-step combination (e.g. '_step50' -> sensitivity_svd_step50.json).
    """
    a_path = os.path.join(A_DIR, model_type, f"sensitivity_{cache_type}{input_suffix}.json")
    b_path = os.path.join(B_DIR, model_type, "block_latency_RTX_4090_precise.json")
    if not os.path.isfile(b_path):
        # profile_blocks.py names the file after the local GPU; use whichever one exists.
        found = sorted(glob.glob(os.path.join(B_DIR, model_type, "block_latency_*_precise.json")))
        if found:
            b_path = found[0]
    if not os.path.isfile(a_path):
        raise FileNotFoundError("LRAE table missing (run calibrate.py): %s" % a_path)
    if not os.path.isfile(b_path):
        raise FileNotFoundError("block profile missing (run profile_blocks.py --block --tag precise): %s" % b_path)
    with open(a_path) as f: a = json.load(f)
    with open(b_path) as f: b = json.load(f)
    return a, b


def get_cost(a_data, cost_name, block, step, rank):
    """Mean LRAE of one (block, step, rank) cell."""
    d = a_data['sensitivity'][cost_name].get(str(block), {}).get(str(step), {}).get(str(rank), {})
    return float(d.get('mean', 0)) if isinstance(d, dict) else float(d)


def solve_block_dp(a_data, b_data, cost_name, target_ratio,
                          candidate_ranks):
    """Block-level MACs-based Multi-Choice Knapsack DP.

    Each cell (t, b) selects one rank (FULL or candidate_ranks).
    minimize sum cost s.t. sum flops_saving >= target_saving

    Bin-based DP: bin = FLOPs-saving unit (SCALE).
    Time: O(cells x ranks x bins).

    Args:
      a_data: LRAE table (calibrate.py)
      b_data: block profile (profile_blocks.py)
      target_ratio: FLOPs saving ratio (0~1)
      candidate_ranks: [256, 224, ..., 4]

    Returns:
      rank_map, achieved_ratio, total_saving, target_saving
    """
    num_steps = a_data['num_steps']
    block_indices = a_data['block_indices']
    total_full_flops = b_data['total_full_flops_per_step']
    block_flops_saving = b_data['block_flops_saving']

    total_budget = total_full_flops * num_steps
    target_saving = total_budget * target_ratio

    # option list (rank, cost, flops_saving) per cell
    # FULL = (FULL_RANK, 0, 0). candidate_ranks = LR options.
    cells = [(t, b) for t in range(num_steps) for b in block_indices]
    n_cells = len(cells)

    # scale: keep the number of bins reasonable
    SCALE = max(1, int(total_budget / 5000))  # 5000 bins
    target_bin = int(target_saving / SCALE)

    # max saving in bin units
    max_saving_bin = sum(int(max(int(block_flops_saving[str(b)].get(str(r), 0))
                                  for r in candidate_ranks) / SCALE)
                         for _, b in cells)
    n_bins = min(max_saving_bin + 2, target_bin + 100)

    INF = float('inf')
    # dp[j] = minimum cost when total saving == j * SCALE
    dp = np.full(n_bins, INF, dtype=np.float64)
    dp[0] = 0.0

    # backtracking via parent pointers: parent[i][j] = (prev_j, rank_chosen)
    parent = np.full((n_cells + 1, n_bins), -1, dtype=np.int32)
    chosen_rank = np.full((n_cells + 1, n_bins), -1, dtype=np.int32)

    for i, (t, b) in enumerate(tqdm(cells, desc=f"  DP cells", leave=False, ncols=80)):
        new_dp = np.full(n_bins, INF, dtype=np.float64)
        # options: FULL(saving=0, cost=0) + each candidate_rank
        options = [(FULL_RANK, 0, 0)]
        for r in candidate_ranks:
            c = get_cost(a_data, cost_name, b, t, r)
            s = int(block_flops_saving.get(str(b), {}).get(str(r), 0))
            sb = int(s / SCALE)
            if sb < 0: sb = 0
            options.append((r, c, sb))

        for j in range(n_bins):
            if dp[j] == INF:
                continue
            for r, c, sb in options:
                nj = j + sb
                if nj >= n_bins:
                    nj = n_bins - 1
                new_cost = dp[j] + c
                if new_cost < new_dp[nj]:
                    new_dp[nj] = new_cost
                    parent[i + 1, nj] = j
                    chosen_rank[i + 1, nj] = r if r < FULL_RANK else 999
        dp = new_dp

    # find minimum cost at or above target_bin
    best_j = -1
    best_c = INF
    for j in range(min(target_bin, n_bins - 1), n_bins):
        if dp[j] < best_c:
            best_c = dp[j]
            best_j = j
    if best_j < 0:
        # if target is unreachable, take minimum cost at the largest reachable saving bin
        for j in range(n_bins - 1, -1, -1):
            if dp[j] < INF:
                best_j = j
                break

    # backtrack
    current_rank = {(t, b): FULL_RANK for t, b in cells}
    j = best_j
    for i in range(n_cells, 0, -1):
        r = chosen_rank[i, j]
        t, b = cells[i - 1]
        current_rank[(t, b)] = int(r) if r < 999 else FULL_RANK
        j = parent[i, j]

    # compute actual saving
    total_saving = 0
    for (t, b), r in current_rank.items():
        if r < FULL_RANK:
            s = int(block_flops_saving.get(str(b), {}).get(str(r), 0))
            total_saving += s

    achieved_ratio = total_saving / total_budget if total_budget > 0 else 0
    return current_rank, achieved_ratio, total_saving, target_saving


def estimate_latency(rank_map, b_data, num_steps, block_indices, candidate_ranks):
    """Estimate latency from the block profile.

    Uses block_latency[b][r]['saving_per_step_ms'].
    Note: latency additivity does not hold, so this estimate is an UPPER bound
    (naive summation tends to exceed the actual saving). Verify with measured latency.
    """
    full_core = b_data['full_core_ms']
    full_step = b_data['full_step_ms']
    block_lat = b_data['block_latency']

    total_saving_ms_sum = 0.0
    for t in range(num_steps):
        for b in block_indices:
            r = rank_map[(t, b)]
            if r >= FULL_RANK:
                continue
            # saving_per_step_ms has the profile's step count, which may differ from the LRAE table's
            bd = block_lat.get(str(b), {}).get(str(r), {})
            sp = bd.get('saving_per_step_ms', [])
            if not sp:
                continue
            # use the average saving per step
            avg_sp = float(np.mean(sp))
            total_saving_ms_sum += avg_sp

    # full_core is measured at the profile's step count; rescale to the LRAE table's.
    b_num_steps = b_data['num_steps']
    full_per_step = full_core / b_num_steps
    a_full_core = full_per_step * num_steps

    estimated_core = a_full_core - total_saving_ms_sum
    if estimated_core <= 0:
        estimated_core = a_full_core * 0.1  # clamp
    speedup = a_full_core / estimated_core
    return {
        'estimated_full_core_ms': round(a_full_core, 2),
        'estimated_core_ms': round(estimated_core, 2),
        'estimated_saving_ms_sum': round(total_saving_ms_sum, 2),
        'estimated_speedup_upper_bound': round(speedup, 4),
        'note': 'additivity does not hold -> upper bound; verify with measured latency.',
    }


def summarize_schedule(rank_map, num_steps, block_indices, candidate_ranks):
    """Schedule statistics."""
    all_ranks = candidate_ranks + [FULL_RANK]
    count = {r: 0 for r in all_ranks}
    n_full = 0
    n_lr = 0
    for t in range(num_steps):
        for b in block_indices:
            r = rank_map[(t, b)]
            if r >= FULL_RANK:
                count[FULL_RANK] += 1
                n_full += 1
            else:
                count[r] = count.get(r, 0) + 1
                n_lr += 1
    total = num_steps * len(block_indices)
    return {
        'total_cells': total,
        'n_full': n_full,
        'n_lr': n_lr,
        'lr_pct': round(n_lr / total * 100, 1),
        'rank_distribution': {str(r): count[r] for r in all_ranks if count.get(r, 0) > 0},
    }


def process_model(model_type, min_rank=4, out_tag="", cache_type='svd',
                  candidate_ranks_override=None, input_suffix='', output_suffix=''):
    """
    input_suffix: LRAE table file suffix. '' (default) or e.g. '_step50' for solver combination.
    output_suffix: schedules_*.json output suffix. '' (default) or e.g. '_step50'.
    """
    print("\n" + "=" * 70)
    print("  SARA-DP: %s (min_rank=%d, tag='%s', cache=%s, in='%s', out='%s')" % (
        LABELS.get(model_type, model_type), min_rank, out_tag, cache_type, input_suffix, output_suffix))
    print("=" * 70)

    a_data, b_data = load_data(model_type, cache_type=cache_type, input_suffix=input_suffix)
    num_steps = a_data['num_steps']
    block_indices = a_data['block_indices']
    # only allow ranks >= minR
    base_ranks = candidate_ranks_override if candidate_ranks_override else CANDIDATE_RANKS
    candidate_ranks = [r for r in base_ranks if r >= min_rank]
    print("  candidate_ranks (min_rank=%d): %s" % (min_rank, candidate_ranks))

    suffix = ("_" + out_tag) if out_tag else ""
    out_dir = os.path.join(SAVE_DIR, model_type + suffix)
    os.makedirs(out_dir, exist_ok=True)

    print("  num_steps=%d, blocks=%d, candidate_ranks=%s" % (
        num_steps, len(block_indices), candidate_ranks))
    print("  costs=%s" % COST_METRICS)
    print("  targets=%s" % TARGETS)

    summary = {
        'model_type': model_type,
        'num_steps': num_steps,
        'block_indices': block_indices,
        'candidate_ranks': candidate_ranks,
        'full_core_ms_ref': b_data['full_core_ms'],
        'ref_gpu': b_data['gpu'],
        'total_full_flops_per_step': b_data['total_full_flops_per_step'],
        'schedules': {},
    }

    # heatmap grid: rows=cost, cols=target
    fig, axes = plt.subplots(len(COST_METRICS), len(TARGETS),
                              figsize=(3 * len(TARGETS), 2 + 0.4 * len(block_indices)),
                              squeeze=False)

    total_schedules = len(COST_METRICS) * len(TARGETS)
    outer_pbar = tqdm(total=total_schedules, desc="%s schedules" % model_type, ncols=80)
    for ci, cost in enumerate(COST_METRICS):
        for tgi, tgt in enumerate(TARGETS):
            outer_pbar.set_postfix_str("%s sp%.2f" % (cost, tgt))
            target_ratio = 1 - 1.0 / tgt
            rank_map, achieved_ratio, total_saving, target_saving = solve_block_dp(
                a_data, b_data, cost, target_ratio, candidate_ranks)

            stats = summarize_schedule(rank_map, num_steps, block_indices, candidate_ranks)
            lat_est = estimate_latency(rank_map, b_data, num_steps, block_indices, candidate_ranks)
            achieved_flops_speedup = 1 / (1 - achieved_ratio) if achieved_ratio < 1 else 999

            key = f"{cost}_sp{int(round(tgt*100))}"
            summary['schedules'][key] = {
                'cost': cost,
                'target_speedup': tgt,
                'target_flops_ratio': round(target_ratio, 4),
                'achieved_flops_ratio': round(achieved_ratio, 4),
                'achieved_flops_speedup': round(achieved_flops_speedup, 4),
                'latency_estimated': lat_est,
                'stats': stats,
                'rank_map': {f"{t},{b}": rank_map[(t,b)] for t in range(num_steps) for b in block_indices},
            }

            tqdm.write("  [%s sp%.2fx] FLOPs %.3fx (target %.3fx), latency~%.3fx (est), %d/%d LR cells" % (
                cost, tgt, achieved_flops_speedup, tgt,
                lat_est['estimated_speedup_upper_bound'],
                stats['n_lr'], stats['total_cells']))
            outer_pbar.update(1)

            # heatmap
            ax = axes[ci][tgi]
            mat = np.full((len(block_indices), num_steps), FULL_RANK, dtype=float)
            for ti in range(num_steps):
                for bi, bb in enumerate(block_indices):
                    mat[bi, ti] = rank_map[(ti, bb)]
            all_ranks = sorted(candidate_ranks + [FULL_RANK])
            cmap_colors = []
            for r in all_ranks:
                if r == FULL_RANK:
                    cmap_colors.append('#ffffff')
                else:
                    t01 = (r - min(candidate_ranks)) / (max(candidate_ranks) - min(candidate_ranks))
                    cmap_colors.append(plt.cm.RdYlGn(t01))
            cmap = ListedColormap(cmap_colors)
            bounds = [0] + [(all_ranks[i]+all_ranks[i+1])/2 for i in range(len(all_ranks)-1)] + [FULL_RANK+1]
            norm = BoundaryNorm(bounds, cmap.N)
            ax.imshow(mat, aspect='auto', cmap=cmap, norm=norm, origin='lower', interpolation='nearest')
            ax.set_xticks([])
            ax.set_yticks([])
            if ci == 0:
                ax.set_title(f"sp{tgt:.2f}x\nFLOPs={achieved_flops_speedup:.2f}x, lat~{lat_est['estimated_speedup_upper_bound']:.2f}x", fontsize=7)
            if tgi == 0:
                ax.set_ylabel(cost, fontsize=8, rotation=0, ha='right', va='center')

    outer_pbar.close()
    fig.suptitle(f"{LABELS.get(model_type, model_type)} — SARA-DP schedules (cost x target)",
                 fontsize=11, fontweight='bold')
    plt.tight_layout()
    hm_name = f"heatmap_grid_{cache_type}.png"
    plt.savefig(os.path.join(out_dir, hm_name), dpi=150, bbox_inches='tight')
    plt.close()

    sched_name = f"schedules_{cache_type}{output_suffix}.json"
    with open(os.path.join(out_dir, sched_name), 'w') as f:
        json.dump(summary, f, indent=2)
    print("\n  Saved: %s/" % out_dir)
    print(f"    - {sched_name} ({len(summary['schedules'])} schedules)")
    print(f"    - {hm_name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_type", type=str, default=None)
    parser.add_argument("--all", action="store_true", help="run all models")
    parser.add_argument("--min_rank", type=int, default=128,
                        help="candidate rank lower bound (paper setting: 128)")
    parser.add_argument("--out_tag", type=str, default="", help="output folder suffix (e.g. minr64)")
    parser.add_argument("--cache_type", choices=["svd"], default="svd",
                        help="sensitivity file suffix + output file suffix (paper setting: svd)")
    parser.add_argument("--candidate_ranks", type=int, nargs='+', default=None,
                        help="candidate rank set override (default: 128 160 192 224 256). For minR sweeps, e.g. --candidate_ranks 64 96 128 160 192 224 256")
    parser.add_argument("--input_suffix", type=str, default="",
                        help="LRAE table file suffix (e.g. '_step50' -> sensitivity_svd_step50.json)")
    parser.add_argument("--output_suffix", type=str, default="",
                        help="output schedules_*.json file suffix (e.g. '_step50' -> schedules_svd_step50.json)")
    args = parser.parse_args()

    if args.all:
        models = ['sdxl', 'tangoflux', 'stable-audio', 'sd3']
    elif args.model_type:
        models = [args.model_type]
    else:
        raise ValueError("specify --model_type or --all")

    for m in models:
        try:
            process_model(m, min_rank=args.min_rank, out_tag=args.out_tag,
                          cache_type=args.cache_type,
                          candidate_ranks_override=args.candidate_ranks,
                          input_suffix=args.input_suffix,
                          output_suffix=args.output_suffix)
        except FileNotFoundError as e:
            print("  skip %s: %s" % (m, e))


if __name__ == "__main__":
    main()
