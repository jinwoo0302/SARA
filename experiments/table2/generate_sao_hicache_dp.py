"""HiCache x SARA-DP on Stable Audio Open (Table 2 quality).

HiCache wraps attn1/attn2/ff of every StableAudioDiTBlock: on full steps it runs the block and
updates its derivative cache, on cache steps it skips the block and returns the Hermite
extrapolation. The SARA-DP rank map is applied by a forward pre-hook on full steps only. The
step count stays at 100, so the 100-step schedule is used unchanged.

Modes: full_baseline, blockdp_only, hicache_only, hicache_blockdp_combo.
"""
import os, sys, json, argparse
import torch
import soundfile as sf
import numpy as np
from tqdm import tqdm
# Stable Audio Open transformer block class (wrapped by HiCache)
from diffusers.models.transformers.stable_audio_transformer import StableAudioDiTBlock

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROJ = os.path.join(REPO, "experiments", "lib", "dp")
RESULTS = os.environ.get("SARA_RESULTS", os.path.join(REPO, "results"))
sys.path.insert(0, PROJ)
sys.path.insert(0, os.path.join(REPO, 'experiments', 'hicache'))

from new_analysis.common import get_eval_samples, get_gen_kwargs, setup_pipeline
from final_analysis.exp_b4_sample import (
    group_targets_by_block, parse_rank_map, apply_rank_map_block, FULL_RANK,
)

from hicache_lib.hicache_hook import HiCacheHook

SCH_PATH = f"{REPO}/schedules/stable-audio/schedules_svd.json"
OUT_ROOT = f"{RESULTS}/table2_quality/hicache_v2_blockdp_sao"


def make_block_dp_hook(rm, block_groups, all_targets, get_step_fn, hicache=None):
    """Forward pre-hook that applies the SARA-DP rank map at every step.
    get_step_fn() returns the current step (HiCache's global_step). With HiCache, the rank is
    applied on full steps only; cache steps skip the blocks, so their rank has no effect.
    """
    def hook(module, args_, kwargs):
        t = get_step_fn()
        # rank is applied on full steps only
        if hicache is not None:
            try:
                is_full = hicache.is_full_global_step(t)
            except Exception:
                is_full = True
            if not is_full:
                return  # cache step: rank untouched
        rm_t = rm.get(t, {})
        if rm_t:
            apply_rank_map_block(rm_t, block_groups, all_targets)
        else:
            # no entry for this step: full rank
            for m in all_targets:
                m.use_full_weight = True
    return hook


def make_full_weight_hook(all_targets):
    """Force full-rank weights in every target layer."""
    def hook(module, args_, kwargs):
        for m in all_targets:
            m.use_full_weight = True
    return hook


def run_one_mode(pipe, core, all_targets, block_groups, rm, samples, mode,
                 sp_tag, ci, model_kwargs, n_dir_total=None):
    """Generate the samples of one mode.
    Output folders:
      full_baseline           -> 'full_baseline'
      blockdp_only            -> 'blockdp_only_sp{X}'
      hicache_only            -> 'ci{N}_hicache_only'
      hicache_blockdp_combo   -> 'ci{N}_hicache_blockdp_combo_sp{X}'
    """
    use_blockdp_naming = 'blockdp' in mode
    if use_blockdp_naming:
        tag = f"ci{ci}_{mode}_{sp_tag}" if 'hicache' in mode else f"{mode}_{sp_tag}"
    else:  # full_baseline / hicache_only
        tag = f"ci{ci}_{mode}" if 'hicache' in mode else mode
    n_dir = n_dir_total if n_dir_total is not None else len(samples)
    out_dir = f"{OUT_ROOT}/n{n_dir}/{tag}"
    os.makedirs(out_dir, exist_ok=True)
    print(f"\n=== mode={mode}  out_dir={out_dir} ===")

    # skip if every sample exists
    done = sum(1 for s in samples if os.path.isfile(f"{out_dir}/{s['id']}.wav"))
    if done >= len(samples):
        print(f"  [skip] all {done} done")
        return out_dir

    # HiCache wrapping
    use_hicache = 'hicache' in mode
    use_blockdp = 'blockdp' in mode
    hicache = None
    if use_hicache:
        hicache = HiCacheHook(
            pipe=pipe,
            method='HiCache',
            model_kwargs=model_kwargs,
            block_classes=[StableAudioDiTBlock],
            components_to_wrap=['attn1', 'attn2', 'ff'],
            block_name_map={                  # separate cache slots per wrapped component
                'attn1': 'img_attn',           #   self-attn → img_attn slot
                'attn2': 'txt_attn',           #   cross-attn → txt_attn slot
                'ff':    'img_mlp',
            },
            mode='base',
            verbose=False,
        )
        hicache.enable()

    # block-DP / FULL weight pre-hook
    pre_hook_handle = None
    if use_blockdp:
        get_step = (lambda: hicache.global_step) if use_hicache else (
            lambda: pre_hook_state['step']
        )
        pre_hook_state = {'step': 0}
        if use_hicache:
            hook_fn = make_block_dp_hook(rm, block_groups, all_targets, get_step, hicache=hicache)
        else:
            # blockdp_only: own step counter
            def hook_fn(module, args_, kwargs):
                t = pre_hook_state['step']
                rm_t = rm.get(t, {})
                if rm_t:
                    apply_rank_map_block(rm_t, block_groups, all_targets)
                pre_hook_state['step'] += 1
        pre_hook_handle = core.register_forward_pre_hook(hook_fn, with_kwargs=True)
    else:
        # full / hicache_only: full-rank weights
        hook_fn = make_full_weight_hook(all_targets)
        pre_hook_handle = core.register_forward_pre_hook(hook_fn, with_kwargs=True)

    try:
        for pi, sample in enumerate(tqdm(samples, desc=tag, ncols=80)):
            out_path = f"{out_dir}/{sample['id']}.wav"
            if os.path.isfile(out_path):
                continue
            # reset HiCache state per prompt
            if use_hicache:
                hicache.reset_state()
                hicache.set_image_idx(pi)
            else:
                if use_blockdp:
                    pre_hook_state['step'] = 0
            kw = get_gen_kwargs('stable-audio', sample['caption'], 'cuda', pi)
            with torch.no_grad():
                output = pipe(**kw)
            # SAO output: AudioPipelineOutput.audios → (N, channels, samples)
            wav = output.audios[0]
            if hasattr(wav, 'cpu'): wav = wav.cpu().numpy()
            if wav.dtype == np.float16: wav = wav.astype(np.float32)
            if wav.ndim == 2: wav = wav.T
            sf.write(out_path, wav, 44100)
    finally:
        if pre_hook_handle is not None:
            pre_hook_handle.remove()
        for m in all_targets:
            m.use_full_weight = True
        if hicache is not None:
            hicache.disable()
    return out_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_prompt', type=int, default=10)
    ap.add_argument('--sample_start', type=int, default=None,
                    help='first sample index (default: all)')
    ap.add_argument('--sample_end', type=int, default=None,
                    help='last sample index (exclusive)')
    ap.add_argument('--cache_intervals', nargs='+', type=int, default=[6])  # HiCache interval
    ap.add_argument('--sp_target', type=float, default=1.25)
    ap.add_argument('--cost', default='gits_l2_edm')
    ap.add_argument('--modes', nargs='+',
                    default=['full_baseline', 'blockdp_only', 'hicache_only', 'hicache_blockdp_combo'])
    ap.add_argument('--max_order', type=int, default=2, help='HiCache N_order')
    ap.add_argument('--first_enhance', type=int, default=3, help='HiCache: the first N steps are always full')
    ap.add_argument('--hicache_scale', type=float, default=0.5, help='HiCache scale')
    args = ap.parse_args()

    device = 'cuda'

    # Pipe + block-DP infra
    pipe, core, all_targets, _ = setup_pipeline('stable-audio', device, cache_type='svd')
    block_groups = group_targets_by_block(all_targets, core)

    # Schedule load
    sched_data = json.load(open(SCH_PATH))
    num_steps = sched_data['num_steps']  # 100 for SAO
    block_indices = sched_data['block_indices']
    sp_tag = f"sp{int(round(args.sp_target*100))}"
    sched_key = f"{args.cost}_{sp_tag}"
    rm_dict = sched_data['schedules'][sched_key]['rank_map']
    rm = parse_rank_map(rm_dict, num_steps, block_indices)
    print(f"[block-DP] schedule={sched_key}, num_steps={num_steps}, blocks={len(block_indices)}")
    print(f"           target FLOPs sp={sched_data['schedules'][sched_key]['achieved_flops_speedup']:.3f}x")

    samples = get_eval_samples('stable-audio', args.n_prompt)
    if args.sample_start is not None or args.sample_end is not None:
        s = args.sample_start or 0
        e = args.sample_end if args.sample_end is not None else len(samples)
        samples = samples[s:e]
        print(f"[samples] split [{s}:{e}] = {len(samples)} (of {args.n_prompt})")
    else:
        print(f"[samples] n={len(samples)}")

    for ci in args.cache_intervals:
        model_kwargs = {
            'interval': ci,
            'max_order': args.max_order,
            'first_enhance': args.first_enhance,
            'num_steps': num_steps,
            'hicache_scale': args.hicache_scale,
        }
        # HiCache schedule sanity
        n_full_estimate = max(1, num_steps // ci)
        print(f"\n[HiCache] interval={ci}, max_order={args.max_order}, first_enhance={args.first_enhance}")
        print(f"          about {args.first_enhance + n_full_estimate} of {num_steps} steps are full")
        for mode in args.modes:
            run_one_mode(pipe, core, all_targets, block_groups, rm, samples, mode,
                         sp_tag, ci, model_kwargs, n_dir_total=args.n_prompt)

    print("\n=== ALL MODES DONE ===")


if __name__ == '__main__':
    main()
