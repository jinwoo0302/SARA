"""Generate samples with SARA-Online and measure their latency.

SARAHook selects the rank from the model output's singular values, the noise level
and lambda (--c_vals), and re-decides it every N steps (--num_skip), within
[--min_rank, --max_rank]. Runs the full-rank baseline and each lambda, saves the
generated samples, and writes a latency JSON with per-step timings and rank histories.

Usage:
  CUDA_VISIBLE_DEVICES="0" python sample_online.py --model_type stable-audio
"""
import os, sys
REPO_ROOT = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, REPO_ROOT)
DATA_DIR = os.environ.get("SARA_DATA", os.path.join(REPO_ROOT, "data"))
CACHE_DIR = os.environ.get("SARA_CACHE", os.path.join(REPO_ROOT, "cache"))
RESULTS_DIR = os.environ.get("SARA_RESULTS", os.path.join(REPO_ROOT, "results"))

import json, time
import numpy as np
import torch

from sara.backbones import setup_pipeline, get_eval_samples, save_sample, IMAGE_MODELS
from sara.sara_hook import SARAHook
from sara.rank_policies import get_rank_strategy

OUT_BASE = os.path.join(RESULTS_DIR, "online")


def measure_one(pipe, core, model_type, prompts, n_warmup, n_measure,
                strategy, mode, num_skip, c_val, ids=None, save_dir=None):
    """Measure one online-policy config.
    mode='base' makes SARAHook register no hooks, i.e. FULL behavior.
    """

    def make_timing_hook():
        cuda_events = []
        def pre_h(module, args, kwargs):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            cuda_events.append((s, e))
            s.record()
        def post_h(module, args, kwargs, output):
            if cuda_events:
                cuda_events[-1][1].record()
        return pre_h, post_h, cuda_events

    def get_kw(prompt):
        # model-specific prompt kwargs (negative prompt + duration + generator + cfg)
        from sara.backbones import get_gen_kwargs
        kw = get_gen_kwargs(model_type, prompt, "cuda", 0)
        return kw

    def run_once(prompt):
        pre_h, post_h, cuda_events = make_timing_hook()
        # Timing boundary: inclusive — rank selection and application are inside the window.
        # SARAHook registers its own forward pre-hook (rank application) and forward
        # post-hook (rank selection for the next step). The start event is registered
        # with prepend=True so it fires before SARAHook's pre-hook, and the end event
        # is appended so it fires after SARAHook's post-hook — both fall inside the
        # timed window.
        rank_history = []
        with torch.no_grad(), SARAHook(pipe, strategy, mode=mode,
                                        num_skip=num_skip, c_val=c_val) as sara:
            h_pre = core.register_forward_pre_hook(pre_h, with_kwargs=True, prepend=True)
            h_post = core.register_forward_hook(post_h, with_kwargs=True)
            try:
                kw = get_kw(prompt)
                output = pipe(**kw)
                torch.cuda.synchronize()                          # end-of-measurement sync
                step_ms = [s.elapsed_time(e) for s, e in cuda_events]
                # After the sync, outside the timed region. SARAHook appends to this
                # list on every pre-forward call. The policy's get_rank returns a
                # torch.tensor, so cast to int.
                rh_raw = list(getattr(sara, 'rank_history', []))
                rank_history = [int(r.item()) if torch.is_tensor(r) else int(r)
                                for r in rh_raw]
            finally:
                h_pre.remove()
                h_post.remove()
        return step_ms, rank_history, output

    # warmup
    for wi in range(n_warmup):
        run_once(prompts[wi % len(prompts)])

    # measure
    step_times_all = []
    core_ms_all = []
    rank_history_all = []
    ext = '.png' if model_type in IMAGE_MODELS else '.wav'
    for pi in range(n_measure):
        step_ms, rank_history, output = run_once(prompts[pi % len(prompts)])
        if save_dir and ids and pi < len(ids):
            save_sample(output, model_type, os.path.join(save_dir, ids[pi] + ext))
        step_times_all.append(step_ms)
        core_ms_all.append(sum(step_ms))
        rank_history_all.append(rank_history)

    core_ms_median = float(np.median(core_ms_all))
    return {
        'mode': mode,
        'num_skip': num_skip,
        'c_val': c_val,
        'n_warmup': n_warmup,
        'n_measure': n_measure,
        'core_ms_per_run': [round(v, 2) for v in core_ms_all],
        'core_ms_median': round(core_ms_median, 2),
        'step_ms_all': [[round(v, 4) for v in st] for st in step_times_all],
        'rank_history_per_run': rank_history_all,   # for FLOPs back-calculation
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_type', default='stable-audio',
                    choices=['sdxl', 'sd3', 'tangoflux', 'stable-audio'])
    ap.add_argument('--n_warmup', type=int, default=1)
    ap.add_argument('--n_measure', type=int, default=10)
    ap.add_argument('--gpu_tag', default='3090')
    ap.add_argument('--min_rank', type=int, default=32)
    ap.add_argument('--max_rank', type=int, default=128)
    ap.add_argument('--num_skip', type=int, default=5)
    ap.add_argument('--c_vals', type=float, nargs='+',
                    default=[0.5, 1.0, 1.5, 2.0])
    ap.add_argument('--skip_full', action='store_true',
                    help='skip the FULL baseline measurement')
    args = ap.parse_args()

    model_type = args.model_type
    device = 'cuda'

    # Pipeline setup — max_rank matches the sweep maximum
    pipe, core, all_targets, _ = setup_pipeline(model_type, device,
                                                 max_rank=args.max_rank)
    print(f"[{model_type}] pipeline ready (max_rank={args.max_rank}, "
          f"min_rank={args.min_rank})")

    # default sampler steps
    from sara.model_config import MODEL_CONFIGS
    num_steps = MODEL_CONFIGS[model_type].get('default_steps', 100)
    print(f"  num_steps={num_steps}")

    # prompts
    samples = get_eval_samples(model_type, args.n_measure + args.n_warmup + 5)
    prompts = [s['caption'] for s in samples]
    ids = [s['id'] for s in samples]
    print(f"  prompts={len(prompts)}")

    # output dir
    out_root = f"{OUT_BASE}/{model_type}/samples"
    os.makedirs(out_root, exist_ok=True)
    suffix = f"_{args.gpu_tag}_n{args.n_measure}.json"

    # Strategy (built once — c_val is passed to SARAHook per config)
    strategy = get_rank_strategy('ours2', args.min_rank, args.max_rank,
                                  model_name=model_type, num_steps=num_steps)
    print(f"  strategy: {type(strategy).__name__} "
          f"(min={args.min_rank}, max={args.max_rank})")

    # ============ FULL ============
    if not args.skip_full:
        full_dir = f"{out_root}/full"
        os.makedirs(full_dir, exist_ok=True)
        full_outfile = f"{full_dir}/latency{suffix}"
        if os.path.exists(full_outfile):
            print(f"\n[FULL] skip (exists): {full_outfile}")
            full_data = json.load(open(full_outfile))
        else:
            print(f"\n[FULL] measuring...")
            t0 = time.time()
            full_data = measure_one(pipe, core, model_type, prompts,
                                     args.n_warmup, args.n_measure,
                                     strategy, mode='base',
                                     num_skip=1, c_val=1.0, ids=ids, save_dir=full_dir)
            elapsed = time.time() - t0
            with open(full_outfile, 'w') as f:
                json.dump(full_data, f, indent=2)
            print(f"  saved: {full_outfile}  (elapsed {elapsed:.1f}s)")
        full_ms = full_data['core_ms_median']
        print(f"  FULL core_ms_median = {full_ms:.2f} ms")
    else:
        full_ms = None

    # ============ online-policy sweep ============
    for c in args.c_vals:
        cfg_name = f"ours2_r{args.min_rank}-{args.max_rank}_c{c}_s{args.num_skip}"
        cfg_dir = f"{out_root}/{cfg_name}"
        os.makedirs(cfg_dir, exist_ok=True)
        outfile = f"{cfg_dir}/latency{suffix}"

        if os.path.exists(outfile):
            print(f"\n[{cfg_name}] skip (exists)")
            d = json.load(open(outfile))
            sp_str = f"{full_ms/d['core_ms_median']:.4f}x" if full_ms else "—"
            print(f"  core_ms={d['core_ms_median']:.2f}, lat_sp={sp_str}")
            continue

        print(f"\n[{cfg_name}] measuring...")
        t0 = time.time()
        d = measure_one(pipe, core, model_type, prompts,
                         args.n_warmup, args.n_measure,
                         strategy, mode='ours2',
                         num_skip=args.num_skip, c_val=c, ids=ids, save_dir=cfg_dir)
        elapsed = time.time() - t0

        # extra metadata
        d['config'] = {
            'min_rank': args.min_rank,
            'max_rank': args.max_rank,
            'num_skip': args.num_skip,
            'c_val': c,
        }

        with open(outfile, 'w') as f:
            json.dump(d, f, indent=2)
        print(f"  saved: {outfile}  (elapsed {elapsed:.1f}s)")
        sp_str = f"{full_ms/d['core_ms_median']:.4f}x" if full_ms else "—"
        print(f"  core_ms={d['core_ms_median']:.2f}, lat_sp={sp_str}")

    print(f"\n[{model_type}] DONE — FULL + {len(args.c_vals)} online configs")
    print(f"  output: {out_root}")


if __name__ == '__main__':
    main()
