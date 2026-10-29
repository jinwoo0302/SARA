"""Shared backbone utilities (Sec. 3): pipeline setup with SVD patching,
calibration/eval prompt loading, scheduler info, per-step rank setting,
tangent/deviation utilities, and the DP schedule solvers.

Inputs: model configs from sara.model_config, SVD caches under CACHE_DIR,
datasets under DATA_DIR. Outputs: shared helpers imported by scripts/.
"""
import os, sys, json
import torch
import numpy as np

# Repo-relative path convention. Override with env vars for external storage.
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.environ.get("SARA_DATA", os.path.join(REPO_ROOT, "data"))
CACHE_DIR = os.environ.get("SARA_CACHE", os.path.join(REPO_ROOT, "cache"))
RESULTS_DIR = os.environ.get("SARA_RESULTS", os.path.join(REPO_ROOT, "results"))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import diffusers
diffusers.utils.logging.set_verbosity_error()
import logging
logging.getLogger("diffusers").setLevel(logging.ERROR)

from sara.model_config import MODEL_CONFIGS, LABELS, COLORS, IMAGE_MODELS, load_pipeline
from sara.dynamic_linear import DynamicHybridLinear, patch_layers

# ============================================================
# Constants
# ============================================================
FULL_RANK = 999
CANDIDATE_RANKS = [128, 144, 160, 176, 192, 208, 224, 240, 256]  # minR=128, spacing 16.
ACCEL_MODELS = ["stable-audio", "sd3", "sdxl", "pixart-sigma", "tangoflux", "flux-klein", "audioldm2"]

TARGET_SPEEDUPS_AUDIO = [1.05, 1.10, 1.15, 1.20, 1.25]
TARGET_SPEEDUPS_IMAGE = [1.05, 1.10, 1.15, 1.20, 1.25]

# Scheduler alternatives (solver-variation experiments)
SOLVER_ALTERNATIVES = {
    "pixart-sigma": ["EulerDiscreteScheduler"],
    "sdxl": ["DPMSolverMultistepScheduler"],
    "sd3": [],  # flow matching limits scheduler swaps
    "stable-audio": [],  # model-specific cosine schedule
}

# Timing settings
TIMING_WARMUP = 5
TIMING_REPEATS = 10

RANK_COLORS = {
    8: '#B71C1C', 16: '#D32F2F', 32: '#F44336', 64: '#F57C00',
    96: '#FBC02D', 128: '#66BB6A', 144: '#26A69A',
    192: '#42A5F5', 256: '#5C6BC0', FULL_RANK: '#E0E0E0',
}

# ============================================================
# Calibration data (calibration/eval split kept disjoint)
# ============================================================
# Calibration: COCO-2017 train / AudioCaps train.
# Eval:        COCO-2017 val (full 5000; DeepCache/InstaFlow/Rectified Diffusion
#              standard) / AudioCaps test (957).
AUDIOCAPS_TRAIN_CSV = os.path.join(DATA_DIR, "audiocaps",
                                    "csv_files", "train.csv")
COCO_TRAIN_ANN = os.path.join(DATA_DIR, "coco2017",
                               "annotations", "captions_train2017.json")

# Evaluation splits (test/val — disjoint from calibration).
AUDIOCAPS_TEST_CSV = os.path.join(DATA_DIR, "audiocaps",
                                   "csv_files", "test.csv")
COCO_VAL_ANN = os.path.join(DATA_DIR, "coco2017",
                             "annotations", "captions_val2017.json")


def get_prompts(model_type, n, split='train'):
    """Load calibration prompts. split='train' (default, calibration) / 'test' (eval).

    Calibration MUST use the train split; overlapping with eval would leak data.
    """
    if model_type in IMAGE_MODELS:
        ann_path = COCO_TRAIN_ANN if split == 'train' else COCO_VAL_ANN
        with open(ann_path) as f:
            coco = json.load(f)
        seen, prompts = set(), []
        for ann in coco['annotations']:
            iid = ann['image_id']
            if iid in seen:
                continue
            seen.add(iid)
            prompts.append(ann['caption'])
            if len(prompts) >= n:
                break
        return prompts
    else:
        import pandas as pd
        csv_path = AUDIOCAPS_TRAIN_CSV if split == 'train' else AUDIOCAPS_TEST_CSV
        df = pd.read_csv(csv_path)
        cap_col = 'caption_1' if 'caption_1' in df.columns else 'caption'
        return list(df[cap_col].iloc[:n])


def get_eval_samples(model_type, n):
    """Evaluation samples. Follows the filename convention expected by sara.metrics.

    Returns:
      [{'id': str, 'caption': str, 'ref_path': str_or_None}, ...]

    Image (COCO val):
      - id = str(image_id)  (e.g. '391895')
      - saved as f"{id}.png"
      - CLIP recovers the id via int(splitext(fname)[0])
    Audio (AudioCaps test):
      - id = file_name without .wav  (e.g. 'Y5n2s3GZ8Bco')
      - saved as f"{id}.wav"
      - KLD extracts yid from the Y{yid} form and maps it to audiocap_id
    """
    if model_type in IMAGE_MODELS:
        with open(COCO_VAL_ANN) as f:
            coco = json.load(f)
        id_to_file = {img['id']: img['file_name'] for img in coco['images']}
        coco_img_dir = os.path.join(DATA_DIR, "coco2017", "val2017")
        seen, samples = set(), []
        for ann in coco['annotations']:
            iid = ann['image_id']
            if iid in seen: continue
            seen.add(iid)
            fname = id_to_file.get(iid, '')
            ref = os.path.join(coco_img_dir, fname) if fname else None
            samples.append({
                'id': str(iid),
                'caption': ann['caption'],
                'ref_path': ref if (ref and os.path.isfile(ref)) else None,
            })
            if len(samples) >= n:
                break
        return samples
    else:
        import pandas as pd
        df = pd.read_csv(AUDIOCAPS_TEST_CSV)
        cap_col = 'caption_1' if 'caption_1' in df.columns else 'caption'
        audiocaps_dir = os.path.join(DATA_DIR, "audiocaps",
                                      "waveforms", "test")
        samples = []
        for _, row in df.iterrows():
            fname = row.get('file_name', '')
            if not fname: continue
            cap = row.get(cap_col, '')
            if not cap or str(cap) == 'nan': continue
            ref = os.path.join(audiocaps_dir, fname)
            samples.append({
                'id': fname.replace('.wav', ''),
                'caption': str(cap),
                'ref_path': ref if os.path.isfile(ref) else None,
            })
            if len(samples) >= n:
                break
        return samples


N_VIZ_SAMPLES = 5

def get_viz_prompts(model_type):
    """Five visualization prompts, loaded from the test set."""
    return get_prompts(model_type, N_VIZ_SAMPLES, split='test')


def get_viz_prompts_with_gt(model_type):
    """Five visualization prompts plus ground-truth paths, from the test set.

    Returns: [(prompt, gt_path_or_None), ...]
    """
    if model_type in IMAGE_MODELS:
        with open(COCO_VAL_ANN) as f:
            coco = json.load(f)
        # image_id → filename mapping
        id_to_file = {img['id']: img['file_name'] for img in coco['images']}
        coco_img_dir = os.path.join(DATA_DIR, "coco2017", "val2017")

        seen, results = set(), []
        for ann in coco['annotations']:
            iid = ann['image_id']
            if iid in seen:
                continue
            seen.add(iid)
            prompt = ann['caption']
            gt_path = os.path.join(coco_img_dir, id_to_file.get(iid, ''))
            if not os.path.isfile(gt_path):
                gt_path = None
            results.append((prompt, gt_path))
            if len(results) >= N_VIZ_SAMPLES:
                break
        return results
    else:
        import pandas as pd
        df = pd.read_csv(AUDIOCAPS_TEST_CSV)
        cap_col = 'caption_1' if 'caption_1' in df.columns else 'caption'
        audiocaps_dir = os.path.join(DATA_DIR, "audiocaps",
                                      "waveforms", "test")
        results = []
        for _, row in df.iterrows():
            prompt = row[cap_col]
            fname = row.get('file_name', '')
            gt_path = os.path.join(audiocaps_dir, fname) if fname else None
            if gt_path and not os.path.isfile(gt_path):
                gt_path = None
            results.append((prompt, gt_path))
            if len(results) >= N_VIZ_SAMPLES:
                break
        return results


# ============================================================
# Pipeline / model utilities
# ============================================================
def get_gen_kwargs(model_type, prompt, device, sample_idx, num_steps=None):
    """Per-model generation kwargs.
    num_steps: None uses the model default. Override for solver-step combination.
    """
    m_cfg = MODEL_CONFIGS[model_type]
    if num_steps is None:
        num_steps = m_cfg['default_steps']
    kw = {'prompt': prompt, 'num_inference_steps': num_steps,
          'guidance_scale': m_cfg.get('guidance_scale', 7.0)}
    if model_type in IMAGE_MODELS:
        kw['generator'] = torch.Generator(device).manual_seed(42 + sample_idx)
    else:
        lp = m_cfg.get('length_param')
        if lp:
            kw[lp] = 10.0
        if m_cfg.get('is_diffusers', True):
            kw['negative_prompt'] = 'low quality, noise, mono, distorted'
            kw['generator'] = torch.Generator(device).manual_seed(42 + sample_idx)
        else:
            kw['seed'] = 42 + sample_idx
    return kw


def setup_pipeline(model_type, device, cache_type='svd', max_rank=256):
    """Load pipeline and apply the SVD patch. Returns (pipe, core, all_targets, accel_targets).
    max_rank: SVD cache upper bound. Default 256. Use e.g. 1024 for extended naive baselines.
    """
    pipe, core = load_pipeline(model_type, device)
    if hasattr(pipe, 'set_progress_bar_config'):
        pipe.set_progress_bar_config(disable=True)

    # Cache selection (filename depends on max_rank)
    cache_dir = CACHE_DIR
    if cache_type == 'casvd':
        cache_path = os.path.join(cache_dir, f"casvd_cache_{model_type}_r{max_rank}.pt")
    else:
        cache_path = os.path.join(cache_dir, f"svd_cache_{model_type}_r{max_rank}.pt")
    # If the cache file is missing, patch_layers builds it fresh and saves it to
    # cache_path. No silent fallback to another rank's cache: that would mask
    # max_rank/schedule mismatches.

    patch_layers(pipe, max_rank=max_rank, min_rank=2, cache_path=cache_path)

    # Klein: load_pipeline returns it on CPU (no cpu_offload). Move to GPU after patching.
    # transformer 7.75GB + Qwen3 8GB + VAE 0.17GB + SVD buffers ~1GB ≈ 17GB (fits in 24GB).
    if model_type == "flux-klein":
        pipe.to(device)

    all_targets = [m for m in core.modules() if isinstance(m, DynamicHybridLinear)]
    for m in all_targets:
        m.structural_min_rank = 2

    # accel targets: min(m,n) >= 1024
    accel_targets = [m for m in all_targets
                     if min(m.out_features, m.in_features) >= 1024]
    if not accel_targets:
        accel_targets = all_targets

    return pipe, core, all_targets, accel_targets


def get_scheduler_info(pipe, model_type, device, num_steps=None):
    """Extract the sigma schedule and prediction type from the scheduler.
    num_steps: None uses the model default. Override for solver-step combination
    (e.g. Stable Audio 100→50).
    """
    m_cfg = MODEL_CONFIGS[model_type]
    if num_steps is None:
        num_steps = m_cfg['default_steps']
    scheduler = getattr(pipe, 'scheduler', None)

    sigmas = None
    pred_type = 'epsilon'

    if scheduler is not None:
        # Klein: FlowMatchEulerDiscreteScheduler with use_dynamic_shifting=True needs mu.
        # 1024×1024 image @ patch_size=1, VAE 8x + 2×2 patching → image_seq_len=64²=4096
        if model_type == 'flux-klein':
            from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu
            image_seq_len = 4096  # Klein default 1024×1024
            mu = compute_empirical_mu(image_seq_len=image_seq_len, num_steps=num_steps)
            scheduler.set_timesteps(num_steps, device=device, mu=mu)
        else:
            scheduler.set_timesteps(num_steps, device=device)
        if hasattr(scheduler, 'sigmas') and scheduler.sigmas is not None:
            sigmas = scheduler.sigmas.cpu().float()

        pred_type = getattr(scheduler.config, 'prediction_type', None)
        sched_name = type(scheduler).__name__
        if pred_type is None or pred_type == '':
            if 'FlowMatch' in sched_name:
                pred_type = 'flow_matching'
            else:
                pred_type = 'epsilon'

    return scheduler, sigmas, pred_type, num_steps


# ============================================================
# Core output handling
# ============================================================
def extract_noise_pred(core_output):
    """Extract the noise-prediction tensor from the core output."""
    if isinstance(core_output, tuple):
        return core_output[0]
    elif hasattr(core_output, 'sample'):
        return core_output.sample
    return core_output


def extract_latent(core_input_args, core_input_kwargs):
    """Extract the latent from the core input. If CFG-doubled, take the first half."""
    if len(core_input_args) > 0 and torch.is_tensor(core_input_args[0]):
        x = core_input_args[0]
    elif 'hidden_states' in core_input_kwargs and torch.is_tensor(core_input_kwargs['hidden_states']):
        x = core_input_kwargs['hidden_states']
    elif 'sample' in core_input_kwargs and torch.is_tensor(core_input_kwargs['sample']):
        x = core_input_kwargs['sample']
    else:
        for v in core_input_kwargs.values():
            if torch.is_tensor(v) and v.dim() >= 3:
                x = v
                break
        else:
            return None
    if x.shape[0] > 1 and x.shape[0] % 2 == 0:
        x = x[:x.shape[0] // 2]
    return x


# ============================================================
# Rank setting
# ============================================================
def set_lowrank(accel_targets, all_targets, rank):
    """Set the per-step rank. rank >= FULL_RANK uses full weights everywhere."""
    if rank >= FULL_RANK:
        for m in all_targets:
            m.use_full_weight = True
    else:
        for m in accel_targets:
            m.set_rank(rank, mode='ours')
            if m.use_full_weight:
                rc = max(m.structural_min_rank, min(int(rank), m.max_rank_threshold))
                m._Vh_view = m.Vh_scaled[:rc, :]
                m._U_T_view = m.U_scaled_T[:rc, :]
                m.current_rank = rc
            m.use_full_weight = False
        for m in all_targets:
            if m not in accel_targets:
                m.use_full_weight = True


def set_all_lowrank(all_targets, rank):
    """Set the same rank on all layers (allpatch mode)."""
    if rank >= FULL_RANK:
        for m in all_targets:
            m.use_full_weight = True
    else:
        for m in all_targets:
            m.set_rank(rank, mode='ours')
            if m.use_full_weight:
                rc = max(m.structural_min_rank, min(int(rank), m.max_rank_threshold))
                m._Vh_view = m.Vh_scaled[:rc, :]
                m._U_T_view = m.U_scaled_T[:rc, :]
                m.current_rank = rc
            m.use_full_weight = False


# ============================================================
# Learned-sigma handling
# ============================================================
def clean_pred(pred, x_t):
    """Reshape the core output to the same shape as the latent.

    Order of operations (4D case):
      1. CFG doubling: pred (2,C,H,W) → (1,C,H,W)  (halve batch)
      2. learned sigma: pred (B,C*2,H,W) → (B,C,H,W)  (halve channels)
      3. flatten

    PixArt: output (2,8,128,128), latent (1,4,128,128) → (65536,)

    Also supports 1D input: if pred.numel() is 2x or 4x x_t.numel(), keep the head.
    """
    # 4D case
    if pred.dim() >= 3 and x_t.dim() >= 3:
        # 1) CFG: match batch
        if pred.shape[0] > x_t.shape[0]:
            pred = pred[:x_t.shape[0]]
        # 2) learned sigma: match channels
        if pred.shape[1] > x_t.shape[1] and pred.shape[1] == 2 * x_t.shape[1]:
            pred = pred[:, :x_t.shape[1]]
        return pred.flatten()

    # 1D case (already flattened)
    x_n = x_t.numel()
    p_n = pred.numel()
    if p_n != x_n:
        # 4x (CFG x2 + learned_sigma x2) or 2x
        if p_n == 4 * x_n:
            pred = pred[:x_n]
        elif p_n == 2 * x_n:
            pred = pred[:x_n]
    return pred


# ============================================================
# Preconditioning (denoised conversion)
# ============================================================
def to_denoised(output, x_t, sigma, prediction_type):
    """Convert core output to denoised."""
    if prediction_type == 'epsilon':
        return x_t - sigma * output
    elif prediction_type == 'v_prediction':
        return output * (-sigma / (sigma**2 + 1)**0.5) + x_t / (sigma**2 + 1)
    elif prediction_type == 'flow_matching':
        return x_t - sigma * output
    else:
        return x_t - sigma * output  # fallback


def to_edm_tangent(output, x_t, sigma, prediction_type):
    """Convert core output to the EDM ODE tangent: d = (x - denoised) / σ."""
    denoised = to_denoised(output, x_t, sigma, prediction_type)
    if abs(sigma) < 1e-8:
        return output
    return (x_t - denoised) / sigma


# ============================================================
# ============================================================
def cal_deviation(x_start, x_mid, x_end):
    """GITS deviation: perpendicular distance of x_mid from the line x_start→x_end."""
    line = x_end - x_start
    line_norm = torch.norm(line)
    if line_norm < 1e-10:
        return torch.tensor(0.0)
    line_unit = line / line_norm
    vec = x_mid - x_start
    proj = torch.dot(vec, line_unit) * line_unit
    perp = vec - proj
    return torch.norm(perp)


# ============================================================
# ============================================================
def knapsack_dp(cost_table, saving_table, target_saving, candidate_ranks=None):
    """Knapsack DP. Minimize cost subject to saving >= target_saving.

    Args:
        cost_table: (num_steps, num_ranks) — quality cost per step/rank.
        saving_table: (num_steps, num_ranks) — saving per step/rank (latency or FLOPs).
        target_saving: total saving to reach.
        candidate_ranks: rank list. None uses CANDIDATE_RANKS.

    Returns:
        (schedule, actual_saving): schedule is a rank list of length num_steps.
    """
    if candidate_ranks is None:
        candidate_ranks = CANDIDATE_RANKS

    num_steps, num_ranks = cost_table.shape
    all_ranks = list(candidate_ranks) + [FULL_RANK]

    cost_ext = np.zeros((num_steps, num_ranks + 1))
    saving_ext = np.zeros((num_steps, num_ranks + 1))
    cost_ext[:, :num_ranks] = cost_table
    saving_ext[:, :num_ranks] = saving_table

    INF = 1e18
    DISC = 0.1

    max_s = float(np.sum(np.max(saving_ext, axis=1)))
    if max_s <= 0:
        return [FULL_RANK] * num_steps, 0

    n_bins = min(int(max_s / DISC) + 2, 100000)
    target_bin = int(target_saving / DISC)

    dp = np.full(n_bins, INF)
    choice = [[[] for _ in range(n_bins)] for _ in range(2)]
    dp[0] = 0.0
    cur = 0

    for t in range(num_steps):
        nd = np.full(n_bins, INF)
        nxt = 1 - cur
        for ri in range(num_ranks + 1):
            s = saving_ext[t, ri]
            c = cost_ext[t, ri]
            sb = int(round(s / DISC))
            r = all_ranks[ri] if ri < len(all_ranks) else FULL_RANK
            if sb == 0:
                for j in range(n_bins):
                    if dp[j] + c < nd[j]:
                        nd[j] = dp[j] + c
                        choice[nxt][j] = choice[cur][j] + [r]
            elif sb > 0:
                for j in range(sb, n_bins):
                    if dp[j - sb] + c < nd[j]:
                        nd[j] = dp[j - sb] + c
                        choice[nxt][j] = choice[cur][j - sb] + [r]
        dp = nd
        cur = nxt

    bj, bc = -1, INF
    for j in range(min(target_bin, n_bins - 1), n_bins):
        if dp[j] < bc:
            bc = dp[j]
            bj = j
    if bj < 0:
        for j in range(n_bins - 1, -1, -1):
            if dp[j] < INF:
                bj = j
                break
    if bj >= 0 and len(choice[cur][bj]) == num_steps:
        return choice[cur][bj], bj * DISC
    return [FULL_RANK] * num_steps, 0


def knapsack_dp_flops(cost_table, flops_saving_per_rank, total_full_flops,
                       num_steps, target_saving_ratio, candidate_ranks=None):
    """FLOPs-based DP. Hardware-agnostic.

    Args:
        flops_saving_per_rank: dict {rank: saving_per_step_flops}
        total_full_flops: full FLOPs for one step.
        target_saving_ratio: fraction to save (0-1).
    """
    if candidate_ranks is None:
        candidate_ranks = CANDIDATE_RANKS

    num_ranks = len(candidate_ranks)
    target_saving = total_full_flops * num_steps * target_saving_ratio

    all_ranks = list(candidate_ranks) + [FULL_RANK]
    cost_ext = np.zeros((num_steps, num_ranks + 1))
    saving_ext = np.zeros((num_steps, num_ranks + 1))
    cost_ext[:, :num_ranks] = cost_table

    for ri, rank in enumerate(candidate_ranks):
        saving_ext[:, ri] = flops_saving_per_rank[rank]

    INF = 1e18
    max_saving_per_step = max(flops_saving_per_rank.values())
    DISC = max_saving_per_step / 1000
    if DISC <= 0:
        return [FULL_RANK] * num_steps, 0

    max_s = max_saving_per_step * num_steps
    n_bins = min(int(max_s / DISC) + 2, 50000)
    target_bin = int(target_saving / DISC)

    dp = np.full(n_bins, INF)
    choice = [[[] for _ in range(n_bins)] for _ in range(2)]
    dp[0] = 0.0
    cur = 0

    for t in range(num_steps):
        nd = np.full(n_bins, INF)
        nxt = 1 - cur
        for ri in range(num_ranks + 1):
            s = saving_ext[t, ri]
            c = cost_ext[t, ri]
            sb = int(round(s / DISC))
            r = all_ranks[ri] if ri < len(all_ranks) else FULL_RANK
            if sb == 0:
                for j in range(n_bins):
                    if dp[j] + c < nd[j]:
                        nd[j] = dp[j] + c
                        choice[nxt][j] = choice[cur][j] + [r]
            elif sb > 0:
                for j in range(sb, n_bins):
                    if dp[j - sb] + c < nd[j]:
                        nd[j] = dp[j - sb] + c
                        choice[nxt][j] = choice[cur][j - sb] + [r]
        dp = nd
        cur = nxt

    bj, bc = -1, INF
    for j in range(min(target_bin, n_bins - 1), n_bins):
        if dp[j] < bc:
            bc = dp[j]
            bj = j
    if bj < 0:
        for j in range(n_bins - 1, -1, -1):
            if dp[j] < INF:
                bj = j
                break
    if bj >= 0 and len(choice[cur][bj]) == num_steps:
        return choice[cur][bj], bj * DISC
    return [FULL_RANK] * num_steps, 0


def coeff_dp(cost_table, saving_table, full_latency_ms, num_steps,
             target_speedup, coeff=1.0, candidate_ranks=None):
    """GITS-style coeff DP. coeff weights future cost.

    V[j][k] = cost[j][i] + coeff × V[i][k-1]
    coeff > 1 → protect later steps (compress early; better for audio)
    coeff < 1 → discount later steps (compress late; better for images)
    """
    if candidate_ranks is None:
        candidate_ranks = CANDIDATE_RANKS

    num_ranks = len(candidate_ranks)
    all_ranks = list(candidate_ranks) + [FULL_RANK]

    # coeff-weighted cost per step
    weighted_cost = np.zeros_like(cost_table)
    for t in range(num_steps):
        weighted_cost[t] = cost_table[t] * (coeff ** t)

    cost_ext = np.zeros((num_steps, num_ranks + 1))
    saving_ext = np.zeros((num_steps, num_ranks + 1))
    cost_ext[:, :num_ranks] = weighted_cost
    saving_ext[:, :num_ranks] = saving_table

    target_saving = full_latency_ms * (1 - 1.0 / target_speedup)

    INF = 1e18
    DISC = 0.1
    max_s = float(np.sum(np.max(saving_ext, axis=1)))
    if max_s <= 0:
        return [FULL_RANK] * num_steps, 0

    n_bins = min(int(max_s / DISC) + 2, 100000)
    target_bin = int(target_saving / DISC)

    dp = np.full(n_bins, INF)
    choice = [[[] for _ in range(n_bins)] for _ in range(2)]
    dp[0] = 0.0
    cur = 0

    for t in range(num_steps):
        nd = np.full(n_bins, INF)
        nxt = 1 - cur
        for ri in range(num_ranks + 1):
            s = saving_ext[t, ri]
            c = cost_ext[t, ri]
            sb = int(round(s / DISC))
            r = all_ranks[ri] if ri < len(all_ranks) else FULL_RANK
            if sb == 0:
                for j in range(n_bins):
                    if dp[j] + c < nd[j]:
                        nd[j] = dp[j] + c
                        choice[nxt][j] = choice[cur][j] + [r]
            elif sb > 0:
                for j in range(sb, n_bins):
                    if dp[j - sb] + c < nd[j]:
                        nd[j] = dp[j - sb] + c
                        choice[nxt][j] = choice[cur][j - sb] + [r]
        dp = nd
        cur = nxt

    bj, bc = -1, INF
    for j in range(min(target_bin, n_bins - 1), n_bins):
        if dp[j] < bc:
            bc = dp[j]
            bj = j
    if bj < 0:
        for j in range(n_bins - 1, -1, -1):
            if dp[j] < INF:
                bj = j
                break
    if bj >= 0 and len(choice[cur][bj]) == num_steps:
        actual_saving = bj * DISC
        actual_sp = full_latency_ms / (full_latency_ms - actual_saving) if actual_saving < full_latency_ms else 999
        return choice[cur][bj], actual_sp
    return [FULL_RANK] * num_steps, 1.0


# ============================================================
# FLOPs computation
# ============================================================
def compute_flops_saving(all_targets, candidate_ranks=None):
    """Compute per-layer FLOPs savings.

    Returns:
        total_full_flops: total FLOPs for one step.
        flops_saving_per_rank: {rank: saving_per_step}.
    """
    if candidate_ranks is None:
        candidate_ranks = CANDIDATE_RANKS

    total_full = 0
    flops_per_rank = {r: 0 for r in candidate_ranks}

    for m in all_targets:
        M, N = m.out_features, m.in_features
        full_flops = M * N
        total_full += full_flops
        for r in candidate_ranks:
            rc = min(r, min(M, N))
            lr_flops = rc * (M + N)
            flops_per_rank[r] += (full_flops - lr_flops)

    return total_full, flops_per_rank


# ============================================================
# Sample saving
# ============================================================
def save_sample(output, model_type, path):
    """Save a generated result to file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if model_type in IMAGE_MODELS:
        if hasattr(output, 'images'):
            output.images[0].save(path)
        else:
            output.save(path)
    else:
        import soundfile as sf
        if hasattr(output, 'audios'):
            audio = output.audios[0]
        else:
            audio = output
        if torch.is_tensor(audio):
            audio = audio.cpu().float().numpy()
        audio = audio.squeeze()
        if audio.ndim == 1:
            audio = audio[:, None]
        elif audio.ndim >= 2 and audio.shape[0] < audio.shape[-1]:
            audio = audio.T
        sr = MODEL_CONFIGS[model_type].get('sample_rate', 44100)
        sf.write(path, audio, sr, subtype='FLOAT')


# ============================================================
# ============================================================
def load_a2v2(model_type):
    f = os.path.join(RESULTS_DIR, "a2v2", model_type, "cost_table.json")
    if not os.path.isfile(f):
        raise FileNotFoundError("cost table not found: %s. Run the LRAE calibration first." % f)
    with open(f) as fh:
        d = json.load(fh)
    # verify rank list consistency
    if d['candidate_ranks'] != CANDIDATE_RANKS:
        print("WARNING: cost-table ranks %s != backbones.py %s" % (d['candidate_ranks'], CANDIDATE_RANKS))
    return d


def get_best_cost(data, model_type):
    """Select the best cost per model: image → gits_l2, audio → noise_pred_l2."""
    if model_type in IMAGE_MODELS:
        return np.array(data['gits_l2_table']), 'gits_l2'
    else:
        return np.array(data['noise_pred_l2_table']), 'noise_pred_l2'


# ============================================================
# Timing utilities
# ============================================================
def measure_latency(pipe, core, all_targets, model_type, rank, device,
                    warmup=None, repeats=None):
    """CUDA-event timing. Returns (core_ms, pipe_ms, step_times_ms)."""
    if warmup is None:
        warmup = TIMING_WARMUP
    if repeats is None:
        repeats = TIMING_REPEATS

    prompt = ("a photo of a cat sitting on a table" if model_type in IMAGE_MODELS
              else "birds chirping in the morning")

    all_step_times = []
    all_pipe_times = []

    for run_idx in range(warmup + repeats):
        # set rank
        if rank >= FULL_RANK:
            for m in all_targets:
                m.use_full_weight = True
        else:
            for m in all_targets:
                rc = max(m.structural_min_rank, min(int(rank), m.max_rank_threshold))
                m._Vh_view = m.Vh_scaled[:rc, :]
                m._U_T_view = m.U_scaled_T[:rc, :]
                m.current_rank = rc
                m.use_full_weight = False

        cuda_events = []

        def make_pre(rank_val):
            def f(module, args, kwargs):
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                cuda_events.append((s, e))
                s.record()
                # re-apply rank (other hooks may change it)
                if rank_val >= FULL_RANK:
                    for m in all_targets:
                        m.use_full_weight = True
                else:
                    for m in all_targets:
                        rc = max(m.structural_min_rank, min(int(rank_val), m.max_rank_threshold))
                        m._Vh_view = m.Vh_scaled[:rc, :]
                        m._U_T_view = m.U_scaled_T[:rc, :]
                        m.current_rank = rc
                        m.use_full_weight = False
            return f

        def make_post():
            def f(module, args, kwargs, output):
                if cuda_events:
                    cuda_events[-1][1].record()
            return f

        h_pre = core.register_forward_pre_hook(make_pre(rank), with_kwargs=True)
        h_post = core.register_forward_hook(make_post(), with_kwargs=True)

        pipe_s = torch.cuda.Event(enable_timing=True)
        pipe_e = torch.cuda.Event(enable_timing=True)

        kw = get_gen_kwargs(model_type, prompt, device, run_idx)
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
    arr = np.array([st[:min_len] for st in all_step_times])
    step_median = np.median(arr, axis=0)
    core_med = float(np.median(arr.sum(axis=1)))
    pipe_med = float(np.median(all_pipe_times))
    return core_med, pipe_med, step_median.tolist()


def swap_scheduler(pipe, scheduler_name):
    """Swap the pipeline scheduler. Returns the original scheduler for restore."""
    import diffusers
    original = pipe.scheduler
    sched_cls = getattr(diffusers, scheduler_name, None)
    if sched_cls is None:
        print("  WARNING: scheduler '%s' not found" % scheduler_name)
        return None
    try:
        pipe.scheduler = sched_cls.from_config(original.config)
        print("  Scheduler → %s" % scheduler_name)
        return original
    except Exception as e:
        print("  WARNING: scheduler swap failed: %s" % e)
        return None


def load_legacy_cost_table(model_type, result_name='4k_dev_cost'):
    """Load a cost table from legacy analysis results, if present."""
    f = os.path.join(REPO_ROOT, "analysis", "new_results",
                     result_name, model_type, "cost_table.json")
    if not os.path.isfile(f):
        return None
    with open(f) as fh:
        return json.load(fh)


def load_legacy_saving(model_type, min_rank=64):
    """Load the saving table from legacy results. Keeps ranks >= min_rank only."""
    d = load_legacy_cost_table(model_type)
    if d is None:
        return None, 0
    all_ranks = d.get('candidate_ranks', CANDIDATE_RANKS)
    mask = [i for i, r in enumerate(all_ranks) if r >= min_rank]
    saving = np.array(d['saving_table'])[:, mask]
    return saving, d['full_latency_ms']


# ============================================================
# Visualization utilities
# ============================================================
def plot_schedule_bar(ax, schedule, ylim=256*1.3):
    """Draw a schedule as a color-coded bar chart."""
    num_steps = len(schedule)
    colors = [RANK_COLORS.get(r, '#E0E0E0') for r in schedule]
    heights = [r if r < FULL_RANK else 0 for r in schedule]
    ax.bar(range(num_steps), heights, color=colors, width=1.0, edgecolor='none')
    for t, r in enumerate(schedule):
        if r >= FULL_RANK:
            ax.axvspan(t - 0.5, t + 0.5, color='#F5F5F5', zorder=0)
    ax.set_ylim(0, ylim)
    ax.tick_params(labelsize=5)


def schedule_summary(schedule, num_steps):
    """Classify a schedule as an EARLY/LATE/MIX pattern."""
    lr_steps = [t for t in range(num_steps) if schedule[t] < FULL_RANK]
    n_lr = len(lr_steps)
    if n_lr == 0:
        return 'FULL', 0
    early = sum(1 for t in lr_steps if t < num_steps * 0.33)
    late = sum(1 for t in lr_steps if t >= num_steps * 0.66)
    if late > early:
        pos = 'LATE'
    elif early > late:
        pos = 'EARLY'
    else:
        pos = 'MIX'
    return pos, n_lr
