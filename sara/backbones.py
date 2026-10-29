"""Shared backbone utilities (Sec. 3): pipeline setup with SVD patching,
calibration/eval prompt loading, scheduler info, tangent/deviation utilities,
sample saving and latency measurement.

Inputs: model configs from sara.model_config, SVD caches under CACHE_DIR,
datasets under DATA_DIR. Outputs: shared helpers imported by the top-level scripts.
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
ACCEL_MODELS = ["stable-audio", "sd3", "sdxl", "tangoflux"]

# Timing settings
TIMING_WARMUP = 5
TIMING_REPEATS = 10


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
    cache_path = os.path.join(cache_dir, f"svd_cache_{model_type}_r{max_rank}.pt")
    # If the cache file is missing, patch_layers builds it fresh and saves it to
    # cache_path. No silent fallback to another rank's cache: that would mask
    # max_rank/schedule mismatches.

    patch_layers(pipe, max_rank=max_rank, min_rank=2, cache_path=cache_path)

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
# Deviation (GITS)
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
