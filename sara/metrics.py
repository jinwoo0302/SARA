"""Quality metrics used by evaluate.py.

Protocols:
  - Audio: stable-audio-metrics reference code
    - FAD: OpenL3, sr=44100, content_type='env', hop=0.5
    - CLAP: LAION-CLAP 630k-audioset-fusion-best.pt
    - KLD: PaSST (hear21passt), collect='mean', NOT_IN_AUDIOCAPS excluded
    - Reference: stable-audio-metrics/examples/audiocaps.py

  - Image: DeepCache/InstaFlow/Rectified Diffusion protocol
    - FID: clean-fid, COCO-2017 val reference (5000 images)
    - CLIP: ViT-B/32 (openai/clip-vit-base-patch32)

Usage:
  from sara.metrics import compute_audio_metrics, compute_image_metrics
"""
import os
import sys
import json
import numpy as np
import torch

# ─── Paths ───
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.environ.get("SARA_DATA", os.path.join(REPO_ROOT, "data"))
METRICS_DIR = os.path.join(REPO_ROOT, "stable-audio-metrics")

AUDIOCAPS_REF_WAV = os.path.join(DATA_DIR, "audiocaps", "waveforms", "test")
AUDIOCAPS_CSV = os.path.join(METRICS_DIR, "load", "audiocaps-test.csv")
KLD_REF_PATH = os.path.join(METRICS_DIR, "load", "passt_kld",
    "audiocaps-test__collectmean__reference_probabilities.pkl")
COCO_DIR = os.path.join(DATA_DIR, "coco2017")
COCO_VAL_DIR = os.path.join(COCO_DIR, "val2017")
COCO_ANN_PATH = os.path.join(COCO_DIR, "annotations", "captions_val2017.json")

# AudioCaps IDs that could not be downloaded (from the official examples/audiocaps.py)
NOT_IN_AUDIOCAPS = [
    'gQMTOKsCIyk', '9HVgYs8OOLc', 'WHRnyGXcdy8', 'hFCmq9pCBbM', 'D9GHUPGWsV0',
    'fmEft49sPfE', 'OTLtzk0W4zg', 'ZNEZLlDVgrE', 'HUwXtfYRFwk', 'g0l8ArPOTvA',
    'orgwzt45ojE', '1oOYqBroWoA', 'lYhwCRX2wNc', '31WGUPOYS5g', 'XIooZl1QdM4',
    'vEWmHtiznF8', 'c0IggDOisOo', 'lTJLvSvjUZk', 'QoEal_hKz4Q', 'xnVqvc7N7Po',
    'YqYCDis3EUA', 'PtW0cZVprJQ', 'Yk274Wr5iIE', '3n05BjV7r7M', 'NDaVSIJaXVs',
    'Ep72tyiL3as', 'cK2kSVR1d2o', 't3VFlDiEKgY', 'jPayI-MTnag', 'cr0GiZr0TNY',
    '-mhFGevxLUg', 'QARuiRtfy-k', 'A2mcp0N__7U', 'qWYncqPSy9A', 'OmmPaIAXN0s',
    'GSHcgY6ATkQ', '2GehEKSOgc8', 'S_3aeOvniZc', '3IguMJkqpl4', '2bq2lc3DLwM',
    '0UJtGcoPYa0', 'Q3vkJMVMbC8', 'hhSqQN1Ou68', '7-HCqJFwHoI', '5eSRL3PRHzo',
    'bmEF-c-M174', 'zFzPOsOKog4', 'SNIaYhri76w', 'hpDltmawxIM', 'ram-QPKSQYc',
    'zEM94PH29VQ', '_w2pA1VeB40', 'rgrmLLhxoCQ', '1OyEgzXCkYE', 'NtQiduPRiRg',
    '8BPTQO_cx7E', '4bUL_ttiOdw', 'pPLisQ_QXxw', 'NX0gR9Eebp0', 'yau2WIRkxb8',
    'XP1L5k-Zxro', 'B-gTt3_rceQ', '2ItTq2JShdU', '7WkB6pflr6o', '77nElZGi5NU',
    '404cD3bVXDc', 'ITP7tMt1BDg', 'qPYwp1K4sZE', 'jso1tv-zG-E', 'PuLuZ_TXv-0',
    'MSziND26UTA', 'eJCaRgf1M20', 'cN-oYKd-M4E', 'ETb9EIQOMAA', '4_Cak7gvly4',
    'MOxddxW5PXs', 'Af4a-9rcnP0', 'BrPFQDr99Gg', '9XqkKuTqEOM', '5rh5-MCjqq8',
    'nuZEAuAl8hQ', '3iLGu2Omgrw', 'vsy1IpYmrSY', 'q46VXJ6JN9M', 'XL8JV9qXGLE',
    'Lh0UmwRgA7s', 'EQVWhHmT_cE', 'Z7yDwpdGelM', 'dvY_HUaRgW8', 'baThGFuiYys',
    'awxrHOpt-sE', '3kBlVLkN0zo', 'mVjub3o_IxE', 'RNBoH2LHQEM',
]


# ─── Audio Metrics ───

def compute_audio_metrics(gen_dir, model_type, id2text=None):
    """
    Compute audio metrics (FAD + CLAP + KLD).

    Args:
        gen_dir: directory of generated wav files
        model_type: 'stable-audio', 'tangoflux'
        id2text: {wav_filename_without_ext: caption} dict. None skips CLAP.

    Returns:
        dict with FAD, CLAP, KLD keys.

    Official settings (stable-audio-metrics/examples/audiocaps.py):
        FAD: sr=44100, content_type='env', hop=0.5, AudioCaps test reference
        CLAP: 630k-audioset-fusion-best.pt
        KLD: PaSST, collect='mean', no_ids=NOT_IN_AUDIOCAPS
    """
    if METRICS_DIR not in sys.path:
        sys.path.insert(0, METRICS_DIR)
    from src import clap_score as clap_mod, openl3_fd as fad_mod, passt_kld as kld_mod

    sr = 44100
    result = {}

    # 1. FAD (OpenL3)
    print(f"  FAD (channels=1, sr={sr})...")
    try:
        # channels=1, channels1 NPZ, no batching — matches the reference protocol
        ref_npz = os.path.join(METRICS_DIR, "load", "openl3_fd",
            "audiocaps-test__channels1__44100__openl3env__openl3hopsize0.5__batchFalse.npz")
        fad = fad_mod.openl3_fd(
            eval_path=gen_dir,
            load_ref_embeddings=ref_npz,
            channels=1,
            samplingrate=sr,
            content_type='env',
            openl3_hop_size=0.5)
        result["FAD"] = float(fad)
    except Exception as e:
        print(f"    FAD error: {e}")
        result["FAD"] = -1.0

    # 2. CLAP
    if id2text:
        print(f"  CLAP ({len(id2text)} texts)...")
        try:
            clap = clap_mod.clap_score(id2text, gen_dir, audio_files_extension='.wav')
            result["CLAP"] = float(clap)
        except Exception as e:
            print(f"    CLAP error: {e}")
            result["CLAP"] = -1.0
    else:
        result["CLAP"] = -1.0

    # 3. KLD
    print(f"  KLD...")
    try:
        import pandas as pd
        df = pd.read_csv(AUDIOCAPS_CSV)
        yt_to_acid = dict(zip(df['youtube_id'], df['audiocap_id']))

        # map wav filenames to audiocap_ids
        wav_files = [f for f in os.listdir(gen_dir) if f.endswith('.wav')]
        acid_ids = []
        for wf in wav_files:
            wid = wf.replace('.wav', '')
            ytid = wid[1:] if wid.startswith('Y') else wid
            if ytid in yt_to_acid:
                acid_ids.append(yt_to_acid[ytid])

        # convert NOT_IN_AUDIOCAPS to audiocap_ids
        no_ids = df[df['youtube_id'].isin(NOT_IN_AUDIOCAPS)]['audiocap_id'].tolist()

        if acid_ids:
            # symlink as audiocap_id.wav in a temp directory
            import tempfile
            tmp_dir = tempfile.mkdtemp()
            for wf in wav_files:
                wid = wf.replace('.wav', '')
                ytid = wid[1:] if wid.startswith('Y') else wid
                if ytid in yt_to_acid:
                    acid = yt_to_acid[ytid]
                    src = os.path.join(gen_dir, wf)
                    dst = os.path.join(tmp_dir, f"{acid}.wav")
                    if not os.path.exists(dst):
                        os.symlink(os.path.abspath(src), dst)

            kld = kld_mod.passt_kld(
                ids=acid_ids,
                eval_path=tmp_dir,
                load_ref_probabilities=KLD_REF_PATH,
                no_ids=no_ids,
                collect='mean')
            result["KLD"] = float(kld)

            import shutil
            shutil.rmtree(tmp_dir)
        else:
            result["KLD"] = -1.0
    except Exception as e:
        print(f"    KLD error: {e}")
        result["KLD"] = -1.0

    return result


# ─── Image Metrics ───

def compute_image_metrics(gen_dir):
    """
    Compute image metrics (FID + CLIP Score).

    Args:
        gen_dir: directory of generated png files

    Returns:
        dict with FID, CLIP keys.

    Official settings (DeepCache/InstaFlow/Rectified Diffusion protocol):
        FID: clean-fid, COCO-2017 val 5000 reference
        CLIP: ViT-B/32 (openai/clip-vit-base-patch32)
    """
    result = {}

    # 1. FID (clean-fid)
    print(f"  FID (clean-fid, COCO val)...")
    try:
        from cleanfid import fid as cleanfid
        fid_val = cleanfid.compute_fid(gen_dir, COCO_VAL_DIR)
        result["FID"] = float(fid_val)
    except Exception as e:
        print(f"    FID error: {e}")
        result["FID"] = -1.0

    # 1b. KID (unbiased — for small-n reproduction checks)
    #     FID is biased upward for small n, so KID is preferred when n ≪ 5000.
    #     cleanfid's kernel_distance auto-adjusts the subset size to
    #     min(n_gen, n_ref, 1000), so no extra configuration is needed.
    print(f"  KID (clean-fid, unbiased)...")
    try:
        from cleanfid import fid as cleanfid
        result["KID"] = float(cleanfid.compute_kid(gen_dir, COCO_VAL_DIR))
    except Exception as e:
        print(f"    KID error: {e}")

    # 2. CLIP Score (ViT-B/32)
    print(f"  CLIP Score (ViT-B/32)...")
    try:
        from torchmetrics.multimodal import CLIPScore
        from PIL import Image

        clip_metric = CLIPScore(
            model_name_or_path="openai/clip-vit-base-patch32"
        ).to("cuda")

        with open(COCO_ANN_PATH) as f:
            coco = json.load(f)
        id2cap = {}
        for ann in coco["annotations"]:
            img_id = ann["image_id"]
            if img_id not in id2cap:
                id2cap[img_id] = ann["caption"]

        count = 0
        for fname in sorted(os.listdir(gen_dir)):
            if not fname.endswith(".png"):
                continue
            try:
                img_id = int(fname.replace(".png", "").split("_")[-1])
            except ValueError:
                continue
            if img_id not in id2cap:
                continue
            img = Image.open(os.path.join(gen_dir, fname)).convert("RGB")
            img_t = torch.tensor(np.array(img)).permute(2, 0, 1).unsqueeze(0).to("cuda")
            clip_metric.update(img_t, [id2cap[img_id]])
            count += 1

        if count > 0:
            result["CLIP"] = float(clip_metric.compute().item())
        else:
            result["CLIP"] = -1.0
        print(f"    {count} images evaluated")
    except Exception as e:
        print(f"    CLIP error: {e}")
        result["CLIP"] = -1.0

    return result
