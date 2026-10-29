import torch

# ============================================================
# Model Configs
# ============================================================
MODEL_CONFIGS = {
    "stable-audio": {
        "model_id": "stabilityai/stable-audio-open-1.0",
        "default_steps": 100,
        "sample_rate": 44100,
        "length_param": "audio_end_in_s",
        "guidance_scale": 7.0,
        "is_diffusers": True
    },
    "audioldm2": {
        "model_id": "cvssp/audioldm2",
        "default_steps": 100,
        "sample_rate": 16000,
        "length_param": "audio_length_in_s",
        "guidance_scale": 3.5,
        "is_diffusers": True
    },
    "tangoflux": {
        "model_id": "declare-lab/TangoFlux",
        "default_steps": 50,
        "sample_rate": 44100,
        "length_param": "duration",
        "guidance_scale": 4.5,
        "is_diffusers": False
    },
    "sd3": {
        "model_id": "stabilityai/stable-diffusion-3-medium-diffusers",
        "default_steps": 28,
        "sample_rate": None,
        "length_param": None,
        "guidance_scale": 7.0,
        "is_diffusers": True
    },
    # --- additional models ---
    "audioldm2-large": {
        "model_id": "cvssp/audioldm2-large",
        "default_steps": 100,
        "sample_rate": 16000,
        "length_param": "audio_length_in_s",
        "guidance_scale": 3.5,
        "is_diffusers": True
    },
    "sdxl": {
        "model_id": "stabilityai/stable-diffusion-xl-base-1.0",
        "default_steps": 25,
        "sample_rate": None,
        "length_param": None,
        "guidance_scale": 7.5,
        "is_diffusers": True
    },
    "pixart-sigma": {
        "model_id": "PixArt-alpha/PixArt-Sigma-XL-2-1024-MS",
        "default_steps": 20,
        "sample_rate": None,
        "length_param": None,
        "guidance_scale": 4.5,
        "is_diffusers": True
    },
    "flux-dev": {
        "model_id": "black-forest-labs/FLUX.1-dev",
        "default_steps": 50,
        "sample_rate": None,
        "length_param": None,
        "guidance_scale": 3.5,
        "is_diffusers": True
    },
    "flux-klein": {
        "model_id": "black-forest-labs/FLUX.2-klein-base-4B",
        "default_steps": 50,
        "sample_rate": None,
        "length_param": None,
        "guidance_scale": 4.0,
        "is_diffusers": True
    },
}

# ============================================================
# Common constants
# ============================================================
ALL_MODELS = list(MODEL_CONFIGS.keys())
AUDIO_MODELS = ["stable-audio", "audioldm2", "tangoflux", "audioldm2-large"]
IMAGE_MODELS = ["sd3", "sdxl", "pixart-sigma", "flux-dev", "flux-klein"]

LABELS = {
    "stable-audio": "Stable Audio Open", "audioldm2": "AudioLDM2",
    "tangoflux": "TangoFlux", "audioldm2-large": "AudioLDM2-Large",
    "sd3": "SD3-medium", "sdxl": "SDXL", "pixart-sigma": "PixArt-Sigma",
    "flux-dev": "FLUX.1-dev", "flux-klein": "FLUX.2-klein-base-4B",
}

COLORS = {
    "stable-audio": "#2196F3", "audioldm2": "#FF9800",
    "tangoflux": "#4CAF50", "audioldm2-large": "#FF5722",
    "sd3": "#E91E63", "sdxl": "#9C27B0", "pixart-sigma": "#00BCD4",
    "flux-dev": "#795548", "flux-klein": "#FF5722",
}


# ============================================================
# Shared load_pipeline
# ============================================================
def load_pipeline(model_type, device="cuda"):
    """Pipeline loader shared by all scripts."""
    m_cfg = MODEL_CONFIGS[model_type]
    model_id = m_cfg["model_id"]
    print(f">>> Loading {model_type} ({model_id})...")

    if model_type == "stable-audio":
        from diffusers import StableAudioPipeline
        pipe = StableAudioPipeline.from_pretrained(model_id, torch_dtype=torch.float16).to(device)
        return pipe, pipe.transformer
    elif model_type in ("audioldm2", "audioldm2-large"):
        from diffusers import AudioLDM2Pipeline
        pipe = AudioLDM2Pipeline.from_pretrained(model_id, torch_dtype=torch.float16).to(device)
        return pipe, pipe.unet
    elif model_type == "tangoflux":
        from pipe.tangoflux import TangoFluxSVDPipeline
        from tangoflux import TangoFluxInference
        ti = TangoFluxInference(name=model_id, device=device)
        pipe = TangoFluxSVDPipeline(ti.model, ti).to(device)
        return pipe, ti.model.transformer
    elif model_type == "sd3":
        from diffusers import StableDiffusion3Pipeline
        pipe = StableDiffusion3Pipeline.from_pretrained(model_id, torch_dtype=torch.float16).to(device)
        return pipe, pipe.transformer
    elif model_type == "sdxl":
        from diffusers import StableDiffusionXLPipeline
        pipe = StableDiffusionXLPipeline.from_pretrained(model_id, torch_dtype=torch.float16).to(device)
        return pipe, pipe.unet
    elif model_type == "pixart-sigma":
        from diffusers import PixArtSigmaPipeline
        pipe = PixArtSigmaPipeline.from_pretrained(model_id, torch_dtype=torch.float16).to(device)
        return pipe, pipe.transformer
    elif model_type == "flux-dev":
        from diffusers import FluxPipeline
        pipe = FluxPipeline.from_pretrained(model_id, torch_dtype=torch.float16)
        pipe.enable_model_cpu_offload()
        return pipe, pipe.transformer
    elif model_type == "flux-klein":
        # FLUX.2 Klein-base-4B: rectified flow, MMDiT dual(5) + single(20) = 25 blocks.
        # transformer 3.876B (bf16 7.75GB) + Qwen3 text enc 4.022B (bf16 8GB) + VAE 0.084B.
        # cpu_offload hooks do not stay device-synced with the _Vh_view slices of
        # SARA-patched layers -> disabled. Instead, move manually after loading:
        # once patching is done, pipe.to(device) moves everything to GPU at once.
        # Patching is fast if the SVD cache (casvd_cache_flux-klein_r256.pt, 771MB) exists.
        from diffusers import Flux2KleinPipeline
        pipe = Flux2KleinPipeline.from_pretrained(model_id, torch_dtype=torch.bfloat16)
        # Returned on CPU. The caller must call pipe.to(device) manually after setup.
        return pipe, pipe.transformer
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
