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
    "flux-klein": {
        "model_id": "black-forest-labs/FLUX.2-klein-4B",
        "default_steps": 50,
        "sample_rate": None,
        "length_param": None,
        "guidance_scale": 1.0,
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
}

# ============================================================
# ============================================================
ALL_MODELS = list(MODEL_CONFIGS.keys())
AUDIO_MODELS = ["stable-audio","tangoflux", "audioldm2"]
IMAGE_MODELS = ["sd3", "sdxl", "pixart-sigma", "flux-klein"]

LABELS = {
    "stable-audio": "Stable Audio Open",
    "tangoflux": "TangoFlux",
    "sd3": "SD3-medium", "sdxl": "SDXL", "pixart-sigma": "PixArt-Sigma",
    "flux-klein": "FLUX-Klein",
    "audioldm2": "AudioLDM2",
}

COLORS = {
    "stable-audio": "#2196F3", 
    "tangoflux": "#4CAF50",
    "sd3": "#E91E63", "sdxl": "#9C27B0", "pixart-sigma": "#00BCD4",
    "flux-klein": "#FF5722",
    "audioldm2": "#3F51B5",
}


# ============================================================
# ============================================================
def load_pipeline(model_type, device="cuda"):
    m_cfg = MODEL_CONFIGS[model_type]
    model_id = m_cfg["model_id"]
    print(f">>> Loading {model_type} ({model_id})...")

    if model_type == "stable-audio":
        from diffusers import StableAudioPipeline
        pipe = StableAudioPipeline.from_pretrained(model_id, torch_dtype=torch.float16).to(device)
        return pipe, pipe.transformer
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
    elif model_type == "flux-klein":
        from diffusers import Flux2KleinPipeline
        pipe = Flux2KleinPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
        ).to(device)
        return pipe, pipe.transformer
    elif model_type == "audioldm2":
        from diffusers import AudioLDM2Pipeline
        pipe = AudioLDM2Pipeline.from_pretrained(model_id, torch_dtype=torch.float16).to(device)
        return pipe, pipe.unet
    else:
        raise ValueError(f"Unknown model_type: {model_type}")