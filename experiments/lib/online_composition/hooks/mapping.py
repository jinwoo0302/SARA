import torch

MODEL_TARGET_MAPPING = {
    # Audio Models
    "StableAudioPipeline": ["attn", "ff"],
    "AudioLDM2Pipeline": ["to_q", "to_k", "to_v", "ff.net"],
    "TangoFluxSVDPipeline": ["attn", "ff", "proj_mlp", "proj_out"],
    "MusicGenPipeline": ["attn", "mlp"],
    
    "StableDiffusion3Pipeline": ["attn", "ff", "mlp"],
    "StableDiffusionPipeline": ["attn", "ff"],
    "StableDiffusionXLPipeline": ["attn", "ff"],
    "PixArtSigmaPipeline": ["attn", "ff"],
    "FluxPipeline": ["attn", "ff", "mlp"],
    # FLUX.2 Klein (dual block: attn + ff/ff_context, single block: attn containing to_qkv_mlp_proj + to_out)
    "Flux2KleinPipeline": ["attn", "ff"],
    "Flux2Pipeline": ["attn", "ff"],

    "default": ["attn", "ff", "mlp"]
}


def get_target_modules(pipe_or_model) -> list:
    class_name = pipe_or_model.__class__.__name__
    
    if class_name in MODEL_TARGET_MAPPING:
        print(f">>> [Mapping] Recognized Pipeline: '{class_name}'. Using target modules: {MODEL_TARGET_MAPPING[class_name]}")
        return MODEL_TARGET_MAPPING[class_name]
    else:
        print(f">>> [Mapping] Unknown Pipeline: '{class_name}'. Falling back to default modules: {MODEL_TARGET_MAPPING['default']}")
        return MODEL_TARGET_MAPPING["default"]