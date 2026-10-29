import torch

# ─────────────────────────────────────────────────────────────────────────
# Target-module keyword mapping per pipeline class name
#
# Principle (SARA target-layer classification):
#   - SARA SVD targets = layers inside transformer blocks (Class D) only
#   - skipped:
#     - Class A: embeddings (timestep, vocab) — SVD breaks their semantics
#     - Class B: conditioning projections — run once per step + risk of semantic loss
#     - Class C: input/output projections outside blocks — run once per step + critical mapping
#
# Substring matching can cause side effects (e.g. the 'proj_out' keyword for
# TangoFlux also matches the outer FluxTransformer2DModel.proj_out). In that case
# EXCLUDE_TOP_LEVEL_KEYS explicitly lists the top-level (outside-transformer)
# attribute names so that patch_layers skips them.
# ─────────────────────────────────────────────────────────────────────────

MODEL_TARGET_MAPPING = {
    # Audio Models
    "StableAudioPipeline": ["attn", "ff"],
    "AudioLDM2Pipeline": ["to_q", "to_k", "to_v", "ff.net"],
    # TangoFlux: FLUX-style hybrid (double MMDiT + single DiT).
    # proj_mlp + proj_out of the single blocks added (Class D, 36 layers).
    # The outer FluxTransformer2DModel.proj_out (Class C, 1 layer) is excluded via EXCLUDE_TOP_LEVEL_KEYS.
    "TangoFluxSVDPipeline": ["attn", "ff", "proj_mlp", "proj_out"],
    "MusicGenPipeline": ["attn", "mlp"],

    # Vision Models
    "StableDiffusion3Pipeline": ["attn", "ff"],   # 'mlp' keyword matches nothing (= noop), removed for simplicity
    "StableDiffusionPipeline": ["attn", "ff"],
    "StableDiffusionXLPipeline": ["attn", "ff"],
    "PixArtSigmaPipeline": ["attn", "ff"],
    "FluxPipeline": ["attn", "ff", "proj_mlp", "proj_out"],
    "Flux2KleinPipeline": ["attn", "ff"],
    "Flux2Pipeline": ["attn", "ff"],

    "default": ["attn", "ff"]
}

# Top-level attribute names (direct attributes of the transformer, i.e. layer names with no '.').
# If a name matches this list exactly, patch_layers skips it.
# -> Prevents the side effect of the TangoFlux/FLUX 'proj_out' keyword also matching the outer
#    FluxTransformer2DModel.proj_out. 'transformer_blocks.X.proj_out' inside blocks is
#    unaffected (it contains a '.').
MODEL_EXCLUDE_TOP_LEVEL_KEYS = {
    "TangoFluxSVDPipeline": ["proj_out"],   # FluxTransformer2DModel.proj_out (outer, Class C, 1024->64)
    "FluxPipeline":         ["proj_out"],
}


def get_target_modules(pipe_or_model) -> list:
    """
    Returns the list of target-layer keywords to patch, based on the class
    name of the given pipeline or model instance.
    """
    class_name = pipe_or_model.__class__.__name__

    if class_name in MODEL_TARGET_MAPPING:
        print(f">>> [Mapping] Recognized Pipeline: '{class_name}'. Using target modules: {MODEL_TARGET_MAPPING[class_name]}")
        return MODEL_TARGET_MAPPING[class_name]
    else:
        print(f">>> [Mapping] Unknown Pipeline: '{class_name}'. Falling back to default modules: {MODEL_TARGET_MAPPING['default']}")
        return MODEL_TARGET_MAPPING["default"]


def get_exclude_top_level_keys(pipe_or_model) -> list:
    """Skip list of top-level attribute names. Usually used to exclude outer Class C layers such as proj_out."""
    class_name = pipe_or_model.__class__.__name__
    return MODEL_EXCLUDE_TOP_LEVEL_KEYS.get(class_name, [])
