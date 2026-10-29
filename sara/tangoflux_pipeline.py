import torch
import torch.nn as nn
import numpy as np
from typing import Union, List


class TangoFluxSVDPipeline(nn.Module):
    """Thin sampling wrapper around the official TangoFlux model.

    Exposes a diffusers-like __call__ so SARA's forward pre/post hooks on the
    transformer can control ranks per step. Returns the decoded audio tensor.
    """

    def __init__(self, tangoflux_model, tango_inference):
        super().__init__()
        self.model = tangoflux_model
        self.tango_inference = tango_inference
        self.transformer = self.model.transformer
        self.scheduler = self.model.noise_scheduler

    @torch.no_grad()
    def __call__(
        self,
        prompt: Union[str, List[str]],
        num_inference_steps=25,
        guidance_scale=4.5,
        duration=10,
        seed=42,
        num_samples_per_prompt=1,
        **kwargs,  # safely ignore extra kwargs (mode, rank_strategy, ...)
    ):
        device = self.transformer.device

        # 1. seeding
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)

        # 2. preprocessing and text encoding
        if not isinstance(prompt, list):
            prompt = [prompt]
        bsz = num_samples_per_prompt
        classifier_free_guidance = guidance_scale > 1.0

        duration_tensor = torch.tensor([duration], device=device)
        duration_hidden_states = self.model.encode_duration(duration_tensor)

        if classifier_free_guidance:
            encoder_hidden_states, boolean_encoder_mask = self.model.encode_text_classifier_free(
                prompt, num_samples_per_prompt=num_samples_per_prompt
            )
            model_bsz = 2 * bsz
            duration_hidden_states = duration_hidden_states.repeat(model_bsz, 1, 1)
        else:
            encoder_hidden_states, boolean_encoder_mask = self.model.encode_text(
                prompt, num_samples_per_prompt=num_samples_per_prompt
            )
            model_bsz = bsz

        # pooled text projection
        mask_expanded = boolean_encoder_mask.unsqueeze(-1).expand_as(encoder_hidden_states)
        masked_data = torch.where(mask_expanded, encoder_hidden_states,
                                  torch.tensor(float("nan"), device=device))
        pooled = torch.nanmean(masked_data, dim=1)
        pooled_projection = self.model.fc(pooled)

        # concatenate text and duration conditioning
        encoder_hidden_states = torch.cat([encoder_hidden_states, duration_hidden_states], dim=1)

        # 3. scheduler and latents
        sigmas_lin = np.linspace(1.0, 1 / num_inference_steps, num_inference_steps)
        self.scheduler.set_timesteps(num_inference_steps=num_inference_steps,
                                     device=device, sigmas=sigmas_lin)
        timesteps = self.scheduler.timesteps

        latents = torch.randn(bsz, self.model.audio_seq_len, 64).to(device)
        txt_ids = torch.zeros(model_bsz, encoder_hidden_states.shape[1], 3).to(device)
        audio_ids = (torch.arange(self.model.audio_seq_len)
                     .unsqueeze(0).unsqueeze(-1).repeat(model_bsz, 1, 3).to(device))

        # 4. denoising loop — SARA hooks act on each transformer forward
        for i, t in enumerate(timesteps):
            latents_input = torch.cat([latents] * 2) if classifier_free_guidance else latents

            noise_pred = self.transformer(
                hidden_states=latents_input,
                timestep=torch.tensor([t / 1000], device=device),
                guidance=None,
                pooled_projections=pooled_projection,
                encoder_hidden_states=encoder_hidden_states,
                txt_ids=txt_ids,
                img_ids=audio_ids,
                return_dict=False,
            )[0]

            if classifier_free_guidance:
                noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)

            latents = self.scheduler.step(noise_pred, t, latents).prev_sample

        # 5. slice the valid audio region and decode with the VAE
        # (220 latent frames correspond to duration=10s)
        latents = latents[:, :220, :]

        with torch.no_grad():
            # (B, L, C) -> (B, C, L) transpose required by the VAE
            audio_tensor = self.tango_inference.vae.decode(latents.transpose(2, 1)).sample
            audio_tensor = torch.clamp(audio_tensor, -1.0, 1.0)

        # 6. return the audio tensor only
        return audio_tensor
