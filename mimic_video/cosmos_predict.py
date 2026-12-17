from __future__ import annotations

import os
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import torch
import torch.nn.functional as F
from torch import cat, Tensor, tensor
from torch.nn import Module
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

import einx
from einops import rearrange, repeat

from transformers import T5EncoderModel, T5TokenizerFast, T5Config

from torch_einops_utils import (
    shape_with_replace,
    masked_mean,
    pad_right_at_dim_to,
    device_dtype,
    unfreeze
)
from torch_einops_utils.shape import shape, size

from mimic_video.utils import (
    exists,
    default,
    check_import,
    logit_normal_sample,
    normalize_timestep,
    resolve_video_frames_mask,
    apply_fixed_prefix_mask,
    load_lora_adapter,
    ensure_lora_model,
    TINY_T5_CONFIG
)

# constants

TINY_TRANSFORMER_CONFIG = dict(
    in_channels = 16,
    out_channels = 16,
    num_attention_heads = 1,
    attention_head_dim = 16,
    mlp_ratio = 1.0,
    text_embed_dim = 32,
    adaln_lora_dim = 32,
    patch_size = (1, 2, 2),
    max_size = (4, 16, 16),
    extra_pos_embed_type = None,
    concat_padding_mask = False,
)

TINY_VAE_CONFIG = dict(
    in_channels = 3,
    out_channels = 3,
    latent_channels = 16,
    encoder_block_out_channels = (8, 16),
    decode_block_out_channels = (8, 16),
    temporal_compression_ratio = 4,
    spatial_compression_ratio = 4,
    num_layers = 1,
    attention_resolutions = (),
    resolution = 64,
)

REAL_TRANSFORMER_CONFIG = dict(
    in_channels = 16,
    out_channels = 16,
    num_attention_heads = 32,
    attention_head_dim = 128,
    mlp_ratio = 4.0,
    text_embed_dim = 1024,
    patch_size = (1, 2, 2),
    max_size = (128, 240, 240),
    extra_pos_embed_type = 'learnable',
    concat_padding_mask = False,
)

REAL_VAE_CONFIG = dict(
    in_channels = 3,
    out_channels = 3,
    latent_channels = 16,
    encoder_block_out_channels = (128, 256, 512, 512),
    decode_block_out_channels = (256, 512, 512, 512),
    temporal_compression_ratio = 8,
    spatial_compression_ratio = 8,
)

REAL_T5_CONFIG = dict(
    vocab_size = 32128,
    d_model = 1024,
    d_kv = 64,
    d_ff = 2048,
    num_layers = 12,
    num_heads = 16,
)

# main class

class CosmosPredictWrapper(Module):
    def __init__(
        self,
        model_name: str = 'nvidia/Cosmos-1.0-Diffusion-7B-Video2World',
        extract_layers: int | list[int] | None = None,
        random_weights: bool = False,
        tiny: bool = False,
        normalize = lambda t: (t - 0.5) * 2.0,
        extract_layer: int | None = None,
        lora_path: str | None = None,
        video_time_sample_mu: float = 0.,
        video_time_sample_sigma: float = 1.,
        train_fixed_video_prefix: bool = False,
        train_fixed_video_prefix_max_delay: int | None = None
    ):
        super().__init__()
        extract_layers = default(default(extract_layers, extract_layer), 19)
        self.extract_layers = [extract_layers] if isinstance(extract_layers, int) else extract_layers
        self.return_list = isinstance(extract_layers, list)

        self.hook_handles = []
        self.cached_hidden_states = []

        err = '`diffusers` must be installed for the Cosmos wrapper - `pip install "diffusers>=0.32"`'
        check_import('diffusers', (0, 32, 0), err)
        check_import('diffusers.models.transformers.transformer_cosmos', None, err)
        check_import('diffusers.models.autoencoders.autoencoder_kl_cosmos', None, err)

        if random_weights:
            self._init_random_weights(tiny = tiny)
        else:
            self._init_pretrained(model_name)

        self.dim_latent = self.transformer.config.num_attention_heads * self.transformer.config.attention_head_dim
        self.normalize = normalize

        if exists(lora_path):
            self.load_lora(lora_path)

        self.video_time_sample_mu = video_time_sample_mu
        self.video_time_sample_sigma = video_time_sample_sigma

        self.train_fixed_video_prefix = train_fixed_video_prefix
        self.train_fixed_video_prefix_max_delay = train_fixed_video_prefix_max_delay

        if random_weights:
            latents_mean = torch.zeros(1, self.vae_latent_channels, 1, 1, 1)
            latents_std = torch.ones(1, self.vae_latent_channels, 1, 1, 1)
        else:
            latents_mean = rearrange(tensor(self.vae.config.latents_mean[:self.vae_latent_channels]), 'c -> 1 c 1 1 1')
            latents_std = rearrange(tensor(self.vae.config.latents_std[:self.vae_latent_channels]), 'c -> 1 c 1 1 1')

        self.register_buffer('latents_mean', latents_mean, persistent = False)
        self.register_buffer('latents_std', latents_std, persistent = False)

        self._register_hook()

    @property
    def device(self):
        return next(self.parameters()).device

    def _init_pretrained(self, model_name: str):
        from diffusers import CosmosVideoToWorldPipeline

        pipeline = CosmosVideoToWorldPipeline.from_pretrained(model_name)
        self.vae = pipeline.vae
        self.transformer = pipeline.transformer
        self.text_encoder = pipeline.text_encoder
        self.tokenizer = pipeline.tokenizer

        self.vae_temporal_compression_ratio = self.vae.config.temporal_compression_ratio
        self.vae_spatial_compression_ratio = self.vae.config.spatial_compression_ratio
        self.vae_latent_channels = self.vae.config.latent_channels
        del pipeline

    def _init_random_weights(self, tiny: bool = False):
        from diffusers.models.transformers.transformer_cosmos import CosmosTransformer3DModel
        from diffusers.models.autoencoders.autoencoder_kl_cosmos import AutoencoderKLCosmos

        config_t = TINY_TRANSFORMER_CONFIG if tiny else REAL_TRANSFORMER_CONFIG
        config_v = TINY_VAE_CONFIG if tiny else REAL_VAE_CONFIG
        config_t5 = TINY_T5_CONFIG if tiny else REAL_T5_CONFIG

        num_layers = max(2 if tiny else 28, *(layer + 1 for layer in self.extract_layers))

        self.transformer = CosmosTransformer3DModel(num_layers = num_layers, **config_t)
        self.vae = AutoencoderKLCosmos(**config_v)
        self.text_encoder = T5EncoderModel(T5Config(**config_t5))
        self.tokenizer = T5TokenizerFast.from_pretrained('google-t5/t5-small')

        self.vae_temporal_compression_ratio = config_v['temporal_compression_ratio']
        self.vae_spatial_compression_ratio = config_v['spatial_compression_ratio']
        self.vae_latent_channels = config_v['latent_channels']

    def _register_hook(self):
        for layer_index in self.extract_layers:
            target = self.transformer.transformer_blocks[layer_index]
            self.hook_handles.append(
                target.register_forward_hook(lambda _m, _i, out: self.cached_hidden_states.append(out.detach().cpu()))
            )

    def load_lora(self, lora_path: str):
        self.transformer = load_lora_adapter(self.transformer, lora_path)

    def encode_latents(self, videos: Tensor, device = None) -> Tensor:
        device = default(device, self.device)
        videos = rearrange(self.normalize(videos), 'b t c h w -> b c t h w').to(device)
        latents = self.vae.encode(videos).latent_dist.sample()
        return (latents - self.latents_mean.to(latents)) / self.latents_std.to(latents)

    def encode_text(self, prompts = None, prompt_token_ids = None, batch: int = 1, device = None) -> Tensor:
        device = default(device, self.device)

        if exists(prompt_token_ids):
            text_inputs = dict(input_ids = prompt_token_ids.to(device))
        else:
            if isinstance(prompts, str):
                prompts = [prompts] * batch

            text_inputs = self.tokenizer(
                default(prompts, [''] * batch),
                return_tensors = 'pt',
                padding = True,
                truncation = True,
                max_length = 512
            ).to(device)

        encoder_states = self.text_encoder(**text_inputs)
        return getattr(encoder_states, 'last_hidden_state', encoder_states)

    @torch.no_grad()
    def sample_flow_trajectory(
        self,
        latents: Tensor,
        encoder_states: Tensor,
        target_tau: float = 1.0,
        steps: int = 10,
        num_prefix_frames: int = 0
    ) -> None:
        batch_size, total_frames = shape(latents, 'b c f ... -> b f')

        def make_dense_time(t_value):
            ts = torch.zeros((batch_size, 1, total_frames, 1, 1), **device_dtype(latents, device = self.device))
            ts[:, :, num_prefix_frames:] = t_value
            return ts

        if target_tau >= 1.0 - 1e-4:
            self.cached_hidden_states.clear()
            self.transformer(
                hidden_states = latents,
                encoder_hidden_states = encoder_states,
                timestep = make_dense_time(999),
                return_dict = False
            )
            return

        # euler ode solve over future latents only

        timesteps = torch.linspace(1.0, target_tau, steps + 1, device = self.device)
        curr_latents = latents.clone()

        for t_curr, t_next in zip(timesteps[:-1], timesteps[1:]):
            dt = t_next - t_curr

            self.cached_hidden_states.clear()

            velocity = self.transformer(
                hidden_states = curr_latents,
                encoder_hidden_states = encoder_states,
                timestep = make_dense_time(t_curr) * 1000,
                return_dict = False
            )[0]

            curr_latents[:, :, num_prefix_frames:] += velocity[:, :, num_prefix_frames:] * dt

        # final pass at target_tau to extract hidden states

        self.cached_hidden_states.clear()

        self.transformer(
            hidden_states = curr_latents,
            encoder_hidden_states = encoder_states,
            timestep = make_dense_time(target_tau) * 1000,
            return_dict = False
        )

    def forward(
        self,
        videos: Tensor,
        prompts: str | list[str] | None = None,
        prompt_token_ids: Tensor | None = None,
        timestep: float | Tensor | None = None,
        predict_num_future_latents = 0, # future frames to predict at inference (prefix fixed at T = 0, future at T = 1)
        video_flow_target_tau: float = 1.0,
        inference_steps: int = 10,
        video_frames_mask = None,       # (b, f) | (f,) bool - latent frames attended to by the action tower (kept clean during training)
        context_frames = 0              # shorthand for the leading `context_frames` frames (in pixels)
    ) -> Tensor | list[Tensor]:
        batch = size(videos, '[b] ...')
        self.cached_hidden_states.clear()

        encoder_states = self.encode_text(prompts, prompt_token_ids, batch = batch)
        latents = self.encode_latents(videos)
        num_latent_frames = size(latents, 'b c [f] ...')

        video_frames_mask = resolve_video_frames_mask(
            batch,
            num_latent_frames,
            self.vae_temporal_compression_ratio,
            context_frames = context_frames,
            video_frames_mask = video_frames_mask,
            device = self.device
        )

        # `predict_num_future_latents > 0` differentiates inference from training

        is_inference = predict_num_future_latents > 0

        if not is_inference:
            timestep = normalize_timestep(timestep, batch, self.device)
            noise = torch.randn_like(latents)
            padded_timestep = repeat(timestep, 'b -> b 1 f 1 1', f = num_latent_frames)

            # train-time fixed video prefixing (analogous to train-time RTC - https://arxiv.org/abs/2512.05964)

            if self.training and self.train_fixed_video_prefix:
                padded_timestep, _ = apply_fixed_prefix_mask(padded_timestep, self.train_fixed_video_prefix_max_delay)

            if exists(video_frames_mask):
                frame_mask = rearrange(video_frames_mask, 'b f -> b 1 f 1 1')
                padded_timestep = einx.where('b 1 f 1 1, , b 1 f 1 1 -> b 1 f 1 1', frame_mask, 0., padded_timestep)

            noisy_latents = torch.lerp(latents, noise, padded_timestep)

            self.transformer(
                hidden_states = noisy_latents,
                encoder_hidden_states = encoder_states,
                timestep = padded_timestep * 1000,
                return_dict = False
            )
        else:
            pred_shape = shape_with_replace(latents, {2: predict_num_future_latents})
            starting_latents = cat((latents, torch.randn(pred_shape, device = latents.device)), dim = 2)

            self.sample_flow_trajectory(
                latents = starting_latents,
                encoder_states = encoder_states,
                target_tau = video_flow_target_tau,
                steps = inference_steps,
                num_prefix_frames = num_latent_frames
            )

        hiddens = self.cached_hidden_states[:len(self.extract_layers)]
        out = hiddens if self.return_list else hiddens[0]

        if exists(video_frames_mask):
            context_mask = self.get_context_mask(hiddens[0], latents, video_frames_mask)
            return out, context_mask

        return out

    def get_context_mask(
        self,
        hidden: Tensor,
        latents: Tensor,
        video_frames_mask: Tensor
    ) -> Tensor:
        seq_len = size(hidden, 'b [n] d')
        latent_height, latent_width = shape(latents, 'b c f h w -> h w')

        p_h, p_w = self.transformer.config.patch_size[1], self.transformer.config.patch_size[2]
        rows_per_frame = (latent_height // p_h) * (latent_width // p_w)

        context_mask = repeat(video_frames_mask, 'b f -> b (f r)', r = rows_per_frame)
        return pad_right_at_dim_to(context_mask, seq_len, dim = -1, value = False) # mask out appended future frames at inference

    def finetune(
        self,
        dataset,
        save_path: str = 'cosmos-lora-adapter',
        batch_size: int = 1,
        lr: float = 1e-4,
        epochs: int = 1,
        mu: float = 0.0,
        sigma: float = 1.0,
        lora_config = None,
        accelerator = None,
        unfreeze_transformer: bool = False,
        train_fixed_video_prefix_max_delay: int = 0
    ):
        from accelerate import Accelerator

        if not exists(accelerator):
            accelerator = Accelerator()

        device = accelerator.device

        self.transformer = ensure_lora_model(self.transformer, lora_config)
        self.transformer.train()

        if unfreeze_transformer:
            unfreeze(self.transformer)

        dataloader = DataLoader(dataset, batch_size = batch_size, shuffle = True)
        optimizer = torch.optim.AdamW(self.transformer.parameters(), lr = lr)

        self.transformer, self.vae, self.text_encoder, optimizer, dataloader = accelerator.prepare(
            self.transformer, self.vae, self.text_encoder, optimizer, dataloader
        )

        for epoch in range(epochs):
            pbar = tqdm(dataloader, desc = f'Epoch {epoch}', disable = not accelerator.is_local_main_process)

            for videos, texts in pbar:
                self.cached_hidden_states.clear()

                batch = size(videos, '[b] ...')

                with torch.no_grad():
                    latents = self.encode_latents(videos, device = device)

                    if isinstance(texts, (list, tuple)) and isinstance(texts[0], str):
                        encoder_states = self.encode_text(prompts = list(texts), batch = batch, device = device)
                    else:
                        encoder_states = self.encode_text(prompt_token_ids = texts, batch = batch, device = device)

                ts = logit_normal_sample((batch,), mu = mu, sigma = sigma, device = device)
                noise = torch.randn_like(latents)

                frames = size(latents, 'b c [f] ...')
                padded_ts = repeat(ts, 'b -> b 1 f 1 1', f = frames)
                loss_mask = None

                if train_fixed_video_prefix_max_delay > 0:
                    padded_ts, prefix_mask = apply_fixed_prefix_mask(padded_ts, train_fixed_video_prefix_max_delay)
                    loss_mask = ~prefix_mask

                noisy_latents = torch.lerp(latents, noise, padded_ts)
                flow_target = noise - latents

                pred = self.transformer(
                    hidden_states = noisy_latents,
                    encoder_hidden_states = encoder_states,
                    timestep = padded_ts * 1000,
                    return_dict = False
                )[0]

                loss = F.mse_loss(pred, flow_target, reduction = 'none')
                loss = masked_mean(loss, loss_mask)

                accelerator.backward(loss)
                optimizer.step()
                optimizer.zero_grad()

                pbar.set_postfix(loss = loss.item())

        accelerator.wait_for_everyone()

        if accelerator.is_main_process:
            accelerator.unwrap_model(self.transformer).save_pretrained(save_path)

# cosmos 2.5 wrapper

class Cosmos2_5PredictWrapper(CosmosPredictWrapper):
    def __init__(
        self,
        model_name: str = 'nvidia/Cosmos-Predict2.5-2B',
        **kwargs
    ):
        super().__init__(
            model_name = model_name,
            **kwargs
        )
