from __future__ import annotations

import math
import os
import warnings

os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import torch
import torch.nn.functional as F
from torch import cat, stack, tensor, nn, Tensor
from torch.nn import Module
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

import einx
from einops import rearrange, repeat

from torch_einops_utils import (
    shape_with_replace,
    masked_mean,
    temp_eval,
    exclusive_cumsum,
    pad_left_at_dim,
    pad_right_at_dim_to,
    pad_or_truncate_at_dim,
    pad_at_dim_to_multiple,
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

MINIMAX_H3_VIDEO_TAG = 0
MINIMAX_H3_TEXT_TAG = 1
MINIMAX_H3_AUDIO_TAG = 2

MINIMAX_H3_TEXT_ENCODER_LAYER = 50

MINIMAX_H3_FPS = 24
MINIMAX_H3_IMAGENET_MEAN = (0.485, 0.456, 0.406)
MINIMAX_H3_IMAGENET_STD = (0.229, 0.224, 0.225)

MINIMAX_H3_AUDIO_SAMPLING_RATE = 32000
MINIMAX_H3_AUDIO_LATENTS_PER_SECOND = 40
MINIMAX_H3_AUDIO_CHANNELS = 2

_ROPE_FRAME_RESCALE = 5.0 / 3.0
_ROPE_FRAMES_PER_LATENT = (1, 4, 4, 4, 4)
_ROPE_SPATIAL_SCALE = 32

TINY_TRANSFORMER_CONFIG = dict(
    num_attention_heads = 2,
    attention_head_dim = 16,
    hidden_size = 32,
    num_refiner_layers = 1,
    ffn_dim = 64,
    in_channels = 24,
    audio_in_channels = 32,
    patch_size = (1, 2, 2),
    text_dim = 32,
    freq_dim = 32,
    time_embed_hidden_dim = 32,
    time_embed_dim = 32,
    rope_freq_dim = 2,
    rope_theta = 10000.,
    norm_eps = 1e-5,
    qk_norm_eps = 1e-5,
    final_norm_eps = 1e-5,
)

TINY_VAE_CONFIG = dict(
    in_channels = 3,
    out_channels = 3,
    latent_channels = 24,
    block_out_channels = (8, 16, 32),
    layers_per_block = 1,
    spatial_downsample_factors = (2, 2, 1),
    temporal_downsample_factors = (1, 2, 1),
    norm_num_groups = 4,
    norm_eps = 1e-6,
    decoder_num_layers = 1,
    decoder_num_attention_heads = 1,
    decoder_attention_head_dim = 8,
    decoder_num_register_tokens = 1,
    decoder_ffn_mult = 2,
    decoder_rope_theta = 100.,
    decoder_rope_dim_ratio = 0.75,
    decoder_norm_eps = 1e-5,
    clip_length = 17,
    token_drop = 3,
    latents_mean = (0.,) * 24,
    latents_std = (1.,) * 24,
)

TINY_AUDIO_VAE_CONFIG = dict(
    encoder_dim = 8,
    encoder_rates = (2, 4, 4, 5, 5),
    latent_dim = 32,
    latent_channels = 32,
    num_attention_heads = 1,
    decoder_dim = 128,
    decoder_rates = (5, 5, 2, 2, 2, 2, 2),
    decoder_kernel_sizes = (9, 9, 4, 4, 4, 4, 4),
    resblock_kernel_sizes = (3, 7, 11),
    resblock_dilation_sizes = ((1, 3, 5), (1, 3, 5), (1, 3, 5)),
    sampling_rate = 32000,
    latents_mean = [0.] * 32,
    latents_std = [1.] * 32,
)

REAL_T5_CONFIG = dict(
    vocab_size = 32128,
    d_model = 1024,
    d_kv = 64,
    d_ff = 2048,
    num_layers = 4,
    num_heads = 16,
)

def imagenet_normalize(t: Tensor) -> Tensor:
    mean = rearrange(tensor(MINIMAX_H3_IMAGENET_MEAN, **device_dtype(t)), 'c -> 1 c 1 1 1')
    std = rearrange(tensor(MINIMAX_H3_IMAGENET_STD, **device_dtype(t)), 'c -> 1 c 1 1 1')
    return (t - mean) / std

# main class

class MiniMaxH3PredictWrapper(Module):
    def __init__(
        self,
        model_name: str = 'MiniMaxAI/MiniMax-H3',
        extract_layers: int | list[int] | None = None,
        random_weights: bool = False,
        tiny: bool = False,
        normalize = imagenet_normalize,
        extract_layer: int | None = None,
        lora_path: str | None = None,
        dtype: torch.dtype | None = None,
        video_time_sample_mu: float = 0.,
        video_time_sample_sigma: float = 1.,
        train_fixed_video_prefix: bool = False,
        train_fixed_video_prefix_max_delay: int | None = None
    ):
        super().__init__()
        extract_layers = default(default(extract_layers, extract_layer), 24)
        self.extract_layers = [extract_layers] if isinstance(extract_layers, int) else extract_layers
        self.return_list = isinstance(extract_layers, list)

        self.hook_handles = []
        self.cached_hidden_states = []
        self._current_extract_indices = None

        self.random_weights = random_weights

        err = '`diffusers` must be installed from main branch for MiniMax H3 wrapper - `pip install "diffusers@git+https://github.com/huggingface/diffusers.git"`'
        check_import('diffusers', (0, 32, 0), err)
        check_import('diffusers.models.transformers.transformer_minimax_h3', None, err)
        check_import('diffusers.models.autoencoders.autoencoder_kl_minimax_h3', None, err)
        check_import('diffusers.models.autoencoders.autoencoder_kl_minimax_h3_audio', None, err)

        if random_weights:
            self._init_random_weights(tiny = tiny)
        else:
            self._init_pretrained(model_name, dtype = dtype)

        self.normalize = normalize
        self.dim_latent = self.transformer.config.hidden_size
        self.patch_size = tuple(self.transformer.config.patch_size)

        self.vae_latent_channels = self.vae.config.latent_channels
        self.vae_spatial_compression_ratio = self.vae.spatial_compression_ratio
        self.vae_temporal_compression_ratio = self.vae.temporal_compression_ratio
        self.audio_latent_channels = self.transformer.config.audio_in_channels
        self.canvas_multiple = self.vae_spatial_compression_ratio * self.patch_size[2]

        self.video_tag = MINIMAX_H3_VIDEO_TAG
        self.text_tag = MINIMAX_H3_TEXT_TAG
        self.audio_tag = MINIMAX_H3_AUDIO_TAG
        self.audio_channels = MINIMAX_H3_AUDIO_CHANNELS

        # audio vae

        from diffusers.models.autoencoders.autoencoder_kl_minimax_h3_audio import AutoencoderKLMiniMaxH3Audio

        if random_weights:
            self.audio_vae = AutoencoderKLMiniMaxH3Audio(**TINY_AUDIO_VAE_CONFIG) if tiny else None
        else:
            self.audio_vae = AutoencoderKLMiniMaxH3Audio.from_pretrained(model_name, subfolder = 'audio_vae', **self._load_kwargs)

        self.audio_sampling_rate = self.audio_vae.config.sampling_rate if exists(self.audio_vae) else MINIMAX_H3_AUDIO_SAMPLING_RATE
        self.audio_hop_length = self.audio_vae.hop_length if exists(self.audio_vae) else None

        if exists(self.audio_vae):
            audio_mean = default(self.audio_vae.config.latents_mean, (0.,) * self.audio_latent_channels)
            audio_std = default(self.audio_vae.config.latents_std, (1.,) * self.audio_latent_channels)
            self.register_buffer('audio_latents_mean', rearrange(tensor(audio_mean), 'c -> 1 c 1'), persistent = False)
            self.register_buffer('audio_latents_std', rearrange(tensor(audio_std), 'c -> 1 c 1'), persistent = False)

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

    def _init_pretrained(self, model_name: str, dtype: torch.dtype | None = None):
        from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import AutoencoderKLMiniMaxH3
        from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Transformer3DModel
        from transformers import Qwen3VLForConditionalGeneration, Qwen2TokenizerFast, Qwen3VLProcessor

        check_import('transformers', (4, 55, 0), '`transformers` must be recent enough for Qwen3-VL conditioner of MiniMax H3 wrapper - `pip install -U transformers`')

        self._load_kwargs = dict(torch_dtype = dtype) if exists(dtype) else dict()

        self.vae = AutoencoderKLMiniMaxH3.from_pretrained(model_name, subfolder = 'vae', **self._load_kwargs)
        self.transformer = MiniMaxH3Transformer3DModel.from_pretrained(model_name, subfolder = 'transformer', **self._load_kwargs)
        self.text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(model_name, subfolder = 'text_encoder', **self._load_kwargs)
        self.tokenizer = Qwen2TokenizerFast.from_pretrained(model_name, subfolder = 'tokenizer')
        self.processor = Qwen3VLProcessor.from_pretrained(model_name, subfolder = 'processor')

        self.text_encoder_layer = MINIMAX_H3_TEXT_ENCODER_LAYER
        self.text_proj = nn.Identity()

        num_layers = self.text_encoder.config.text_config.num_hidden_layers
        assert num_layers > self.text_encoder_layer, f'MiniMax-H3 conditions on layer {self.text_encoder_layer} of Qwen3-VL conditioner, but loaded model only has {num_layers} layers'

    def _init_random_weights(self, tiny: bool = False):
        from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import AutoencoderKLMiniMaxH3
        from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Transformer3DModel
        from transformers import T5EncoderModel, T5TokenizerFast, T5Config

        self._load_kwargs = dict()

        config_t = TINY_TRANSFORMER_CONFIG if tiny else dict()
        config_v = TINY_VAE_CONFIG if tiny else dict()
        config_t5 = TINY_T5_CONFIG if tiny else REAL_T5_CONFIG

        num_layers = max(4 if tiny else 50, *(layer + 1 for layer in self.extract_layers))

        self.transformer = MiniMaxH3Transformer3DModel(num_layers = num_layers, **config_t)
        self.vae = AutoencoderKLMiniMaxH3(**config_v)
        self.text_encoder = T5EncoderModel(T5Config(**config_t5))
        self.text_proj = nn.Linear(self.text_encoder.config.d_model, self.transformer.config.text_dim)
        self.tokenizer = T5TokenizerFast.from_pretrained('google-t5/t5-small')
        self.processor = None
        self.text_encoder_layer = None

    def _register_hook(self):
        for layer_index in self.extract_layers:
            target = self.transformer.transformer_blocks[layer_index]
            self.hook_handles.append(
                target.register_forward_hook(
                    lambda _m, _i, out: self.cached_hidden_states.append(out[:, self._current_extract_indices].detach().cpu())
                )
            )

    def load_lora(self, lora_path: str):
        self.transformer = load_lora_adapter(self.transformer, lora_path)

    # video, text, and audio encoding

    def encode_video_latents(self, videos: Tensor, device = None, warn_chunk_size: bool = False) -> tuple[Tensor, int]:
        device = default(device, self.device)
        videos = self.normalize(rearrange(videos, 'b t c h w -> b c t h w').to(device))

        num_frames = size(videos, 'b c [t] h w')
        videos, _ = pad_at_dim_to_multiple(videos, self.canvas_multiple, dim = -2)
        videos, _ = pad_at_dim_to_multiple(videos, self.canvas_multiple, dim = -1)

        if warn_chunk_size and not self.random_weights and num_frames % 17 != 5:
            warnings.warn(f'MiniMax H3 video vae encodes 17n + 5 frames at a time, but {num_frames} frames were given - the last chunk will be padded')

        latents = self.vae.encode(videos).latent_dist.sample()
        latents = (latents - self.latents_mean.to(latents)) / self.latents_std.to(latents)
        return latents, num_frames

    def _encode_text(self, prompts: list[str] | None = None, prompt_token_ids: Tensor | None = None):
        device = self.device

        if self.random_weights:
            if exists(prompt_token_ids):
                input_ids = prompt_token_ids.to(device)
            else:
                input_ids = self.tokenizer(prompts, return_tensors = 'pt', padding = True, truncation = True, max_length = 512).input_ids.to(device)

            hiddens = self.text_proj(self.text_encoder(input_ids = input_ids).last_hidden_state)
            return hiddens, torch.ones(size(hiddens, 'b [n] ...'), dtype = torch.long, device = device)

        if exists(prompt_token_ids):
            ids_list = [ids.tolist() for ids in prompt_token_ids]
            input_ids = prompt_token_ids.to(device)
        else:
            pad_id = default(self.tokenizer.pad_token_id, 151643)
            ids_list = [self.tokenizer(prompt, add_special_tokens = False)['input_ids'] or [pad_id] for prompt in prompts]
            max_len = max(len(ids) for ids in ids_list)
            ids_list = [ids + [pad_id] * (max_len - len(ids)) for ids in ids_list]
            input_ids = tensor(ids_list, dtype = torch.long, device = device)

        if hasattr(self.processor, 'create_mm_token_type_ids'):
            mm_token_type_ids = tensor(self.processor.create_mm_token_type_ids(ids_list), dtype = torch.long, device = device)
        else:
            mm_token_type_ids = torch.zeros_like(input_ids)

        outputs = self.text_encoder.model(
            input_ids = input_ids,
            attention_mask = torch.ones_like(input_ids),
            mm_token_type_ids = mm_token_type_ids,
            use_cache = False,
            output_hidden_states = True
        )

        hiddens = outputs.hidden_states[self.text_encoder_layer]
        return hiddens, torch.ones(size(hiddens, 'b [n] ...'), dtype = torch.long, device = device)

    def _audio_latent_num_frames(self, num_frames: int) -> int:
        return int(round(num_frames / MINIMAX_H3_FPS * MINIMAX_H3_AUDIO_LATENTS_PER_SECOND))

    def _encode_audio(self, audio: Tensor, num_audio_latents: int) -> Tensor:
        assert exists(self.audio_vae), 'audio given but no audio vae available'

        if audio.ndim == 2:
            audio = rearrange(audio, 'b s -> b 1 s')

        batch, channels = shape(audio, 'b ch s -> b ch')
        assert channels == self.audio_channels, f'audio must have {self.audio_channels} channels, but got {channels} - convert mono to stereo before passing into the wrapper'

        num_samples = num_audio_latents * self.audio_hop_length
        audio = pad_or_truncate_at_dim(audio, num_samples, dim = -1)

        posterior = self.audio_vae.encode(rearrange(audio, 'b ch s -> (b ch) 1 s'), return_dict = False)[0]
        latents = posterior.mode().float()
        latents = (latents - self.audio_latents_mean.to(latents)) / self.audio_latents_std.to(latents)

        return rearrange(latents, '(b ch) c n -> b (ch n) c', b = batch, ch = channels)

    # 3D MM-RoPE position grids and packed sequence layout

    def _spatial_position_grid(self, dim: int, patch: int, sqrt_area: float) -> Tensor:
        n = dim // patch
        ratio = dim / sqrt_area
        left = (1.0 - ratio) / 2.0
        return (left + torch.arange(n, dtype = torch.float64) * (ratio / n)) * _ROPE_SPATIAL_SCALE

    def _temporal_position_grid(self, num_latent_frames: int, origin: float) -> Tensor:
        spans = tensor(
            [_ROPE_FRAME_RESCALE * _ROPE_FRAMES_PER_LATENT[i % len(_ROPE_FRAMES_PER_LATENT)] for i in range(num_latent_frames)],
            dtype = torch.float64
        )
        return origin + exclusive_cumsum(spans)

    def _frame_position_grid(self, latent_height: int, latent_width: int, patch_h: int, patch_w: int) -> tuple[Tensor, Tensor]:
        sqrt_area = math.sqrt(latent_height * latent_width)
        height_grid = self._spatial_position_grid(latent_height, patch_h, sqrt_area)
        width_grid = self._spatial_position_grid(latent_width, patch_w, sqrt_area)
        grid = rearrange(stack(torch.meshgrid(height_grid, width_grid, indexing = 'ij'), dim = -1), 'h w d -> (h w) d')
        return grid, width_grid

    def _build_layout(self, text_token_tags: Tensor, num_latent_frames: int, latent_height: int, latent_width: int, num_audio_latents: int = 0):
        device = self.device
        patch_h, patch_w = self.patch_size[1], self.patch_size[2]
        rows_per_frame = (latent_height // patch_h) * (latent_width // patch_w)

        num_text = size(text_token_tags, '[n] ...')
        num_audio = num_audio_latents * self.audio_channels
        num_video = num_latent_frames * rows_per_frame
        seq_len = num_text + num_audio + num_video

        audio_start = num_text
        video_start = audio_start + num_audio

        position_ids = torch.zeros(seq_len, 3, dtype = torch.float64)
        position_ids[:num_text, 0] = torch.arange(num_text, dtype = torch.float64)

        frame_grid, width_grid = self._frame_position_grid(latent_height, latent_width, patch_h, patch_w)

        if num_audio > 0:
            audio_time = float(num_text) + torch.arange(num_audio_latents, dtype = torch.float64)
            audio_slice = slice(audio_start, video_start)
            position_ids[audio_slice, 0] = audio_time.repeat(self.audio_channels)
            position_ids[audio_slice, 2] = cat((
                torch.full((num_audio_latents,), float(width_grid[0]), dtype = torch.float64),
                torch.full((num_audio - num_audio_latents,), float(width_grid[-1]), dtype = torch.float64)
            ))

        video_pos = torch.empty(num_latent_frames, rows_per_frame, 3, dtype = torch.float64)
        video_pos[..., 0] = rearrange(self._temporal_position_grid(num_latent_frames, float(num_text)), 'f -> f 1')
        video_pos[..., 1:] = rearrange(frame_grid, 'r d -> 1 r d')
        position_ids[video_start:] = rearrange(video_pos, 'f r d -> (f r) d')

        text_indices = torch.arange(num_text, device = device)
        audio_indices = torch.arange(audio_start, video_start, device = device)
        video_indices = torch.arange(video_start, seq_len, device = device)

        token_tags = torch.empty(seq_len, dtype = torch.long, device = device)
        token_tags[text_indices] = text_token_tags.to(device = device, dtype = torch.long)
        token_tags[audio_indices] = self.audio_tag
        token_tags[video_indices] = self.video_tag

        position_ids = position_ids.to(device, dtype = torch.float32 if device.type == 'mps' else None)

        return position_ids, token_tags, video_indices, audio_indices, text_indices

    # patchify / unpatchify

    def _patchify_video_latents(self, latents: Tensor) -> Tensor:
        pt, ph, pw = self.patch_size
        return rearrange(latents, 'b c (f pt) (h ph) (w pw) -> b (f h w) (c pt ph pw)', pt = pt, ph = ph, pw = pw).contiguous()

    def _unpatchify_video_latents(self, rows: Tensor, num_latent_frames: int, latent_height: int, latent_width: int) -> Tensor:
        pt, ph, pw = self.patch_size
        return rearrange(rows, 'b (f h w) (c pt ph pw) -> b c (f pt) (h ph) (w pw)', f = num_latent_frames, h = latent_height // ph, w = latent_width // pw, pt = pt, ph = ph, pw = pw)

    # transformer forward

    def _transformer_forward(
        self,
        latents: Tensor,
        encoder_states: Tensor,
        timestep: Tensor,
        text_token_tags: Tensor,
        audio_rows: Tensor | None = None,
        num_prefix_audio: int = 0
    ):
        batch, num_latent_frames, latent_height, latent_width = shape(latents, 'b c f h w -> b f h w')

        has_audio = exists(audio_rows)
        num_audio_latents = size(audio_rows, 'b [n] ...') // self.audio_channels if has_audio else 0

        position_ids, token_tags, video_indices, audio_indices, text_indices = self._build_layout(
            text_token_tags, num_latent_frames, latent_height, latent_width, num_audio_latents
        )

        self._current_extract_indices = cat((audio_indices, video_indices)) if has_audio else video_indices

        patch_h, patch_w = self.patch_size[1], self.patch_size[2]
        rows_per_frame = (latent_height // patch_h) * (latent_width // patch_w)

        video_rows = self._patchify_video_latents(latents)
        per_row_ts = repeat(timestep[:, 0, :, 0, 0], 'b f -> b (f r)', r = rows_per_frame)

        base_ts = per_row_ts[0, -1]
        num_text = size(text_token_tags, '[n] ...')
        num_audio = size(audio_indices, '[n] ...')
        num_video = size(video_indices, '[n] ...')

        row_timesteps = torch.full((num_text + num_audio + num_video,), base_ts, dtype = torch.float32, device = self.device)

        if has_audio:
            audio_ts = torch.full((num_audio,), base_ts, dtype = torch.float32, device = self.device)
            audio_ts[:num_prefix_audio * self.audio_channels] = 1.0
            row_timesteps[num_text:num_text + num_audio] = audio_ts

        row_timesteps[num_text + num_audio:] = per_row_ts[0]

        unique_ts, timestep_indices = torch.unique(row_timesteps, sorted = True, return_inverse = True)
        audio_hidden_states = audio_rows if exists(audio_rows) else torch.zeros((batch, 0, self.audio_latent_channels), device = self.device)

        return self.transformer(
            hidden_states = video_rows,
            audio_hidden_states = audio_hidden_states,
            encoder_hidden_states = encoder_states,
            timestep = unique_ts,
            timestep_indices = timestep_indices,
            token_tags = token_tags,
            position_ids = position_ids,
            video_indices = video_indices,
            audio_indices = audio_indices,
            text_indices = text_indices,
            return_dict = False
        )

    # sampling

    @torch.no_grad()
    def sample_flow_trajectory(
        self,
        latents: Tensor,
        encoder_states: Tensor,
        text_token_tags: Tensor,
        target_tau: float = 1.0,
        steps: int = 10,
        num_prefix_frames: int = 0,
        audio_rows: Tensor | None = None,
        num_prefix_audio: int = 0
    ) -> None:
        batch_size, total_frames, latent_height, latent_width = shape(latents, 'b c f h w -> b f h w')
        has_audio = exists(audio_rows)
        prefix_audio_rows = num_prefix_audio * self.audio_channels

        def make_dense_time(t_value):
            ts = torch.full((batch_size, 1, total_frames, 1, 1), t_value, **device_dtype(latents, device = self.device))
            ts[:, :, :num_prefix_frames] = 1.0
            return ts

        if target_tau >= 1.0 - 1e-4:
            self.cached_hidden_states.clear()
            self._transformer_forward(latents, encoder_states, make_dense_time(0.0), text_token_tags, audio_rows = audio_rows, num_prefix_audio = num_prefix_audio)
            return

        timesteps = torch.linspace(0.0, 1.0 - target_tau, steps + 1, device = self.device)
        curr_latents = latents.clone()

        curr_audio = None
        if has_audio:
            curr_audio = audio_rows.clone()
            curr_audio[:, prefix_audio_rows:] = torch.randn_like(curr_audio[:, prefix_audio_rows:])

        for t_curr, t_next in zip(timesteps[:-1], timesteps[1:]):
            dt = t_next - t_curr
            self.cached_hidden_states.clear()

            video_vel, audio_vel = self._transformer_forward(
                curr_latents, encoder_states, make_dense_time(t_curr), text_token_tags,
                audio_rows = curr_audio, num_prefix_audio = num_prefix_audio
            )

            video_vel = self._unpatchify_video_latents(video_vel, total_frames, latent_height, latent_width)
            curr_latents[:, :, num_prefix_frames:] += video_vel[:, :, num_prefix_frames:] * dt

            if has_audio:
                curr_audio[:, prefix_audio_rows:] += audio_vel[:, prefix_audio_rows:] * dt

        self.cached_hidden_states.clear()
        self._transformer_forward(
            curr_latents, encoder_states, make_dense_time(1.0 - target_tau), text_token_tags,
            audio_rows = curr_audio, num_prefix_audio = num_prefix_audio
        )

    # train forward item

    def _train_forward_item(
        self,
        latents: Tensor,
        noise: Tensor,
        encoder_states: Tensor,
        text_token_tags: Tensor,
        timestep: Tensor,
        use_fixed_prefix: bool = False,
        video_frames_mask: Tensor | None = None,
        audio_rows: Tensor | None = None,
        audio_noise: Tensor | None = None
    ):
        self.cached_hidden_states.clear()

        frames = size(latents, 'b c [f] ...')
        padded_timestep = repeat(timestep, 'b -> b 1 f 1 1', f = frames)

        if use_fixed_prefix:
            padded_timestep, _ = apply_fixed_prefix_mask(padded_timestep, self.train_fixed_video_prefix_max_delay)

        if exists(video_frames_mask):
            frame_mask = rearrange(video_frames_mask, 'b f -> b 1 f 1 1')
            padded_timestep = einx.where('b 1 f 1 1, , b 1 f 1 1 -> b 1 f 1 1', frame_mask, 0., padded_timestep)

        noisy_latents = torch.lerp(latents, noise, padded_timestep)
        transformer_timestep = 1.0 - padded_timestep

        noised_audio = None
        if exists(audio_rows):
            audio_ts = repeat(timestep, 'b -> b n 1', n = size(audio_rows, 'b [n] ...'))
            noised_audio = torch.lerp(audio_rows, audio_noise, audio_ts)

        self._transformer_forward(noisy_latents, encoder_states, transformer_timestep, text_token_tags, audio_rows = noised_audio)
        return self.cached_hidden_states[:len(self.extract_layers)]

    # forward

    @torch.no_grad()
    @temp_eval
    def forward(
        self,
        videos: Tensor,
        prompts: str | list[str] | None = None,
        prompt_token_ids: Tensor | None = None,
        audio: Tensor | None = None,
        timestep: float | Tensor | None = None,
        predict_num_future_latents = 0,
        video_flow_target_tau: float = 1.0,
        inference_steps: int = 10,
        video_frames_mask: Tensor | None = None, # (b, f) | (f,) bool - latent frames attended to by the action tower (kept clean during training)
        context_frames = 0                       # shorthand for the leading `context_frames` frames (in pixels)
    ) -> Tensor | list[Tensor]:
        batch = size(videos, '[b] ...')

        if isinstance(prompts, str):
            prompts = [prompts] * batch

        self.cached_hidden_states.clear()

        latents, num_frames = self.encode_video_latents(videos, warn_chunk_size = True)
        encoder_states, text_token_tags = self._encode_text(default(prompts, [''] * batch), prompt_token_ids = prompt_token_ids)

        num_latent_frames, latent_height, latent_width = shape(latents, 'b c f h w -> f h w')

        video_frames_mask = resolve_video_frames_mask(
            batch,
            num_latent_frames,
            self.vae_temporal_compression_ratio,
            context_frames = context_frames,
            video_frames_mask = video_frames_mask,
            device = self.device
        )

        is_inference = predict_num_future_latents > 0

        audio_rows = None
        if exists(audio):
            total_frames = num_frames + (predict_num_future_latents * self.vae_temporal_compression_ratio if is_inference else 0)
            audio_rows = self._encode_audio(audio, self._audio_latent_num_frames(total_frames))

        if not is_inference:
            timestep = normalize_timestep(timestep, batch, self.device)
            use_fixed_prefix = self.training and self.train_fixed_video_prefix

            noise = torch.randn_like(latents)
            audio_noise = torch.randn_like(audio_rows) if exists(audio_rows) else None

            same_timestep = (timestep == timestep[0]).all()
            same_mask = not exists(video_frames_mask) or (video_frames_mask == video_frames_mask[0]).all()

            if batch == 1 or (same_timestep and same_mask and not use_fixed_prefix):
                hiddens = self._train_forward_item(
                    latents, noise, encoder_states, text_token_tags, timestep,
                    use_fixed_prefix, video_frames_mask = video_frames_mask,
                    audio_rows = audio_rows, audio_noise = audio_noise
                )
            else:
                per_item = [
                    self._train_forward_item(
                        latents[i:i + 1], noise[i:i + 1], encoder_states[i:i + 1], text_token_tags, timestep[i:i + 1],
                        use_fixed_prefix,
                        video_frames_mask = video_frames_mask[i:i + 1] if exists(video_frames_mask) else None,
                        audio_rows = audio_rows[i:i + 1] if exists(audio_rows) else None,
                        audio_noise = audio_noise[i:i + 1] if exists(audio_noise) else None
                    )
                    for i in range(batch)
                ]

                hiddens = [cat([item[k] for item in per_item], dim = 0) for k in range(len(self.extract_layers))]
        else:
            pred_shape = shape_with_replace(latents, {2: predict_num_future_latents})
            starting_latents = cat((latents, torch.randn(pred_shape, device = latents.device)), dim = 2)

            self.sample_flow_trajectory(
                latents = starting_latents,
                encoder_states = encoder_states,
                text_token_tags = text_token_tags,
                target_tau = video_flow_target_tau,
                steps = inference_steps,
                num_prefix_frames = num_latent_frames,
                audio_rows = audio_rows,
                num_prefix_audio = self._audio_latent_num_frames(num_frames)
            )

            hiddens = self.cached_hidden_states[:len(self.extract_layers)]

        out = hiddens if self.return_list else hiddens[0]

        if exists(video_frames_mask):
            patch_h, patch_w = self.patch_size[1], self.patch_size[2]
            rows_per_frame = (latent_height // patch_h) * (latent_width // patch_w)
            num_audio_rows = size(audio_rows, 'b [n] ...') if exists(audio_rows) else 0
            context_mask = self.get_context_mask(hiddens[0], num_audio_rows, rows_per_frame, video_frames_mask)
            return out, context_mask

        return out

    def get_context_mask(
        self,
        hidden: Tensor,
        num_audio_rows: int,
        rows_per_frame: int,
        video_frames_mask: Tensor
    ) -> Tensor:
        seq_len = size(hidden, 'b [n] d')

        video_mask = repeat(video_frames_mask, 'b f -> b (f r)', r = rows_per_frame)
        video_mask = pad_right_at_dim_to(video_mask, seq_len - num_audio_rows, dim = -1, value = False)
        return pad_left_at_dim(video_mask, num_audio_rows, dim = -1, value = True)

    # finetuning

    def finetune(
        self,
        dataset,
        save_path: str = 'minimax-h3-lora-adapter',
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

        self.vae.eval()
        self.text_encoder.eval()
        self.text_proj.eval()

        if exists(self.audio_vae):
            self.audio_vae.eval()

        dataloader = DataLoader(dataset, batch_size = batch_size, shuffle = True)
        optimizer = torch.optim.AdamW(self.transformer.parameters(), lr = lr)

        prepared_modules = [self.transformer, self.vae, self.text_encoder, self.text_proj]
        if exists(self.audio_vae):
            prepared_modules.append(self.audio_vae)

        self.transformer, self.vae, self.text_encoder, self.text_proj, *audio_vae_prepared, optimizer, dataloader = accelerator.prepare(*prepared_modules, optimizer, dataloader)

        if exists(self.audio_vae):
            self.audio_vae = audio_vae_prepared[0]

        for epoch in range(epochs):
            pbar = tqdm(dataloader, desc = f'Epoch {epoch}', disable = not accelerator.is_local_main_process)

            for batch_items in pbar:
                self.cached_hidden_states.clear()

                has_audio = len(batch_items) == 3
                videos, audios, texts = batch_items if has_audio else (batch_items[0], None, batch_items[1])
                batch = size(videos, '[b] ...')

                with torch.no_grad():
                    latents, num_frames = self.encode_video_latents(videos, device = device)

                    if isinstance(texts, (list, tuple)) and isinstance(texts[0], str):
                        encoder_states, text_token_tags = self._encode_text(list(texts))
                    else:
                        encoder_states, text_token_tags = self._encode_text(prompt_token_ids = texts)

                    audio_rows = self._encode_audio(audios, self._audio_latent_num_frames(num_frames)) if has_audio else None

                ts = logit_normal_sample((batch,), mu = mu, sigma = sigma, device = device)
                noise = torch.randn_like(latents)
                audio_noise = torch.randn_like(audio_rows) if exists(audio_rows) else None

                frames, latent_height, latent_width = shape(latents, 'b c f h w -> f h w')
                total_loss = torch.zeros((), device = device)

                for i in range(batch):
                    latents_i = latents[i:i + 1]
                    noise_i = noise[i:i + 1]

                    padded_ts = repeat(ts[i:i + 1], '1 -> 1 1 f 1 1', f = frames)
                    loss_mask = None

                    if train_fixed_video_prefix_max_delay > 0:
                        padded_ts, prefix_mask = apply_fixed_prefix_mask(padded_ts, train_fixed_video_prefix_max_delay)
                        loss_mask = ~prefix_mask

                    noisy_latents = torch.lerp(latents_i, noise_i, padded_ts)
                    flow_target = latents_i - noise_i

                    audio_rows_i = audio_noise_i = None
                    if exists(audio_rows):
                        audio_ts = repeat(ts[i:i + 1], '1 -> 1 n 1', n = size(audio_rows, 'b [n] ...'))
                        audio_rows_i = torch.lerp(audio_rows[i:i + 1], audio_noise[i:i + 1], audio_ts)
                        audio_noise_i = audio_noise[i:i + 1]

                    video_pred, audio_pred = self._transformer_forward(
                        noisy_latents, encoder_states[i:i + 1], 1.0 - padded_ts, text_token_tags, audio_rows = audio_rows_i
                    )

                    video_pred = self._unpatchify_video_latents(video_pred, frames, latent_height, latent_width)
                    loss = F.mse_loss(video_pred, flow_target, reduction = 'none')
                    loss = masked_mean(loss, loss_mask)

                    if exists(audio_rows_i):
                        loss = loss + F.mse_loss(audio_pred, audio_rows[i:i + 1] - audio_noise_i)

                    accelerator.backward(loss)
                    optimizer.step()
                    optimizer.zero_grad()

                    total_loss += loss.detach()

                self.cached_hidden_states.clear()
                pbar.set_postfix(loss = (total_loss / batch).item())

        accelerator.wait_for_everyone()

        if accelerator.is_main_process:
            accelerator.unwrap_model(self.transformer).save_pretrained(save_path)
