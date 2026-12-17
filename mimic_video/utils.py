from __future__ import annotations

import importlib
import math
import re

import torch
from torch import Tensor, tensor

import einx
from einops import rearrange, repeat
from torch_einops_utils import cast_tensor, lens_to_mask
from torch_einops_utils.shape import size

# constants

DEFAULT_LORA_CONFIG = dict(
    r = 8,
    lora_alpha = 16,
    target_modules = ['to_q', 'to_k', 'to_v', 'to_out.0'],
    lora_dropout = 0.05,
    bias = 'none',
)

TINY_T5_CONFIG = dict(
    vocab_size = 32128,
    d_model = 32,
    d_kv = 8,
    d_ff = 64,
    num_layers = 1,
    num_heads = 1,
)

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def check_import(library, min_version = None, error_message = None):
    try:
        module = importlib.import_module(library)
    except ImportError:
        raise ImportError(default(error_message, f'`{library}` must be installed'))

    if exists(min_version):
        version = getattr(module, '__version__', '0')
        version_ints = tuple(int(num) for num in re.findall(r'\d+', version))[:3]

        if version_ints < min_version:
            raise ImportError(default(error_message, f'`{library}` must be at least version {".".join(map(str, min_version))}'))

# shared video wrapper helpers

def logit_normal_sample(sample_shape, mu = 0., sigma = 1., device = None):
    return torch.sigmoid(torch.randn(sample_shape, device = device) * sigma + mu)

def normalize_timestep(timestep: float | Tensor | None, batch: int, device: torch.device) -> Tensor:
    if not exists(timestep):
        return torch.zeros((batch,), device = device)

    timestep = cast_tensor(timestep, dtype = torch.float, device = device)

    if timestep.ndim == 0:
        return repeat(timestep, '-> b', b = batch)

    if size(timestep, '[b] ...') == 1 and batch > 1:
        return repeat(timestep, '1 -> b', b = batch)

    assert size(timestep, '[b] ...') == batch, f'`timestep` batch size must match videos ({batch})'
    return timestep

def resolve_video_frames_mask(
    batch: int,
    num_latent_frames: int,
    temporal_compression_ratio: int,
    context_frames: int = 0,
    video_frames_mask: Tensor | None = None,
    device: torch.device | None = None
) -> Tensor | None:
    if context_frames > 0:
        assert not exists(video_frames_mask), 'give either `context_frames` or `video_frames_mask`, not both'

        context_latent_frames = math.ceil(context_frames / temporal_compression_ratio)
        video_frames_mask = lens_to_mask(tensor([context_latent_frames]), num_latent_frames)
        video_frames_mask = repeat(video_frames_mask, '1 f -> b f', b = batch)

    if not exists(video_frames_mask):
        return None

    if video_frames_mask.ndim == 1:
        video_frames_mask = repeat(video_frames_mask, 'f -> b f', b = batch)

    if exists(device):
        video_frames_mask = video_frames_mask.to(device)

    assert video_frames_mask.shape == (batch, num_latent_frames), f'`video_frames_mask` must be of shape (batch, {num_latent_frames}) or ({num_latent_frames},)'
    return video_frames_mask

def apply_fixed_prefix_mask(padded_timestep: Tensor, max_delay: int) -> tuple[Tensor, Tensor]:
    batch, _, frames, _, _ = padded_timestep.shape
    rand_prefix_len = torch.randint(0, max_delay, (batch,), device = padded_timestep.device)
    prefix_mask = rearrange(lens_to_mask(rand_prefix_len, frames), 'b f -> b 1 f 1 1')
    padded_timestep = einx.where('b 1 f 1 1, , b 1 f 1 1 -> b 1 f 1 1', prefix_mask, 0., padded_timestep)
    return padded_timestep, prefix_mask

def load_lora_adapter(transformer, lora_path: str):
    from peft import PeftModel

    if isinstance(transformer, PeftModel):
        transformer.load_adapter(lora_path, adapter_name = 'default')
        return transformer

    return PeftModel.from_pretrained(transformer, lora_path)

def ensure_lora_model(transformer, lora_config = None):
    from peft import LoraConfig, get_peft_model, PeftModel

    if isinstance(transformer, PeftModel):
        return transformer

    lora_config = default(lora_config, DEFAULT_LORA_CONFIG)
    if isinstance(lora_config, dict):
        lora_config = LoraConfig(**lora_config)

    return get_peft_model(transformer, lora_config)
