"""Frozen video diffusion transformers with query/key capture.

Each backbone wraps a pretrained checkpoint (VAE, transformer, scheduler and a
cached empty-prompt embedding) and exposes the same two calls:

    encode_frames(frames)          (n, 3, H, W) in [-1, 1] -> (n, 16, H/8, W/8)
    forward_capture(latents, t)    one transformer pass on clean latents at
                                   conditioning timestep t; returns the video
                                   tokens' queries and keys of the selected
                                   block as (heads, F * h * w, head_dim)

Frames are encoded one at a time, so the causal video VAE produces exactly one
latent frame per input frame. Queries and keys are read after query/key
normalisation and positional encoding, immediately before attention. Tokens
are ordered frame-major then row-major on a grid with a stride of 16 model
pixels (VAE stride 8, patch size 2).

Checkpoints are pinned to the Hugging Face revisions used in the paper.
"""
from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import (
    AutoencoderKLCogVideoX,
    AutoencoderKLWan,
    CogVideoXDDIMScheduler,
    CogVideoXTransformer3DModel,
    CosmosTransformer3DModel,
    FlowMatchEulerDiscreteScheduler,
    UniPCMultistepScheduler,
    WanTransformer3DModel,
)
from diffusers.models.attention_dispatch import dispatch_attention_fn
from diffusers.models.attention_processor import CogVideoXAttnProcessor2_0
from diffusers.models.transformers.transformer_cosmos import CosmosAttnProcessor2_0
from diffusers.models.transformers.transformer_wan import WanAttnProcessor

STRIDE = 16  # model pixels per token

# name -> (Hugging Face model id, pinned revision)
CHECKPOINTS = {
    "cogvideox_2b": ("THUDM/CogVideoX-2b", "1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01"),
    "cogvideox_5b": ("THUDM/CogVideoX-5b", "8fc5b281006c82b82d34fd2543d2f0ebb4e7e321"),
    "wan21_1_3b": ("Wan-AI/Wan2.1-T2V-1.3B-Diffusers", "0fad780a534b6463e45facd96134c9f345acfa5b"),
    "wan21_14b": ("Wan-AI/Wan2.1-T2V-14B-Diffusers", "38ec498cb3208fb688890f8cc7e94ede2cbd7f68"),
    "cosmos_predict2_2b": ("nvidia/Cosmos-Predict2-2B-Video2World", "f50c09f5d8ab133a90cac3f4886a6471e9ba3f18"),
    "cosmos_predict2_14b": ("nvidia/Cosmos-Predict2-14B-Video2World", "03b03a377fede782647afac998f674d9f358e319"),
}

_COMPONENTS = ("vae", "transformer", "scheduler", "text_encoder", "tokenizer")
_ALLOW_PATTERNS = [f"{d}/*" for d in _COMPONENTS] + ["model_index.json"]


def default_cache_dir() -> Path:
    return Path(os.environ.get("FROZEN_DIT_TRACKS_CACHE", Path.home() / ".cache" / "frozen_dit_tracks"))


def snapshot_dir(model_id: str, revision: str) -> Path:
    """Local directory of the pinned checkpoint, downloading only the components
    the readout needs (no pipeline extras)."""
    from huggingface_hub import constants, snapshot_download
    from huggingface_hub.file_download import repo_folder_name

    local = (Path(constants.HF_HUB_CACHE) / repo_folder_name(repo_id=model_id, repo_type="model")
             / "snapshots" / revision)
    if local.is_dir() and all((local / d).is_dir() for d in _COMPONENTS):
        return local
    try:
        return Path(snapshot_download(model_id, revision=revision, local_files_only=True,
                                      allow_patterns=_ALLOW_PATTERNS))
    except Exception:
        return Path(snapshot_download(model_id, revision=revision, allow_patterns=_ALLOW_PATTERNS))


def _save_atomic(tensor: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp{os.getpid()}")
    torch.save(tensor, tmp)
    os.replace(tmp, path)


def _truncate_after(transformer, block: int):
    """Drop the transformer blocks after the one we read. Nothing after block b
    can change its queries and keys, so this is exact; it is what lets the 14B
    checkpoints fit on a 24 GB card."""
    blocks = getattr(transformer, "transformer_blocks", None) or getattr(transformer, "blocks", None)
    keep = block + 1
    if blocks is None or keep >= len(blocks):
        return transformer
    new = nn.ModuleList(list(blocks)[:keep])
    if hasattr(transformer, "transformer_blocks"):
        transformer.transformer_blocks = new
    else:
        transformer.blocks = new
    return transformer


def _to_device_with_offload(transformer, device, n_offload: int):
    """Move the transformer to `device`, except its first `n_offload` blocks,
    which wait in host memory and are moved in only for their own forward pass.
    The computation is unchanged. Used for Cosmos-Predict2-14B on 24 GB cards."""
    if n_offload <= 0:
        return transformer.to(device)
    blocks = getattr(transformer, "transformer_blocks", None) or getattr(transformer, "blocks", None)
    if blocks is None or n_offload >= len(blocks):
        raise ValueError(f"cannot offload {n_offload} of {0 if blocks is None else len(blocks)} blocks")
    for _, child in transformer.named_children():
        if child is blocks:
            for i, blk in enumerate(blocks):
                if i >= n_offload:
                    blk.to(device)
        else:
            child.to(device)
    for k, prm in list(transformer._parameters.items()):
        if prm is not None:
            transformer._parameters[k] = nn.Parameter(prm.data.to(device), requires_grad=prm.requires_grad)
    for k, buf in list(transformer._buffers.items()):
        if buf is not None:
            transformer._buffers[k] = buf.to(device)

    def pre(mod, args, kwargs):
        mod.to(device)

    def post(mod, args, kwargs, out):
        mod.to("cpu")
        return out

    for i in range(n_offload):
        blocks[i].register_forward_pre_hook(pre, with_kwargs=True)
        blocks[i].register_forward_hook(post, with_kwargs=True)
    return transformer


def _check_qk_shape(name: str, Q: torch.Tensor, K: torch.Tensor, heads: int, tokens: int, head_dim: int) -> None:
    expected = (heads, tokens, head_dim)
    if tuple(Q.shape) != expected or tuple(K.shape) != expected:
        raise RuntimeError(f"{name}: captured Q/K shapes {tuple(Q.shape)}, {tuple(K.shape)}; expected "
                           f"{expected}. The frame-major token layout does not hold for this checkpoint.")


# ----------------------------------------------------------------------------- CogVideoX

COGVIDEOX_TEXT_LEN = 226


class _CapturingCogVideoXProcessor(CogVideoXAttnProcessor2_0):
    """diffusers' CogVideoX processor that also keeps the video tokens' queries
    and keys after q/k LayerNorm and RoPE. Text and video tokens are attended
    jointly, so the text prefix is sliced off."""

    def __init__(self):
        super().__init__()
        self.query = None
        self.key = None

    def __call__(self, attn, hidden_states, encoder_hidden_states, attention_mask=None, image_rotary_emb=None):
        text_seq_length = encoder_hidden_states.size(1)
        hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim=1)
        batch_size, sequence_length, _ = hidden_states.shape
        if attention_mask is not None:
            attention_mask = attn.prepare_attention_mask(attention_mask, sequence_length, batch_size)
            attention_mask = attention_mask.view(batch_size, attn.heads, -1, attention_mask.shape[-1])
        query = attn.to_q(hidden_states)
        key = attn.to_k(hidden_states)
        value = attn.to_v(hidden_states)
        head_dim = key.shape[-1] // attn.heads
        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)
        if image_rotary_emb is not None:
            from diffusers.models.embeddings import apply_rotary_emb

            query[:, :, text_seq_length:] = apply_rotary_emb(query[:, :, text_seq_length:], image_rotary_emb)
            if not attn.is_cross_attention:
                key[:, :, text_seq_length:] = apply_rotary_emb(key[:, :, text_seq_length:], image_rotary_emb)
        self.query = query[:, :, text_seq_length:].detach()
        self.key = key[:, :, text_seq_length:].detach()
        hidden_states = F.scaled_dot_product_attention(query, key, value, attn_mask=attention_mask,
                                                       dropout_p=0.0, is_causal=False)
        hidden_states = hidden_states.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        encoder_hidden_states, hidden_states = hidden_states.split(
            [text_seq_length, hidden_states.size(1) - text_seq_length], dim=1)
        return hidden_states, encoder_hidden_states


def _cogvideox_null_prompt(model_id, revision, snap, cache_dir, device, dtype) -> torch.Tensor:
    """T5 embedding of the empty prompt, padded to 226 tokens as the pipeline
    does. Built once and cached (T5-XXL itself is 9.5 GB)."""
    path = Path(cache_dir) / f"null_prompt_{model_id.replace('/', '_')}_{revision[:8]}.pt"
    if path.exists():
        return torch.load(path, map_location="cpu").to(device=device, dtype=dtype)
    from transformers import AutoTokenizer, T5EncoderModel

    tok = AutoTokenizer.from_pretrained(str(snap / "tokenizer"))
    enc = T5EncoderModel.from_pretrained(str(snap / "text_encoder"), torch_dtype=dtype).to(device).eval()
    ids = tok([""], padding="max_length", max_length=COGVIDEOX_TEXT_LEN, truncation=True,
              add_special_tokens=True, return_tensors="pt").input_ids.to(device)
    with torch.no_grad():
        emb = enc(ids)[0]
    del enc
    if device.type == "cuda":
        torch.cuda.empty_cache()
    _save_atomic(emb.detach().cpu(), path)
    return emb.to(device=device, dtype=dtype)


class FrozenCogVideoX:
    """CogVideoX-2B / 5B. The 2B checkpoint has no RoPE; the 5B checkpoint
    expects the pipeline to build its 3D rotary embedding, which we do here."""

    def __init__(self, name: str, block: int, device="cuda", cache_dir=None, dtype=torch.bfloat16):
        self.model_id, self.revision = CHECKPOINTS[name]
        self.device, self.dtype, self.block = torch.device(device), dtype, block
        snap = snapshot_dir(self.model_id, self.revision)
        self.vae = AutoencoderKLCogVideoX.from_pretrained(str(snap / "vae"), torch_dtype=dtype)
        self.vae = self.vae.to(self.device).eval().requires_grad_(False)
        self.transformer = CogVideoXTransformer3DModel.from_pretrained(str(snap / "transformer"), torch_dtype=dtype)
        self.transformer = self.transformer.to(self.device).eval().requires_grad_(False)
        self.scheduler = CogVideoXDDIMScheduler.from_pretrained(str(snap / "scheduler"))
        self.uses_rope = bool(self.transformer.config.use_rotary_positional_embeddings)
        self._rope_cache = {}
        self.null_embed = _cogvideox_null_prompt(self.model_id, self.revision, snap,
                                                 cache_dir or default_cache_dir(), self.device, dtype)
        self.processor = _CapturingCogVideoXProcessor()
        self.transformer.transformer_blocks[block].attn1.set_processor(self.processor)
        self.heads = self.transformer.config.num_attention_heads
        self.head_dim = self.transformer.config.attention_head_dim
        self.vae_scale = float(self.vae.config.scaling_factor)

    def _rotary_emb(self, n_frames: int, h8: int, w8: int):
        """CogVideoXPipeline._prepare_rotary_positional_embeddings on the latent grid."""
        if not self.uses_rope:
            return None
        key = (n_frames, h8, w8)
        if key not in self._rope_cache:
            from diffusers.models.embeddings import get_3d_rotary_pos_embed
            from diffusers.pipelines.cogvideo.pipeline_cogvideox import get_resize_crop_region_for_grid

            cfg = self.transformer.config
            p = cfg.patch_size
            grid_h, grid_w = h8 // p, w8 // p
            base_h, base_w = cfg.sample_height // p, cfg.sample_width // p
            p_t = getattr(cfg, "patch_size_t", None)
            if p_t is None:  # CogVideoX 1.0 (the 5B checkpoint)
                coords = get_resize_crop_region_for_grid((grid_h, grid_w), base_w, base_h)
                emb = get_3d_rotary_pos_embed(embed_dim=cfg.attention_head_dim, crops_coords=coords,
                                              grid_size=(grid_h, grid_w), temporal_size=n_frames,
                                              device=self.device)
            else:  # CogVideoX 1.5
                emb = get_3d_rotary_pos_embed(embed_dim=cfg.attention_head_dim, crops_coords=None,
                                              grid_size=(grid_h, grid_w),
                                              temporal_size=(n_frames + p_t - 1) // p_t,
                                              grid_type="slice", max_size=(base_h, base_w), device=self.device)
            self._rope_cache[key] = tuple(x.to(self.device) for x in emb)
        return self._rope_cache[key]

    @torch.no_grad()
    def encode_frames(self, frames: torch.Tensor) -> torch.Tensor:
        out = [self.vae.encode(f[None, :, None].to(self.device, self.dtype)).latent_dist.mode()[:, :, 0]
               for f in frames]
        return torch.cat(out) * self.vae_scale

    @torch.no_grad()
    def forward_capture(self, latents: torch.Tensor, t: int) -> tuple[torch.Tensor, torch.Tensor]:
        n, _, h8, w8 = latents.shape
        self.transformer(hidden_states=latents[None].to(self.device, self.dtype),
                         encoder_hidden_states=self.null_embed,
                         timestep=torch.tensor([t], device=self.device, dtype=torch.long),
                         image_rotary_emb=self._rotary_emb(n, h8, w8), return_dict=False)
        return self.processor.query[0], self.processor.key[0]


# ----------------------------------------------------------------------------- Wan2.1 and Cosmos

TEXT_LEN_512 = 512


def _masked_null_prompt(model_id, revision, snap, cache_dir, device, dtype, encoder_cls, tag) -> torch.Tensor:
    """Empty-prompt embedding for UMT5 (Wan) and T5 (Cosmos). Both pipelines zero
    the embedding past the real token length, so we do the same."""
    path = Path(cache_dir) / f"null_prompt_{tag}_{model_id.replace('/', '_')}_{revision[:8]}.pt"
    if path.exists():
        return torch.load(path, map_location="cpu").to(device=device, dtype=dtype)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(snap / "tokenizer"))
    enc = encoder_cls.from_pretrained(str(snap / "text_encoder"), torch_dtype="auto").to(device).eval()
    inputs = tok([""], padding="max_length", max_length=TEXT_LEN_512, truncation=True,
                 add_special_tokens=True, return_tensors="pt")
    mask = inputs.attention_mask.to(device)
    with torch.no_grad():
        emb = enc(inputs.input_ids.to(device), attention_mask=mask).last_hidden_state
    emb = emb.float().clone()
    emb[:, int(mask.sum().item()):] = 0
    del enc
    if device.type == "cuda":
        torch.cuda.empty_cache()
    _save_atomic(emb.detach().cpu(), path)
    return emb.to(device=device, dtype=dtype)


class _CapturingWanProcessor(WanAttnProcessor):
    """diffusers' WanAttnProcessor that also keeps queries and keys after RMSNorm
    and RoPE. attn1 is video-only self-attention (text enters through attn2)."""

    def __init__(self):
        super().__init__()
        self.query = None
        self.key = None

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, rotary_emb=None):
        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        if attn.add_k_proj is not None:
            raise NotImplementedError("image-conditioned Wan attention is not supported")
        query = attn.norm_q(attn.to_q(hidden_states)).unflatten(2, (attn.heads, -1))
        key = attn.norm_k(attn.to_k(encoder_hidden_states)).unflatten(2, (attn.heads, -1))
        value = attn.to_v(encoder_hidden_states).unflatten(2, (attn.heads, -1))
        if rotary_emb is not None:
            def apply_rotary_emb(x, freqs_cos, freqs_sin):
                x1, x2 = x.unflatten(-1, (-1, 2)).unbind(-1)
                cos, sin = freqs_cos[..., 0::2], freqs_sin[..., 1::2]
                out = torch.empty_like(x)
                out[..., 0::2] = x1 * cos - x2 * sin
                out[..., 1::2] = x1 * sin + x2 * cos
                return out.type_as(x)

            query = apply_rotary_emb(query, *rotary_emb)
            key = apply_rotary_emb(key, *rotary_emb)
        # (B, S, heads, head_dim) -> (heads, S, head_dim); batch size is always 1.
        self.query = query[0].permute(1, 0, 2).detach()
        self.key = key[0].permute(1, 0, 2).detach()
        hidden_states = dispatch_attention_fn(query, key, value, attn_mask=attention_mask, dropout_p=0.0,
                                              is_causal=False, backend=self._attention_backend,
                                              parallel_config=None)
        hidden_states = hidden_states.flatten(2, 3).type_as(query)
        hidden_states = attn.to_out[0](hidden_states)
        return attn.to_out[1](hidden_states)


class _CapturingCosmosProcessor(CosmosAttnProcessor2_0):
    """diffusers' Cosmos processor that also keeps queries and keys after RMSNorm
    and RoPE. attn1 is video-only self-attention."""

    def __init__(self):
        super().__init__()
        self.query = None
        self.key = None

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, image_rotary_emb=None):
        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        query = attn.to_q(hidden_states).unflatten(2, (attn.heads, -1)).transpose(1, 2)
        key = attn.to_k(encoder_hidden_states).unflatten(2, (attn.heads, -1)).transpose(1, 2)
        value = attn.to_v(encoder_hidden_states).unflatten(2, (attn.heads, -1)).transpose(1, 2)
        query, key = attn.norm_q(query), attn.norm_k(key)
        if image_rotary_emb is not None:
            from diffusers.models.embeddings import apply_rotary_emb

            query = apply_rotary_emb(query, image_rotary_emb, use_real=True, use_real_unbind_dim=-2)
            key = apply_rotary_emb(key, image_rotary_emb, use_real=True, use_real_unbind_dim=-2)
        self.query = query[0].detach()
        self.key = key[0].detach()
        key = key.repeat_interleave(query.size(3) // key.size(3), dim=3)
        value = value.repeat_interleave(query.size(3) // value.size(3), dim=3)
        hidden_states = dispatch_attention_fn(query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2),
                                              attn_mask=attention_mask, dropout_p=0.0, is_causal=False)
        hidden_states = hidden_states.flatten(2, 3).type_as(query)
        hidden_states = attn.to_out[0](hidden_states)
        return attn.to_out[1](hidden_states)


class _WanVAEBackbone:
    """Shared VAE handling for Wan2.1 and Cosmos-Predict2 (both use AutoencoderKLWan)."""

    latent_gain = 1.0

    def _load_vae(self, snap):
        self.vae = AutoencoderKLWan.from_pretrained(str(snap / "vae"), torch_dtype=self.dtype)
        self.vae = self.vae.to(self.device).eval().requires_grad_(False)
        if self.vae.config.z_dim != 16:
            raise RuntimeError(f"expected a 16-channel VAE, got {self.vae.config.z_dim}")
        mean = torch.tensor(self.vae.config.latents_mean).view(1, 16, 1, 1)
        std = torch.tensor(self.vae.config.latents_std).view(1, 16, 1, 1)
        self._latents_mean = mean.to(self.device, self.dtype)
        self._latents_std_inv = (1.0 / std).to(self.device, self.dtype)

    @torch.no_grad()
    def encode_frames(self, frames: torch.Tensor) -> torch.Tensor:
        """Normalised as the diffusers pipelines do: (latent - mean) / std, times
        sigma_data for Cosmos."""
        out = [self.vae.encode(f[None, :, None].to(self.device, self.dtype)).latent_dist.mode()[:, :, 0]
               for f in frames]
        raw = torch.cat(out)
        normalised = (raw - self._latents_mean) * self._latents_std_inv
        return normalised * self.latent_gain if self.latent_gain != 1.0 else normalised

    def _captured(self, n_frames, h8, w8):
        Q, K = self.processor.query, self.processor.key
        _check_qk_shape(type(self).__name__, Q, K, self.heads, n_frames * (h8 // 2) * (w8 // 2), self.head_dim)
        return Q, K


class FrozenWan(_WanVAEBackbone):
    """Wan2.1-T2V 1.3B / 14B (flow matching, UniPC scheduler, flow_shift 3)."""

    def __init__(self, name: str, block: int, device="cuda", cache_dir=None, dtype=torch.bfloat16):
        from transformers import UMT5EncoderModel

        self.model_id, self.revision = CHECKPOINTS[name]
        self.device, self.dtype, self.block = torch.device(device), dtype, block
        snap = snapshot_dir(self.model_id, self.revision)
        self._load_vae(snap)
        tr = WanTransformer3DModel.from_pretrained(str(snap / "transformer"), torch_dtype=dtype)
        self.transformer = _truncate_after(tr, block).to(self.device).eval().requires_grad_(False)
        c = self.transformer.config
        if (c.attention_head_dim, tuple(c.patch_size), c.in_channels, c.text_dim) != (128, (1, 2, 2), 16, 4096):
            raise RuntimeError(f"unexpected Wan transformer config: {dict(c)}")
        self.scheduler = UniPCMultistepScheduler.from_pretrained(str(snap / "scheduler"))
        self.null_embed = _masked_null_prompt(self.model_id, self.revision, snap, cache_dir or default_cache_dir(),
                                              self.device, dtype, UMT5EncoderModel, "wan")
        self.processor = _CapturingWanProcessor()
        self.transformer.blocks[block].attn1.set_processor(self.processor)
        self.heads, self.head_dim = c.num_attention_heads, c.attention_head_dim

    @torch.no_grad()
    def forward_capture(self, latents: torch.Tensor, t: int) -> tuple[torch.Tensor, torch.Tensor]:
        n, _, h8, w8 = latents.shape
        x0 = latents[None].permute(0, 2, 1, 3, 4).to(self.device, self.dtype)  # (1, 16, F, h8, w8)
        self.transformer(hidden_states=x0, timestep=torch.tensor([t], device=self.device, dtype=torch.long),
                         encoder_hidden_states=self.null_embed, return_dict=False)
        return self._captured(n, h8, w8)


class FrozenCosmos(_WanVAEBackbone):
    """Cosmos-Predict2 Video2World 2B / 14B.

    Cosmos uses EDM preconditioning rather than a 0..1000 timestep. Our integer
    t is per mille of current_t = sigma / (sigma + 1): the transformer receives
    hidden = latents * (1 - current_t) and timestep = current_t for every latent
    frame, exactly as in Cosmos2VideoToWorldPipeline's denoising loop. No frame
    is a conditioning frame, so condition_mask and padding_mask are zeros.
    """

    def __init__(self, name: str, block: int, device="cuda", cache_dir=None, dtype=torch.bfloat16,
                 offload_blocks: int = 0):
        from transformers import T5EncoderModel

        self.model_id, self.revision = CHECKPOINTS[name]
        self.device, self.dtype, self.block = torch.device(device), dtype, block
        snap = snapshot_dir(self.model_id, self.revision)
        self._load_vae(snap)
        tr = CosmosTransformer3DModel.from_pretrained(str(snap / "transformer"), torch_dtype=dtype)
        tr = _to_device_with_offload(_truncate_after(tr, block), self.device, offload_blocks)
        self.transformer = tr.eval().requires_grad_(False)
        c = self.transformer.config
        if (c.attention_head_dim, tuple(c.patch_size), c.in_channels) != (128, (1, 2, 2), 17) \
                or not c.concat_padding_mask:
            raise RuntimeError(f"unexpected Cosmos transformer config: {dict(c)}")
        self.scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(str(snap / "scheduler"))
        self.latent_gain = float(getattr(self.scheduler.config, "sigma_data", 1.0))
        self.null_embed = _masked_null_prompt(self.model_id, self.revision, snap, cache_dir or default_cache_dir(),
                                              self.device, dtype, T5EncoderModel, "cosmos")
        self.processor = _CapturingCosmosProcessor()
        self.transformer.transformer_blocks[block].attn1.set_processor(self.processor)
        self.heads, self.head_dim = c.num_attention_heads, c.attention_head_dim

    @torch.no_grad()
    def forward_capture(self, latents: torch.Tensor, t: int) -> tuple[torch.Tensor, torch.Tensor]:
        n, _, h8, w8 = latents.shape
        current_t = float(t) / 1000.0
        if not 0.0 < current_t < 1.0:
            raise ValueError(f"t={t} is outside the usable range [2, 988] for Cosmos")
        x0 = latents[None].permute(0, 2, 1, 3, 4).to(self.device, self.dtype)
        self.transformer(
            hidden_states=x0 * (1.0 - current_t),
            timestep=torch.full((1, 1, n, 1, 1), current_t, device=self.device, dtype=self.dtype),
            encoder_hidden_states=self.null_embed,
            condition_mask=torch.zeros(1, 1, n, h8, w8, device=self.device, dtype=self.dtype),
            padding_mask=torch.zeros(1, 1, h8, w8, device=self.device, dtype=self.dtype),
            fps=None, return_dict=False)
        return self._captured(n, h8, w8)


def build_backbone(name: str, block: int, device="cuda", cache_dir=None, dtype=torch.bfloat16,
                   offload_blocks: int = 0):
    """Load a frozen backbone by short name (see CHECKPOINTS)."""
    if name.startswith("cogvideox"):
        return FrozenCogVideoX(name, block, device, cache_dir, dtype)
    if name.startswith("wan21"):
        return FrozenWan(name, block, device, cache_dir, dtype)
    if name.startswith("cosmos"):
        return FrozenCosmos(name, block, device, cache_dir, dtype, offload_blocks)
    raise ValueError(f"unknown backbone {name!r}; choose from {sorted(CHECKPOINTS)}")
