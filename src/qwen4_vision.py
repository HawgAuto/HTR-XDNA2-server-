#!/usr/bin/env python3
"""
Standalone Zero-GPU Qwen4-35B-A3B Vision Encoder (CPU BF16 PyTorch) + 3D mRoPE Helper.

Implements the exact Qwen4-35B-A3B 27-layer ViT + 2x2 spatial patch merger
(`qwen4_moe_vision`, `vision_bf16.safetensors`, ~852 MiB BF16) with zero
`trust_remote_code` and zero GPU dependency, plus OpenAI multimodal image
extraction and interleaved 3D mRoPE position computation (`mrope_section=[11, 11, 10]`).
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open


# Qwen4-35B-A3B vision & special token constants (from config.json)
IMAGE_TOKEN_ID = 248056
VIDEO_TOKEN_ID = 248057
VISION_START_TOKEN_ID = 248053
VISION_END_TOKEN_ID = 248054

VISION_DEPTH = 27
VISION_HIDDEN_SIZE = 1152
VISION_NUM_HEADS = 16
VISION_HEAD_DIM = VISION_HIDDEN_SIZE // VISION_NUM_HEADS  # 72
VISION_INTERMEDIATE_SIZE = 4304
VISION_OUT_HIDDEN_SIZE = 2048
VISION_PATCH_SIZE = 16
VISION_TEMPORAL_PATCH_SIZE = 2
VISION_SPATIAL_MERGE_SIZE = 2
VISION_NUM_POS_EMBED = 2304  # 48 x 48
VISION_GRID_SIDE = 48
VISION_NORM_EPS = 1e-6

# Default image pixel budget for fast, high-detail CPU encoding (~1024x1024 -> 1024 tokens)
DEFAULT_MIN_PIXELS = 65536     # 256 x 256 (64 merged tokens)
DEFAULT_MAX_PIXELS = 1048576   # 1024 x 1024 (1024 merged tokens); raise via env/flag if needed


def smart_resize(
    height: int,
    width: int,
    factor: int = VISION_PATCH_SIZE * VISION_SPATIAL_MERGE_SIZE,  # 32
    min_pixels: int = DEFAULT_MIN_PIXELS,
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> tuple[int, int]:
    """Match Qwen2VL / Qwen4 smart_resize: keep aspect ratio, align to factor=32."""
    if height < factor or width < factor:
        scale = max(factor / max(height, 1), factor / max(width, 1))
        height = int(round(height * scale))
        width = int(round(width * scale))
    if max(height, width) / max(min(height, width), 1) > 200:
        raise ValueError(f"Extreme image aspect ratio: {width}x{height}")
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / max(height * width, 1))
        h_bar = max(factor, math.ceil(height * beta / factor) * factor)
        w_bar = max(factor, math.ceil(width * beta / factor) * factor)
    return int(h_bar), int(w_bar)


def preprocess_image_pil(
    img: Image.Image,
    min_pixels: int = DEFAULT_MIN_PIXELS,
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> tuple[torch.Tensor, tuple[int, int, int]]:
    """
    Convert PIL Image -> (pixel_values [N_patches, 3*2*16*16] float32, grid_thw (1, grid_h, grid_w)).
    Matches Qwen2VLImageProcessorFast exact patch ordering (spatial-merge 2x2 grouped).
    """
    rgb = img.convert("RGB")
    orig_w, orig_h = rgb.size
    rh, rw = smart_resize(orig_h, orig_w, min_pixels=min_pixels, max_pixels=max_pixels)
    if (rw, rh) != (orig_w, orig_h):
        rgb = rgb.resize((rw, rh), resample=Image.Resampling.BICUBIC)

    arr = np.asarray(rgb, dtype=np.float32)  # [H, W, 3] in 0..255
    arr = (arr * (1.0 / 255.0) - 0.5) * 2.0  # mean=0.5, std=0.5
    # Duplicate single image across temporal_patch_size=2 -> [T=2, C=3, H, W]
    x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).repeat(VISION_TEMPORAL_PATCH_SIZE, 1, 1, 1)

    grid_t = 1
    grid_h = rh // VISION_PATCH_SIZE
    grid_w = rw // VISION_PATCH_SIZE
    m = VISION_SPATIAL_MERGE_SIZE
    p = VISION_PATCH_SIZE

    # Exact Qwen2VL/Qwen4 patchify order:
    # [grid_t, tp, C, grid_h//m, m, p, grid_w//m, m, p] ->
    # [grid_t, grid_h//m, grid_w//m, m, m, C, tp, p, p] -> [N_patches, C*tp*p*p]
    x = x.reshape(grid_t, VISION_TEMPORAL_PATCH_SIZE, 3, grid_h // m, m, p, grid_w // m, m, p)
    x = x.permute(0, 3, 6, 4, 7, 2, 1, 5, 8).contiguous()
    patches = x.reshape(grid_t * grid_h * grid_w, 3 * VISION_TEMPORAL_PATCH_SIZE * p * p)
    return patches, (grid_t, grid_h, grid_w)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_vision_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # q, k: [1, num_heads, seq_len, head_dim]; cos, sin: [1, 1, seq_len, head_dim]
    q_f = q.float()
    k_f = k.float()
    q_out = (q_f * cos) + (_rotate_half(q_f) * sin)
    k_out = (k_f * cos) + (_rotate_half(k_f) * sin)
    return q_out.to(q.dtype), k_out.to(k.dtype)


def _get_vision_pos_embed_bilinear(
    pos_embed_weight: torch.Tensor, grid_h: int, grid_w: int, grid_t: int = 1
) -> torch.Tensor:
    """
    Exact Qwen3VL / Qwen4 bilinear position embedding interpolation from 48x48 grid
    (align_corners=True) reordered into spatial-merge 2x2 blocks.
    """
    m = VISION_SPATIAL_MERGE_SIZE
    h_idxs = torch.linspace(0, VISION_GRID_SIDE - 1, grid_h, dtype=torch.float32)
    w_idxs = torch.linspace(0, VISION_GRID_SIDE - 1, grid_w, dtype=torch.float32)

    h_floor = h_idxs.long()
    w_floor = w_idxs.long()
    h_ceil = (h_floor + 1).clamp(max=VISION_GRID_SIDE - 1)
    w_ceil = (w_floor + 1).clamp(max=VISION_GRID_SIDE - 1)

    dh = h_idxs - h_floor.float()
    dw = w_idxs - w_floor.float()

    base_h = h_floor * VISION_GRID_SIDE
    base_h_ceil = h_ceil * VISION_GRID_SIDE

    idx00 = (base_h[:, None] + w_floor[None, :]).reshape(-1)
    idx01 = (base_h[:, None] + w_ceil[None, :]).reshape(-1)
    idx10 = (base_h_ceil[:, None] + w_floor[None, :]).reshape(-1)
    idx11 = (base_h_ceil[:, None] + w_ceil[None, :]).reshape(-1)

    w00 = ((1.0 - dh)[:, None] * (1.0 - dw)[None, :]).reshape(-1, 1)
    w01 = ((1.0 - dh)[:, None] * dw[None, :]).reshape(-1, 1)
    w10 = (dh[:, None] * (1.0 - dw)[None, :]).reshape(-1, 1)
    w11 = (dh[:, None] * dw[None, :]).reshape(-1, 1)

    emb = (
        pos_embed_weight[idx00].float() * w00
        + pos_embed_weight[idx01].float() * w01
        + pos_embed_weight[idx10].float() * w10
        + pos_embed_weight[idx11].float() * w11
    )
    # Reorder [grid_h, grid_w, D] -> [grid_h//m, grid_w//m, m, m, D] -> [N, D]
    emb = emb.reshape(grid_h // m, m, grid_w // m, m, -1).permute(0, 2, 1, 3, 4).reshape(-1, pos_embed_weight.shape[-1])
    if grid_t > 1:
        emb = emb.repeat(grid_t, 1)
    return emb.to(pos_embed_weight.dtype)


def _get_vision_rotary_cos_sin(grid_h: int, grid_w: int, grid_t: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact 2D Vision RoPE for Qwen4 ViT (head_dim=72, half=36, 18 freqs H + 18 freqs W)."""
    m = VISION_SPATIAL_MERGE_SIZE
    hpos = torch.arange(grid_h, dtype=torch.long).unsqueeze(1).expand(grid_h, grid_w)
    hpos = hpos.reshape(grid_h // m, m, grid_w // m, m).transpose(1, 2).flatten()

    wpos = torch.arange(grid_w, dtype=torch.long).unsqueeze(0).expand(grid_h, grid_w)
    wpos = wpos.reshape(grid_h // m, m, grid_w // m, m).transpose(1, 2).flatten()

    if grid_t > 1:
        hpos = hpos.repeat(grid_t)
        wpos = wpos.repeat(grid_t)

    dim_half = VISION_HEAD_DIM // 2  # 36
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, dim_half, 2, dtype=torch.float32) / float(dim_half)))  # [18]
    max_pos = max(grid_h, grid_w)
    seq = torch.arange(max_pos, dtype=torch.float32)
    freqs_table = torch.outer(seq, inv_freq)  # [max_pos, 18]

    freqs_h = freqs_table[hpos]  # [N, 18]
    freqs_w = freqs_table[wpos]  # [N, 18]
    freqs = torch.cat((freqs_h, freqs_w), dim=-1)  # [N, 36]
    emb = torch.cat((freqs, freqs), dim=-1)        # [N, 72]
    return emb.cos().unsqueeze(0).unsqueeze(0), emb.sin().unsqueeze(0).unsqueeze(0)


class Qwen4VisionBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(VISION_HIDDEN_SIZE, eps=VISION_NORM_EPS, dtype=torch.bfloat16)
        self.norm2 = nn.LayerNorm(VISION_HIDDEN_SIZE, eps=VISION_NORM_EPS, dtype=torch.bfloat16)
        self.qkv = nn.Linear(VISION_HIDDEN_SIZE, 3 * VISION_HIDDEN_SIZE, bias=True, dtype=torch.bfloat16)
        self.proj = nn.Linear(VISION_HIDDEN_SIZE, VISION_HIDDEN_SIZE, bias=True, dtype=torch.bfloat16)
        self.fc1 = nn.Linear(VISION_HIDDEN_SIZE, VISION_INTERMEDIATE_SIZE, bias=True, dtype=torch.bfloat16)
        self.fc2 = nn.Linear(VISION_INTERMEDIATE_SIZE, VISION_HIDDEN_SIZE, bias=True, dtype=torch.bfloat16)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        seq_len = x.shape[0]
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(seq_len, 3, VISION_NUM_HEADS, VISION_HEAD_DIM)
        q, k, v = qkv.unbind(dim=1)  # each [seq_len, H, D]
        q = q.transpose(0, 1).unsqueeze(0)  # [1, H, seq_len, D]
        k = k.transpose(0, 1).unsqueeze(0)
        v = v.transpose(0, 1).unsqueeze(0)
        q, k = _apply_vision_rope(q, k, cos, sin)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        attn = attn.squeeze(0).transpose(0, 1).reshape(seq_len, VISION_HIDDEN_SIZE)
        x = x + self.proj(attn)
        h2 = self.norm2(x)
        x = x + self.fc2(F.gelu(self.fc1(h2), approximate="tanh"))
        return x


class Qwen4VisionEncoder:
    """Lazy-loaded Zero-GPU CPU BF16 Qwen4-35B-A3B Vision Encoder (~852 MiB)."""

    def __init__(
        self,
        weights_path: Path,
        min_pixels: int = DEFAULT_MIN_PIXELS,
        max_pixels: int = DEFAULT_MAX_PIXELS,
    ) -> None:
        self.weights_path = Path(weights_path)
        self.min_pixels = int(min_pixels)
        self.max_pixels = int(max_pixels)
        self._lock = threading.Lock()
        self._loaded = False

        self.patch_w: torch.Tensor | None = None
        self.patch_b: torch.Tensor | None = None
        self.pos_embed_w: torch.Tensor | None = None
        self.blocks: list[Qwen4VisionBlock] = []
        self.merger_norm: nn.LayerNorm | None = None
        self.merger_fc1: nn.Linear | None = None
        self.merger_fc2: nn.Linear | None = None

    @staticmethod
    def find_weights(model_dir: Path) -> Path | None:
        for name in ("vision_bf16.safetensors", "qwen4_vision_bf16.safetensors"):
            p = Path(model_dir) / name
            if p.is_file():
                return p
        return None

    def ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            t0 = time.perf_counter()
            if not self.weights_path.is_file():
                raise FileNotFoundError(f"Qwen4 vision weights not found: {self.weights_path}")

            # Load all 333 tensors from vision_bf16.safetensors onto CPU BF16
            sd: dict[str, torch.Tensor] = {}
            with safe_open(str(self.weights_path), framework="pt", device="cpu") as f:
                for k in f.keys():
                    nk = k.removeprefix("model.").removeprefix("visual.")
                    sd[nk] = f.get_tensor(k).to(dtype=torch.bfloat16).contiguous()

            self.patch_w = sd["patch_embed.proj.weight"].reshape(VISION_HIDDEN_SIZE, -1).contiguous()
            self.patch_b = sd["patch_embed.proj.bias"].contiguous()
            self.pos_embed_w = sd["pos_embed.weight"].contiguous()

            blocks: list[Qwen4VisionBlock] = []
            for i in range(VISION_DEPTH):
                blk = Qwen4VisionBlock()
                p = f"blocks.{i}."
                with torch.no_grad():
                    blk.norm1.weight.copy_(sd[p + "norm1.weight"])
                    blk.norm1.bias.copy_(sd[p + "norm1.bias"])
                    blk.norm2.weight.copy_(sd[p + "norm2.weight"])
                    blk.norm2.bias.copy_(sd[p + "norm2.bias"])
                    blk.qkv.weight.copy_(sd[p + "attn.qkv.weight"])
                    blk.qkv.bias.copy_(sd[p + "attn.qkv.bias"])
                    blk.proj.weight.copy_(sd[p + "attn.proj.weight"])
                    blk.proj.bias.copy_(sd[p + "attn.proj.bias"])
                    blk.fc1.weight.copy_(sd[p + "mlp.linear_fc1.weight"])
                    blk.fc1.bias.copy_(sd[p + "mlp.linear_fc1.bias"])
                    blk.fc2.weight.copy_(sd[p + "mlp.linear_fc2.weight"])
                    blk.fc2.bias.copy_(sd[p + "mlp.linear_fc2.bias"])
                blk.eval()
                blocks.append(blk)
            self.blocks = blocks

            m_dim = VISION_HIDDEN_SIZE * (VISION_SPATIAL_MERGE_SIZE ** 2)  # 4608
            self.merger_norm = nn.LayerNorm(VISION_HIDDEN_SIZE, eps=VISION_NORM_EPS, dtype=torch.bfloat16)
            self.merger_fc1 = nn.Linear(m_dim, m_dim, bias=True, dtype=torch.bfloat16)
            self.merger_fc2 = nn.Linear(m_dim, VISION_OUT_HIDDEN_SIZE, bias=True, dtype=torch.bfloat16)
            with torch.no_grad():
                self.merger_norm.weight.copy_(sd["merger.norm.weight"])
                self.merger_norm.bias.copy_(sd["merger.norm.bias"])
                self.merger_fc1.weight.copy_(sd["merger.linear_fc1.weight"])
                self.merger_fc1.bias.copy_(sd["merger.linear_fc1.bias"])
                self.merger_fc2.weight.copy_(sd["merger.linear_fc2.weight"])
                self.merger_fc2.bias.copy_(sd["merger.linear_fc2.bias"])
            self.merger_norm.eval()
            self.merger_fc1.eval()
            self.merger_fc2.eval()

            self._loaded = True
            print(
                f"[Qwen4 Vision] Loaded 27L BF16 ViT + 2x2 merger from {self.weights_path.name} "
                f"in {time.perf_counter() - t0:.2f}s (CPU-only, Zero GPU)",
                flush=True,
            )

    @torch.inference_mode()
    def encode_image(self, img: Image.Image) -> tuple[np.ndarray, tuple[int, int, int]]:
        """Encode one PIL image -> (embeddings [N_merged, 2048] float32, grid_thw (1, gh, gw))."""
        self.ensure_loaded()
        patches, (gt, gh, gw) = preprocess_image_pil(
            img, min_pixels=self.min_pixels, max_pixels=self.max_pixels
        )
        x = F.linear(patches.to(torch.bfloat16), self.patch_w, self.patch_b)
        pos_emb = _get_vision_pos_embed_bilinear(self.pos_embed_w, gh, gw, gt)
        x = x + pos_emb

        cos, sin = _get_vision_rotary_cos_sin(gh, gw, gt)
        for blk in self.blocks:
            x = blk(x, cos, sin)

        # Merger: norm BEFORE 2x2 spatial concat (`use_postshuffle_norm=False`)
        x = self.merger_norm(x)
        n_merged = (gt * gh * gw) // (VISION_SPATIAL_MERGE_SIZE ** 2)
        x = x.reshape(n_merged, -1)
        x = self.merger_fc2(F.gelu(self.merger_fc1(x), approximate="tanh"))
        return x.float().contiguous().numpy(), (gt, gh, gw)


def load_image_from_url_or_data(url: str) -> tuple[Image.Image, bytes]:
    """Decode base64 data URI, local path, or HTTP(S) image URL -> (PIL.Image, raw_bytes)."""
    if url.startswith("data:"):
        header, b64 = url.split(",", 1)
        raw = base64.b64decode(b64)
    elif url.startswith(("http://", "https://")):
        req = urllib.request.Request(url, headers={"User-Agent": "HTR-xdna-server/qwen4-vision"})
        with urllib.request.urlopen(req, timeout=30) as r:
            raw = r.read()
    elif url.startswith("file://"):
        raw = Path(url[7:]).read_bytes()
    else:
        p = Path(url)
        if p.is_file():
            raw = p.read_bytes()
        else:
            # Try raw base64 fallback
            raw = base64.b64decode(url)
    img = Image.open(io.BytesIO(raw))
    img.load()
    return img, raw


@dataclass
class PreparedVisionPrompt:
    token_ids: list[int]
    cache_keys: list[int]          # Same length as token_ids; image pad tokens carry unique negative hash keys
    pos3d: np.ndarray              # shape [3, seq_len] int32 (T, H, W)
    rope_delta: int                # max_pos + 1 - seq_len (<= 0)
    img_positions: np.ndarray      # shape [N_img] int32 indices in token_ids
    img_embeds: np.ndarray         # shape [N_img, 2048] float32 contiguous
    grid_thws: list[tuple[int, int, int]]


def extract_images_from_messages(messages: list[dict[str, Any]]) -> list[tuple[Image.Image, str]]:
    """Extract all image_url / image parts in exact chat-template traversal order."""
    out: list[tuple[Image.Image, str]] = []
    for m in messages:
        content = m.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if not isinstance(item, dict):
                continue
            itype = item.get("type")
            url = None
            if itype == "image_url":
                iu = item.get("image_url")
                url = iu.get("url") if isinstance(iu, dict) else iu
            elif itype == "image":
                url = item.get("image") or item.get("url")
            if isinstance(url, str) and url:
                img, raw = load_image_from_url_or_data(url)
                h = hashlib.sha256(raw).hexdigest()
                out.append((img, h))
    return out


def build_vision_prompt(
    base_token_ids: list[int],
    encoded_images: list[tuple[np.ndarray, tuple[int, int, int], str]],
) -> PreparedVisionPrompt:
    """
    Expand each single `<|image_pad|>` (248056) placeholder into `N_merged` pad tokens,
    assign exact Qwen4 3D mRoPE coordinates (T, H, W) + `rope_delta`, and tag image
    positions with unique negative cache keys derived from each image's SHA-256 hash.
    """
    if not encoded_images:
        n = len(base_token_ids)
        ar = np.arange(n, dtype=np.int32)
        return PreparedVisionPrompt(
            token_ids=list(base_token_ids),
            cache_keys=list(base_token_ids),
            pos3d=np.stack([ar, ar, ar], axis=0),
            rope_delta=0,
            img_positions=np.zeros((0,), dtype=np.int32),
            img_embeds=np.zeros((0, VISION_OUT_HIDDEN_SIZE), dtype=np.float32),
            grid_thws=[],
        )

    out_ids: list[int] = []
    out_keys: list[int] = []
    pos_t: list[int] = []
    pos_h: list[int] = []
    pos_w: list[int] = []
    img_positions: list[int] = []
    embeds_list: list[np.ndarray] = []
    grid_thws: list[tuple[int, int, int]] = []

    img_idx = 0
    cur_pos = 0
    m = VISION_SPATIAL_MERGE_SIZE

    for tid in base_token_ids:
        if tid == IMAGE_TOKEN_ID:
            if img_idx >= len(encoded_images):
                raise ValueError("More <|image_pad|> placeholders than provided images")
            emb, (gt, gh, gw), img_sha = encoded_images[img_idx]
            img_idx += 1
            llm_t = gt
            llm_h = gh // m
            llm_w = gw // m
            n_tok = llm_t * llm_h * llm_w
            if emb.shape[0] != n_tok:
                raise ValueError(f"Vision embed count {emb.shape[0]} != grid {llm_t}x{llm_h}x{llm_w}={n_tok}")

            start_seq = len(out_ids)
            out_ids.extend([IMAGE_TOKEN_ID] * n_tok)

            # Unique negative 63-bit prefix-cache keys per (image_sha, patch_idx)
            seed_hi = int(img_sha[:12], 16)
            for k in range(n_tok):
                out_keys.append(-((seed_hi << 16) ^ (k + 1)))
                img_positions.append(start_seq + k)

            # Exact Qwen4 get_vision_position_ids: T=cur_pos+t, H=cur_pos+h, W=cur_pos+w
            for t in range(llm_t):
                for h in range(llm_h):
                    for w in range(llm_w):
                        pos_t.append(cur_pos + t)
                        pos_h.append(cur_pos + h)
                        pos_w.append(cur_pos + w)

            cur_pos += max(llm_t, llm_h, llm_w)
            embeds_list.append(np.ascontiguousarray(emb, dtype=np.float32))
            grid_thws.append((gt, gh, gw))
        else:
            out_ids.append(tid)
            out_keys.append(tid)
            pos_t.append(cur_pos)
            pos_h.append(cur_pos)
            pos_w.append(cur_pos)
            cur_pos += 1

    if img_idx != len(encoded_images):
        raise ValueError(f"Provided {len(encoded_images)} images, but chat template had {img_idx} placeholders")

    seq_len = len(out_ids)
    pos3d = np.array([pos_t, pos_h, pos_w], dtype=np.int32)
    max_pos = int(pos3d.max()) if seq_len > 0 else -1
    rope_delta = (max_pos + 1) - seq_len

    return PreparedVisionPrompt(
        token_ids=out_ids,
        cache_keys=out_keys,
        pos3d=np.ascontiguousarray(pos3d, dtype=np.int32),
        rope_delta=int(rope_delta),
        img_positions=np.asarray(img_positions, dtype=np.int32),
        img_embeds=np.ascontiguousarray(np.concatenate(embeds_list, axis=0), dtype=np.float32),
        grid_thws=grid_thws,
    )
