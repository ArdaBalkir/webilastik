"""Blind CPU whole-brain histology alignment endpoints for Webilastik 2.0.

Drop trained ``*.pt`` checkpoints (raw ``best.pt`` or weights-only stripped ``.pt``)
into ``WHOLE_BRAIN_MODELS_DIR`` (default: ``<repo>/models/whole-brain``).
Every route is authenticated via the main server's bearer token dependency.
No EBRAINS bucket URLs or credentials are accepted or touched by this module —
callers upload only downscaled section preview images and acquisition metadata.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import math
import os
import pathlib
import re
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from fastapi import APIRouter, Header, HTTPException, Request
from PIL import Image

logger = logging.getLogger(__name__)

# ── Constants & acquisition metadata ──────────────────────────────────────────

_SAFE_MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_MAX_SECTIONS = 512
_MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MiB per preview image
_MAX_LOADED_MODELS = int(os.environ.get("WHOLE_BRAIN_CACHE_SIZE", "2"))

PROGRESSIONS: Dict[str, Dict[str, Tuple[int, int, int]]] = {
    "coronal": {
        "anterior_to_posterior": (0, -1, 0),
        "posterior_to_anterior": (0, 1, 0),
    },
    "sagittal": {
        "left_to_right": (1, 0, 0),
        "right_to_left": (-1, 0, 0),
    },
    "horizontal": {
        "dorsal_to_ventral": (0, 0, -1),
        "ventral_to_dorsal": (0, 0, 1),
    },
}

_PROGRESSION_ALIASES: Dict[str, str] = {
    "front-to-back": "anterior_to_posterior",
    "front_to_back": "anterior_to_posterior",
    "anterior-to-posterior": "anterior_to_posterior",
    "back-to-front": "posterior_to_anterior",
    "back_to_front": "posterior_to_anterior",
    "posterior-to-anterior": "posterior_to_anterior",
    "left-to-right": "left_to_right",
    "right-to-left": "right_to_left",
    "top-to-bottom": "dorsal_to_ventral",
    "top_to_bottom": "dorsal_to_ventral",
    "dorsal-to-ventral": "dorsal_to_ventral",
    "bottom-to-top": "ventral_to_dorsal",
    "bottom_to_top": "ventral_to_dorsal",
    "ventral-to-dorsal": "ventral_to_dorsal",
}

_DEFAULT_FRAMES: Dict[str, List[List[float]]] = {
    "coronal": [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]],
    "sagittal": [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
    "horizontal": [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]],
}

_SEGFORMER_BLOCK_MAP = (
    ("layernorm_before.", "layer_norm_1."),
    ("layernorm_after.", "layer_norm_2."),
    ("attention.q_proj.", "attention.self.query."),
    ("attention.k_proj.", "attention.self.key."),
    ("attention.v_proj.", "attention.self.value."),
    ("attention.o_proj.", "attention.output.dense."),
    ("attention.sequence_reduction.sequence_reduction.", "attention.self.sr."),
    ("attention.sequence_reduction.layer_norm.", "attention.self.layer_norm."),
    ("mlp.fc1.", "mlp.dense1."),
    ("mlp.fc2.", "mlp.dense2."),
)

# Dedicated single-worker executor so CPU inference requests queue cleanly without
# oversubscribing PyTorch's intra-op thread pool.
_wb_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="whole-brain")
_cache_lock = threading.Lock()
_meta_cache: Dict[str, Tuple[int, int, Dict[str, Any]]] = {}
_model_cache: "OrderedDict[Tuple[str, int, int], Dict[str, Any]]" = OrderedDict()


def get_models_dir() -> pathlib.Path:
    raw = os.environ.get("WHOLE_BRAIN_MODELS_DIR", "").strip()
    if raw:
        return pathlib.Path(raw).expanduser().resolve()
    return (pathlib.Path(__file__).resolve().parent.parent / "models" / "whole-brain").resolve()


def _torch_available() -> bool:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        return True
    except Exception:
        return False


def _normalize_plane_and_progression(plane: str, progression: str) -> Tuple[str, str]:
    p = str(plane or "").strip().lower()
    if p not in PROGRESSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported plane {plane!r}. Expected one of: {', '.join(PROGRESSIONS)}.",
        )
    raw_prog = str(progression or "").strip().lower()
    prog = _PROGRESSION_ALIASES.get(raw_prog, raw_prog)
    if prog not in PROGRESSIONS[p]:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported progression {progression!r} for plane {p!r}. "
                f"Expected one of: {', '.join(PROGRESSIONS[p])}."
            ),
        )
    return p, prog


def _infer_atlas_meta(checkpoint: Dict[str, Any], filename: str) -> Dict[str, Any]:
    atlas_info = checkpoint.get("atlas") or {}
    snap = atlas_info.get("manifest_snapshot") or {}
    geom = snap.get("geometry") or {}
    v2w = geom.get("voxel_to_world")
    voxel_size_mm: Optional[float] = None
    if isinstance(v2w, list) and len(v2w) >= 3:
        try:
            mat = np.asarray(v2w, dtype=float)[:3, :3]
            norms = np.linalg.norm(mat, axis=0)
            if np.all(norms > 0):
                voxel_size_mm = float(np.median(norms))
        except Exception:
            voxel_size_mm = None

    raw_id = f"{atlas_info.get('id', '')} {snap.get('name', '')} {filename}".lower()
    if "whs" in raw_id or "waxholm" in raw_id or "rat" in raw_id:
        species = "rat"
        atlas_name = "WHS_SD_Rat_v4_39um"
        if voxel_size_mm is None:
            voxel_size_mm = 0.0390625
    else:
        species = "mouse"
        atlas_name = "ABA_Mouse_CCFv3_2017_25um"
        if voxel_size_mm is None:
            voxel_size_mm = 0.025

    cfg = checkpoint.get("config") or {}
    return {
        "atlas": atlas_name,
        "species": species,
        "voxel_size_mm": round(float(voxel_size_mm), 7),
        "image_size": int(cfg.get("image_size", 256)),
        "input_mode": str(cfg.get("input_mode", "rgb_gray")),
        "model_type": str(checkpoint.get("model_type", "")),
        "planes": list(PROGRESSIONS.keys()),
        "progressions": {k: list(v.keys()) for k, v in PROGRESSIONS.items()},
    }


def _resolve_model_path(model_name: str) -> pathlib.Path:
    clean = str(model_name or "").strip()
    if clean.endswith(".pt"):
        clean = clean[:-3]
    if not _SAFE_MODEL_RE.fullmatch(clean):
        raise HTTPException(status_code=400, detail="Invalid model name.")
    models_dir = get_models_dir()
    candidate = (models_dir / f"{clean}.pt").resolve()
    if not candidate.is_relative_to(models_dir) or not candidate.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"Model {clean!r} not found in {models_dir}.",
        )
    return candidate


def _load_snapshot(path: pathlib.Path) -> Dict[str, Any]:
    import torch

    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        return torch.load(path, map_location="cpu", weights_only=True)


def _remap_segformer_state_dict(state_dict: Dict[str, Any], target_keys) -> Dict[str, Any]:
    target = set(target_keys)
    has_v5_target = any(k.startswith("encoder.net.stages.") for k in target)
    has_v4_target = any(k.startswith("encoder.net.encoder.") for k in target)
    has_v5_src = any(k.startswith("encoder.net.stages.") for k in state_dict)
    has_v4_src = any(k.startswith("encoder.net.encoder.") for k in state_dict)
    if (has_v5_src and has_v5_target) or (has_v4_src and has_v4_target):
        return state_dict

    remapped: Dict[str, Any] = {}
    for key, val in state_dict.items():
        new_key = key
        if has_v5_src and has_v4_target:
            m = re.match(r"^encoder\.net\.stages\.(\d+)\.patch_embeddings\.(.+)$", key)
            if m:
                new_key = f"encoder.net.encoder.patch_embeddings.{m.group(1)}.{m.group(2)}"
            else:
                m = re.match(r"^encoder\.net\.stages\.(\d+)\.layer_norm\.(.+)$", key)
                if m:
                    new_key = f"encoder.net.encoder.layer_norm.{m.group(1)}.{m.group(2)}"
                else:
                    m = re.match(r"^encoder\.net\.stages\.(\d+)\.blocks\.(\d+)\.(.+)$", key)
                    if m:
                        sub = m.group(3)
                        for v5_sub, v4_sub in _SEGFORMER_BLOCK_MAP:
                            if sub.startswith(v5_sub):
                                sub = v4_sub + sub[len(v5_sub):]
                                break
                        new_key = f"encoder.net.encoder.block.{m.group(1)}.{m.group(2)}.{sub}"
        elif has_v4_src and has_v5_target:
            m = re.match(r"^encoder\.net\.encoder\.patch_embeddings\.(\d+)\.(.+)$", key)
            if m:
                new_key = f"encoder.net.stages.{m.group(1)}.patch_embeddings.{m.group(2)}"
            else:
                m = re.match(r"^encoder\.net\.encoder\.layer_norm\.(\d+)\.(.+)$", key)
                if m:
                    new_key = f"encoder.net.stages.{m.group(1)}.layer_norm.{m.group(2)}"
                else:
                    m = re.match(r"^encoder\.net\.encoder\.block\.(\d+)\.(\d+)\.(.+)$", key)
                    if m:
                        sub = m.group(3)
                        for v5_sub, v4_sub in _SEGFORMER_BLOCK_MAP:
                            if sub.startswith(v4_sub):
                                sub = v5_sub + sub[len(v4_sub):]
                                break
                        new_key = f"encoder.net.stages.{m.group(1)}.blocks.{m.group(2)}.{sub}"
        remapped[new_key] = val
    return remapped


# ── Self-contained inference architecture (exact match to synthetic-tests) ────


def _build_conditioned_model(saved: Dict[str, Any]):
    import torch
    from torch import nn
    from torch.nn import functional as F
    from transformers import SegformerConfig, SegformerModel

    class MiTStages(nn.Module):
        channels = (64, 128, 320, 512)

        def __init__(self):
            super().__init__()
            self.net = SegformerModel(
                SegformerConfig(
                    hidden_sizes=list(self.channels),
                    depths=[2, 2, 2, 2],
                    num_attention_heads=[1, 2, 5, 8],
                    sr_ratios=[8, 4, 2, 1],
                    mlp_ratios=[4, 4, 4, 4],
                    drop_path_rate=0.0,
                    hidden_dropout_prob=0.0,
                    attention_probs_dropout_prob=0.0,
                    layer_norm_eps=1e-6,
                )
            )

        def forward(self, images):
            return self.net(images, output_hidden_states=True).hidden_states

    class SpatialPyramid(nn.Module):
        def __init__(self, channels):
            super().__init__()
            self.projections = nn.ModuleList([nn.Conv2d(c, 32, 1) for c in channels])

        def forward(self, features):
            return torch.cat(
                [
                    F.adaptive_avg_pool2d(F.gelu(project(value)), (4, 4)).flatten(1)
                    for value, project in zip(features, self.projections)
                ],
                dim=1,
            )

    def _fit_section_line(section_positions, weights, x, valid, direction, center, normal, atlas_center):
        mask = valid.to(x.dtype)
        count = mask.sum(1, keepdim=True)
        mean = (x * mask).sum(1, keepdim=True) / count
        spread = (((x - mean) * mask).square().sum(1, keepdim=True) / count).sqrt().clamp_min(1e-6)
        xn = (x - mean) / spread * mask
        w = weights
        for _ in range(3):
            sw = w.sum(1, keepdim=True).clamp_min(1e-6)
            mx = (w * xn).sum(1, keepdim=True) / sw
            my = (w * section_positions).sum(1, keepdim=True) / sw
            slope = (w * (xn - mx) * (section_positions - my)).sum(1, keepdim=True) / (
                (w * (xn - mx).square()).sum(1, keepdim=True).clamp_min(1e-6)
            )
            slope = direction[:, None] * F.softplus(direction[:, None] * slope * 20) / 20
            intercept = my - slope * mx
            residual = (section_positions - (intercept + slope * xn)).abs().detach()
            huber = (0.5 / residual.clamp_min(0.5)).clamp_max(1.0)
            w = weights * huber
        fitted = (intercept + slope * xn) * mask
        base = atlas_center[None] + ((center - atlas_center[None]) * 0)
        inplane = (center - atlas_center[None]) - (
            ((center - atlas_center[None]) * normal).sum(-1, keepdim=True) * normal
        )
        middle = intercept.squeeze(1)
        new_center = base + inplane + middle[:, None] * normal
        depths = (fitted - middle[:, None]) * mask
        lengths = valid.sum(1)
        last = depths.gather(1, (lengths - 1)[:, None]).squeeze(1)
        extent = (last - depths[:, 0]).abs()
        return depths, extent, new_center

    class ConditionedChunkInferenceModel(nn.Module):
        def __init__(self, ckpt: Dict[str, Any]):
            super().__init__()
            cfg = ckpt.get("config") or {}
            encoder_name = cfg.get("encoder_name", "mit_b1_multiscale")
            if encoder_name != "mit_b1_multiscale":
                raise ValueError(f"Unsupported encoder_name in checkpoint: {encoder_name!r}")

            self.encoder = MiTStages()
            self.pool = SpatialPyramid(self.encoder.channels)
            self.project = nn.Sequential(nn.Flatten(), nn.Linear(2048, 192), nn.GELU())
            self.position = nn.Linear(5, 192)
            layer = nn.TransformerEncoderLayer(
                192, 4, 384, dropout=0.0, batch_first=True, norm_first=True
            )
            self.context = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)

            families = int(ckpt.get("families", 15))
            self.families = families
            self.family_head = nn.Linear(192, families)
            self.landmark_head = nn.Linear(192, (families - 1) * 2)

            self.register_buffer("atlas_center", torch.as_tensor(ckpt["atlas_center_mm"], dtype=torch.float32))
            self.register_buffer("length_scale", torch.tensor(float(ckpt["length_scale_mm"]), dtype=torch.float32))

            self.model_type = str(ckpt.get("model_type", "bbp_metadata_conditioned_chunk_v2"))
            self.minimum_log_span = -3.0 if self.model_type == "bbp_metadata_conditioned_chunk_v1" else -5.0
            self.maximum_log_extent = 0.7 if self.minimum_log_span == -3.0 else 1.0
            self.use_images = bool(cfg.get("use_images", True))
            self.position_mode = str(cfg.get("position_mode", "series_extent"))
            self.pooling_mode = str(cfg.get("pooling_mode", "mean"))
            self.predict_tissue_box = bool(cfg.get("predict_tissue_box", False))
            self.even_spacing = bool(cfg.get("even_spacing", False))
            sr = cfg.get("shared_rotation_deg")
            self.shared_rotation_deg = None if sr is None else float(sr)
            self.encoder_microbatch = int(cfg.get("encoder_microbatch", 12))

            if self.position_mode == "per_section_line":
                self.position_head = nn.Linear(192, 2)
            if self.predict_tissue_box:
                self.box_head = nn.Linear(192, 4)

            self.cutting = nn.Embedding(6, 192)
            global_in = 576 if self.pooling_mode == "mean_endpoints" else 192
            self.global_head = nn.Linear(global_in, 6)
            self.local_head = nn.Linear(192, 6)

            self.register_buffer(
                "canonical_frames",
                torch.tensor(
                    [_DEFAULT_FRAMES[f] for f in ("coronal", "sagittal", "horizontal")],
                    dtype=torch.float32,
                ),
            )
            self.register_buffer(
                "canonical_depth_extent",
                torch.tensor(
                    ckpt.get("canonical_depth_extent") or [14.15, 11.4, 8.0],
                    dtype=torch.float32,
                ),
            )
            self.register_buffer(
                "canonical_image_spans",
                torch.tensor(
                    ckpt.get("canonical_image_spans") or [[13.5, 9.5], [16.0, 9.5], [13.5, 16.0]],
                    dtype=torch.float32,
                ),
            )

        def encode(self, images, microbatch=None):
            mb = self.encoder_microbatch if microbatch is None else microbatch
            return torch.cat([self.project(self.pool(self.encoder(b))) for b in images.split(mb)])

        def forward_features(self, features, valid, family, direction, positions=None):
            lengths = valid.sum(1)
            ordinal = torch.arange(features.shape[1], device=features.device)[None, :]
            rank = ordinal / (lengths[:, None] - 1)
            pos = torch.stack(
                (
                    rank,
                    rank.square(),
                    (rank * torch.pi).sin(),
                    (rank * torch.pi).cos(),
                    lengths[:, None].expand_as(rank) / 64,
                ),
                -1,
            )
            identity = family * 2 + (direction < 0).long()
            context = self.context(
                features + self.position(pos) + self.cutting(identity)[:, None],
                src_key_padding_mask=~valid,
            )
            mean_pooled = (context * valid[..., None]).sum(1) / lengths[:, None]
            if self.pooling_mode == "mean_endpoints":
                first_tok = context[:, 0]
                last_idx = (lengths - 1)[:, None, None].expand(-1, 1, context.shape[-1])
                last_tok = context.gather(1, last_idx).squeeze(1)
                neg_pole = torch.where(direction[:, None] > 0, first_tok, last_tok)
                pos_pole = torch.where(direction[:, None] > 0, last_tok, first_tok)
                pooled = torch.cat((mean_pooled, neg_pole, pos_pole), dim=-1)
            else:
                pooled = mean_pooled

            global_raw, local = self.global_head(pooled), self.local_head(context)
            canonical = self.canonical_frames[family]
            base_u, base_v, base_n = canonical.unbind(-1)
            slopes = global_raw[:, 3:5].tanh() * 0.55
            normal = F.normalize(base_n + slopes[:, :1] * base_u + slopes[:, 1:] * base_v, dim=-1)
            base_u = F.normalize(base_u - (base_u * normal).sum(-1, keepdim=True) * normal, dim=-1)
            base_v = torch.linalg.cross(normal, base_u, dim=-1)
            center = self.atlas_center + global_raw[:, :3] * self.length_scale
            extent = (
                self.canonical_depth_extent[family]
                * 0.65
                * global_raw[:, 5].clamp(-4, self.maximum_log_extent).exp()
            )
            if self.position_mode == "per_section_line":
                x = (positions if positions is not None else ordinal.expand_as(rank)).to(features.dtype)
                raw = self.position_head(context)
                first = x[:, :1]
                last = x.gather(1, (lengths - 1)[:, None])
                frac = (x - first) / (last - first).clamp_min(1e-6)
                middle = ((center - self.atlas_center) * normal).sum(-1, keepdim=True)
                prior = middle + direction[:, None] * (frac - 0.5) * extent[:, None]
                section_positions = (prior + raw[..., 0] * self.length_scale * 0.5) * valid
                weights = torch.sigmoid(raw[..., 1] + 2.0) * valid
                depths, extent, center = _fit_section_line(
                    section_positions, weights, x, valid, direction, center, normal, self.atlas_center
                )
            else:
                if self.even_spacing:
                    x = (positions if positions is not None else ordinal.expand_as(rank)).to(features.dtype)
                    first = x[:, :1]
                    last = x.gather(1, (lengths - 1)[:, None])
                    progress = ((x - first) / (last - first).clamp_min(1e-6)) * valid
                else:
                    steps = F.softplus(local[..., 5]) * valid * (ordinal > 0)
                    progress = steps.cumsum(1) / steps.sum(1, keepdim=True).clamp_min(1e-6)
                depths = (progress - 0.5) * extent[:, None] * direction[:, None]

            centers = center[:, None] + depths[..., None] * normal[:, None]
            centers = centers + self.length_scale * (
                local[..., :1] * base_u[:, None] + local[..., 1:2] * base_v[:, None]
            )
            angle = local[..., 2] * torch.pi
            if self.shared_rotation_deg is not None:
                sin_mean = (angle.sin() * valid).sum(1, keepdim=True) / lengths[:, None]
                cos_mean = (angle.cos() * valid).sum(1, keepdim=True) / lengths[:, None]
                base_angle = torch.atan2(sin_mean, cos_mean)
                if self.shared_rotation_deg <= 0.0:
                    angle = base_angle.expand_as(angle)
                else:
                    limit = self.shared_rotation_deg * (torch.pi / 180.0)
                    delta = torch.atan2((angle - base_angle).sin(), (angle - base_angle).cos())
                    angle = base_angle + limit * torch.tanh(delta / limit)

            u_axis = angle.cos()[..., None] * base_u[:, None] + angle.sin()[..., None] * base_v[:, None]
            v_axis = -angle.sin()[..., None] * base_u[:, None] + angle.cos()[..., None] * base_v[:, None]
            spans = (
                self.canonical_image_spans[family, None]
                * local[..., 3:5].clamp(self.minimum_log_span, 1).exp()
            )
            u, v = u_axis * spans[..., :1], v_axis * spans[..., 1:]
            return {
                "planes": torch.stack((centers - (u + v) / 2, u, v), -2),
                "shared_normal": normal,
                "applied_direction": direction,
            }

    model = ConditionedChunkInferenceModel(saved)
    remapped = _remap_segformer_state_dict(saved["model_state"], model.state_dict().keys())
    model.load_state_dict(remapped)
    model.eval()
    return model


def _letterbox(image: Image.Image, target_size: int) -> Tuple[np.ndarray, Dict[str, Any]]:
    gray_rgb = image.convert("L").convert("RGB")
    width, height = gray_rgb.size
    scale = min(target_size / width, target_size / height)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    left, top = (target_size - size[0]) // 2, (target_size - size[1]) // 2
    canvas = Image.new("RGB", (target_size, target_size), (255, 255, 255))
    canvas.paste(gray_rgb.resize(size, Image.Resampling.LANCZOS), (left, top))
    mapping = {
        "source_size": [width, height],
        "network_size": [target_size, target_size],
        "resized_size": list(size),
        "padding_left_top": [left, top],
        "source_uv_origin_in_canvas": [left / target_size, top / target_size],
        "source_uv_span_in_canvas": [size[0] / target_size, size[1] / target_size],
    }
    return np.asarray(canvas), mapping


def _plane_to_source(plane: np.ndarray, mapping: Dict[str, Any]) -> np.ndarray:
    plane = np.asarray(plane, dtype=float)
    offset = mapping["source_uv_origin_in_canvas"]
    span = mapping["source_uv_span_in_canvas"]
    return np.stack(
        (
            plane[0] + offset[0] * plane[1] + offset[1] * plane[2],
            span[0] * plane[1],
            span[1] * plane[2],
        )
    )


def _encode_section_channels(arr: np.ndarray, input_mode: str = "rgb_gray"):
    import torch

    def _to_tensor(rgb: np.ndarray):
        value = torch.from_numpy(np.asarray(rgb).copy()).permute(2, 0, 1).float() / 255.0
        mean = value.new_tensor([0.485, 0.456, 0.406])[:, None, None]
        std = value.new_tensor([0.229, 0.224, 0.225])[:, None, None]
        return (value - mean) / std

    if input_mode == "rgb_gray":
        if arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, axis=-1)
        return _to_tensor(arr)
    if input_mode != "multi_cue_v1":
        raise ValueError(f"Unknown section input_mode: {input_mode!r}")

    gray = np.asarray(arr, dtype=np.float32)
    if gray.ndim == 3:
        gray = gray[..., 0]
    bg = float(np.percentile(gray, 98.0))
    dark = np.maximum(bg - gray, 0.0)
    hi = max(float(np.percentile(dark, 99.0)), 8.0)
    stretched = 255.0 * (1.0 - np.clip(dark / hi, 0.0, 1.0))
    clean = np.maximum(dark - max(2.5, bg * 0.01), 0.0)
    rim = 255.0 * (1.0 - np.sqrt(np.clip(clean / hi, 0.0, 1.0)))
    stacked = np.stack((np.clip(gray, 0.0, 255.0), stretched, rim), axis=-1)
    return _to_tensor(stacked)


def _get_or_load_model(path: pathlib.Path) -> Dict[str, Any]:
    stat = path.stat()
    key = (path.stem, stat.st_mtime_ns, stat.st_size)
    with _cache_lock:
        if key in _model_cache:
            _model_cache.move_to_end(key)
            return _model_cache[key]

    t0 = time.perf_counter()
    saved = _load_snapshot(path)
    meta = _infer_atlas_meta(saved, path.name)
    model = _build_conditioned_model(saved)
    bundle = {"model": model, "meta": meta}
    logger.info(
        "[whole-brain] loaded %s (%s, %dpx) in %.2fs",
        path.name,
        meta["atlas"],
        meta["image_size"],
        time.perf_counter() - t0,
    )

    with _cache_lock:
        _meta_cache[path.stem] = (stat.st_mtime_ns, stat.st_size, meta)
        _model_cache[key] = bundle
        _model_cache.move_to_end(key)
        while len(_model_cache) > max(1, _MAX_LOADED_MODELS):
            evicted_key, _ = _model_cache.popitem(last=False)
            logger.info("[whole-brain] evicted cached model %s", evicted_key[0])
    return bundle


def _list_models_sync() -> Dict[str, Any]:
    models_dir = get_models_dir()
    torch_ok = _torch_available()
    entries: List[Dict[str, Any]] = []
    if models_dir.is_dir():
        for pt_path in sorted(models_dir.glob("*.pt")):
            if not _SAFE_MODEL_RE.fullmatch(pt_path.stem):
                continue
            stat = pt_path.stat()
            cached = _meta_cache.get(pt_path.stem)
            if cached and cached[0] == stat.st_mtime_ns and cached[1] == stat.st_size:
                meta = cached[2]
            else:
                if torch_ok:
                    try:
                        saved = _load_snapshot(pt_path)
                        meta = _infer_atlas_meta(saved, pt_path.name)
                    except Exception as exc:
                        logger.warning("[whole-brain] could not inspect %s: %s", pt_path.name, exc)
                        meta = _infer_atlas_meta({}, pt_path.name)
                else:
                    meta = _infer_atlas_meta({}, pt_path.name)
                _meta_cache[pt_path.stem] = (stat.st_mtime_ns, stat.st_size, meta)

            entries.append(
                {
                    "name": pt_path.stem,
                    "filename": pt_path.name,
                    "size_mb": round(stat.st_size / (1024 * 1024), 1),
                    **meta,
                }
            )
    return {
        "models_dir": str(models_dir),
        "torch_available": torch_ok,
        "models": entries,
    }


def _select_dzi_level(width: int, height: int, max_long_edge: int) -> Tuple[int, int, int]:
    """Return (level, level_width, level_height) for the highest DZI level <= max_long_edge."""
    max_dim = max(width, height)
    max_level = 0 if max_dim <= 1 else math.ceil(math.log2(max_dim))
    levels: List[Tuple[int, int, int]] = []
    cur_w, cur_h = width, height
    for lvl in range(max_level, -1, -1):
        levels.append((lvl, cur_w, cur_h))
        cur_w = math.ceil(cur_w / 2)
        cur_h = math.ceil(cur_h / 2)
    # levels is high -> low; pick the highest resolution whose longest edge fits
    for lvl, lw, lh in levels:
        if max(lw, lh) <= max_long_edge:
            return lvl, lw, lh
    return levels[-1]


def _fetch_dzip_preview_image(
    dzip_url: str,
    bearer_token: Optional[str],
    max_long_edge: int = 256,
) -> Tuple[Image.Image, int, int]:
    """Fetch a low-resolution stitched section preview directly from an EBRAINS DZIP."""
    from .dzi_source import DzipSource
    from .security import validate_url

    validate_url(dzip_url, proxy_only=True)
    src = DzipSource(dzip_url, bearer_token=bearer_token)
    dzi_name, meta = src.find_dzi()
    level, lw, lh = _select_dzi_level(meta.width, meta.height, max_long_edge)
    ts, ol = meta.tile_size, meta.overlap
    cols = math.ceil(lw / ts)
    rows = math.ceil(lh / ts)

    if cols == 1 and rows == 1:
        tile_arr = src.get_tile(dzi_name, level, 0, 0, meta.format)
        return Image.fromarray(tile_arr), meta.width, meta.height

    canvas = Image.new("RGB", (lw, lh), (255, 255, 255))
    for row in range(rows):
        for col in range(cols):
            tile_arr = src.get_tile(dzi_name, level, col, row, meta.format)
            left_ol = 0 if col == 0 else ol
            top_ol = 0 if row == 0 else ol
            dest_x = col * ts
            dest_y = row * ts
            core_w = min(ts, lw - dest_x)
            core_h = min(ts, lh - dest_y)
            crop = tile_arr[top_ol : top_ol + core_h, left_ol : left_ol + core_w]
            canvas.paste(Image.fromarray(crop), (dest_x, dest_y))
    return canvas, meta.width, meta.height


def _predict_images_sync(
    model_path: pathlib.Path,
    plane: str,
    progression: str,
    sections: List[Dict[str, Any]],
    images: List[Image.Image],
) -> Dict[str, Any]:
    import torch

    t0 = time.perf_counter()
    bundle = _get_or_load_model(model_path)
    model = bundle["model"]
    meta = bundle["meta"]
    image_size = int(meta["image_size"])
    input_mode = str(meta["input_mode"])
    voxel_size_mm = float(meta["voxel_size_mm"])

    features = []
    mappings = []
    with torch.inference_mode():
        for start in range(0, len(images), 12):
            pixels = []
            for img in images[start : start + 12]:
                arr, mapping = _letterbox(img, image_size)
                pixels.append(_encode_section_channels(arr, input_mode))
                mappings.append(mapping)
            features.append(
                model.encode(torch.stack(pixels))
                if model.use_images
                else torch.zeros((len(pixels), 192))
            )

        feat_tensor = torch.cat(features)[None]
        valid = torch.ones(feat_tensor.shape[:2], dtype=torch.bool)
        family_index = ("coronal", "sagittal", "horizontal").index(plane)
        unit_vec = np.asarray(PROGRESSIONS[plane][progression], dtype=float)
        normal = model.canonical_frames[family_index, :, 2].cpu().numpy()
        sign = int(np.sign(np.dot(normal, unit_vec))) or 1

        positions = None
        if model.position_mode == "per_section_line" or model.even_spacing:
            snrs = [sec.get("snr") for sec in sections]
            if all(isinstance(s, (int, float)) and np.isfinite(s) for s in snrs):
                pos_arr = np.asarray(snrs, dtype=np.float32)
                diffs = np.diff(pos_arr)
                if np.all(diffs < 0):
                    pos_arr = pos_arr[0] - pos_arr
                    diffs = np.diff(pos_arr)
                if np.all(diffs > 0):
                    positions = torch.from_numpy(pos_arr[None, :])
            if positions is None:
                positions = torch.arange(len(sections), dtype=feat_tensor.dtype)[None, :]

        result = model.forward_features(
            feat_tensor,
            valid,
            torch.tensor([family_index], dtype=torch.long),
            torch.tensor([sign], dtype=torch.long),
            positions=positions,
        )
        planes_canvas = result["planes"][0].cpu().numpy()

    out_sections = []
    for idx, (sec, plane_canvas, mapping) in enumerate(zip(sections, planes_canvas, mappings)):
        plane_mm = _plane_to_source(plane_canvas, mapping)
        ouv_voxels = (plane_mm / voxel_size_mm).reshape(9).tolist()
        out_sections.append(
            {
                "filename": sec.get("filename", f"section_{idx + 1}.png"),
                "snr": sec.get("snr", idx + 1),
                "width": sec.get("width") or mapping["source_size"][0],
                "height": sec.get("height") or mapping["source_size"][1],
                "ouv": [round(float(v), 4) for v in ouv_voxels],
            }
        )

    elapsed = time.perf_counter() - t0
    logger.info(
        "[whole-brain] predicted %d sections with %s (%s/%s) in %.2fs",
        len(out_sections),
        model_path.stem,
        plane,
        progression,
        elapsed,
    )
    return {
        "model": model_path.stem,
        "atlas": meta["atlas"],
        "species": meta["species"],
        "voxel_size_mm": voxel_size_mm,
        "plane": plane,
        "progression": progression,
        "elapsed_sec": round(elapsed, 3),
        "sections": out_sections,
    }


def _predict_sync(
    model_path: pathlib.Path,
    plane: str,
    progression: str,
    sections: List[Dict[str, Any]],
    image_bytes_list: List[bytes],
) -> Dict[str, Any]:
    images: List[Image.Image] = []
    for raw in image_bytes_list:
        with Image.open(io.BytesIO(raw)) as img:
            images.append(img.convert("RGB"))
    return _predict_images_sync(model_path, plane, progression, sections, images)


def _predict_from_dzip_urls_sync(
    model_path: pathlib.Path,
    plane: str,
    progression: str,
    sections: List[Dict[str, Any]],
    bearer_token: Optional[str],
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    bundle = _get_or_load_model(model_path)
    target_edge = max(256, int(bundle["meta"].get("image_size", 256)))

    def _fetch_one(sec: Dict[str, Any]) -> Tuple[Image.Image, int, int]:
        url = str(sec.get("dzip_url") or "").strip()
        if not url:
            raise ValueError(f"Missing dzip_url for section {sec.get('filename')!r}")
        return _fetch_dzip_preview_image(url, bearer_token, max_long_edge=target_edge)

    workers = min(8, max(1, len(sections)))
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="wb-dzip") as pool:
        fetched = list(pool.map(_fetch_one, sections))

    images: List[Image.Image] = []
    enriched_sections: List[Dict[str, Any]] = []
    for sec, (img, orig_w, orig_h) in zip(sections, fetched):
        images.append(img)
        enriched_sections.append(
            {
                **sec,
                "width": sec.get("width") or orig_w,
                "height": sec.get("height") or orig_h,
            }
        )

    fetch_sec = time.perf_counter() - t0
    logger.info(
        "[whole-brain] fetched %d DZIP previews on VM in %.2fs",
        len(images),
        fetch_sec,
    )
    res = _predict_images_sync(model_path, plane, progression, enriched_sections, images)
    res["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    res["fetch_sec"] = round(fetch_sec, 3)
    return res


def create_whole_brain_router(auth_fn: Callable[[Optional[str]], Dict[str, Any]]) -> APIRouter:
    """Create the authenticated `/whole-brain` router mounted into `backend.server`."""
    router = APIRouter(prefix="/whole-brain", tags=["whole-brain"])

    @router.get("/models")
    async def list_whole_brain_models(
        authorization: Optional[str] = Header(default=None),
    ):
        auth_fn(authorization)
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(_wb_executor, _list_models_sync)

    @router.post("/predict/{model_name}")
    async def predict_whole_brain(
        model_name: str,
        request: Request,
        authorization: Optional[str] = Header(default=None),
    ):
        auth_fn(authorization)
        if not _torch_available():
            raise HTTPException(
                status_code=503,
                detail=(
                    "Whole-brain inference dependencies (torch, transformers) are not installed "
                    "in this environment. Install backend/requirements-whole-brain.txt."
                ),
            )

        model_path = _resolve_model_path(model_name)
        content_type = (request.headers.get("content-type") or "").lower()
        loop = asyncio.get_running_loop()

        if "application/json" in content_type:
            try:
                parsed = await request.json()
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc
            if not isinstance(parsed, dict):
                raise HTTPException(status_code=400, detail="Request body must be a JSON object.")

            plane, progression = _normalize_plane_and_progression(
                parsed.get("plane", ""),
                parsed.get("progression", ""),
            )
            sections = parsed.get("sections")
            if not isinstance(sections, list) or not (2 <= len(sections) <= _MAX_SECTIONS):
                raise HTTPException(
                    status_code=400,
                    detail=f"Request must include between 2 and {_MAX_SECTIONS} sections.",
                )

            bearer_token: Optional[str] = None
            if authorization:
                parts = authorization.split()
                bearer_token = parts[1] if len(parts) == 2 else authorization

            try:
                return await loop.run_in_executor(
                    _wb_executor,
                    _predict_from_dzip_urls_sync,
                    model_path,
                    plane,
                    progression,
                    sections,
                    bearer_token,
                )
            except HTTPException:
                raise
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:
                logger.exception("[whole-brain] DZIP URL prediction failed for %s", model_name)
                raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc

        # Fallback: multipart/form-data upload of local preview blobs
        try:
            form = await request.form()
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Expected application/json or multipart/form-data: {exc}",
            ) from exc

        manifest_raw = form.get("manifest")
        if not isinstance(manifest_raw, str):
            raise HTTPException(status_code=400, detail="Missing 'manifest' form field.")
        try:
            parsed = json.loads(manifest_raw)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid manifest JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise HTTPException(status_code=400, detail="Manifest must be a JSON object.")

        plane, progression = _normalize_plane_and_progression(
            parsed.get("plane", ""),
            parsed.get("progression", ""),
        )
        sections = parsed.get("sections")
        if not isinstance(sections, list) or not (2 <= len(sections) <= _MAX_SECTIONS):
            raise HTTPException(
                status_code=400,
                detail=f"Manifest must include between 2 and {_MAX_SECTIONS} sections.",
            )
        uploads = form.getlist("files")
        if len(uploads) != len(sections):
            raise HTTPException(
                status_code=400,
                detail=f"Uploaded file count ({len(uploads)}) must match manifest sections ({len(sections)}).",
            )

        image_bytes_list: List[bytes] = []
        for idx, upload in enumerate(uploads):
            data = await upload.read()
            if not data:
                raise HTTPException(status_code=400, detail=f"Uploaded image #{idx + 1} is empty.")
            if len(data) > _MAX_FILE_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail=f"Uploaded image #{idx + 1} exceeds {_MAX_FILE_BYTES // (1024 * 1024)} MiB limit.",
                )
            image_bytes_list.append(data)

        try:
            return await loop.run_in_executor(
                _wb_executor,
                _predict_sync,
                model_path,
                plane,
                progression,
                sections,
                image_bytes_list,
            )
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("[whole-brain] prediction failed for %s", model_name)
            raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc

    return router
