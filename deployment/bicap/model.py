"""Inference architecture matching V6.3 SCST Resume Clean (worker cell 6)."""


import torch
from torch import nn
import torch.nn.functional as F

from .decoder import LanguageDecoder, VisualQueryPool, _scaled_attend, _split_attention_heads
from .generation import (
    constrained_logp,
    decode_text,
    generate_language_memory,
    generate_memory,
    load_ce,
    reorder_cache,
)
from .vision import LANGS, LoRALinear, Stage, Vision, _SWIN_LINEAR_NAMES, _build_smoke_proxy, sha256_file


class BilingualCaptioner(nn.Module):
    def __init__(
        self,
        vocab: int,
        pad: int,
        d: int,
        heads: int,
        layers: int,
        max_len: int,
        dropout: float,
        vision: Vision,
        size: int,
        text_dim: int = 256,
        train_heads: bool = True,
    ):
        super().__init__()
        self.vision = vision
        self.grid = size // 32
        self.d = d
        self.max_len = max_len
        self.pad = pad
        channels = vision.channels

        self.project = nn.ModuleList([
            nn.Sequential(nn.Conv2d(ch, d, kernel_size=factor, stride=factor), nn.GroupNorm(1, d))
            for ch, factor in zip(channels, (4, 2, 1))
        ])
        self.gate = nn.Sequential(nn.Linear(3 * d, d // 2), nn.GELU(), nn.Linear(d // 2, 3))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

        self.visual_position = nn.Parameter(torch.empty(1, self.grid * self.grid, d))
        self.detail_position = nn.Parameter(torch.empty(1, (2 * self.grid) ** 2, d))
        self.memory_type = nn.Parameter(torch.empty(5, d))
        for param in (self.visual_position, self.detail_position, self.memory_type):
            nn.init.normal_(param, std=0.02)

        self.detail_project = nn.Sequential(nn.Conv2d(channels[1], d, 1), nn.GroupNorm(1, d))
        self.fusion_norm = nn.LayerNorm(d)
        self.detail_norm = nn.LayerNorm(d)

        # High-resolution stage 2 and top-down dense context supplement stage 3.
        self.lateral2 = nn.Sequential(nn.Conv2d(channels[0], d, 2, stride=2), nn.GroupNorm(1, d))
        self.detail_gate = nn.Sequential(nn.Linear(3 * d, d // 2), nn.GELU(), nn.Linear(d // 2, 3))
        nn.init.zeros_(self.detail_gate[-1].weight)
        nn.init.zeros_(self.detail_gate[-1].bias)

        self.object_queries = VisualQueryPool(d, heads, 24, dropout)
        self.scene_queries = VisualQueryPool(d, heads, 16, dropout)
        self.relation_queries = VisualQueryPool(d, heads, 16, dropout)
        self.object_geometry = nn.Sequential(nn.Linear(4, d // 2), nn.GELU(), nn.Linear(d // 2, d))
        self.object_norm = nn.LayerNorm(d)
        self.rel_subject = nn.Linear(d, d)
        self.rel_object = nn.Linear(d, d)
        self.rel_geometry = nn.Sequential(nn.Linear(7, d // 2), nn.GELU(), nn.Linear(d // 2, d))
        self.rel_norm = nn.LayerNorm(d)

        # Pixel centers in [0, 1], independent of original aspect ratio after square resize.
        coord = (torch.arange(2 * self.grid, dtype=torch.float32) + 0.5) / (2 * self.grid)
        yy, xx = torch.meshgrid(coord, coord, indexing="ij")
        self.register_buffer("detail_xy", torch.stack((xx, yy), -1).reshape(-1, 2), persistent=False)

        slot_ids = torch.arange(24)
        pairs = torch.cartesian_prod(slot_ids, slot_ids)
        pairs = pairs[pairs[:, 0] != pairs[:, 1]]
        self.register_buffer("pair_indices", pairs, persistent=False)

        self.memory_tokens = 2 * self.grid**2 + 24 + 16 + 16
        self.languages = nn.ModuleDict({
            lang: LanguageDecoder(vocab, pad, d, heads, layers, max_len, dropout)
            for lang in LANGS
        })

        if train_heads:
            self.object_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 80))
            self.region_head = nn.Linear(d, 80)
            self.slot_region_head = nn.Linear(d, 80)
            self.image_align = nn.Linear(d, text_dim, bias=False)
            # Detached auxiliary text encoders prevent alignment losses from mutating decoders.
            self.text_project = nn.ModuleDict({lang: nn.Linear(d, text_dim) for lang in LANGS})
            self.text_position = nn.ModuleDict({lang: nn.Embedding(max_len, text_dim) for lang in LANGS})
            self.text_encoder = nn.ModuleDict({
                lang: nn.TransformerEncoder(
                    nn.TransformerEncoderLayer(
                        text_dim,
                        4,
                        4 * text_dim,
                        dropout,
                        batch_first=True,
                        norm_first=True,
                        activation="gelu",
                    ),
                    2,
                    norm=nn.LayerNorm(text_dim),
                    enable_nested_tensor=False,
                )
                for lang in LANGS
            })

    def set_finetune(self, stage: int) -> None:
        self.vision.set_stage(stage)

    def encode(self, images: torch.Tensor, return_aux: bool = False):
        features = self.vision(images)
        projected: list[torch.Tensor] = []
        expected_cells = self.grid * self.grid
        for feat, proj, expected_ch in zip(features, self.project, self.vision.channels):
            if feat.ndim != 4 or feat.shape[-1] != expected_ch:
                raise RuntimeError(f"Expected NHWC features with {expected_ch} channels, got {feat.shape}")
            tokens = proj(feat.permute(0, 3, 1, 2).contiguous()).flatten(2).transpose(1, 2)
            if tokens.shape[1] != expected_cells:
                raise RuntimeError(f"Invalid projected grid {tokens.shape}")
            projected.append(tokens)

        fusion_weights = self.gate(torch.cat(projected, -1)).softmax(-1)
        weighted_sum = sum(fusion_weights[..., idx : idx + 1] * tok for idx, tok in enumerate(projected))
        fused = self.fusion_norm(projected[-1] + weighted_sum + self.visual_position)

        batch_size = images.size(0)
        grid = self.grid
        detail = self.detail_project(features[1].permute(0, 3, 1, 2).contiguous()).flatten(2).transpose(1, 2)
        shallow = self.lateral2(features[0].permute(0, 3, 1, 2).contiguous()).flatten(2).transpose(1, 2)
        top = F.interpolate(
            fused.transpose(1, 2).reshape(batch_size, self.d, grid, grid),
            size=(2 * grid, 2 * grid),
            mode="bilinear",
            align_corners=False,
        ).flatten(2).transpose(1, 2)

        detail_weights = self.detail_gate(torch.cat((detail, shallow, top), -1)).softmax(-1)
        detail = self.detail_norm(
            detail
            + detail_weights[..., 0:1] * detail
            + detail_weights[..., 1:2] * shallow
            + detail_weights[..., 2:3] * top
            + self.detail_position
        )

        # Object slots query the full-resolution detail pyramid rather than prepooled tokens.
        objects, attn = self.object_queries(detail, return_map=True)
        with torch.autocast(device_type=images.device.type, enabled=False):
            prob = attn.float()
            xy = self.detail_xy.float()
            center = prob @ xy
            second_moment = prob @ xy.square()
            spread = (second_moment - center.square()).clamp_min(1e-6).sqrt()
            geometry = torch.cat((center, spread), -1)
        objects = self.object_norm(objects + self.object_geometry(geometry.to(objects.dtype)))

        # Ordered pairs exclude self-pairs and use learned cross-attention pair pooling.
        src_idx, dst_idx = self.pair_indices.unbind(-1)
        delta = center[:, dst_idx] - center[:, src_idx]
        distance = delta.square().sum(-1, keepdim=True).clamp_min(1e-6).sqrt()
        rel_geo = torch.cat((delta, distance, spread[:, src_idx], spread[:, dst_idx]), -1)
        pair_features = self.rel_norm(
            self.rel_subject(objects[:, src_idx])
            + self.rel_object(objects[:, dst_idx])
            + self.rel_geometry(rel_geo.to(objects.dtype))
        )
        relations, _ = self.relation_queries(pair_features)
        scene, _ = self.scene_queries(torch.cat((fused, detail), 1))
        fine = F.avg_pool2d(
            detail.transpose(1, 2).reshape(batch_size, self.d, 2 * grid, 2 * grid),
            2,
        ).flatten(2).transpose(1, 2)

        memories = (fused, fine, objects, relations, scene)
        memory = torch.cat(
            [segment + self.memory_type[idx].to(segment.dtype) for idx, segment in enumerate(memories)],
            dim=1,
        )
        if memory.size(1) != self.memory_tokens:
            raise RuntimeError("Unexpected structured memory shape")
        if not return_aux:
            return memory

        assignment = prob.reshape(batch_size, 24, grid, 2, grid, 2).sum((3, 5)).flatten(2)
        assignment = assignment / assignment.sum(1, keepdim=True).clamp_min(1e-6)
        with torch.autocast(device_type=images.device.type, enabled=False):
            slot_logits = self.slot_region_head(objects.float())
            slot_regions = assignment.transpose(1, 2) @ slot_logits
        aux = {
            "slots": objects,
            "slot_regions": slot_regions,
            "attention": prob,
            "geometry": geometry,
        }
        return memory, aux

    def decode(
        self,
        ids: torch.Tensor,
        memory: torch.Tensor,
        lang: str = "en",
        last_only: bool = False,
    ) -> torch.Tensor:
        return self.languages[lang].decode(ids, memory, last_only)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.encode(images)

__all__ = [
    "BilingualCaptioner",
    "LANGS",
    "LanguageDecoder",
    "LoRALinear",
    "Stage",
    "Vision",
    "VisualQueryPool",
    "_SWIN_LINEAR_NAMES",
    "_build_smoke_proxy",
    "_scaled_attend",
    "_split_attention_heads",
    "constrained_logp",
    "decode_text",
    "generate_language_memory",
    "generate_memory",
    "load_ce",
    "reorder_cache",
    "sha256_file",
]
