"""Inference architecture matching V6.3 SCST Resume Clean (worker cell 6).

Training-only forward paths and optional auxiliary heads are retained for exact
state_dict and parameter-count fidelity; inference runs strictly in eval mode.
"""

import hashlib
import math
from pathlib import Path

import sentencepiece as spm
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as activation_checkpoint

LANGS = ("en", "vi")
_SWIN_LINEAR_NAMES = ("attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2", "mlp.0", "mlp.3")


def sha256_file(path) -> str:
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Stage(nn.Module):
    """Lightweight stage container mirroring the timm stage attribute layout for smoke tests."""

    def __init__(self, downsample: nn.Module, blocks: nn.Module):
        super().__init__()
        self.downsample = downsample
        self.blocks = blocks


def _build_smoke_proxy() -> tuple[nn.Module, nn.ModuleList, nn.LayerNorm, tuple[int, int, int]]:
    """Construct a tiny local vision backbone used exclusively by synthetic unit tests."""

    class Attention(nn.Module):
        def __init__(self, channels: int):
            super().__init__()
            self.qkv = nn.Linear(channels, 3 * channels)
            self.proj = nn.Linear(channels, channels)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            q, k, v = self.qkv(x).chunk(3, -1)
            return self.proj(q.sigmoid() * k.sigmoid() * v)

    class Block(nn.Module):
        def __init__(self, channels: int):
            super().__init__()
            self.attn = Attention(channels)
            self.mlp = nn.Sequential(
                nn.Linear(channels, 2 * channels),
                nn.GELU(),
                nn.Identity(),
                nn.Linear(2 * channels, channels),
            )
            self.norm = nn.LayerNorm(channels)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.mlp(self.norm(x + self.attn(x)))

    class Patch(nn.Module):
        def __init__(self, in_ch: int, out_ch: int, kernel: int):
            super().__init__()
            self.proj = nn.Conv2d(in_ch, out_ch, kernel, kernel)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.proj(x).permute(0, 2, 3, 1)

    class Down(nn.Module):
        def __init__(self, channels: int):
            super().__init__()
            self.proj = Patch(channels, channels * 2, 2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.proj(x.permute(0, 3, 1, 2))

    patch = Patch(3, 16, 4)
    stages = nn.ModuleList([
        Stage(nn.Identity(), nn.Sequential(Block(16))),
        *[
            Stage(Down(ch), nn.Sequential(Block(ch * 2), Block(ch * 2)))
            for ch in (16, 32, 64)
        ],
    ])
    norm = nn.LayerNorm(128)
    return patch, stages, norm, (32, 64, 128)


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.A = nn.Linear(base.in_features, rank, bias=False)
        self.B = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)
        self.scale = alpha / rank
        self.drop = nn.Dropout(dropout)
        self.active = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        if not self.active:
            return base_out
        delta = (self.B(self.A(self.drop(x))) * self.scale).to(base_out.dtype)
        return base_out + delta


class Vision(nn.Module):
    def __init__(
        self,
        name: str,
        size: int,
        pretrained: bool = False,
        mode: str = "lora_fp16",
        rank: int = 32,
        alpha: int = 64,
        dropout: float = 0.05,
        last_blocks: int = 8,
        ckpt: bool = True,
        stage3_rank: int = 16,
    ):
        super().__init__()
        self.mode = mode
        self.ckpt = ckpt
        self.stage = 0
        self.last_blocks = last_blocks

        if name == "smoke_proxy":
            self.patch, self.stages, self.norm, self.channels = _build_smoke_proxy()
        else:
            import timm

            net = timm.create_model(name, pretrained=pretrained, num_classes=0, img_size=size)
            self.patch = net.patch_embed
            self.stages = net.layers
            self.norm = net.norm
            self.channels = tuple(feat["num_chs"] for feat in net.feature_info[-3:])
            if self.channels != (384, 768, 1536):
                raise ValueError(f"Unexpected SwinV2 feature channels: {self.channels}")
            # timm V2 otherwise calls F.linear directly, bypassing a QKV module wrapper.
            for stage in self.stages:
                for block in stage.blocks:
                    if hasattr(block.attn, "qkv_bias_separate"):
                        block.attn.qkv_bias_separate = True

        self.requires_grad_(False)
        self.dense_count = sum(param.numel() for param in self.parameters())
        self.adapters: list[tuple[int, LoRALinear]] = []
        self.rank = rank
        self.alpha = alpha
        self.stage3_rank = stage3_rank
        self.lora_dropout = dropout

    def _should_adapt_block(self, stage_idx: int, block_idx: int, total_blocks: int) -> bool:
        if self.mode in ("dense", "frozen_fp16"):
            return False
        if stage_idx == 3:
            return True
        return stage_idx == 2 and block_idx >= total_blocks - self.last_blocks

    def _block_has_active_adapter(self, stage_idx: int, block_idx: int, total_blocks: int) -> bool:
        if self.mode in ("dense", "frozen_fp16"):
            return False
        if stage_idx == 3 and self.stage >= 1:
            return True
        return stage_idx == 2 and self.stage >= 2 and block_idx >= total_blocks - self.last_blocks

    def install_adapters(self) -> None:
        # Must be called after loading immutable dense backbone weights and before .to(cuda).
        if self.mode == "dense":
            return
        if self.mode not in ("lora_fp16", "frozen_fp16"):
            raise ValueError(self.mode)

        for stage_idx, stage in enumerate(self.stages):
            total_blocks = len(stage.blocks)
            for block_idx, block in enumerate(stage.blocks):
                targets = [
                    (mod_name, module)
                    for mod_name, module in block.named_modules()
                    if isinstance(module, nn.Linear) and mod_name in _SWIN_LINEAR_NAMES
                ]
                if len(targets) != 4:
                    found = [mod_name for mod_name, _ in targets]
                    raise RuntimeError(f"Unexpected Swin linear layout {stage_idx}/{block_idx}: {found}")

                adapt = self._should_adapt_block(stage_idx, block_idx, total_blocks)
                for mod_name, linear in targets:
                    parent_name, attr_name = mod_name.rsplit(".", 1)
                    parent = block.get_submodule(parent_name)
                    replacement: nn.Module = linear
                    if adapt:
                        block_rank = self.stage3_rank if stage_idx == 2 else self.rank
                        scaled_alpha = self.alpha * block_rank / self.rank
                        lora_layer = LoRALinear(linear, block_rank, scaled_alpha, self.lora_dropout)
                        self.adapters.append((stage_idx, lora_layer))
                        replacement = lora_layer
                    setattr(parent, attr_name, replacement)
        self.set_stage(2)

    def set_stage(self, stage: int) -> None:
        self.stage = int(stage)
        for stage_idx, adapter in self.adapters:
            adapter.active = (stage_idx == 3 and self.stage >= 1) or (stage_idx == 2 and self.stage >= 2)
            adapter.A.requires_grad_(True)
            adapter.B.requires_grad_(True)
            adapter.drop.train(self.training and adapter.active)

    def train(self, mode: bool = True):
        # Keep frozen backbone deterministic while toggling adapter dropout only.
        super().train(False)
        self.training = mode
        for _, adapter in self.adapters:
            adapter.drop.train(mode and adapter.active)
        return self

    def forward(self, images: torch.Tensor) -> list[torch.Tensor]:
        with torch.no_grad():
            hidden = self.patch(images)

        features: list[torch.Tensor] = []
        grad_enabled = torch.is_grad_enabled()
        for stage_idx, stage in enumerate(self.stages):
            # Preserve gradient flow through frozen suffix when preceding adapters are active.
            with torch.set_grad_enabled(grad_enabled and hidden.requires_grad):
                hidden = stage.downsample(hidden)

            total_blocks = len(stage.blocks)
            for block_idx, block in enumerate(stage.blocks):
                has_adapter = self._block_has_active_adapter(stage_idx, block_idx, total_blocks)
                block_grad = grad_enabled and (has_adapter or hidden.requires_grad)
                with torch.set_grad_enabled(block_grad):
                    if block_grad and self.ckpt and self.training:
                        hidden = activation_checkpoint(block, hidden, use_reentrant=False)
                    else:
                        hidden = block(hidden)

            if stage_idx >= 1:
                features.append(hidden)

        features[-1] = self.norm(features[-1])
        return features


def _split_attention_heads(tensor: torch.Tensor, num_heads: int, head_dim: int) -> torch.Tensor:
    return tensor.reshape(tensor.size(0), tensor.size(1), num_heads, head_dim).transpose(1, 2)


def _scaled_attend(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_module: nn.MultiheadAttention,
    d_model: int,
) -> torch.Tensor:
    attended = F.scaled_dot_product_attention(query, key, value, dropout_p=0.0)
    merged = attended.transpose(1, 2).reshape(query.size(0), 1, d_model)
    return attn_module.out_proj(merged)


class LanguageDecoder(nn.Module):
    def __init__(
        self,
        vocab: int,
        pad: int,
        d: int,
        heads: int,
        layers: int,
        max_len: int,
        dropout: float,
    ):
        super().__init__()
        self.d = d
        self.max_len = max_len
        self.pad = pad
        self.embedding = nn.Embedding(vocab, d, padding_idx=pad)
        self.position = nn.Embedding(max_len, d)
        self.drop = nn.Dropout(dropout)
        decoder_layer = nn.TransformerDecoderLayer(
            d,
            heads,
            4 * d,
            dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, layers, norm=nn.LayerNorm(d))
        self.output = nn.Linear(d, vocab, bias=False)
        self.output.weight = self.embedding.weight
        self.register_buffer("allowed_vocab", torch.ones(vocab, dtype=torch.bool))

        # Language-private residual visual adapter initialized to exact identity.
        bottleneck = max(8, d // 8)
        self.visual_adapter = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, bottleneck, bias=False),
            nn.GELU(),
            nn.Linear(bottleneck, d, bias=False),
        )
        nn.init.zeros_(self.visual_adapter[-1].weight)

        for param in self.decoder.parameters():
            if param.ndim > 1:
                nn.init.xavier_uniform_(param)
        nn.init.normal_(self.embedding.weight, std=0.02)
        nn.init.normal_(self.position.weight, std=0.02)
        with torch.no_grad():
            self.embedding.weight[pad].zero_()

    def adapt_memory(self, memory: torch.Tensor) -> torch.Tensor:
        return memory + self.visual_adapter(memory)

    def decode(self, ids: torch.Tensor, memory: torch.Tensor, last_only: bool = False) -> torch.Tensor:
        adapted_memory = self.adapt_memory(memory)
        seq_len = ids.shape[1]
        if seq_len > self.max_len:
            raise ValueError("Sequence too long")

        positions = torch.arange(seq_len, device=ids.device)
        embedded = self.drop(self.embedding(ids) * math.sqrt(self.d) + self.position(positions))
        causal_mask = torch.ones(seq_len, seq_len, dtype=torch.bool, device=ids.device).triu(1)
        hidden = self.decoder(
            embedded,
            adapted_memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=ids.eq(self.pad),
        )
        return self.output(hidden[:, -1:] if last_only else hidden)

    def init_cache(self, memory: torch.Tensor) -> list[tuple[None, None, torch.Tensor, torch.Tensor]]:
        adapted_memory = self.adapt_memory(memory)
        cache: list[tuple[None, None, torch.Tensor, torch.Tensor]] = []
        d_model = self.d
        for layer in self.decoder.layers:
            cross_attn = layer.multihead_attn
            num_heads = cross_attn.num_heads
            head_dim = d_model // num_heads
            key_proj = F.linear(
                adapted_memory,
                cross_attn.in_proj_weight[d_model : 2 * d_model],
                cross_attn.in_proj_bias[d_model : 2 * d_model],
            )
            val_proj = F.linear(
                adapted_memory,
                cross_attn.in_proj_weight[2 * d_model :],
                cross_attn.in_proj_bias[2 * d_model :],
            )
            cache.append((
                None,
                None,
                _split_attention_heads(key_proj, num_heads, head_dim),
                _split_attention_heads(val_proj, num_heads, head_dim),
            ))
        return cache

    def decode_step(self, token: torch.Tensor, position: int, cache):
        # Exact incremental pre-norm decoder in eval mode; prefix is supplied one token at a time.
        if self.training:
            raise RuntimeError("decode_step requires eval mode")

        d_model = self.d
        hidden = self.embedding(token[:, None]) * math.sqrt(d_model) + self.position.weight[position]
        next_cache = []

        for layer, (old_k, old_v, mem_k, mem_v) in zip(self.decoder.layers, cache):
            self_attn = layer.self_attn
            num_heads = self_attn.num_heads
            head_dim = d_model // num_heads

            qkv_proj = F.linear(layer.norm1(hidden), self_attn.in_proj_weight, self_attn.in_proj_bias)
            query, key, value = (
                _split_attention_heads(chunk, num_heads, head_dim)
                for chunk in qkv_proj.chunk(3, -1)
            )
            if old_k is not None:
                key = torch.cat([old_k, key], dim=2)
                value = torch.cat([old_v, value], dim=2)
            hidden = hidden + _scaled_attend(query, key, value, self_attn, d_model)

            cross_attn = layer.multihead_attn
            cross_q_proj = F.linear(
                layer.norm2(hidden),
                cross_attn.in_proj_weight[:d_model],
                cross_attn.in_proj_bias[:d_model],
            )
            cross_q = _split_attention_heads(cross_q_proj, cross_attn.num_heads, d_model // cross_attn.num_heads)
            hidden = hidden + _scaled_attend(cross_q, mem_k, mem_v, cross_attn, d_model)
            hidden = hidden + layer.linear2(layer.activation(layer.linear1(layer.norm3(hidden))))
            next_cache.append((key, value, mem_k, mem_v))

        logits = self.output(self.decoder.norm(hidden))[:, 0]
        return logits, next_cache


class VisualQueryPool(nn.Module):
    """Fixed-size learned cross-attention pooling with optional spatial attention maps."""

    def __init__(self, d: int, heads: int, count: int, dropout: float):
        super().__init__()
        self.queries = nn.Parameter(torch.empty(1, count, d))
        nn.init.normal_(self.queries, std=0.02)
        self.qnorm = nn.LayerNorm(d)
        self.knorm = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=0.0, batch_first=True)
        self.ff = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, 2 * d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d, d),
        )
        self.norm = nn.LayerNorm(d)

    def forward(self, memory: torch.Tensor, return_map: bool = False):
        queries = self.queries.expand(memory.size(0), -1, -1)
        keys = self.knorm(memory)
        delta, attn = self.attn(
            self.qnorm(queries),
            keys,
            keys,
            need_weights=return_map,
            average_attn_weights=True,
        )
        hidden = queries + delta
        hidden = self.norm(hidden + self.ff(hidden))
        return hidden, attn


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


def reorder_cache(cache, indices: torch.Tensor):
    return [
        tuple(tensor.index_select(0, indices) if tensor is not None else None for tensor in layer)
        for layer in cache
    ]


def constrained_logp(
    logits: torch.Tensor,
    step: int,
    max_len: int,
    min_new: int = 0,
    renormalize: bool = True,
    tokenizer=None,
) -> torch.Tensor:
    if tokenizer is None:
        raise ValueError("Tokenizer required")

    pad_id = tokenizer.pad_id()
    bos_id = tokenizer.bos_id()
    eos_id = tokenizer.eos_id()
    lang_ids = [tokenizer.piece_to_id(f"<{lang}>") for lang in LANGS]

    scores = logits.float().clone()
    if not renormalize:
        scores = scores.log_softmax(-1)
    scores[..., [pad_id, bos_id, tokenizer.unk_id(), *lang_ids]] = -torch.inf
    if step < min(min_new, max_len - 3):
        scores[..., eos_id] = -torch.inf
    if step == max_len - 3:
        eos_score = scores[..., eos_id].clone()
        scores.fill_(-torch.inf)
        scores[..., eos_id] = eos_score
    return scores.log_softmax(-1) if renormalize else scores


def decode_text(token_ids: list[int], tokenizer=None) -> str:
    if tokenizer is None:
        raise ValueError("Tokenizer required")
    eos_id = tokenizer.eos_id()
    trimmed = token_ids[2:]
    if eos_id in trimmed:
        trimmed = trimmed[: trimmed.index(eos_id)]
    return tokenizer.decode(trimmed).strip()


@torch.no_grad()
def generate_language_memory(
    model: LanguageDecoder,
    memory: torch.Tensor,
    langs: list[str],
    beam: int = 3,
    max_len: int = 48,
    alpha: float = 0.7,
    min_new: int = 0,
    tokenizer=None,
) -> list[str]:
    if tokenizer is None:
        raise ValueError("Tokenizer required")
    if model.training:
        raise RuntimeError("generate_language_memory requires eval mode")

    bos_id = tokenizer.bos_id()
    eos_id = tokenizer.eos_id()
    lang_ids = {lang: tokenizer.piece_to_id(f"<{lang}>") for lang in LANGS}

    batch_size = memory.size(0)
    device = memory.device
    vocab_size = model.embedding.num_embeddings

    prefix = torch.tensor([[bos_id, lang_ids[lang]] for lang in langs], device=device)
    sequences = prefix[:, None, :].expand(batch_size, beam, 2).clone()
    scores = torch.full((batch_size, beam), -torch.inf, device=device)
    scores[:, 0] = 0.0
    finished = torch.zeros((batch_size, beam), dtype=torch.bool, device=device)
    lengths = torch.zeros((batch_size, beam), dtype=torch.long, device=device)
    expanded_memory = memory.repeat_interleave(beam, 0)

    use_cuda_amp = device.type == "cuda"
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_cuda_amp):
        cache = model.init_cache(expanded_memory)
        _, cache = model.decode_step(sequences[:, :, 0].reshape(-1), 0, cache)

    for step_idx in range(max_len - 2):
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_cuda_amp):
            logits, cache = model.decode_step(sequences[:, :, -1].reshape(-1), step_idx + 1, cache)

        logits = logits.masked_fill(~model.allowed_vocab, -torch.inf)
        log_probs = constrained_logp(
            logits.reshape(batch_size, beam, vocab_size),
            step_idx,
            max_len,
            min_new,
            renormalize=False,
            tokenizer=tokenizer,
        )
        log_probs = log_probs.masked_fill(finished[:, :, None], -torch.inf)
        log_probs[:, :, eos_id] = torch.where(finished, torch.zeros_like(scores), log_probs[:, :, eos_id])

        candidates = scores[:, :, None] + log_probs
        next_lengths = lengths + (~finished).long()
        length_penalty = ((5 + next_lengths[:, :, None].clamp_min(1)) / 6).pow(alpha)
        _, top_idx = (candidates / length_penalty).reshape(batch_size, -1).topk(beam, dim=1)

        parents = top_idx // vocab_size
        next_tokens = top_idx % vocab_size
        scores = candidates.reshape(batch_size, -1).gather(1, top_idx)
        lengths = next_lengths.gather(1, parents)
        finished = finished.gather(1, parents) | next_tokens.eq(eos_id)

        parent_seq = sequences.gather(1, parents[:, :, None].expand(-1, -1, sequences.size(-1)))
        sequences = torch.cat([parent_seq, next_tokens[:, :, None]], dim=-1)
        if bool(finished.all()):
            break

        beam_offsets = (torch.arange(batch_size, device=device)[:, None] * beam + parents).reshape(-1)
        cache = reorder_cache(cache, beam_offsets)

    final_penalty = ((5 + lengths.clamp_min(1)) / 6).pow(alpha)
    best_beam = (scores / final_penalty).argmax(1)
    best_sequences = sequences[torch.arange(batch_size, device=device), best_beam].tolist()
    return [decode_text(seq, tokenizer) for seq in best_sequences]


@torch.no_grad()
def generate_memory(
    model: BilingualCaptioner,
    memory: torch.Tensor,
    langs: list[str],
    beam: int = 3,
    max_len: int = 48,
    alpha: float = 0.7,
    min_new: int = 0,
    tokenizer=None,
) -> list[str]:
    if len(langs) != len(memory) or any(lang not in LANGS for lang in langs):
        raise ValueError("Language batch must match memory batch size and contain only 'en'/'vi'")

    results = [""] * len(langs)
    for lang in LANGS:
        indices = [idx for idx, item in enumerate(langs) if item == lang]
        if not indices:
            continue
        captions = generate_language_memory(
            model.languages[lang],
            memory[indices],
            [lang] * len(indices),
            beam,
            max_len,
            alpha,
            min_new,
            tokenizer,
        )
        for idx, text in zip(indices, captions):
            results[idx] = text
    return results


def load_ce(folder):
    folder_path = Path(folder)
    ckpt = torch.load(folder_path / "model.pt", map_location="cpu", weights_only=True, mmap=True)
    cfg = ckpt["config"]
    sp = spm.SentencePieceProcessor(model_file=str(folder_path / "tokenizer.model"))

    if sha256_file(folder_path / "tokenizer.model") != ckpt["tokenizer_hash"]:
        raise ValueError("Tokenizer hash mismatch")
    special_ids = (
        sp.pad_id(),
        sp.unk_id(),
        sp.bos_id(),
        sp.eos_id(),
        sp.piece_to_id("<en>"),
        sp.piece_to_id("<vi>"),
    )
    if special_ids != (0, 1, 2, 3, 4, 5):
        raise ValueError(f"Unexpected tokenizer special IDs: {special_ids}")
    if sp.get_piece_size() != cfg["vocab_size"]:
        raise ValueError("Tokenizer vocabulary size does not match model config")

    vision = Vision(cfg["backbone"], cfg["image_size"], False, "dense", ckpt=False)
    net = BilingualCaptioner(
        cfg["vocab_size"],
        0,
        cfg["d_model"],
        cfg["heads"],
        cfg["layers"],
        cfg["max_len"],
        cfg["dropout"],
        vision,
        cfg["image_size"],
        cfg["text_dim"],
        train_heads=False,
    )
    net.load_state_dict(ckpt["model"], strict=True)
    net.requires_grad_(False)
    net.eval()

    for lang in LANGS:
        allowed = net.languages[lang].allowed_vocab
        if not bool(allowed[3]) or int(allowed.sum()) <= 5:
            raise ValueError(f"Invalid vocabulary mask for language '{lang}'")

    net.languages.requires_grad_(False)
    meta = {key: ckpt[key] for key in ("config", "epoch", "score", "tokenizer_hash", "manifest_hash")}
    del ckpt
    return net, sp, meta
