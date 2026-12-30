"""Inference architecture matching V6.3 SCST Resume Clean (worker cell 6).

Training-only forward paths and optional auxiliary heads are retained for exact
state_dict and parameter-count fidelity; inference runs strictly in eval mode.
"""

import hashlib
import math

import torch
from torch import nn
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
