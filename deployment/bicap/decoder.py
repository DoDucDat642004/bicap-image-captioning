"""Transformer language decoder and visual query pooling modules for SwinV2-BiCap."""

import math

import torch
from torch import nn
import torch.nn.functional as F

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
