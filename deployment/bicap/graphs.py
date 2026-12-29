"""Static batch/beam graph adapters sharing weights with the reference model.

Fixed-length KV cache avoids dynamic sequence shapes across ONNX and Core ML while
preserving exact beam search behavior on host and mobile clients.
"""

import math

import torch
from torch import nn
import torch.nn.functional as F


class Encoder(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, images):
        return self.net.encode(images)


class Prefill(nn.Module):
    def __init__(self, decoder):
        super().__init__()
        self.dec = decoder

    def forward(self, memory):
        cache = self.dec.init_cache(memory)
        cross_k = torch.stack([layer_cache[2] for layer_cache in cache])
        cross_v = torch.stack([layer_cache[3] for layer_cache in cache])
        return cross_k, cross_v


class FixedStep(nn.Module):
    def __init__(self, decoder):
        super().__init__()
        self.dec = decoder
        self.register_buffer("positions", torch.arange(decoder.max_len, dtype=torch.int32), persistent=False)

    def forward(self, token, position, self_k, self_v, cross_k, cross_v):
        decoder = self.dec
        d_model = decoder.d
        hidden = (
            decoder.embedding(token.long()[:, None]) * math.sqrt(d_model)
            + decoder.position(position.long())[None, :, :]
        )
        write_mask = (self.positions == position[0]).reshape(1, 1, -1, 1)
        future_mask = (self.positions > position[0]).reshape(1, 1, 1, -1)

        next_keys = []
        next_values = []
        batch_size = hidden.size(0)

        for layer_idx, layer in enumerate(decoder.decoder.layers):
            self_attn = layer.self_attn
            num_heads = self_attn.num_heads
            head_dim = d_model // num_heads

            def split_heads(tensor, heads=num_heads, dim=head_dim):
                return tensor.reshape(tensor.size(0), tensor.size(1), heads, dim).transpose(1, 2)

            def attend(query, key, value, attn_mod, mask=None, dim=head_dim):
                scores = (query @ key.transpose(-2, -1)) / math.sqrt(dim)
                if mask is not None:
                    scores = scores.masked_fill(mask, -1e4)
                context = scores.softmax(-1) @ value
                merged = context.transpose(1, 2).reshape(batch_size, 1, d_model)
                return attn_mod.out_proj(merged)

            qkv = F.linear(layer.norm1(hidden), self_attn.in_proj_weight, self_attn.in_proj_bias).chunk(3, -1)
            query, key, value = map(split_heads, qkv)
            key = torch.where(write_mask, key, self_k[layer_idx])
            value = torch.where(write_mask, value, self_v[layer_idx])
            next_keys.append(key)
            next_values.append(value)

            hidden = hidden + attend(query, key, value, self_attn, future_mask)

            cross_attn = layer.multihead_attn
            cross_proj = F.linear(
                layer.norm2(hidden),
                cross_attn.in_proj_weight[:d_model],
                cross_attn.in_proj_bias[:d_model],
            )
            cross_query = split_heads(cross_proj)
            hidden = hidden + attend(cross_query, cross_k[layer_idx], cross_v[layer_idx], cross_attn)
            hidden = hidden + layer.linear2(layer.activation(layer.linear1(layer.norm3(hidden))))

        logits = decoder.output(decoder.decoder.norm(hidden))[:, 0]
        return logits, torch.stack(next_keys), torch.stack(next_values)
