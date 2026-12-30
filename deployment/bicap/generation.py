from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .decoder import LanguageDecoder
    from .model import BilingualCaptioner

"""KV-cached beam generation and checkpoint loading for SwinV2-BiCap."""

from pathlib import Path

import sentencepiece as spm
import torch

from .vision import LANGS, Vision, sha256_file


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

    from .model import BilingualCaptioner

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
