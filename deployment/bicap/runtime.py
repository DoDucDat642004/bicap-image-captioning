"""PyTorch reference and fixed-cache ONNX/Core ML graph runtime."""

import json
from pathlib import Path
import time

import numpy as np
from PIL import ImageOps
import sentencepiece as spm
import torch
from torchvision import transforms as T

from .artifacts import verify_bundle
from .model import constrained_logp, decode_text, generate_language_memory, load_ce
from .onnx_settings import session_options


def preprocess(image, size: int) -> torch.Tensor:
    transform = T.Compose([
        T.Resize((size, size), interpolation=T.InterpolationMode.BICUBIC, antialias=True),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    rgb_image = ImageOps.exif_transpose(image).convert("RGB")
    return transform(rgb_image)[None]


def device_for(name: str) -> str:
    if name == "auto":
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable; use cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use cpu")
    return name


class TorchEngine:
    def __init__(self, folder, device: str = "cpu", threads: int = 4):
        folder_path = Path(folder)
        verify_bundle(folder_path)
        torch.set_num_threads(threads)

        self.net, self.sp, self.meta = load_ce(folder_path)
        self.conf = self.meta["config"]
        self.device = device_for(device)
        self.net.to(self.device).eval()
        self.net.requires_grad_(False)

        selection_path = folder_path / "selection.json"
        self.selection = json.loads(selection_path.read_text(encoding="utf-8")) if selection_path.exists() else {}

    @torch.inference_mode()
    def caption(self, image, langs=("en", "vi")):
        start = time.perf_counter()
        pixel_values = preprocess(image, self.conf["image_size"]).to(self.device)
        memory = self.net.encode(pixel_values)

        result = {}
        for lang in langs:
            result[lang] = generate_language_memory(
                self.net.languages[lang],
                memory,
                [lang],
                self.conf["beam"],
                self.conf["max_len"],
                self.conf["length_penalty"],
                tokenizer=self.sp,
            )[0]
        return result, time.perf_counter() - start


class GraphEngine:
    def __init__(self, folder, backend: str = "onnx", threads: int = 4):
        self.folder = Path(folder)
        self.spec = json.loads((self.folder / "graph_config.json").read_text(encoding="utf-8"))
        self.conf = self.spec["config"]
        self.sp = spm.SentencePieceProcessor(model_file=str(self.folder / "tokenizer.model"))
        self.backend = backend

        verify_bundle(self.folder)
        if self.spec["backend"] != backend:
            raise ValueError("Graph backend does not match requested runtime")

        if backend == "onnx":
            import onnxruntime as ort

            # Match the exact ORT graph-optimization level validated during export.
            options = session_options(threads, self.spec.get("ort_graph_optimization", "all"))
            self.sessions = {
                graph_name: ort.InferenceSession(
                    str(self.folder / f"{graph_name}.onnx"),
                    sess_options=options,
                    providers=["CPUExecutionProvider"],
                )
                for graph_name in self.spec["graphs"]
            }
            return

        if backend == "coreml":
            import coremltools as ct

            self.sessions = {
                graph_name: ct.models.MLModel(
                    str(self.folder / f"{graph_name}.mlpackage"),
                    compute_units=ct.ComputeUnit.ALL,
                )
                for graph_name in self.spec["graphs"]
            }
            return

        raise ValueError(backend)

    def run(self, name: str, **inputs):
        session = self.sessions[name]
        output_names = self.spec["graphs"][name]["outputs"]
        if self.backend == "onnx":
            return session.run(output_names, inputs)
        predictions = session.predict(inputs)
        return [np.asarray(predictions[out_name]) for out_name in output_names]

    def caption(self, image, langs=("en", "vi")):
        start = time.perf_counter()
        pixel_values = preprocess(image, self.conf["image_size"]).numpy()
        memory = self.run("vision", images=pixel_values)[0]

        beam = self.conf["beam"]
        num_layers = self.conf["layers"]
        num_heads = self.conf["heads"]
        max_len = self.conf["max_len"]
        head_dim = self.conf["d_model"] // num_heads

        result = {}
        for lang in langs:
            cross_k, cross_v = self.run(f"{lang}_prefill", memory=memory)
            empty_cache = np.zeros((num_layers, beam, num_heads, max_len, head_dim), dtype=np.float32)
            allowed = np.array(self.spec["allowed"][lang], dtype=bool)

            def step(token, pos, self_k, self_v, ck=cross_k, cv=cross_v, step_graph=f"{lang}_step"):
                return self.run(
                    step_graph,
                    token=token.astype(np.int32),
                    position=np.array([pos], np.int32),
                    self_k=self_k,
                    self_v=self_v,
                    cross_k=ck,
                    cross_v=cv,
                )

            result[lang] = beam_decode(
                step,
                empty_cache,
                empty_cache.copy(),
                allowed,
                self.sp,
                lang,
                beam,
                max_len,
                self.conf["length_penalty"],
            )
        return result, time.perf_counter() - start


def beam_decode(step, k, v, allowed, sp, lang: str, beam: int, max_len: int, alpha: float) -> str:
    # Keep scoring and topk tie-breaking on CPU torch to match notebook decoding identically.
    bos_id = sp.bos_id()
    eos_id = sp.eos_id()
    vocab_size = len(allowed)
    allowed_mask = torch.from_numpy(allowed)

    sequences = torch.tensor([[bos_id, sp.piece_to_id(f"<{lang}>")]]).expand(beam, 2).clone()
    scores = torch.full((beam,), -torch.inf)
    scores[0] = 0.0
    finished = torch.zeros(beam, dtype=torch.bool)
    lengths = torch.zeros(beam, dtype=torch.long)

    _, k, v = step(sequences[:, 0].numpy(), 0, k, v)

    for step_idx in range(max_len - 2):
        raw_logits, k, v = step(sequences[:, -1].numpy(), step_idx + 1, k, v)
        logits = torch.from_numpy(np.asarray(raw_logits)).float().masked_fill(~allowed_mask, -torch.inf)

        log_probs = constrained_logp(logits, step_idx, max_len, 0, False, sp)
        log_probs = log_probs.masked_fill(finished[:, None], -torch.inf)
        log_probs[:, eos_id] = torch.where(finished, torch.zeros_like(scores), log_probs[:, eos_id])

        candidates = scores[:, None] + log_probs
        next_lengths = lengths + (~finished).long()
        length_norm = ((5 + next_lengths[:, None].clamp_min(1)) / 6).pow(alpha)
        _, top_indices = (candidates / length_norm).reshape(-1).topk(beam)

        parents = top_indices // vocab_size
        next_tokens = top_indices % vocab_size
        scores = candidates.reshape(-1)[top_indices]
        lengths = next_lengths[parents]
        finished = finished[parents] | next_tokens.eq(eos_id)
        sequences = torch.cat([sequences[parents], next_tokens[:, None]], dim=1)
        if bool(finished.all()):
            break

        parent_idx = parents.numpy()
        k = np.ascontiguousarray(k[:, parent_idx])
        v = np.ascontiguousarray(v[:, parent_idx])

    final_norm = ((5 + lengths.clamp_min(1)) / 6).pow(alpha)
    best_beam = (scores / final_norm).argmax()
    return decode_text(sequences[best_beam].tolist(), sp)
