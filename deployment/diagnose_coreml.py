"""Diagnose real Core ML candidates without relaxing the numerical acceptance gate."""

import argparse
import json
from pathlib import Path
import sys

import coremltools as ct
import numpy as np
import sentencepiece as spm
import torch

from bicap.artifacts import verify_bundle
from bicap.runtime import beam_decode


def _load_cpu_model(folder: Path, name: str):
    return ct.models.MLModel(
        str(folder / f"{name}.mlpackage"),
        compute_units=ct.ComputeUnit.CPU_ONLY,
    )


def _evaluate_vision(folder: Path, row: dict, precision: str, tol: float) -> tuple[np.ndarray, bool]:
    input_tensor = np.fromfile(folder / row["input"], dtype="<f4").reshape(1, 3, 384, 384)
    reference = np.fromfile(folder / row["memory"], dtype="<f4").reshape(1, 344, 512)
    vision = _load_cpu_model(folder, "vision")
    memory = np.asarray(vision.predict({"images": input_tensor})["memory"])
    del vision

    delta = np.abs(memory - reference)
    mismatches = int(np.count_nonzero(~np.isfinite(delta) | (delta > tol + tol * np.abs(reference))))
    report = {
        "precision": precision,
        "max_error": float(delta.max()),
        "mean_error": float(delta.mean()),
        "out_of_tolerance": mismatches,
        "elements": int(delta.size),
        "abs_rel_tolerance": tol,
    }
    print(json.dumps(report), flush=True)
    return memory, bool(mismatches)


def _evaluate_language(
    folder: Path,
    spec: dict,
    sp: spm.SentencePieceProcessor,
    memory: np.ndarray,
    expected_caption: str,
    lang: str,
) -> bool:
    config = spec["config"]
    prefill = _load_cpu_model(folder, f"{lang}_prefill")
    cross = prefill.predict({"memory": memory})
    del prefill

    decoder = _load_cpu_model(folder, f"{lang}_step")
    cache_shape = (
        config["layers"],
        config["beam"],
        config["heads"],
        config["max_len"],
        config["d_model"] // config["heads"],
    )
    empty_cache = np.zeros(cache_shape, dtype=np.float32)
    allowed = np.array(spec["allowed"][lang], dtype=bool)

    def step(token, pos, self_k, self_v):
        outputs = decoder.predict({
            "token": token.astype(np.int32),
            "position": np.array([pos], np.int32),
            "self_k": self_k,
            "self_v": self_v,
            "cross_k": cross["cross_k"],
            "cross_v": cross["cross_v"],
        })
        return outputs["logits"], outputs["next_k"], outputs["next_v"]

    actual = beam_decode(
        step,
        empty_cache,
        empty_cache.copy(),
        allowed,
        sp,
        lang,
        config["beam"],
        config["max_len"],
        config["length_penalty"],
    )

    exact = actual == expected_caption
    print(
        json.dumps(
            {"lang": lang, "caption": actual, "expected": expected_caption, "exact": exact},
            ensure_ascii=False,
        ),
        flush=True,
    )
    return not exact


def diagnose(folder) -> int:
    folder_path = Path(folder)
    verify_bundle(folder_path)
    spec = json.loads((folder_path / "graph_config.json").read_text(encoding="utf-8"))
    contract = json.loads((folder_path / "ios_contract.json").read_text(encoding="utf-8"))
    if spec["source_sha256"] != contract["source_sha256"]:
        raise ValueError("Wrong source checkpoint")

    torch.set_num_threads(2)
    sp = spm.SentencePieceProcessor(model_file=str(folder_path / "tokenizer.model"))
    tolerance = 0.002 if spec["precision"] == "fp32" else 0.02
    failed = False

    for row in contract["fixtures"]:
        memory, vision_failed = _evaluate_vision(folder_path, row, spec["precision"], tolerance)
        failed |= vision_failed
        for lang in ("en", "vi"):
            failed |= _evaluate_language(folder_path, spec, sp, memory, row["captions"][lang], lang)

    print("DIAGNOSTIC GATE:", "FAIL" if failed else "PASS", flush=True)
    return 2 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    return diagnose(parser.parse_args().model)


if __name__ == "__main__":
    sys.exit(main())
