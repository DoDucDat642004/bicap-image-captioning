"""Create a separate Core ML weight-only INT8 candidate from a verified floating-point source bundle."""

import argparse
import gc
import json
from pathlib import Path
import shutil
import tempfile

import coremltools as ct
import coremltools.optimize as cto

from bicap.artifacts import verify_bundle
from bicap.model import sha256_file


def quantize(source, out) -> None:
    source_dir, out_dir = Path(source).resolve(), Path(out).resolve()
    if out_dir.exists():
        raise FileExistsError(out_dir)
    verify_bundle(source_dir)

    spec = json.loads((source_dir / "graph_config.json").read_text(encoding="utf-8"))
    if spec["backend"] != "coreml" or spec["precision"] not in ("fp32", "fp16"):
        raise ValueError("Expected a floating-point Core ML candidate")

    source_precision = spec["precision"]
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    quant_config = cto.coreml.OptimizationConfig(
        global_config=cto.coreml.OpLinearQuantizerConfig(
            mode="linear_symmetric",
            dtype="int8",
            granularity="per_channel",
            weight_threshold=512,
        )
    )

    with tempfile.TemporaryDirectory(prefix=".coreml-int8-", dir=out_dir.parent) as temporary:
        root = Path(temporary) / "candidate"
        root.mkdir()
        for name in spec["graphs"]:
            print("Quantizing", name, flush=True)
            model = ct.models.MLModel(str(source_dir / f"{name}.mlpackage"), skip_model_load=True)
            candidate = cto.coreml.linear_quantize_weights(model, config=quant_config)
            candidate.save(str(root / f"{name}.mlpackage"))
            del candidate, model
            gc.collect()

        for name in ("tokenizer.model", "tokenizer.vocab"):
            shutil.copyfile(source_dir / name, root / name)

        spec["precision"] = "int8"
        spec["status"] = "candidate_requires_validation"
        spec["weight_quantization"] = {
            "mode": "linear_symmetric",
            "granularity": "per_channel",
            "weight_threshold": 512,
            "activation_precision": source_precision,
            "description": "weight-only compression; not native W8A8 compute",
        }
        (root / "graph_config.json").write_text(
            json.dumps(spec, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        hashes = {
            str(file_path.relative_to(root)): sha256_file(file_path)
            for file_path in sorted(root.rglob("*"))
            if file_path.is_file()
        }
        (root / "sha256.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")
        root.rename(out_dir)
    print("INT8 candidate:", out_dir, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    quantize(args.model, args.out)


if __name__ == "__main__":
    main()
