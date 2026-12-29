"""Package Apple Core ML candidates with original validated real-image fixtures.

Packaging is not acceptance: Swift or Python must execute the real graphs and
the physical iOS device must pass the verification gate.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from bicap.artifacts import verify_bundle

_SHARED_GRAPH_KEYS = (
    "source_sha256",
    "tokenizer_hash",
    "config",
    "graphs",
    "allowed",
    "cache_layout",
    "cross_cache_batch",
)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dump(path: Path, data: dict) -> None:
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def copy_verified(source: Path, target: Path, name: str, hashes: dict[str, str]) -> None:
    src = (source / name).resolve(strict=True)
    dst = (target / name).resolve()
    if not src.is_relative_to(source) or not dst.is_relative_to(target) or not src.is_file():
        raise ValueError(f"Unsafe bundle path: {name}")
    if digest(src) != hashes[name]:
        raise ValueError(f"Integrity failure: {name}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _validate_contracts(spec: dict, ref: dict, contract: dict) -> None:
    if spec["backend"] != "coreml" or spec["precision"] not in ("fp32", "fp16", "int8"):
        raise ValueError("Expected a Core ML candidate")
    for key in _SHARED_GRAPH_KEYS:
        if spec[key] != ref[key]:
            raise ValueError(f"Core ML and reference disagree on {key}")
    if (
        ref["backend"] != "onnx"
        or ref["precision"] != "fp32"
        or contract["source_sha256"] != spec["source_sha256"]
    ):
        raise ValueError("Expected the validated V6.3 FP32 ONNX reference")
    if contract["raster_profile"] != "pillow_rgb_bicubic_antialias" or not 1 <= len(contract["fixtures"]) <= 8:
        raise ValueError("Invalid real fixture contract")


def create_package(model, baseline, out) -> None:
    model_dir, baseline_dir, out_dir = (Path(p).resolve() for p in (model, baseline, out))
    if out_dir.exists():
        raise FileExistsError(out_dir)
    verify_bundle(model_dir)
    verify_bundle(baseline_dir)

    spec = read_json(model_dir / "graph_config.json")
    ref = read_json(baseline_dir / "graph_config.json")
    contract = read_json(baseline_dir / "android_contract.json")
    _validate_contracts(spec, ref, contract)

    model_hashes = read_json(model_dir / "sha256.json")
    ref_hashes = read_json(baseline_dir / "sha256.json")
    out_dir.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=".ios-bundle-", dir=out_dir.parent) as tmp:
        root = Path(tmp).resolve() / "bundle"
        root.mkdir()
        for name in model_hashes:
            copy_verified(model_dir, root, name, model_hashes)
        copy_verified(baseline_dir, root, "tokenizer_contract.json", ref_hashes)
        for fixture in contract["fixtures"]:
            for name in (fixture["image"], fixture["input"], fixture["memory"]):
                copy_verified(baseline_dir, root, name, ref_hashes)

        dump(
            root / "ios_contract.json",
            {
                "version": 1,
                "source_sha256": spec["source_sha256"],
                "precision": spec["precision"],
                "raster_profile": contract["raster_profile"],
                "fixtures": contract["fixtures"],
                "vision_reference": "FP32 ONNX extended CPU, matched PyTorch sample",
                "scope": "Smoke fixture expectations only; candidate is not yet approved",
            },
        )
        dump(
            root / "sha256.json",
            {
                str(file_path.relative_to(root)): digest(file_path)
                for file_path in sorted(root.rglob("*"))
                if file_path.is_file()
            },
        )
        root.rename(out_dir)

    size = sum(file_path.stat().st_size for file_path in out_dir.rglob("*") if file_path.is_file())
    fixture_count = len(contract["fixtures"])
    print(f"iOS bundle: {out_dir} ({size} bytes, precision={spec['precision']}, fixtures={fixture_count})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    create_package(args.model, args.baseline, args.out)


if __name__ == "__main__":
    main()
