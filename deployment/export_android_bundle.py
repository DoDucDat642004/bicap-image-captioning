"""Create an integrity-checked Android package and real-device parity fixtures."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import onnxruntime
from PIL import Image, ImageOps
import sentencepiece as spm
from sentencepiece import sentencepiece_model_pb2 as pb

from bicap.artifacts import verify_bundle
from bicap.runtime import GraphEngine, TorchEngine, preprocess

_SAMPLE_SENTENCES = (
    "a woman standing in a market",
    "một người phụ nữ đứng ở chợ",
    "English and Tiếng Việt",
    "cà phê ☕",
    "Việt Nam 🇻🇳",
    "a  b",
)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dump(path: Path, data: dict) -> None:
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _validate_tokenizer_proto(proto, sp) -> list[int]:
    ids = [
        sp.pad_id(),
        sp.unk_id(),
        sp.bos_id(),
        sp.eos_id(),
        sp.piece_to_id("<en>"),
        sp.piece_to_id("<vi>"),
    ]
    if ids != [0, 1, 2, 3, 4, 5]:
        raise ValueError("Unsupported tokenizer special IDs")

    invalid_norm = (
        proto.HasField("denormalizer_spec")
        or not proto.normalizer_spec.add_dummy_prefix
        or not proto.normalizer_spec.escape_whitespaces
    )
    invalid_trainer = (
        proto.trainer_spec.treat_whitespace_as_suffix
        or not proto.trainer_spec.byte_fallback
    )
    if invalid_norm or invalid_trainer:
        raise ValueError("Unsupported tokenizer normalization profile")
    return ids


def _extract_pieces_and_bytes(proto) -> tuple[list[dict], dict[int, int]]:
    pieces = [{"piece": item.piece, "type": int(item.type)} for item in proto.pieces]
    if any(item["type"] not in (1, 2, 3, 4, 6) for item in pieces):
        raise ValueError("Unsupported SentencePiece piece type")

    byte_ids = {
        int(item["piece"][3:5], 16): idx
        for idx, item in enumerate(pieces)
        if item["type"] == 6
    }
    if len(byte_ids) != 256:
        raise ValueError("Incomplete SentencePiece byte fallback")
    return pieces, byte_ids


def tokenizer_contract(path: Path) -> dict:
    proto = pb.ModelProto()
    proto.ParseFromString(path.read_bytes())
    sp = spm.SentencePieceProcessor(model_file=str(path))

    special_ids = _validate_tokenizer_proto(proto, sp)
    pieces, byte_ids = _extract_pieces_and_bytes(proto)

    cases = [sp.encode(sample, out_type=int) for sample in _SAMPLE_SENTENCES]
    # Exercise valid and invalid UTF-8 byte fallback, control/unknown tokens, and mixed pieces.
    raw_byte_sequences = (
        b"hello",
        "ế".encode(),
        "😀".encode(),
        b"\xe2\x82",
        b"\xed\xa0\x80",
        b"\xff\x80",
        b"\x00",
        b" a ",
    )
    for raw in raw_byte_sequences:
        cases.append([byte_ids[byte] for byte in raw])
    cases.extend([[0, 1, 2, 3], [4, 5], sp.encode("a") + [byte_ids[32]] + sp.encode("cat")])

    return {
        "version": 1,
        "tokenizer_sha256": digest(path),
        "special_ids": special_ids,
        "unk_surface": proto.trainer_spec.unk_surface,
        "pieces": pieces,
        "decode_cases": [{"ids": row, "text": sp.decode(row).strip()} for row in cases],
    }


def write_float(path: Path, values) -> None:
    np.asarray(values, dtype="<f4").tofile(path)


def _copy_verified_sources(model: Path, root: Path) -> None:
    source_hashes = json.loads((model / "sha256.json").read_text(encoding="utf-8"))
    resolved_model = model.resolve()
    for name, expected in source_hashes.items():
        source = (model / name).resolve()
        if not source.is_relative_to(resolved_model) or digest(source) != expected:
            raise ValueError("Invalid source manifest entry")
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)


def _generate_fixture_rows(
    images,
    fixtures_dir: Path,
    image_size: int,
    ref: TorchEngine,
    candidate: GraphEngine,
) -> list[dict]:
    rows = []
    for index, source in enumerate(images):
        name = f"fixture-{index:02d}"
        with Image.open(source) as img:
            rgb = ImageOps.exif_transpose(img).convert("RGB")
            if rgb.width * rgb.height > 24_000_000:
                raise ValueError("Fixture exceeds 24 megapixels")
            # Lossless canonical RGB isolates model/preprocessing parity from JPEG decoder variance.
            rgb.save(fixtures_dir / f"{name}.png")
            tensor = preprocess(rgb, image_size).numpy()
            memory = candidate.run("vision", images=tensor)[0]
            ref_text, _ = ref.caption(rgb)
            ort_text, _ = candidate.caption(rgb)

        if ref_text != ort_text or any(not val.strip() for val in ref_text.values()):
            raise ValueError(f"Reference/candidate text mismatch for {source}")

        write_float(fixtures_dir / f"{name}-input.f32", tensor)
        write_float(fixtures_dir / f"{name}-memory.f32", memory)
        rows.append({
            "image": f"fixtures/{name}.png",
            "input": f"fixtures/{name}-input.f32",
            "memory": f"fixtures/{name}-memory.f32",
            "captions": ref_text,
            "kind": "real_image_smoke",
        })
        print(name, json.dumps(ref_text, ensure_ascii=False), flush=True)
    return rows


def create_package(model, reference, out, images, threads: int = 2) -> None:
    model_dir, reference_dir, out_dir = map(Path, (model, reference, out))
    if out_dir.exists():
        raise FileExistsError(out_dir)
    verify_bundle(model_dir)
    verify_bundle(reference_dir)

    spec = json.loads((model_dir / "graph_config.json").read_text(encoding="utf-8"))
    if spec["source_sha256"] != digest(reference_dir / "model.pt"):
        raise ValueError("Candidate and PyTorch reference differ")
    if spec["backend"] != "onnx" or spec["precision"] != "fp32":
        raise ValueError("Expected ONNX FP32 bundle")
    if spec.get("ort_graph_optimization") != "extended":
        raise ValueError("Expected validated extended ORT optimization policy")
    if not images or len(images) > 8:
        raise ValueError("Supply 1–8 real smoke-test images")

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    ref = TorchEngine(reference_dir, "cpu", threads)
    candidate = GraphEngine(model_dir, "onnx", threads)

    with tempfile.TemporaryDirectory(prefix=".android-bundle-", dir=out_dir.parent) as temp:
        root = Path(temp) / "bundle"
        root.mkdir()
        _copy_verified_sources(model_dir, root)
        dump(root / "tokenizer_contract.json", tokenizer_contract(root / "tokenizer.model"))

        fixtures = root / "fixtures"
        fixtures.mkdir()
        rows = _generate_fixture_rows(images, fixtures, spec["config"]["image_size"], ref, candidate)

        dump(
            root / "android_contract.json",
            {
                "version": 1,
                "ort_version": onnxruntime.__version__,
                "source_sha256": spec["source_sha256"],
                "optimization": "extended",
                "raster_profile": "pillow_rgb_bicubic_antialias",
                "fixtures": rows,
                "scope": "Device smoke tests only; not full validation-set parity",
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
    print(f"Android package: {out_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True, action="append")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    create_package(args.model, args.reference, args.out, args.image, args.threads)


if __name__ == "__main__":
    main()
