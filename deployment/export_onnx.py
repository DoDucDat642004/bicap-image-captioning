"""Export a trusted SwinV2-BiCap deployment .pt to five ONNX FP32 graphs.

Use --check-only to inspect paths without importing any ML dependencies. The
prepared PyTorch reference is retained for numerical and caption parity tests.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import sys
import tempfile
import zipfile

MODEL_FILES = ("model.pt", "model_config.json", "tokenizer.model", "tokenizer.vocab")
RESUME_FILES = ("last.pt", "ce_identity.json")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
INFERENCE_KEYS = (
    "backbone",
    "image_size",
    "vocab_size",
    "d_model",
    "heads",
    "layers",
    "max_len",
    "dropout",
    "text_dim",
    "beam",
    "length_penalty",
)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Packed deployment model .pt, model ZIP, or model directory",
    )
    p.add_argument(
        "--assets-dir",
        type=Path,
        help="For a standalone .pt: directory containing tokenizer.model/tokenizer.vocab",
    )
    p.add_argument(
        "--resume",
        type=Path,
        help="Optional matching SCST last.pt, resume ZIP, or resume directory",
    )
    p.add_argument(
        "--trusted-resume",
        action="store_true",
        help="Authorize pickle loading ONLY for your own trusted SCST resume",
    )
    p.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New ONNX bundle directory, not a .onnx filename",
    )
    p.add_argument("--reference-out", type=Path, help="New prepared PyTorch bundle directory")
    inputs = p.add_mutually_exclusive_group()
    inputs.add_argument("--test-image", type=Path, help="One EN/VI caption parity smoke-test image")
    inputs.add_argument("--images", type=Path, help="Directory of real validation images")
    p.add_argument("--manifest", type=Path, help="Optional bilingual evaluation manifest (with --images)")
    p.add_argument("--report", type=Path, help="New parity JSON report path")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--check-only", action="store_true", help="Preflight paths; no model loading/export")
    return p


def require_file(path: Path) -> Path:
    if not path.is_file():
        raise ValueError(f"Missing file: {path}")
    return path


def check_container(path: Path, names: tuple[str, ...]) -> None:
    """Check the same basename contract used by the shared bundle preparer."""
    if path.is_dir():
        for name in names:
            matches = (
                [path / name]
                if (path / name).is_file()
                else [item for item in path.rglob(name) if item.is_file()]
            )
            if len(matches) != 1:
                raise ValueError(f"{path}: expected exactly one {name}; got {len(matches)}")
        return

    if path.is_file() and zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            basenames = [Path(item.filename).name for item in archive.infolist() if not item.is_dir()]
        for name in names:
            if basenames.count(name) != 1:
                raise ValueError(f"{path}: expected exactly one {name}; got {basenames.count(name)}")
        return

    raise ValueError(f"Expected a model/resume directory or ZIP: {path}")


def _validate_checkpoint_inputs(args: argparse.Namespace) -> None:
    if args.checkpoint.suffix.lower() == ".pt" and not args.checkpoint.is_dir():
        require_file(args.checkpoint)
        args.assets_dir = (args.assets_dir or args.checkpoint.parent).expanduser().resolve()
        for name in ("tokenizer.model", "tokenizer.vocab"):
            require_file(args.assets_dir / name)
    else:
        if args.assets_dir is not None:
            raise ValueError("--assets-dir applies only to a standalone deployment .pt")
        check_container(args.checkpoint, MODEL_FILES)

    if args.resume:
        if not args.trusted_resume:
            raise ValueError("SCST resume loading uses pickle; pass --trusted-resume only for your own artifact")
        args.resume = args.resume.expanduser().resolve()
        if args.resume.suffix.lower() == ".pt":
            require_file(args.resume)
            require_file(args.resume.parent / "ce_identity.json")
        else:
            check_container(args.resume, RESUME_FILES)
    elif args.trusted_resume:
        raise ValueError("--trusted-resume requires --resume")


def _validate_manifest_rows(manifest_path: Path, images_dir: Path) -> None:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = data.get("rows") if isinstance(data, dict) else data
    if not isinstance(rows, list) or not rows:
        raise ValueError("Image manifest has no rows")
    for row in rows:
        image = (images_dir / row["path"]).resolve()
        if not image.is_relative_to(images_dir):
            raise ValueError(f"Manifest image outside image directory: {image}")
        require_file(image)


def _validate_report_path(args: argparse.Namespace) -> None:
    if args.report and not (args.test_image or args.images):
        raise ValueError("--report requires --test-image or --images")
    if not (args.test_image or args.images):
        return
    default_report = args.out.with_name(args.out.name + "_parity.json")
    args.report = (args.report or default_report).expanduser().resolve()
    if args.report.exists():
        raise FileExistsError(f"Report already exists: {args.report}")
    if any(args.report.is_relative_to(out_dir) for out_dir in (args.out, args.reference_out)):
        raise ValueError("Parity report must be outside the immutable model bundles")


def _validate_eval_inputs(args: argparse.Namespace) -> None:
    if args.test_image:
        args.test_image = require_file(args.test_image.expanduser().resolve())
        if args.test_image.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError("Test image must be JPEG, PNG or WebP")

    if args.images:
        args.images = args.images.expanduser().resolve()
        if not args.images.is_dir():
            raise ValueError(f"Missing image directory: {args.images}")

    if args.manifest:
        if not args.images:
            raise ValueError("--manifest requires --images")
        args.manifest = require_file(args.manifest.expanduser().resolve())
        _validate_manifest_rows(args.manifest, args.images)
    elif args.images and not any(
        item.is_file() and item.suffix.lower() in IMAGE_SUFFIXES for item in args.images.rglob("*")
    ):
        raise ValueError("No JPEG, PNG or WebP images found")

    _validate_report_path(args)


def preflight(args: argparse.Namespace) -> dict:
    args.checkpoint = args.checkpoint.expanduser().resolve()
    args.out = args.out.expanduser().resolve()
    default_ref = args.out.with_name(args.out.name + "_pytorch")
    args.reference_out = (args.reference_out or default_ref).expanduser().resolve()

    if args.threads < 1:
        raise ValueError("--threads must be positive")
    if args.out.suffix.lower() == ".onnx":
        raise ValueError("--out must be a directory: V6.3 exports five graphs, not one file")
    if args.out.is_relative_to(args.reference_out) or args.reference_out.is_relative_to(args.out):
        raise ValueError("ONNX and reference output directories must be distinct and non-overlapping")
    for path in (args.out, args.reference_out):
        if path.exists():
            raise FileExistsError(f"Output already exists; choose a new path: {path}")

    _validate_checkpoint_inputs(args)
    _validate_eval_inputs(args)

    return {
        "checkpoint": str(args.checkpoint),
        "assets": str(args.assets_dir) if args.assets_dir else None,
        "resume": str(args.resume) if args.resume else None,
        "reference": str(args.reference_out),
        "onnx": str(args.out),
        "parity_report": str(args.report) if args.report else None,
        "status": "paths_checked_only",
    }


def link_or_copy(source: Path, target: Path) -> None:
    # Temporary links are only read by prepare(), which copies into a new bundle.
    # Cross-volume mounts (e.g. Kaggle input) fall back to a normal copy.
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_deployment_metadata(checkpoint: Path) -> dict:
    """Never implicitly load arbitrary pickle from a raw training checkpoint."""
    import torch

    try:
        packed = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    except (RuntimeError, OSError, zipfile.BadZipFile, pickle.UnpicklingError, ValueError, TypeError, EOFError) as exc:
        raise ValueError(
            "Cannot safely load deployment .pt. Use the exported V6.3 model bundle, "
            "not an optimizer/resume checkpoint."
        ) from exc

    keys = {"model", "config", "epoch", "score", "tokenizer_hash", "manifest_hash"}
    if not isinstance(packed, dict) or not keys.issubset(packed):
        raise ValueError(
            "Expected packed deployment model.pt with model/config/epoch/score/tokenizer_hash/"
            "manifest_hash. A raw SCST last.pt requires the original CE model via --checkpoint "
            "and the resume artifact via --resume --trusted-resume."
        )
    config = packed["config"]
    if not isinstance(config, dict):
        raise ValueError("Checkpoint config must be a dictionary")
    if not set(INFERENCE_KEYS).issubset(config):
        raise ValueError("Deployment config is missing required model fields")

    result = {
        "config": json.loads(json.dumps(config, allow_nan=False)),
        "tokenizer_hash": packed["tokenizer_hash"],
        "selection": {
            "ce_shard": packed["epoch"],
            "scst_shard": packed.get("scst_shard", 0),
            "score": float(packed["score"]),
            "selection": packed.get("selection", "CE"),
        },
    }
    del packed
    return result


def _validate_sidecar_metadata(assets_dir: Path, metadata: dict) -> tuple[dict, Path]:
    config = metadata["config"]
    sidecar = assets_dir / "model_config.json"
    saved = {"config": config}
    if sidecar.is_file():
        saved = json.loads(sidecar.read_text(encoding="utf-8"))
        if not isinstance(saved, dict):
            raise ValueError("model_config.json must be a JSON object")
        candidate = saved.get("config", saved)
        if not isinstance(candidate, dict):
            raise ValueError("Invalid nested model config")
        for key in INFERENCE_KEYS:
            if key in candidate and candidate[key] != config[key]:
                raise ValueError(f"Checkpoint/sidecar configuration mismatch: {key}")

    selection_file = assets_dir / "selection.json"
    selections = [saved.get("scst_selection")]
    if selection_file.is_file():
        selections.append(json.loads(selection_file.read_text(encoding="utf-8")))
    for selection in selections:
        if selection is not None and (
            not isinstance(selection, dict)
            or any(selection.get(key) != value for key, value in metadata["selection"].items())
        ):
            raise ValueError("Selection metadata does not match the deployment checkpoint")
    return saved, sidecar


def stage_inputs(args: argparse.Namespace, temporary: Path) -> tuple[Path, Path | None]:
    source = args.checkpoint
    if not (source.suffix.lower() == ".pt" and source.is_file()):
        return source, stage_resume(args.resume, temporary)

    metadata = load_deployment_metadata(source)
    tokenizer = args.assets_dir / "tokenizer.model"
    if file_sha256(tokenizer) != metadata["tokenizer_hash"]:
        raise ValueError("tokenizer.model SHA-256 does not match the checkpoint")

    saved, sidecar = _validate_sidecar_metadata(args.assets_dir, metadata)

    # Avoid copying a large artifact twice when its original bundle directory is already complete.
    if source.name == "model.pt" and source.parent == args.assets_dir and sidecar.is_file():
        return source.parent, stage_resume(args.resume, temporary)

    bundle = temporary / "model"
    bundle.mkdir()
    link_or_copy(source, bundle / "model.pt")
    for name in ("tokenizer.model", "tokenizer.vocab"):
        link_or_copy(args.assets_dir / name, bundle / name)
    (bundle / "model_config.json").write_text(
        json.dumps(saved, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return bundle, stage_resume(args.resume, temporary)


def stage_resume(resume: Path | None, temporary: Path) -> Path | None:
    if resume and resume.suffix.lower() == ".pt" and resume.is_file():
        folder = temporary / "resume"
        folder.mkdir()
        link_or_copy(resume, folder / "last.pt")
        link_or_copy(resume.parent / "ce_identity.json", folder / "ce_identity.json")
        return folder
    return resume


def export_and_test(args: argparse.Namespace) -> int:
    # Keep heavy ML imports after preflight so --help and --check-only need no torch.
    from bicap.artifacts import prepare
    from bicap.exporter import export

    args.reference_out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".bicap-export-", dir=args.reference_out.parent) as tmp:
        scratch = Path(tmp)
        source, resume = stage_inputs(args, scratch)
        selection = prepare(source, args.reference_out, resume, args.trusted_resume)
        print("Prepared reference:", json.dumps(selection, ensure_ascii=False), flush=True)

        spec = export(args.reference_out, args.out, backend="onnx", precision="fp32", threads=args.threads)
        print(
            "ONNX export:",
            json.dumps({"status": spec["status"], "graphs": sorted(spec["graphs"]), "path": str(args.out)}),
            flush=True,
        )
        if not (args.test_image or args.images):
            print("Caption parity not run: supply --test-image or --images. Candidate is not certified.")
            return 0

        from bicap.quality import validate
        from bicap.runtime import GraphEngine, TorchEngine

        images = args.images
        if args.test_image:
            images = scratch / "test_images"
            images.mkdir()
            shutil.copyfile(args.test_image, images / args.test_image.name)

        reference = TorchEngine(args.reference_out, "cpu", args.threads)
        candidate = GraphEngine(args.out, "onnx", args.threads)
        if candidate.spec["source_sha256"] != file_sha256(args.reference_out / "model.pt"):
            raise ValueError("ONNX candidate does not match prepared reference")

        result = validate(
            reference,
            candidate,
            images,
            args.report,
            args.manifest,
            require_exact=True,
            max_cider_drop=0.0,
        )
        summary = {key: val for key, val in result.items() if key != "rows"}
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        print("Parity report:", args.report, flush=True)
        return 0 if result["passed_on_supplied_images"] else 2


def main(argv: list[str] | None = None) -> int:
    p = parser()
    args = p.parse_args(argv)
    try:
        plan = preflight(args)
        print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
        if args.check_only:
            return 0
        return export_and_test(args)
    except (ValueError, FileExistsError, OSError, ImportError) as exc:
        print(f"Export failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
