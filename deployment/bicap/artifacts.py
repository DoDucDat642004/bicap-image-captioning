"""Strict reconstruction and integrity verification of trusted checkpoints."""

import json
from pathlib import Path
import shutil
import tempfile
import zipfile

import torch

from .model import load_ce, sha256_file

REQUIRED = ("model.pt", "model_config.json", "tokenizer.model", "tokenizer.vocab")


def extract(src, dst, names) -> None:
    src_path = Path(src)
    dst_path = Path(dst)
    dst_path.mkdir(parents=True, exist_ok=True)

    for name in names:
        target = dst_path / name
        if src_path.is_dir():
            matches = [src_path / name] if (src_path / name).is_file() else list(src_path.rglob(name))
            if len(matches) != 1:
                raise ValueError(f"{src_path}: expected exactly one {name}; got {len(matches)}")
            if matches[0].resolve() != target.resolve():
                shutil.copyfile(matches[0], target)
            continue

        with zipfile.ZipFile(src_path) as archive:
            matches = [
                info
                for info in archive.infolist()
                if not info.is_dir() and Path(info.filename).name == name
            ]
            if len(matches) != 1:
                raise ValueError(f"{src_path}: expected exactly one {name}; got {len(matches)}")
            with archive.open(matches[0]) as src_stream, target.open("wb") as dst_stream:
                shutil.copyfileobj(src_stream, dst_stream, 4 * 1024**2)


def _apply_scst_resume(bundle: Path, temp_dir: Path, resume, net, meta: dict) -> dict:
    resume_dir = temp_dir / "resume"
    extract(resume, resume_dir, ["last.pt", "ce_identity.json"])
    resume_ckpt = torch.load(resume_dir / "last.pt", map_location="cpu", weights_only=False, mmap=True)
    identity = json.loads((resume_dir / "ce_identity.json").read_text(encoding="utf-8"))

    expected_identity = {
        "model_sha256": sha256_file(bundle / "model.pt"),
        "tokenizer_hash": meta["tokenizer_hash"],
        "manifest_hash": meta["manifest_hash"],
        "epoch": meta["epoch"],
        "score": meta["score"],
    }
    signature = resume_ckpt["signature"]
    if (
        signature.get("algorithm") != "scst-v1"
        or signature.get("ce") != identity
        or any(identity.get(key) != val for key, val in expected_identity.items())
    ):
        raise ValueError("SCST resume does not match the original CE artifact.")

    best_shard = int(resume_ckpt["best_shard"])
    last_shard = int(resume_ckpt["shard"])
    best_score = float(resume_ckpt["best"])
    if not 0 <= best_shard <= last_shard or not torch.isfinite(torch.tensor(best_score)):
        raise ValueError("Invalid checkpoint counters/score")

    net.languages.load_state_dict(resume_ckpt["best_weights"], strict=True)
    selection = {
        "ce_shard": meta["epoch"],
        "scst_shard": best_shard,
        "last_scst_shard": last_shard,
        "score": best_score,
        "selection": "SCST" if best_shard else "CE fallback",
    }
    del resume_ckpt

    # Preserve stored vision tensor dtypes identically to the training export.
    base_ckpt = torch.load(bundle / "model.pt", map_location="cpu", weights_only=True, mmap=True)
    merged_state = dict(base_ckpt["model"])
    merged_state.update({
        f"languages.{key}": tensor.detach().cpu()
        for key, tensor in net.languages.state_dict().items()
    })
    packed = {
        **meta,
        "model": merged_state,
        "score": best_score,
        "scst_shard": best_shard,
        "selection": selection["selection"],
    }
    updated_pt = bundle / "new.pt"
    torch.save(packed, updated_pt)
    del packed, merged_state, base_ckpt
    updated_pt.replace(bundle / "model.pt")
    return selection


def prepare(source, dest, resume=None, trusted_resume: bool = False) -> dict:
    dest_dir = Path(dest).resolve()
    if dest_dir.exists():
        raise FileExistsError(f"{dest_dir} exists; choose a new directory (no overwrite)")
    dest_dir.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=dest_dir.parent) as temp_root:
        temp_dir = Path(temp_root)
        bundle = temp_dir / "bundle"
        extract(source, bundle, REQUIRED)

        net, _, meta = load_ce(bundle)
        ckpt = torch.load(bundle / "model.pt", map_location="cpu", weights_only=True, mmap=True)
        selection = {
            "ce_shard": meta["epoch"],
            "scst_shard": ckpt.get("scst_shard", 0),
            "score": float(meta["score"]),
            "selection": ckpt.get("selection", "CE"),
        }
        del ckpt

        if resume:
            if not trusted_resume:
                raise ValueError("Resume uses pickle; pass --trusted-resume only for your own training artifact.")
            if selection["scst_shard"]:
                raise ValueError("Reconstruction requires original CE model, not already SCST model.")
            selection = _apply_scst_resume(bundle, temp_dir, resume, net, meta)

        model_cfg = json.loads((bundle / "model_config.json").read_text(encoding="utf-8"))
        model_cfg["scst_selection"] = selection
        (bundle / "model_config.json").write_text(
            json.dumps(model_cfg, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (bundle / "selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")

        hashes = {item.name: sha256_file(item) for item in sorted(bundle.iterdir()) if item.is_file()}
        (bundle / "sha256.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")
        bundle.rename(dest_dir)
    return selection


def verify_bundle(folder) -> None:
    folder_path = Path(folder)
    manifest_path = folder_path / "sha256.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing bundle integrity manifest: {manifest_path}")
    hashes = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError(f"Bundle integrity manifest is empty or invalid: {manifest_path}")
    resolved_root = folder_path.resolve()
    for name, expected_digest in hashes.items():
        candidate = (folder_path / name).resolve()
        if (
            not candidate.is_file()
            or not candidate.is_relative_to(resolved_root)
            or sha256_file(candidate) != expected_digest
        ):
            raise ValueError(f"Bundle integrity failed: {name}")
