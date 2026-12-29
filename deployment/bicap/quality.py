"""Paired image-caption parity evaluation. Never certifies unmeasured quality."""

import json
from pathlib import Path
import re
import statistics
import unicodedata

from PIL import Image

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def tokens(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFC", text).casefold()
    return re.findall(r"[^\W_]+", normalized, flags=re.UNICODE)


def metrics(rows: list[dict], key: str, lang: str) -> dict | None:
    from nltk.translate.meteor_score import meteor_score
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.rouge.rouge import Rouge

    class _IdentityStemmer:
        def stem(self, word):
            return word

    class _EmptyWordNet:
        def synsets(self, word):
            return []

    scored_rows = [row for row in rows if row.get("refs", {}).get(lang)]
    if not scored_rows:
        return None

    ground_truth = {
        idx: [" ".join(tokens(ref)) for ref in row["refs"][lang]]
        for idx, row in enumerate(scored_rows)
    }
    predictions = {
        idx: [" ".join(tokens(row[key][lang]))]
        for idx, row in enumerate(scored_rows)
    }

    cider, _ = Cider().compute_score(ground_truth, predictions)
    bleu, _ = Bleu(4).compute_score(ground_truth, predictions, verbose=0)
    rouge, _ = Rouge().compute_score(ground_truth, predictions)

    meteor = statistics.mean(
        meteor_score(
            [ref.split() for ref in ground_truth[idx]],
            predictions[idx][0].split(),
            stemmer=_IdentityStemmer(),
            wordnet=_EmptyWordNet(),
        )
        if predictions[idx][0]
        else 0.0
        for idx in ground_truth
    )
    bigrams = [list(zip(pred[0].split(), pred[0].split()[1:])) for pred in predictions.values()]
    return {
        "CIDEr": float(cider),
        "BLEU": [float(val) for val in bleu],
        "ROUGE_L": float(rouge),
        "METEOR_exact": float(meteor),
        "empty_rate": sum(not pred[0] for pred in predictions.values()) / len(predictions),
        "repeat_bigram_rate": statistics.mean(len(bg) != len(set(bg)) for bg in bigrams),
        "captions": len(scored_rows),
    }


def _collect_rows(root: Path, manifest) -> list[dict]:
    if not manifest:
        rows = [
            {"path": str(path), "id": str(path.relative_to(root))}
            for path in sorted(root.rglob("*"))
            if path.suffix.lower() in IMAGE_SUFFIXES
        ]
    else:
        raw = json.loads(Path(manifest).read_text(encoding="utf-8"))
        entries = raw["rows"] if isinstance(raw, dict) else raw
        rows = []
        for entry in entries:
            rel_path = Path(entry["path"])
            resolved = (root / rel_path).resolve() if not rel_path.is_absolute() else rel_path.resolve()
            if not resolved.is_relative_to(root):
                raise ValueError(f"Image outside image root: {resolved}")
            rows.append({
                "path": str(resolved),
                "refs": entry.get("refs", {}),
                "id": str(entry.get("id", resolved)),
            })

    if not rows:
        raise ValueError("No images")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate image IDs")
    return rows


def _score_references(rows: list[dict], details: dict, max_cider_drop: float) -> bool:
    for side in ("reference", "candidate"):
        details[side] = {lang: metrics(rows, side, lang) for lang in ("en", "vi")}
        en_cider = details[side]["en"]["CIDEr"]
        vi_cider = details[side]["vi"]["CIDEr"]
        details[side]["harmonic"] = 2 * en_cider * vi_cider / max(1e-12, en_cider + vi_cider)

    passed = True
    for lang in ("en", "vi"):
        ref_m = details["reference"][lang]
        cand_m = details["candidate"][lang]
        passed &= (
            cand_m["CIDEr"] + 1e-12 >= ref_m["CIDEr"] * (1 - max_cider_drop)
            and cand_m["empty_rate"] <= ref_m["empty_rate"] + 1e-12
            and cand_m["repeat_bigram_rate"] <= ref_m["repeat_bigram_rate"] + 1e-12
        )
    return passed


def validate(
    reference,
    candidate,
    images,
    report,
    manifest=None,
    require_exact: bool = True,
    max_cider_drop: float = 0.0,
) -> dict:
    root = Path(images).resolve()
    rows = _collect_rows(root, manifest)

    # Warm up both backends once before recording steady-state per-image latencies.
    with Image.open(rows[0]["path"]) as warmup_image:
        reference.caption(warmup_image)
        candidate.caption(warmup_image)

    for idx, row in enumerate(rows):
        with Image.open(row["path"]) as image:
            row["reference"], row["reference_s"] = reference.caption(image)
            row["candidate"], row["candidate_s"] = candidate.caption(image)
        print(f"{idx + 1}/{len(rows)} {row['id']}", flush=True)

    exact = {
        lang: sum(row["reference"][lang] == row["candidate"][lang] for row in rows) / len(rows)
        for lang in ("en", "vi")
    }
    details = {
        "images": len(rows),
        "exact_match": exact,
        "latency_median_s": {
            side: statistics.median(row[f"{side}_s"] for row in rows)
            for side in ("reference", "candidate")
        },
        "reference": {},
        "candidate": {},
        "rows": rows,
    }

    passed = all(rate == 1.0 for rate in exact.values()) if require_exact else True
    have_refs = all(row.get("refs", {}).get(lang) for row in rows for lang in ("en", "vi"))
    if have_refs:
        passed &= _score_references(rows, details, max_cider_drop)
    elif not require_exact:
        raise ValueError("Relaxed matching requires full bilingual references")

    details.update({
        "passed_on_supplied_images": bool(passed),
        "full_bilingual_references": have_refs,
        "require_exact": require_exact,
        "max_relative_cider_drop": max_cider_drop,
        "scope": "Only the provided images and measured runtime; no universal quality guarantee.",
    })
    report_path = Path(report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(details, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return details
