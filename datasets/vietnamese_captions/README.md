# Curated Vietnamese Image-Caption Corpus (`datasets/vietnamese_captions`)

Consolidated Vietnamese image-caption annotation corpus pairing **2,931** contiguous image IDs (`0000001.jpg`–`0002931.jpg`) with **14,628** deduplicated UTF-8 Vietnamese captions in [`captions.txt`](captions.txt).

## Format & Verified Invariants

Each line in `captions.txt` is a headerless comma-delimited `(image_id, caption)` record split on the first `,` delimiter:

```text
0000001.jpg, Một người đàn ông đang đứng trên đá của đỉnh núi tuyết bao quanh là sương mù .
0000001.jpg, Người leo núi chiêm ngưỡng vẻ đẹp kỳ vĩ của thiên nhiên vào lúc bình minh .
```

Enforced by [`test_dataset_integrity.py`](test_dataset_integrity.py) in CI:
- **Contiguous 2,931-Image Coverage**: Every ID from `0000001.jpg` through `0002931.jpg` is present (`0` gaps, `0` out-of-range filenames).
- **Clean Text Hygiene**: Valid UTF-8 with `0` raw tab characters, `0` stub/punctuation-only captions, and `0` duplicate `(image_id, caption)` pairs (`14,628` rows total).
- **Optional Local Image Folder Alignment**: When `BICAP_VI_IMAGES_DIR` points to a local benchmark `images/` directory, the suite also asserts 100% bidirectional file alignment (`0` missing JPEGs, `0` uncaptioned orphans).

## Quick Loader & Verification

```python
from collections import defaultdict
from pathlib import Path

captions_by_image: dict[str, list[str]] = defaultdict(list)
for line in Path("datasets/vietnamese_captions/captions.txt").read_text(encoding="utf-8").splitlines():
    image_id, caption = line.split(",", 1)
    captions_by_image[image_id.strip()].append(caption.strip())

assert len(captions_by_image) == 2931
assert sum(len(v) for v in captions_by_image.values()) == 14628
```

```bash
python3 -m unittest discover -s datasets/vietnamese_captions -p "test_*.py" -v
```

See [`NOTICE.md`](NOTICE.md) for attribution and upstream photography terms.
