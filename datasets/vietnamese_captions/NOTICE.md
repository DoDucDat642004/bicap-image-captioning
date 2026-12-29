# Dataset Attribution and Redistribution Notice (`datasets/vietnamese_captions`)

## 1. Curated Vietnamese Caption Corpus & External Source Photography

`captions.txt` provides **14,628** deduplicated UTF-8 Vietnamese `(image, caption)` annotations mapped across **2,931** contiguous 7-digit image identifiers (`0000001.jpg`–`0002931.jpg`) derived from academic image-captioning benchmarks for non-commercial multimodal research.

- Raw source photographs (`images/`) are **not** redistributed in this repository; copyright in the underlying photographs remains with the original photographers and upstream benchmark publishers.
- No software license (such as MIT or Apache-2.0) is claimed over third-party benchmark photography.

## 2. First-Party Curation and Verification Tooling (`doducdat`)

7-digit filename padding reconciliation, duplicate and control-character sanitization, and the automated integrity test suite (`test_dataset_integrity.py`) were authored by **Đỗ Đức Đạt (`doducdat`)** and consolidated from `data_image_caption` into `bicap-image-captioning`.
