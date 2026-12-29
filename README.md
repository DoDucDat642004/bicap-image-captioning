# SwinV2-BiCap (`bicap-image-captioning`)

[![Caption API Contract CI](https://github.com/DoDucDat642004/bicap-image-captioning/actions/workflows/caption-contract.yml/badge.svg)](https://github.com/DoDucDat642004/bicap-image-captioning/actions/workflows/caption-contract.yml) [![Source & Metrics Verification CI](https://github.com/DoDucDat642004/bicap-image-captioning/actions/workflows/ci.yml/badge.svg)](https://github.com/DoDucDat642004/bicap-image-captioning/actions/workflows/ci.yml)

End-to-end training, reference inference, web serving, and mobile graph conversion for **SwinV2-BiCap V6.3**: a bilingual English–Vietnamese image captioning model combining a **SwinV2-Large** (`384×384`) visual backbone, multi-scale structured visual memory (`344` tokens), a shared `8,000`-piece SentencePiece vocabulary with language-specific masks, and independent 4-layer Transformer decoders for English and Vietnamese.

## Architecture Summary

1. **Vision Encoder (`SwinV2-Large`, `384×384`)**: Extracts three multi-scale feature maps (`384`, `768`, `1536` channels) fine-tuned with staged LoRA adapters (`rank=32` in Stage 4, `rank=16` in the last 8 blocks of Stage 3) during cross-entropy training (CE V5.2) and merged into dense weights for deployment.
2. **Structured Visual Memory (`344 × 512`)**: Fuses global grid tokens (`144`), high-resolution pooled detail tokens (`144`), spatial geometry-aware object queries (`24`), pairwise relation queries (`16`), and global scene queries (`16`), each tagged with learned memory-type embeddings.
3. **Dual Language Decoders (`EN` & `VI`)**: Each image is encoded once; language-private residual visual adapters and 4-layer pre-norm Transformer decoders generate English and Vietnamese captions with KV-cached beam search (`beam=3`, `max_len=48`, `length_penalty=0.7`).
4. **Static 5-Graph Mobile Contract**: Exports `vision`, `en_prefill`, `vi_prefill`, `en_step`, and `vi_step` graphs with fixed-length KV caches (`[4, 3, 8, 48, 64]`) for ONNX Runtime (Android / CPU) and Apple Core ML (`MLProgram`, iOS 16+ / macOS).

## Repository Layout

| Path | Purpose |
| --- | --- |
| [notebooks/swinv2-bicap-v6.3-ce-scst.ipynb](notebooks/swinv2-bicap-v6.3-ce-scst.ipynb) | Unified Kaggle `2× T4` workflow (`ce_start`, `ce_resume`, `scst_start`, `scst_resume`) |
| [notebooks/swinv2-bicap-v5.2-ce.ipynb](notebooks/swinv2-bicap-v5.2-ce.ipynb) | Standalone Cross-Entropy V5.2 training notebook |
| [deployment/](deployment/) | Installable `swinv2-bicap` (`bicap`) Python package, FastAPI web UI/API, ONNX & Core ML exporters, mobile bundle packagers, and parity gates |
| [datasets/vietnamese_captions/](datasets/vietnamese_captions/) | Curated Vietnamese caption corpus (`14,628` deduplicated captions across `2,931` contiguous image IDs) & integrity tests |
| [results/scst-v6.3/](results/scst-v6.3/) | Author-reported training metrics, shard history (`48/48`), and checkpoint provenance metadata |
| [scripts/verify_source.py](scripts/verify_source.py) | Offline AST/bytecode compiler for notebooks, embedded scripts, deployment modules, and reported CIDEr harmonic consistency |
| [legacy/image-caption-en-vn.ipynb](legacy/image-caption-en-vn.ipynb) | Original prototype notebook retained for historical reference |

## Reported Training & Zero-Shot Results

| Evaluation Split | Checkpoint | EN CIDEr | VI CIDEr | Harmonic CIDEr |
| --- | --- | ---: | ---: | ---: |
| COCO Validation (`4,392` images) | CE V5.2 Baseline (Shard 84) | 1.2640 | 1.5465 | 1.3910 |
| COCO Validation (`4,392` images) | **SCST V6.3 Best (Shard 48/48)** | **1.3834** | **1.6903** | **1.5215** |
| CrossModal-3600 (`3,600` images, zero-shot) | SCST V6.3 Final | 0.6711 | 0.4391 | 0.5309 |

SCST V6.3 improved validation harmonic CIDEr by **+9.38%** relative to the CE V5.2 baseline (`1.3910` → `1.5215`). See [results/scst-v6.3/README.md](results/scst-v6.3/README.md) for BLEU, ROUGE-L, METEOR, repetition/empty rates, and provenance details.

## Quickstart: Prepare, Caption & Serve

Python `3.11` or `3.12` is recommended (`timm==1.0.22` matches the training environment). Trained weights (`~1.04 GB`) are kept outside Git.

```bash
cd deployment
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .

# 1. Prepare an integrity-hashed bundle from your exported final SCST ZIP (or directory)
python -m bicap prepare --model models/final_scst_model.zip --out models/scst_final

# 2. Run single-image CLI inference (en, vi, or both)
python -m bicap caption --model models/scst_final --image /path/to/photo.jpg --device cpu --threads 4

# 3. Start the local bilingual web UI & REST API (http://127.0.0.1:8000)
python -m bicap serve --model models/scst_final --device cpu --threads 4
```

### Web & Mobile LAN Serving Modes

- **Loopback default**: `python -m bicap serve` binds `127.0.0.1:8000` with serialized inference, `10 MiB` / `24 MP` upload limits, `HEAD /` and `HEAD /health` probes, and `no-store` / `nosniff` / `DENY` security headers.
- **Peer-locked private LAN (mobile testing)**: Bind a specific RFC1918 host IPv4 and authorize a single phone Wi-Fi IPv4 (wildcard `0.0.0.0` binding and `X-Forwarded-For` spoofing are rejected):
  ```bash
  python -m bicap serve --model models/scst_final --host 192.168.1.33 --client-ip 192.168.1.45 --port 8000
  ```
- **Reverse-proxy subpath & explicit CORS**: Use `--root-path /bicap` when mounted behind an HTTPS reverse proxy and `--cors-origins http://localhost:3000` (wildcard `*` is rejected) when serving a separate frontend origin.
- **12-factor environment & ASGI factory (`deployment/.env.example`)**: Export `CAPTION_BUNDLE` (plus optional `CAPTION_BACKEND`, `CAPTION_DEVICE`, `CAPTION_THREADS`, `HOST`, `PORT`, `ALLOWED_CLIENT_IP`, `CORS_ALLOW_ORIGINS`, `ROOT_PATH`) and launch via `python -m bicap.env_launcher`, `python -m bicap serve --from-env`, `bicap-serve-env`, or `uvicorn bicap.env_launcher:create_app --factory`.

## Mobile & Edge Graph Conversion

See [deployment/README.md](deployment/README.md) and [deployment/docs/NATIVE.md](deployment/docs/NATIVE.md) for full conversion workflows:

- **Direct `.pt` → 5-Graph ONNX FP32 + Parity Check**:
  ```bash
  python export_onnx.py \
    --checkpoint models/scst-v63-input/model.pt \
    --out models/onnx_scst_v63_fp32 \
    --test-image /path/to/photo.jpg \
    --threads 4
  ```
- **Android ONNX Runtime Package (`android_contract.json` + `tokenizer_contract.json` + lossless fixtures)**:
  ```bash
  python export_android_bundle.py \
    --model models/onnx_scst_v63_fp32 \
    --reference models/onnx_scst_v63_fp32_pytorch \
    --out models/onnx_scst_v63_android \
    --image /path/to/photo.jpg
  ```
- **Apple Core ML Package & Numerical Diagnostics (`ios_contract.json`)**:
  ```bash
  python -m bicap export --model models/onnx_scst_v63_fp32_pytorch --backend coreml --precision fp32 --out models/coreml_scst_v63_fp32
  python export_ios_bundle.py --model models/coreml_scst_v63_fp32 --baseline models/onnx_scst_v63_android --out models/coreml_scst_v63_ios_fp32
  python diagnose_coreml.py --model models/coreml_scst_v63_ios_fp32
  ```

### Verified Host Conversion Status (SCST V6.3 Shard 48)

| Target Artifact | Bundle Size | Vision Max Abs Error | Real-Image EN/VI Parity | Gate Status |
| --- | ---: | ---: | --- | --- |
| PyTorch CPU FP32 (`model.pt`) | 1.042 GB | 0.0 (reference) | Reference | **Reference** |
| ONNX Runtime CPU FP32 (`extended` opt) | 1.052 GiB | Within `2e-3` (`0.0` vs Android host JNI) | Exact match | **Host PASS** (Android device pending) |
| Core ML `MLProgram` FP32 | 1.668 GB | `0.0002951622` (`<= 2e-3`) | Exact match | **Host PASS** (iPhone RAM-guarded) |
| Core ML Reduced Precision (FP16 / Mixed / W8A32 INT8) | 0.40–1.12 GiB | `0.857–1.047` (`> 2e-2`) | Sample text matched | **FAIL** (unapproved for offline use) |

The FP32 Core ML check used one real image on Apple Silicon with PyTorch 2.13.0, torchvision 0.28.0 and coremltools 9.0. All 176,128 encoder values met the absolute and relative tolerance of 0.002 against the FP32 ONNX fixture. Both generated captions matched exactly. The [Swift tests](https://github.com/DoDucDat642004/bicap-ios) also checked the exported bundle and the local FastAPI endpoint. Physical iPhone memory and latency still need measurement.

## Verification & Tests

```bash
# Compile all notebook code cells, embedded scripts, deployment modules, and verify reported CIDEr metrics
python3 scripts/verify_source.py

# Run the deployment unit and contract test suite
cd deployment
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

## Training Reproduction Notes

1. Open [notebooks/swinv2-bicap-v6.3-ce-scst.ipynb](notebooks/swinv2-bicap-v6.3-ce-scst.ipynb) on Kaggle (`2× T4` GPUs) with authorized COCO, bilingual reference, Sama-COCO, and XM3600 datasets mounted.
2. Select `ce_start`, `ce_resume`, `scst_start`, or `scst_resume` in Session settings (`scst_resume` requires your own matching trusted checkpoint archives).
3. Select checkpoints strictly on validation harmonic CIDEr and evaluate XM3600 only once on the final selected checkpoint.

## Related SwinV2-BiCap Repositories

| Repository | Status | Role in SwinV2-BiCap Ecosystem |
| --- | --- | --- |
| [bicap-image-captioning](https://github.com/DoDucDat642004/bicap-image-captioning) | Active (Core) | Core training notebooks, SCST V6.3 metrics, FastAPI/ASGI server, and ONNX/Core ML exporters |
| [bicap-ios](https://github.com/DoDucDat642004/bicap-ios) | Active | Native SwiftUI iOS 16+ client and `BiCapCore` package with online API v1 and 5-graph Core ML offline runner |
| [bicap-android](https://github.com/DoDucDat642004/bicap-android) | Active | Native Kotlin Android client with API v1 `RemoteCaptionEngine` and 5-graph ONNX Runtime `OfflineCaptionEngine` |
| [datasets/vietnamese_captions/](datasets/vietnamese_captions/) | Merged In-Repo | Consolidated Vietnamese caption corpus (`14,628` deduplicated captions across `2,931` contiguous IDs; raw Flickr8k images external) |
