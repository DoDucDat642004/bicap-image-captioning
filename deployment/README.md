# SwinV2-BiCap V6.3 — Deployment & Conversion Guide

Standalone Python package (`swinv2-bicap`, import name `bicap`) for preparing **SwinV2-BiCap V6.3** checkpoints, serving the bilingual web UI and REST API v1, exporting static 5-graph **ONNX FP32** and **Core ML** bundles, packaging mobile verification fixtures for Android and iOS, and enforcing paired caption parity gates.

## 1. Scope & Runtime Guarantees

- **Exact Architecture Fidelity**: Preserves the V6.3 SCST Resume Clean architecture (`384×384` bicubic RGB resize, `344×512` structured visual memory, `8,000`-piece SentencePiece vocabulary, per-language vocabulary masks, `beam=3`, `max_len=48`, `length_penalty=0.7`) without substituting weights or tokenizers.
- **No Committed Weights**: Model archives and exported bundles live under gitignored `deployment/models/` directories and are verified at load time via `sha256.json`.
- **Backend Support**:
  - **PyTorch CPU FP32**: Authoritative reference runtime (`--device mps` and `--device cuda` supported; validate parity against CPU before serving).
  - **ONNX Runtime CPU FP32**: Exported at opset 17 (`5` static-shape graphs) using the validated `extended` ORT graph-optimization policy (`rtol=atol=2e-3`).
  - **Apple Core ML (`MLProgram`, iOS 16+)**: FP32 (`1.668 GiB`) passes host numerical (`max_error = 0.000295 <= 2e-3`) and real-image EN/VI caption parity on Apple Silicon. Reduced-precision Core ML candidates (full FP16, `linear_conv` mixed FP16, and weight-only INT8) exceeded the `0.02` vision-tensor gate and remain unapproved.
- **Network Safety**: `bicap serve` defaults to loopback (`127.0.0.1`), rejects wildcard `0.0.0.0` binding, requires an explicit `--client-ip` RFC1918 peer for private-LAN mobile development, ignores `X-Forwarded-For` headers (`proxy_headers=False`), enforces `10 MiB` and `24 MP` image caps, and serializes inference behind a thread lock.

## 2. Installation

Use Python `3.11` or `3.12` (`16–32 GB` system RAM recommended when exporting `SwinV2-Large` graphs). Keep `timm==1.0.22` aligned with the training notebook.

### macOS / Linux

```bash
cd deployment
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

### Windows PowerShell

```powershell
cd deployment
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

For CPU-only Linux/Windows wheels, see https://pytorch.org/get-started/locally/ before installing `requirements.txt`.

## 3. Preparing a Verified Checkpoint Bundle

Never overwrite an existing bundle directory; `bicap prepare` writes atomically to a new output path and records `selection.json` and `sha256.json`.

### Option A — From a Final Exported SCST Deployment ZIP or Directory

```bash
python -m bicap prepare --model models/final_scst_model.zip --out models/scst_final
```

### Option B — Reconstruct Best SCST Weights from Original CE + Trusted SCST Resume

Requires your own matching `ce_model.zip` (CE shard 84) and `scst_resume.zip` (`last.pt` + `ce_identity.json`, best SCST shard 48, score `1.521525213318554`):

```bash
python -m bicap prepare \
  --model models/ce_model.zip \
  --resume models/scst_resume.zip \
  --trusted-resume \
  --out models/scst_best
```

`prepare` verifies the CE `model.pt` SHA-256, `tokenizer_hash`, `manifest_hash`, CE epoch/score, and `scst-v1` signature, merges `best_weights` strictly into the language decoders while preserving stored vision dtypes, and leaves input archives untouched. Pass `--trusted-resume` only for artifacts you produced yourself.

## 4. CLI Inference & Web / API Serving

### CLI Captioning

```bash
python -m bicap caption --model models/scst_final --image /path/to/photo.jpg --language both --device cpu --threads 4
```

### Local Loopback Web UI & API (`GET /`, `GET /health`, `POST /caption`)

```bash
python -m bicap serve --model models/scst_final --device cpu --threads 4
```

Open http://127.0.0.1:8000 in a browser. The UI uses relative `./health` and `./caption` URLs, prechecks the `10 MiB` upload limit client-side, parses reverse-proxy HTML `413`/`502`/`504` errors cleanly, supports `AbortController` cancellation, and displays separate model inference and end-to-end request durations.

### Private-LAN Mobile Testing (Peer-Locked HTTP)

Bind the host machine's private Wi-Fi IPv4 and lock access to the phone's Wi-Fi IPv4 on trusted private Wi-Fi:

```bash
python -m bicap serve \
  --model models/scst_final \
  --device cpu \
  --host 192.168.1.33 \
  --client-ip 192.168.1.45 \
  --port 8000
```

Any socket peer other than `192.168.1.45` receives HTTP `403` before multipart parsing or model execution. Cleartext LAN IP filtering is for local device development only—place behind an HTTPS reverse proxy with authentication for non-local deployments.

### Reverse-Proxy Subpath & Split-Frontend CORS

```bash
python -m bicap serve \
  --model models/scst_final \
  --root-path /bicap \
  --cors-origins "http://localhost:3000"
```

Wildcard `*` CORS origins and malformed `ROOT_PATH` prefixes are rejected at startup.

### 12-Factor Environment & ASGI Factory Launch (`deployment/.env.example`)

Containerized or process-managed deployments can configure all serving options via environment variables (`CAPTION_BUNDLE`, `CAPTION_BACKEND`, `CAPTION_DEVICE`, `CAPTION_THREADS`, `HOST`, `PORT`, `ALLOWED_CLIENT_IP`, `CORS_ALLOW_ORIGINS`, `ROOT_PATH`):

```bash
export CAPTION_BUNDLE=/absolute/path/to/models/scst_final
export CAPTION_BACKEND=torch
export CAPTION_DEVICE=cpu
export CAPTION_THREADS=4

# Launch via module, console script, CLI flag, or zero-arg Uvicorn ASGI factory:
python -m bicap.env_launcher
bicap-serve-env
python -m bicap serve --from-env
uvicorn bicap.env_launcher:create_app --factory --host 127.0.0.1 --port 8000
```

## 5. ONNX FP32 Conversion & Android Bundle Packaging

```bash
python -m pip install -r requirements-onnx.txt

# Direct .pt / ZIP / folder -> prepared PyTorch bundle + 5-graph ONNX FP32 bundle + parity report
python export_onnx.py \
  --checkpoint models/scst-v63-input/model.pt \
  --out models/onnx_scst_v63_fp32 \
  --test-image /path/to/photo.jpg \
  --threads 4

# Serve directly from the verified ONNX bundle
python -m bicap serve --model models/onnx_scst_v63_fp32 --backend onnx --threads 4
```

- Use `--check-only` on `export_onnx.py` to preflight input/output paths without importing PyTorch or ONNX Runtime.
- Exported `graph_config.json` records `"ort_graph_optimization": "extended"`, which preserved `rtol=atol=0.002` across all `176,128` vision elements on the real shard-48 checkpoint (`1.052 GiB` bundle, exact EN/VI parity: `1.088 s` PyTorch vs. `1.125 s` ONNX on 2 CPU threads).

### Build an Android Verification Package

```bash
python export_android_bundle.py \
  --model models/onnx_scst_v63_fp32 \
  --reference models/onnx_scst_v63_fp32_pytorch \
  --out models/onnx_scst_v63_android \
  --image /path/to/photo.jpg \
  --threads 2
```

Emits the five FP32 `.onnx` graphs, `tokenizer.model`, `tokenizer_contract.json` (including UTF-8 byte-fallback decode cases), lossless PNG/float32 input & vision memory fixtures, `android_contract.json`, and `sha256.json` for `Android_IMAGE_CAPTION`.

## 6. Apple Core ML Conversion, Packaging & Diagnostics

Use an isolated Python `3.12` environment on Apple Silicon with `numpy==1.26.4` pinned in `requirements-coreml.txt`:

```bash
python3.12 -m venv .venv-coreml
source .venv-coreml/bin/activate
python -m pip install -r requirements-coreml.txt
python -m pip install -e .

# 1. Export FP32 Core ML MLProgram graphs (iOS 16+)
python -m bicap export \
  --model models/onnx_scst_v63_fp32_pytorch \
  --backend coreml \
  --precision fp32 \
  --out models/coreml_scst_v63_fp32

# 2. Package with canonical real-image fixtures for iOS_IMAGE_CAPTION
python export_ios_bundle.py \
  --model models/coreml_scst_v63_fp32 \
  --baseline models/onnx_scst_v63_android \
  --out models/coreml_scst_v63_ios_fp32

# 3. Run strict vision-tensor and bilingual caption diagnostics (exits 2 on gate failure)
python diagnose_coreml.py --model models/coreml_scst_v63_ios_fp32
```

Optional reduced-precision candidates can be generated into separate directories via `--precision fp16 --coreml-profile linear_conv` or `python quantize_coreml.py --model models/coreml_scst_v63_fp32 --out models/coreml_scst_v63_int8`:

| Core ML Candidate | Bundle Bytes | Max Vision Abs Error | 1-Image EN/VI Text | Vision Tensor Gate |
| --- | ---: | ---: | --- | --- |
| FP32 (`full`) | `1,668,193,011` | `0.0002951622` | Exact | **PASS** (`<= 0.002`) |
| FP16 (`full`) | `838,161,710` | `1.047368` | Exact | **FAIL** (`27,777 / 176,128 > 0.02`) |
| W8A32 INT8 (from FP32) | `425,296,548` | `0.994478` | Exact | **FAIL** (`37,133 / 176,128 > 0.02`) |
| Mixed FP16 (`linear_conv`) | `1,199,995,901` | `0.856744` | Exact | **FAIL** (`14,105 / 176,128 > 0.02`) |

Keep failed reduced-precision bundles unapproved; use online API v1 mode on RAM-constrained iOS devices (such as iPhone XS Max) until a compact candidate clears both host and physical-device acceptance.

## 7. Held-Out Validation & Quality Gate (`bicap validate`)

Single-image checks are smoke tests only. Before promoting any converted artifact or accelerator backend (`mps`, `onnx`, `coreml`), run `bicap validate` over your held-out validation images (never tune precision on the XM3600 test split):

```bash
python -m bicap validate \
  --model models/scst_final \
  --candidate models/onnx_scst_v63_fp32 \
  --backend onnx \
  --images /path/to/val_images \
  --report reports/onnx_parity.json

# Optional CIDEr / BLEU-1..4 / ROUGE-L / METEOR_exact + repetition/empty gate with bilingual references
python -m pip install -r requirements-eval.txt
python -m bicap validate \
  --model models/scst_final \
  --candidate models/coreml_scst_v63_fp32 \
  --backend coreml \
  --images /path/to/val_images \
  --manifest /path/to/bilingual_refs.json \
  --report reports/coreml_eval.json
```

See `docs/example_eval_manifest.json` for the reference manifest schema. Any caption mismatch (unless `--allow-caption-changes` is explicitly supplied with full bilingual references) or CIDEr/repetition regression exits with status code `2`.

## 8. Running Tests

```bash
# Lightweight contract, LAN/CORS policy, and CLI staging tests (no weights required)
python -m unittest discover -s tests -p "test_*.py" -v

# Full pytest suite including synthetic checkpoint merge, fixed-KV trace parity, and ONNX export integration
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

See [docs/NATIVE.md](docs/NATIVE.md) for the native mobile tensor/decoder specification and [docs/TEST_REPORT.md](docs/TEST_REPORT.md) for recorded test coverage.

## 9. Upstream References

- ONNX Runtime Mobile: https://onnxruntime.ai/docs/tutorials/mobile/
- ONNX Runtime Graph Optimizations: https://onnxruntime.ai/docs/performance/model-optimizations/
- Core ML PyTorch Conversion Workflow: https://apple.github.io/coremltools/docs-guides/source/convert-pytorch-workflow.html
- Core ML Typed Execution: https://apple.github.io/coremltools/docs-guides/source/typed-execution.html
- PyTorch ONNX Exporter: https://docs.pytorch.org/docs/stable/onnx_export.html
