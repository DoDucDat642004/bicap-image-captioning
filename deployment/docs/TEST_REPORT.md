# Deployment Kit — Test & Verification Report

## 1. Automated Source & Unit Test Matrix (`2026-12-28`)

All automated checks below run without internet access or committed model weights:

- `python3 scripts/verify_source.py`: **PASS** — compiles `2` notebooks (`112` code cells, `5` embedded Python scripts) and `21` deployment Python modules, and verifies exact harmonic CIDEr consistency across `results/scst-v6.3/*metrics.json` and `run_summary.json`.
- Deployment test suite (`cd deployment && python -m pytest -q`): **PASS** across `5` test modules:

| Test Module | Coverage Scope | Weight-Free | Status |
| --- | --- | --- | --- |
| `tests/test_deploy.py` | Synthetic CE + SCST `--trusted-resume` reconstruction, wrong-CE rejection, fixed-KV TorchScript trace parity (EN & VI positions `0..6`), ASGI upload/health contract, `validate` quality gate | Yes (uses `smoke_proxy`) | **PASS** |
| `tests/test_api_contract.py` | Versioned `/health` & `/caption` multipart contract (`en`, `vi`, `both`), `HEAD` probes, `10 MiB` & `24 MP` HTTP `413` limits, invalid-image/language HTTP `400`, subpath/HTML UI shell | Yes | **PASS** |
| `tests/test_lan_policy.py` | Loopback default, RFC1918 host/peer pairing, wildcard & `X-Forwarded-For` spoofing HTTP `403` rejection before inference, explicit CORS validation, `ROOT_PATH`, security headers, CLI flags | Yes | **PASS** |
| `tests/test_export_onnx_cli.py` | `--check-only` zero-ML preflight, missing/duplicate ZIP detection, non-overlapping output paths, `--trusted-resume` enforcement, tokenizer SHA-256 & sidecar config/selection validation | Yes | **PASS** |
| `tests/test_export_onnx_integration.py` | End-to-end 5-graph ONNX FP32 export, `onnx.checker`, ORT `extended` numerical verification, and exact EN/VI caption parity on synthetic proxy bundle | Yes (requires `onnx` + `onnxruntime`) | **PASS** |

## 2. Real SCST V6.3 Shard-48 Host Smoke Results (`macOS Apple Silicon`)

Executed locally using the author's final SCST V6.3 checkpoint (`model.pt`, shard `48/48`, validation harmonic CIDEr `1.521525213318554`; artifacts gitignored):

- **5-Graph ONNX FP32 (`1.052 GiB`, ORT `extended` optimization)**: Passed `onnx.checker`, sampled tensor tolerance (`rtol=atol=2e-3`), ASGI `/health` + `/caption` (`en`, `vi`, `both`), and exact bilingual caption parity on a real photograph (`1.088 s` PyTorch CPU vs. `1.125 s` ONNX CPU, 2 threads). Matched `0.0` input and `0.0` vision max error through `Android_IMAGE_CAPTION` Kotlin/ORT desktop JNI (`11/11` behavioral JUnit tests PASS).
- **5-Graph Core ML FP32 (`1.668 GiB`, `MLProgram` iOS 16+)**: Passed `export_ios_bundle.py`, `diagnose_coreml.py`, and `iOS_IMAGE_CAPTION` Swift host tests (`9/9` PASS, `0.0` raster error, `0.0002951622` max vision abs error, exact EN/VI captions).
- **Reduced-Precision Core ML Candidates**: Full FP16 (`1.047` max vision error), weight-only INT8 (`0.994`), and `linear_conv` mixed FP16 (`0.857`) failed the `0.02` vision-tensor gate and remain unapproved.

## 3. Remaining Acceptance Gates (Not Certified Here)

- Full `4,392`-image COCO validation and `3,600`-image XM3600 parity benchmarks across ONNX and Core ML (`bicap validate` with full bilingual reference manifest).
- Physical ARM64 Android device execution (`OfflineDeviceParityTest`), memory/thermal profiling, camera, and TTS verification.
- Physical iPhone XS Max USB trust, Apple Development code signing, LAN end-to-end device test, and compact Core ML quantization passing the `0.02` vision gate within A12 process memory limits.
