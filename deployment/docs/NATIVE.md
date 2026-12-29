# Native Integration Contract — Android (ONNX Runtime) & Apple (Core ML)

The web UI and REST API v1 (`GET /health`, `POST /caption`) serve mobile browsers and hybrid apps over HTTPS or peer-locked private LAN immediately once a prepared bundle is loaded on the host. Native on-device offline inference consumes the static 5-graph packages produced by `export_android_bundle.py` and `export_ios_bundle.py`.

## 1. Static 5-Graph Specification

`graph_config.json` in each exported bundle is authoritative for tensor names, shapes, dtypes, vocabulary masks, and optimization flags. With V6.3 defaults (`image_size=384`, `d_model=512`, `layers=4`, `heads=8`, `beam=3`, `max_len=48`, `vocab_size=8000`):

| Graph | Inputs | Outputs | Notes |
| --- | --- | --- | --- |
| `vision` | `images`: `float32 [1, 3, 384, 384]` | `memory`: `float32 [1, 344, 512]` | Run once per image; shared by EN & VI |
| `en_prefill`, `vi_prefill` | `memory`: `float32 [1, 344, 512]` | `cross_k`, `cross_v`: `float32 [4, 1, 8, 344, 64]` | Computes language-private visual adapter + static cross-attention KV (`batch=1`, broadcast across beams) |
| `en_step`, `vi_step` | `token`: `int32 [3]`, `position`: `int32 [1]`, `self_k`: `float32 [4, 3, 8, 48, 64]`, `self_v`: `float32 [4, 3, 8, 48, 64]`, `cross_k`, `cross_v` | `logits`: `float32 [3, 8000]`, `next_k`, `next_v`: `float32 [4, 3, 8, 48, 64]` | Writes self-KV at `position[0]` and masks future positions `> position[0]` |

Do not reorder `cross_k` / `cross_v` across beam steps (`cross_cache_batch = 1`); reorder `self_k` and `self_v` along beam axis `1` using selected parent beam indices.

## 2. Canonical Image Preprocessing & SentencePiece Contract

1. **EXIF Orientation**: Decode image and apply EXIF orientation transposition identical to `PIL.ImageOps.exif_transpose`.
2. **Pillow-Compatible Bicubic Antialias Resize**: Convert to RGB and resize directly to `384×384` using bicubic antialias resampling (`pillow_rgb_bicubic_antialias` — no center crop or letterbox). Compare native pixel tensors directly against `fixtures/fixture-XX-input.f32` (`1e-6` tolerance on lossless PNG fixtures).
3. **Normalization**: Scale RGB bytes by `1 / 255.0`, normalize per channel with ImageNet mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`, and pack as contiguous `NCHW float32`.
4. **Decode-Only SentencePiece**: Load the bundle's `tokenizer.model` / `tokenizer_contract.json` (`PAD=0`, `UNK=1`, `BOS=2`, `EOS=3`, `<en>=4`, `<vi>=5`, plus all `256` `<0xXX>` UTF-8 byte-fallback pieces) and verify every `decode_cases` entry at bundle verification time.

## 3. Host Beam-Search Contract (`bicap/runtime.py:beam_decode`)

For each requested language (`en` and/or `vi`):

1. Allocate zero-filled `self_k` and `self_v` tensors `[layers, beam, heads, max_len, head_dim]`.
2. Initialize `sequences` to `[BOS, lang_id]` repeated `beam` times, `scores = [0.0, -inf, -inf]`, `finished = [false, false, false]`, and `lengths = [0, 0, 0]`.
3. Prime `{lang}_step` at `position = 0` with `BOS` (`sequences[:, 0]`) to populate `self_k` / `self_v` slot `0` (discarding step-0 logits).
4. Loop `t = 0 .. max_len - 3` inclusive, calling `{lang}_step` with `sequences[:, -1]` at `position = t + 1`:
   - Mask disallowed tokens (`~allowed[lang]`) to `-inf` **before** `log_softmax`.
   - Compute `float32 log_softmax` over the vocabulary.
   - Set `[PAD, UNK, BOS, <en>, <vi>]` to `-inf` without renormalizing; at the final step `t == max_len - 3`, retain only the `EOS` score and set all other tokens to `-inf`.
   - For already-finished beams, mask all tokens to `-inf` except `EOS = 0.0`, and hold `lengths` constant.
   - Rank `beam × vocab_size` candidates by `raw_score / (((5 + max(1, next_length)) / 6) ^ length_penalty)`, select top `beam`, update `scores`, `lengths`, `finished`, and `sequences`, and stop early if all beams are finished; otherwise reorder `self_k` and `self_v` on axis `1` by `parent_beam`.
5. Select the highest length-normalized beam, strip the 2-token `[BOS, lang_id]` prefix, truncate at the first `EOS`, decode via SentencePiece, and strip leading/trailing whitespace.

## 4. Android Implementation (`Android_IMAGE_CAPTION`)

The companion repository [Android_IMAGE_CAPTION](https://github.com/DoDucDat642004/Android_IMAGE_CAPTION) implements this contract in native Kotlin (`com.example.android_image_caption.caption.offline`):

- Consumes bundles created by `export_android_bundle.py` from app-scoped external storage (`bicap-v63/`), never bundled inside the APK or Git.
- Configures ONNX Runtime CPU sessions with the bundle's `extended` optimization policy (`NativeOnnx.kt`), Pillow-matched `BicubicRgb.kt` resampler, `SentencePieceDecoder.kt`, `BeamDecoder.kt`, and a conservative RAM guard (`OfflineCaptionEngine.kt`).
- Verifies SHA-256 digests, tokenizer decode cases, input raster parity (`0.0` max error), vision memory parity (`0.0` max error on desktop ORT JNI), and exact EN/VI captions once per app process before enabling **Offline only** mode (`11/11` behavioral host JUnit tests pass; physical ARM64 Android device acceptance pending).
- Upstream mobile reference: https://onnxruntime.ai/docs/tutorials/mobile/

## 5. Apple Implementation (`iOS_IMAGE_CAPTION`)

The sibling repository `iOS_IMAGE_CAPTION` implements the matching SwiftUI app and reusable `BiCapCore` Swift package:

- Consumes bundles created by `export_ios_bundle.py` (`ios_contract.json` + `sha256.json`), importing verified files into private storage excluded from iCloud backup.
- Compiles and runs one Core ML `.mlpackage` stage at a time (`CoreMLRunner.swift`) alongside `Raster.swift`, `SentencePiece.swift`, `BeamSearch.swift`, and a process-memory guard (`os_proc_available_memory`).
- Passes `9/9` Swift host tests on Apple Silicon (including real FP32 Core ML vision max abs error `0.0002951622`, `0.0` raster error, and live FastAPI HTTP parity). Physical iPhone XS Max signing/USB acceptance and compact Core ML quantization passing the `0.02` vision gate remain open.

## 6. Acceptance Discipline

An exported graph bundle is a candidate until validated. Require exact caption parity and reference CIDEr/BLEU/ROUGE-L/METEOR checks on held-out validation data (`bicap validate`) plus per-device fixture, latency, memory, and thermal verification before production rollout. Never select quantization or mixed-precision profiles using the held-out XM3600 test set.
