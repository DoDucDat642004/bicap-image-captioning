"""Export candidate ONNX or Core ML graphs atomically. Converted artifacts still require parity validation."""

import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import torch

from .artifacts import verify_bundle
from .graphs import Encoder, FixedStep, Prefill
from .model import load_ce, sha256_file
from .onnx_settings import ONNX_OPTIMIZATION, session_options


def _as_tensor_tuple(outputs) -> tuple[torch.Tensor, ...]:
    if isinstance(outputs, torch.Tensor):
        return (outputs,)
    return tuple(outputs)


def _validate_export_args(dest_dir: Path, backend: str, precision: str, coreml_profile: str) -> None:
    if dest_dir.exists():
        raise FileExistsError(f"{dest_dir} exists; choose a new path")
    if backend not in ("onnx", "coreml"):
        raise ValueError(backend)
    if backend == "onnx" and precision != "fp32":
        raise ValueError("ONNX export is FP32 only in this edition")
    if precision not in ("fp32", "fp16"):
        raise ValueError(precision)
    if coreml_profile not in ("full", "linear_conv") or (
        coreml_profile != "full" and (backend != "coreml" or precision != "fp16")
    ):
        raise ValueError("Mixed precision is only supported for Core ML FP16 candidates")


def _export_onnx_graph(
    staging_root: Path,
    name: str,
    module: torch.nn.Module,
    args: tuple,
    input_names: list[str],
    output_names: list[str],
    expected: tuple[torch.Tensor, ...],
    threads: int,
    optimization: str,
) -> None:
    import onnx
    import onnxruntime

    onnx_path = staging_root / f"{name}.onnx"
    torch.onnx.export(
        module,
        args,
        str(onnx_path),
        input_names=input_names,
        output_names=output_names,
        opset_version=17,
        dynamo=False,
        do_constant_folding=True,
    )
    onnx.checker.check_model(str(onnx_path))

    opts = session_options(threads, optimization)
    session = onnxruntime.InferenceSession(
        str(onnx_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    feed = {in_name: tensor.numpy() for in_name, tensor in zip(input_names, args)}
    actual = session.run(output_names, feed)
    for out_name, exp_tensor, act_array in zip(output_names, expected, actual):
        np.testing.assert_allclose(
            exp_tensor.numpy(),
            act_array,
            rtol=2e-3,
            atol=2e-3,
            err_msg=f"{name}:{out_name}",
        )


def _export_coreml_graph(
    staging_root: Path,
    name: str,
    module: torch.nn.Module,
    args: tuple,
    input_names: list[str],
    output_names: list[str],
    expected: tuple[torch.Tensor, ...],
    precision: str,
    coreml_profile: str,
) -> None:
    import coremltools as ct

    traced = torch.jit.trace(module, args, strict=False, check_trace=False)
    for exp_tensor, traced_tensor in zip(expected, _as_tensor_tuple(traced(*args))):
        torch.testing.assert_close(exp_tensor, traced_tensor, rtol=2e-3, atol=2e-3)

    compute_precision = ct.precision.FLOAT32 if precision == "fp32" else ct.precision.FLOAT16
    if coreml_profile == "linear_conv":
        compute_precision = ct.transform.FP16ComputePrecision(
            op_selector=lambda op: op.op_type in ("linear", "conv")
        )

    ct_inputs = [
        ct.TensorType(
            name=in_name,
            shape=tuple(tensor.shape),
            dtype=np.int32 if tensor.dtype == torch.int32 else np.float32,
        )
        for in_name, tensor in zip(input_names, args)
    ]
    ct_outputs = [ct.TensorType(name=out_name, dtype=np.float32) for out_name in output_names]
    mlmodel = ct.convert(
        traced,
        convert_to="mlprogram",
        inputs=ct_inputs,
        outputs=ct_outputs,
        minimum_deployment_target=ct.target.iOS16,
        compute_precision=compute_precision,
    )
    mlmodel.save(str(staging_root / f"{name}.mlpackage"))


def _export_single_graph(
    staging_root: Path,
    spec: dict,
    name: str,
    module: torch.nn.Module,
    args: tuple,
    input_names: list[str],
    output_names: list[str],
    threads: int,
    coreml_profile: str,
) -> tuple[torch.Tensor, ...]:
    module.eval()
    print("Exporting", name, flush=True)
    expected = _as_tensor_tuple(module(*args))
    spec["graphs"][name] = {
        "inputs": {
            in_name: {"shape": list(tensor.shape), "dtype": str(tensor.numpy().dtype)}
            for in_name, tensor in zip(input_names, args)
        },
        "outputs": output_names,
        "output_shapes": {
            out_name: list(tensor.shape)
            for out_name, tensor in zip(output_names, expected)
        },
    }
    if spec["backend"] == "onnx":
        _export_onnx_graph(
            staging_root,
            name,
            module,
            args,
            input_names,
            output_names,
            expected,
            threads,
            spec["ort_graph_optimization"],
        )
    else:
        _export_coreml_graph(
            staging_root,
            name,
            module,
            args,
            input_names,
            output_names,
            expected,
            spec["precision"],
            coreml_profile,
        )
    return expected


def export(
    folder,
    dest,
    backend: str = "onnx",
    precision: str = "fp32",
    threads: int = 4,
    coreml_profile: str = "full",
):
    source_dir = Path(folder)
    dest_dir = Path(dest).resolve()
    _validate_export_args(dest_dir, backend, precision, coreml_profile)

    import importlib.util

    required = ("onnx", "onnxruntime") if backend == "onnx" else ("coremltools",)
    for pkg in required:
        if importlib.util.find_spec(pkg) is None:
            raise ModuleNotFoundError(f"Missing required export dependency: {pkg}")

    torch.set_num_threads(threads)
    verify_bundle(source_dir)

    # Disable fused native MHA fastpath during graph tracing; FP32 math is unchanged.
    previous_fastpath = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    dest_dir.parent.mkdir(parents=True, exist_ok=True)

    try:
        net, _, meta = load_ce(source_dir)
        net.float().eval().requires_grad_(False)
        for module in net.modules():
            if hasattr(module, "fused_attn"):
                module.fused_attn = False

        config = meta["config"]
        beam = config["beam"]
        num_layers = config["layers"]
        num_heads = config["heads"]
        max_len = config["max_len"]
        head_dim = config["d_model"] // num_heads

        selection_path = source_dir / "selection.json"
        selection = json.loads(selection_path.read_text(encoding="utf-8")) if selection_path.exists() else {}
        spec = {
            "backend": backend,
            "precision": precision,
            "config": config,
            "source_sha256": sha256_file(source_dir / "model.pt"),
            "tokenizer_hash": meta["tokenizer_hash"],
            "selection": selection,
            "graphs": {},
            "allowed": {lang: net.languages[lang].allowed_vocab.tolist() for lang in ("en", "vi")},
            "status": "candidate_requires_validation",
            "cache_layout": "layers,beam,heads,time,head_dim",
            "cross_cache_batch": 1,
        }
        if backend == "onnx":
            spec["ort_graph_optimization"] = ONNX_OPTIMIZATION
        else:
            spec["coreml_compute_profile"] = coreml_profile

        with tempfile.TemporaryDirectory(dir=dest_dir.parent) as temp_dir, torch.no_grad():
            staging_root = Path(temp_dir) / "graphs"
            staging_root.mkdir()

            image_size = config["image_size"]
            sample_image = torch.linspace(-1, 1, 3 * image_size**2).reshape(1, 3, image_size, image_size)
            (memory,) = _export_single_graph(
                staging_root, spec, "vision", Encoder(net), (sample_image,), ["images"], ["memory"], threads, coreml_profile
            )

            for lang in ("en", "vi"):
                decoder = net.languages[lang]
                cross_k, cross_v = _export_single_graph(
                    staging_root,
                    spec,
                    f"{lang}_prefill",
                    Prefill(decoder),
                    (memory,),
                    ["memory"],
                    ["cross_k", "cross_v"],
                    threads,
                    coreml_profile,
                )
                empty_cache = torch.zeros(num_layers, beam, num_heads, max_len, head_dim)
                sample_token = torch.full((beam,), 2, dtype=torch.int32)
                sample_pos = torch.zeros(1, dtype=torch.int32)
                _export_single_graph(
                    staging_root,
                    spec,
                    f"{lang}_step",
                    FixedStep(decoder),
                    (sample_token, sample_pos, empty_cache, empty_cache.clone(), cross_k, cross_v),
                    ["token", "position", "self_k", "self_v", "cross_k", "cross_v"],
                    ["logits", "next_k", "next_v"],
                    threads,
                    coreml_profile,
                )

            shutil.copyfile(source_dir / "tokenizer.model", staging_root / "tokenizer.model")
            shutil.copyfile(source_dir / "tokenizer.vocab", staging_root / "tokenizer.vocab")
            (staging_root / "graph_config.json").write_text(
                json.dumps(spec, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

            hashes = {
                str(file_path.relative_to(staging_root)): sha256_file(file_path)
                for file_path in sorted(staging_root.rglob("*"))
                if file_path.is_file()
            }
            (staging_root / "sha256.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")
            staging_root.rename(dest_dir)
        return spec
    finally:
        torch.backends.mha.set_fastpath_enabled(previous_fastpath)
