"""CLI entry point for SwinV2-BiCap preparation, export, validation, and serving."""

import argparse
import json
from pathlib import Path


def options(parser: argparse.ArgumentParser, *, model_required: bool = True) -> None:
    parser.add_argument("--model", required=model_required)
    parser.add_argument("--backend", choices=["torch", "onnx", "coreml"], default="torch")
    parser.add_argument("--device", choices=["cpu", "auto", "mps", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int, default=4)


def engine(args: argparse.Namespace):
    from .runtime import GraphEngine, TorchEngine

    if args.backend == "torch":
        return TorchEngine(args.model, args.device, args.threads)
    return GraphEngine(args.model, args.backend, args.threads)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="BiCap deployment and conversion tools")
    subparsers = parser.add_subparsers(dest="cmd", required=True)

    prepare_cmd = subparsers.add_parser("prepare")
    prepare_cmd.add_argument("--model", required=True, help="Original CE or final SCST model ZIP/directory")
    prepare_cmd.add_argument("--resume", help="Optional SCST resume ZIP/directory")
    prepare_cmd.add_argument("--trusted-resume", action="store_true")
    prepare_cmd.add_argument("--out", required=True)

    caption_cmd = subparsers.add_parser("caption")
    options(caption_cmd)
    caption_cmd.add_argument("--image", required=True)
    caption_cmd.add_argument("--language", choices=["both", "en", "vi"], default="both")

    serve_cmd = subparsers.add_parser("serve")
    options(serve_cmd, model_required=False)
    serve_cmd.add_argument(
        "--from-env",
        action="store_true",
        help="Load CAPTION_BUNDLE, HOST, PORT, ALLOWED_CLIENT_IP, CORS_ALLOW_ORIGINS, and ROOT_PATH from environment",
    )
    serve_cmd.add_argument("--host", default="127.0.0.1")
    serve_cmd.add_argument("--port", type=int, default=8000)
    serve_cmd.add_argument("--client-ip", help="Exact phone Wi-Fi IPv4 for private LAN development")
    serve_cmd.add_argument(
        "--cors-origins",
        default="",
        help="Optional comma-separated explicit http(s):// origins for split-frontend hosting",
    )
    serve_cmd.add_argument(
        "--root-path",
        default="",
        help="Optional reverse-proxy subpath prefix without trailing slash (e.g. /bicap)",
    )

    export_cmd = subparsers.add_parser("export")
    export_cmd.add_argument("--model", required=True)
    export_cmd.add_argument("--out", required=True)
    export_cmd.add_argument("--backend", choices=["onnx", "coreml"], required=True)
    export_cmd.add_argument("--precision", choices=["fp32", "fp16"], default="fp32")
    export_cmd.add_argument(
        "--coreml-profile",
        choices=["full", "linear_conv"],
        default="full",
        help="Core ML FP16 compute profile (full or linear_conv mixed precision)",
    )
    export_cmd.add_argument("--threads", type=int, default=4)

    validate_cmd = subparsers.add_parser("validate")
    validate_cmd.add_argument("--model", required=True, help="Reference PyTorch bundle")
    validate_cmd.add_argument("--candidate", required=True)
    validate_cmd.add_argument("--backend", choices=["onnx", "coreml", "torch"], required=True)
    validate_cmd.add_argument("--candidate-device", choices=["cpu", "mps", "cuda", "auto"], default="cpu")
    validate_cmd.add_argument("--images", required=True)
    validate_cmd.add_argument("--manifest")
    validate_cmd.add_argument("--report", default="reports/parity.json")
    validate_cmd.add_argument("--threads", type=int, default=4)
    validate_cmd.add_argument("--allow-caption-changes", action="store_true")
    validate_cmd.add_argument("--max-cider-drop", type=float, default=0.0)

    return parser


def _run_validate(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    from .model import sha256_file
    from .quality import validate
    from .runtime import GraphEngine, TorchEngine

    if not 0.0 <= args.max_cider_drop <= 1.0:
        parser.error("--max-cider-drop must be in [0,1]")

    reference = TorchEngine(args.model, "cpu", args.threads)
    if args.backend == "torch":
        candidate = TorchEngine(args.candidate, args.candidate_device, args.threads)
    else:
        candidate = GraphEngine(args.candidate, args.backend, args.threads)
        if candidate.spec["source_sha256"] != sha256_file(Path(args.model) / "model.pt"):
            raise ValueError("Candidate exported from a different model")

    report = validate(
        reference,
        candidate,
        args.images,
        args.report,
        args.manifest,
        not args.allow_caption_changes,
        args.max_cider_drop,
    )
    summary = {key: val for key, val in report.items() if key != "rows"}
    print(json.dumps(summary, indent=2))
    raise SystemExit(0 if report["passed_on_supplied_images"] else 2)


def _run_serve(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.from_env:
        if args.model is not None:
            parser.error("--from-env cannot be combined with --model")
        from .env_launcher import main as run_env_launcher

        run_env_launcher()
        return

    if not args.model:
        parser.error("--model is required unless --from-env is specified")

    from .network import normalize_root_path, parse_cors_origins, serve_policy

    try:
        args.host, args.client_ip = serve_policy(args.host, args.client_ip)
        args.cors_origins = parse_cors_origins(args.cors_origins)
        args.root_path = normalize_root_path(args.root_path)
    except ValueError as exc:
        parser.error(str(exc))
    if not 1 <= args.port <= 65535:
        parser.error("--port must be in 1..65535")

    import uvicorn
    from .server import create_app

    runtime_engine = engine(args)
    if args.client_ip:
        print(
            "Private LAN development: IP-restricted, cleartext HTTP; use trusted Wi-Fi only.",
            flush=True,
        )
    uvicorn.run(
        create_app(
            runtime_engine,
            client_ip=args.client_ip,
            cors_origins=args.cors_origins,
            root_path=args.root_path,
        ),
        host=args.host,
        port=args.port,
        workers=1,
        proxy_headers=False,
        access_log=False,
    )


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    if getattr(args, "threads", 1) < 1:
        parser.error("--threads must be positive")

    if args.cmd == "prepare":
        from .artifacts import prepare

        result = prepare(args.model, args.out, args.resume, args.trusted_resume)
        print(json.dumps(result, indent=2))
        return

    if args.cmd == "export":
        from .exporter import export

        spec = export(
            args.model,
            args.out,
            args.backend,
            args.precision,
            args.threads,
            args.coreml_profile,
        )
        print("Export complete; run validate before deployment:", spec["status"])
        return

    if args.cmd == "validate":
        _run_validate(parser, args)
        return

    if args.cmd == "serve":
        _run_serve(parser, args)
        return

    if args.cmd == "caption":
        from PIL import Image

        runtime_engine = engine(args)
        langs = ("en", "vi") if args.language == "both" else (args.language,)
        with Image.open(args.image) as image:
            captions, elapsed = runtime_engine.caption(image, langs)
        print(json.dumps({"captions": captions, "seconds": elapsed}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
