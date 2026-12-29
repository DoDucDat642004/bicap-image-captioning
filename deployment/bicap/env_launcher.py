"""Environment-configured 12-factor ASGI launcher for SwinV2-BiCap V6.3."""

from collections.abc import Mapping
from dataclasses import dataclass
import os
from pathlib import Path

from .network import normalize_root_path, parse_cors_origins, serve_policy

_VALID_BACKENDS = {"torch", "onnx"}
_VALID_DEVICES = {"cpu", "auto", "mps", "cuda"}


def _resolve_bundle_path(raw_bundle: str) -> Path:
    if not raw_bundle:
        raise ValueError("CAPTION_BUNDLE must point to a prepared V6.3 model directory")
    bundle = Path(raw_bundle).expanduser().resolve()
    if not bundle.is_dir() or not (bundle / "sha256.json").is_file():
        raise ValueError("CAPTION_BUNDLE must be a prepared, hashed model directory")
    return bundle


def _parse_runtime_fields(env: Mapping[str, str]) -> tuple[str, str, int, int]:
    backend = env.get("CAPTION_BACKEND", "torch").strip() or "torch"
    device = env.get("CAPTION_DEVICE", "cpu").strip() or "cpu"
    threads = int(env.get("CAPTION_THREADS", "4"))
    port = int(env.get("PORT", "8000"))

    if backend not in _VALID_BACKENDS:
        raise ValueError("CAPTION_BACKEND must be torch or onnx")
    if device not in _VALID_DEVICES:
        raise ValueError("Unsupported CAPTION_DEVICE")
    if backend == "onnx" and device != "cpu":
        raise ValueError("The ONNX reference engine uses CPU")
    if threads < 1 or not 1 <= port <= 65535:
        raise ValueError("Invalid thread count or port")
    return backend, device, threads, port


@dataclass(frozen=True)
class Settings:
    bundle: Path
    backend: str = "torch"
    device: str = "cpu"
    threads: int = 4
    host: str = "127.0.0.1"
    port: int = 8000
    client_ip: str | None = None
    cors_origins: tuple[str, ...] = ()
    root_path: str = ""

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> "Settings":
        env = os.environ if environ is None else environ
        bundle = _resolve_bundle_path(env.get("CAPTION_BUNDLE", "").strip())
        backend, device, threads, port = _parse_runtime_fields(env)
        raw_host = env.get("HOST", "127.0.0.1").strip() or "127.0.0.1"
        raw_client_ip = env.get("ALLOWED_CLIENT_IP", "").strip() or None
        host, client_ip = serve_policy(raw_host, raw_client_ip)
        root_path = normalize_root_path(env.get("ROOT_PATH", ""))
        cors_origins = parse_cors_origins(env.get("CORS_ALLOW_ORIGINS", ""))
        return cls(
            bundle=bundle,
            backend=backend,
            device=device,
            threads=threads,
            host=host,
            port=port,
            client_ip=client_ip,
            cors_origins=cors_origins,
            root_path=root_path,
        )


def create_app(settings: Settings | None = None):
    resolved = settings or Settings.from_env()
    from .runtime import GraphEngine, TorchEngine
    from .server import create_app as create_caption_app

    if resolved.backend == "torch":
        runtime_engine = TorchEngine(resolved.bundle, resolved.device, resolved.threads)
    else:
        runtime_engine = GraphEngine(resolved.bundle, "onnx", resolved.threads)
    return create_caption_app(
        runtime_engine,
        client_ip=resolved.client_ip,
        cors_origins=resolved.cors_origins,
        root_path=resolved.root_path,
    )


def main() -> None:
    import uvicorn

    settings = Settings.from_env()
    if settings.client_ip is not None:
        print(
            "LAN/Web mode: place behind an HTTPS reverse proxy or use ALLOWED_CLIENT_IP on trusted private Wi-Fi.",
            flush=True,
        )
    uvicorn.run(
        create_app(settings),
        host=settings.host,
        port=settings.port,
        workers=1,
        proxy_headers=False,
        access_log=False,
    )


if __name__ == "__main__":
    main()
