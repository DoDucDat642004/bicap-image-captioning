"""Versioned local/LAN/web caption API shared by the browser, iOS, and Android clients."""

from collections.abc import Iterable
from importlib.resources import files
from io import BytesIO
import threading

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from .network import parse_cors_origins, private_ipv4

API_VERSION = "1"
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 24_000_000


def _decode_and_caption(raw: bytes, langs: tuple[str, ...], engine, lock: threading.Lock) -> dict:
    try:
        image = Image.open(BytesIO(raw))
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as exc:
        raise HTTPException(400, "Invalid or unsupported image") from exc

    with image:
        if image.width * image.height > MAX_PIXELS:
            raise HTTPException(413, "Image exceeds 24 megapixels")
        try:
            image.load()
        except (Image.DecompressionBombError, OSError) as exc:
            raise HTTPException(400, "Invalid or unsupported image") from exc
        with lock:
            result, elapsed = engine.caption(image, langs)

    if set(result) != set(langs) or any(
        not isinstance(value, str) or not value.strip() for value in result.values()
    ):
        raise HTTPException(502, "Caption engine returned an invalid result")

    return {
        "api_version": API_VERSION,
        "captions": result,
        "seconds": round(elapsed, 4),
    }


def _attach_middlewares(app: FastAPI, origins: tuple[str, ...], client_ip: str | None) -> None:
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(origins),
            allow_methods=["GET", "HEAD", "POST", "OPTIONS"],
            allow_headers=["Content-Type", "Accept"],
            max_age=600,
        )

    @app.middleware("http")
    async def set_security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Cache-Control", "no-store")
        return response

    if client_ip is None:
        return

    allowed_peer = private_ipv4(client_ip)

    @app.middleware("http")
    async def restrict_lan_peer(request: Request, call_next):
        # CLI disables proxy headers. Authorize the socket peer, not X-Forwarded-For.
        if request.client is None or request.client.host != allowed_peer:
            return JSONResponse(
                {"detail": "Client IP not allowed"},
                status_code=403,
                headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
            )
        return await call_next(request)


def create_app(
    engine,
    *,
    client_ip: str | None = None,
    cors_origins: str | Iterable[str] | None = None,
    root_path: str = "",
):
    origins = parse_cors_origins(cors_origins)
    if root_path and (not root_path.startswith("/") or root_path.endswith("/")):
        raise ValueError("root_path must be empty or start with '/' without a trailing '/'")

    app = FastAPI(
        title="SwinV2-BiCap Caption API",
        version=API_VERSION,
        docs_url=None,
        redoc_url=None,
        root_path=root_path,
    )
    lock = threading.Lock()
    _attach_middlewares(app, origins, client_ip)

    @app.api_route("/", methods=["GET", "HEAD"], response_class=HTMLResponse)
    def home():
        return files("bicap").joinpath("index.html").read_text(encoding="utf-8")

    @app.api_route("/health", methods=["GET", "HEAD"])
    def health():
        return {
            "status": "ready",
            "api_version": API_VERSION,
            "model_family": "swinv2-bicap",
            "backend": getattr(engine, "backend", "pytorch"),
            "device": getattr(engine, "device", "cpu/accelerator"),
            "selection": getattr(engine, "spec", {}).get(
                "selection", getattr(engine, "selection", {})
            ),
        }

    @app.post("/caption")
    async def caption(image: UploadFile = File(...), language: str = Form("both")):
        try:
            if language not in ("both", "en", "vi"):
                raise HTTPException(400, "language must be both, en or vi")
            raw = await image.read(MAX_BYTES + 1)
        finally:
            await image.close()
        if len(raw) > MAX_BYTES:
            raise HTTPException(413, "Image exceeds 10 MiB")
        langs = ("en", "vi") if language == "both" else (language,)
        return await run_in_threadpool(_decode_and_caption, raw, langs, engine, lock)

    return app
