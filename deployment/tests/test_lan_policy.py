"""LAN peer policy, CORS/subpath security headers, and CLI flag contract tests."""

from io import BytesIO
import unittest

from fastapi.testclient import TestClient
from PIL import Image

from bicap.__main__ import _build_parser
from bicap.network import parse_cors_origins, serve_policy
from bicap.server import create_app


class RecordingEngine:
    def __init__(self):
        self.calls = 0

    def caption(self, image, langs):
        self.calls += 1
        return dict.fromkeys(langs, "caption"), 0.01


class LANPolicyTests(unittest.TestCase):
    def test_loopback_default(self):
        self.assertEqual(serve_policy("127.0.0.1", None), ("127.0.0.1", None))

    def test_private_pair(self):
        self.assertEqual(
            serve_policy("192.168.1.2", "192.168.1.3"),
            ("192.168.1.2", "192.168.1.3"),
        )

    def test_reject_unsafe_bind(self):
        unsafe_cases = (
            ("0.0.0.0", "192.168.1.3"),
            ("8.8.8.8", "192.168.1.3"),
            ("192.168.1.2", None),
            ("192.168.1.2", "8.8.8.8"),
            ("localhost", "192.168.1.3"),
            ("169.254.1.2", "192.168.1.3"),
        )
        for host, peer in unsafe_cases:
            with self.subTest(host=host, peer=peer), self.assertRaises(ValueError):
                serve_policy(host, peer)

    def test_direct_peer_not_forwarded_header(self):
        engine = RecordingEngine()
        app = create_app(engine, client_ip="192.168.1.3")
        with TestClient(app, client=("192.168.1.4", 12345)) as unauthorized:
            denied = unauthorized.get("/health", headers={"X-Forwarded-For": "192.168.1.3"})
            self.assertEqual(denied.status_code, 403)
            self.assertEqual(unauthorized.post("/caption", content=b"not multipart").status_code, 403)
            self.assertEqual(engine.calls, 0)

        photo = BytesIO()
        Image.new("RGB", (8, 8)).save(photo, format="JPEG")
        with TestClient(app, client=("192.168.1.3", 12345)) as authorized:
            self.assertEqual(authorized.get("/health").status_code, 200)
            result = authorized.post(
                "/caption",
                data={"language": "vi"},
                files={"image": ("photo.jpg", photo.getvalue(), "image/jpeg")},
            )
            self.assertEqual(result.status_code, 200)
            self.assertEqual(result.json()["captions"], {"vi": "caption"})
            self.assertEqual(engine.calls, 1)

    def test_cors_origins_and_root_path_headers(self):
        origin_a = "http://localhost:3000"
        origin_b = "http://127.0.0.1:8000"
        self.assertEqual(
            parse_cors_origins(f"{origin_a}/, {origin_b}"),
            (origin_a, origin_b),
        )
        for bad in ("*", "not-a-url", f"{origin_a}/subpath", f"{origin_a}?q=1"):
            with self.subTest(origin=bad), self.assertRaises(ValueError):
                parse_cors_origins(bad)

        app = create_app(
            RecordingEngine(),
            cors_origins=(origin_a,),
            root_path="/bicap",
        )
        with TestClient(app) as client:
            head_resp = client.head("/health", headers={"Origin": origin_a})
            self.assertEqual(head_resp.status_code, 200)
            self.assertEqual(head_resp.headers.get("access-control-allow-origin"), origin_a)
            self.assertEqual(head_resp.headers.get("x-content-type-options"), "nosniff")
            self.assertEqual(head_resp.headers.get("x-frame-options"), "DENY")
            self.assertEqual(head_resp.headers.get("cache-control"), "no-store")

    def test_cli_serve_and_export_flags(self):
        parser = _build_parser()
        serve_args = parser.parse_args([
            "serve",
            "--model",
            "models/scst_best",
            "--cors-origins",
            "http://localhost:3000",
            "--root-path",
            "/bicap",
        ])
        self.assertEqual(serve_args.cors_origins, "http://localhost:3000")
        self.assertEqual(serve_args.root_path, "/bicap")

        export_args = parser.parse_args([
            "export",
            "--model",
            "models/scst_best",
            "--out",
            "models/coreml_mixed",
            "--backend",
            "coreml",
            "--precision",
            "fp16",
            "--coreml-profile",
            "linear_conv",
        ])
        self.assertEqual(export_args.coreml_profile, "linear_conv")

    def test_deployment_modules_have_zero_closure_deleted_free_variables(self):
        import ast
        import shutil
        import subprocess
        from pathlib import Path

        deploy_dir = Path(__file__).resolve().parents[1]
        ruff_bin = shutil.which("ruff") or (
            "/opt/anaconda3/bin/ruff" if Path("/opt/anaconda3/bin/ruff").is_file() else None
        )
        if ruff_bin is not None:
            proc = subprocess.run(
                [ruff_bin, "check", "--select", "E9,F63,F7,F82,F401", "."],
                cwd=deploy_dir,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"Ruff undefined-name/import failure:\n{proc.stdout}")
        else:
            src = (deploy_dir / "diagnose_coreml.py").read_text(encoding="utf-8")
            tree = ast.parse(src)
            deleted = {
                t.id
                for node in ast.walk(tree)
                if isinstance(node, ast.Delete)
                for t in node.targets
                if isinstance(t, ast.Name)
            }
            self.assertNotIn("decoder", deleted)
            self.assertNotIn("cross", deleted)


if __name__ == "__main__":
    unittest.main()
