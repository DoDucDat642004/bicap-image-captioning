"""Unit tests for 12-factor environment launcher parity in bicap.env_launcher."""

import os
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

from bicap.__main__ import _build_parser
from bicap.env_launcher import Settings, create_app


class EnvLauncherTests(unittest.TestCase):
    def test_missing_bundle(self):
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(ValueError):
            Settings.from_env()

    def test_prepared_bundle_required(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, {"CAPTION_BUNDLE": tmp}, clear=True),
            self.assertRaises(ValueError),
        ):
            Settings.from_env()

    def test_torch_configuration_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "sha256.json").write_text("{}", encoding="utf-8")
            with patch.dict(os.environ, {"CAPTION_BUNDLE": tmp}, clear=True):
                settings = Settings.from_env()
                self.assertEqual(settings.backend, "torch")
                self.assertEqual(settings.device, "cpu")
                self.assertEqual(settings.threads, 4)
                self.assertEqual(settings.host, "127.0.0.1")
                self.assertEqual(settings.port, 8000)
                self.assertIsNone(settings.client_ip)
                self.assertEqual(settings.cors_origins, ())
                self.assertEqual(settings.root_path, "")

    def test_reject_non_cpu_onnx_and_invalid_runtime_bounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "sha256.json").write_text("{}", encoding="utf-8")
            bad_envs = (
                {"CAPTION_BUNDLE": tmp, "CAPTION_BACKEND": "onnx", "CAPTION_DEVICE": "mps"},
                {"CAPTION_BUNDLE": tmp, "CAPTION_BACKEND": "coreml"},
                {"CAPTION_BUNDLE": tmp, "CAPTION_DEVICE": "tpu"},
                {"CAPTION_BUNDLE": tmp, "CAPTION_THREADS": "0"},
                {"CAPTION_BUNDLE": tmp, "PORT": "70000"},
            )
            for env in bad_envs:
                with (
                    self.subTest(env=env),
                    patch.dict(os.environ, env, clear=True),
                    self.assertRaises(ValueError),
                ):
                    Settings.from_env()

    def test_web_cors_root_path_and_lan_peer(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "sha256.json").write_text("{}", encoding="utf-8")
            env = {
                "CAPTION_BUNDLE": tmp,
                "HOST": "192.168.1.33",
                "ALLOWED_CLIENT_IP": "192.168.1.45",
                "CORS_ALLOW_ORIGINS": "http://localhost:3000/, http://127.0.0.1:8000",
                "ROOT_PATH": "/bicap",
            }
            with patch.dict(os.environ, env, clear=True):
                settings = Settings.from_env()
                self.assertEqual(settings.host, "192.168.1.33")
                self.assertEqual(settings.client_ip, "192.168.1.45")
                self.assertEqual(
                    settings.cors_origins,
                    ("http://localhost:3000", "http://127.0.0.1:8000"),
                )
                self.assertEqual(settings.root_path, "/bicap")

    def test_reject_invalid_cors_root_path_and_lan_peer(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "sha256.json").write_text("{}", encoding="utf-8")
            invalid_cases = (
                {"CAPTION_BUNDLE": tmp, "CORS_ALLOW_ORIGINS": "*"},
                {"CAPTION_BUNDLE": tmp, "CORS_ALLOW_ORIGINS": "not-a-url"},
                {"CAPTION_BUNDLE": tmp, "ROOT_PATH": "bicap"},
                {"CAPTION_BUNDLE": tmp, "ROOT_PATH": "/bicap/"},
                {"CAPTION_BUNDLE": tmp, "HOST": "127.0.0.1", "ALLOWED_CLIENT_IP": "192.168.1.45"},
                {"CAPTION_BUNDLE": tmp, "HOST": "0.0.0.0"},
                {"CAPTION_BUNDLE": tmp, "HOST": "192.168.1.33"},
                {"CAPTION_BUNDLE": tmp, "HOST": "0.0.0.0", "ALLOWED_CLIENT_IP": "192.168.1.45"},
                {"CAPTION_BUNDLE": tmp, "HOST": "192.168.1.33", "ALLOWED_CLIENT_IP": "8.8.8.8"},
            )
            for env in invalid_cases:
                with (
                    self.subTest(env=env),
                    patch.dict(os.environ, env, clear=True),
                    self.assertRaises(ValueError),
                ):
                    Settings.from_env()

    def test_create_app_factory_wires_torch_and_onnx_engines(self):
        recorded: list[tuple] = []
        fake_runtime = types.ModuleType("bicap.runtime")
        fake_runtime.TorchEngine = lambda bundle, dev, thr: ("torch", bundle, dev, thr)
        fake_runtime.GraphEngine = lambda bundle, backend, thr: ("graph", bundle, backend, thr)

        fake_server = types.ModuleType("bicap.server")
        fake_server.create_app = lambda eng, **kw: recorded.append((eng, kw)) or {"engine": eng, **kw}

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict("sys.modules", {"bicap.runtime": fake_runtime, "bicap.server": fake_server}),
        ):
            bundle = Path(tmp).resolve()
            (bundle / "sha256.json").write_text("{}", encoding="utf-8")

            torch_app = create_app(
                Settings(
                    bundle=bundle,
                    backend="torch",
                    device="mps",
                    threads=2,
                    client_ip="192.168.1.45",
                    cors_origins=("http://localhost:3000",),
                    root_path="/bicap",
                )
            )
            self.assertEqual(torch_app["engine"], ("torch", bundle, "mps", 2))
            self.assertEqual(torch_app["client_ip"], "192.168.1.45")
            self.assertEqual(torch_app["cors_origins"], ("http://localhost:3000",))
            self.assertEqual(torch_app["root_path"], "/bicap")

            onnx_app = create_app(Settings(bundle=bundle, backend="onnx", device="cpu", threads=4))
            self.assertEqual(onnx_app["engine"], ("graph", bundle, "onnx", 4))

    def test_cli_serve_supports_from_env_flag(self):
        parser = _build_parser()
        env_args = parser.parse_args(["serve", "--from-env"])
        self.assertTrue(env_args.from_env)
        self.assertIsNone(env_args.model)


if __name__ == "__main__":
    unittest.main()
