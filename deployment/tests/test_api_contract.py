"""ASGI contract tests without weights or accelerator dependencies."""

from io import BytesIO
import unittest

from fastapi.testclient import TestClient
from PIL import Image

from bicap.network import parse_cors_origins
from bicap.server import create_app


class FakeEngine:
    def caption(self, image, langs):
        return dict.fromkeys(langs, "synthetic caption"), 0.01


class CaptionContractTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(create_app(FakeEngine()))
        data = BytesIO()
        Image.new("RGB", (8, 8)).save(data, format="JPEG")
        self.image = data.getvalue()

    def request(self, language: str = "en", image: bytes | None = None):
        payload = self.image if image is None else image
        return self.client.post(
            "/caption",
            data={"language": language},
            files={"image": ("photo.jpg", payload, "image/jpeg")},
        )

    def test_web_resource_and_relative_endpoints(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("fetch('./health'", response.text)
        self.assertIn("fetch('./caption'", response.text)
        self.assertEqual(response.headers.get("x-content-type-options"), "nosniff")
        self.assertEqual(response.headers.get("cache-control"), "no-store")
        self.assertEqual(self.client.head("/").status_code, 200)

    def test_health_get_and_head(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["api_version"], "1")
        self.assertEqual(response.headers.get("cache-control"), "no-store")
        self.assertEqual(self.client.head("/health").status_code, 200)

    def test_single_language(self):
        for language in ("en", "vi"):
            response = self.request(language)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(set(response.json()["captions"]), {language})
            self.assertEqual(response.json()["api_version"], "1")

    def test_both(self):
        self.assertEqual(set(self.request("both").json()["captions"]), {"en", "vi"})

    def test_invalid_language(self):
        self.assertEqual(self.request("fr").status_code, 400)

    def test_invalid_image(self):
        self.assertEqual(self.request(image=b"not an image").status_code, 400)

    def test_oversized_image(self):
        self.assertEqual(self.request(image=b"x" * (10 * 1024 * 1024 + 1)).status_code, 413)

    def test_invalid_engine_output(self):
        class BrokenEngine:
            def caption(self, image, langs):
                return {}, 0.0

        self.client = TestClient(create_app(BrokenEngine()))
        self.assertEqual(self.request().status_code, 502)

    def test_legacy_contract_rejected(self):
        response = self.client.post(
            "/caption",
            files={"file": ("x.jpg", self.image)},
            data={"lang": "en"},
        )
        self.assertEqual(response.status_code, 422)

    def test_cors_origins_and_root_path(self):
        with self.assertRaises(ValueError):
            parse_cors_origins("*")
        with self.assertRaises(ValueError):
            create_app(FakeEngine(), root_path="bicap")
        app = create_app(
            FakeEngine(),
            cors_origins="https://demo.example.com, http://localhost:3000",
            root_path="/bicap",
        )
        client = TestClient(app)
        preflight = client.options(
            "/caption",
            headers={
                "Origin": "https://demo.example.com",
                "Access-Control-Request-Method": "POST",
            },
        )
        self.assertEqual(preflight.status_code, 200)
        self.assertEqual(
            preflight.headers.get("access-control-allow-origin"),
            "https://demo.example.com",
        )
        blocked = client.options(
            "/caption",
            headers={
                "Origin": "https://evil.example.com",
                "Access-Control-Request-Method": "POST",
            },
        )
        self.assertIsNone(blocked.headers.get("access-control-allow-origin"))
