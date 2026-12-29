"""Preflight and input staging tests: no torch, weights, or converters required."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import export_onnx as cli


class ExportOnnxTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.assets = self.root / "assets"
        self.assets.mkdir()
        self.checkpoint = self.root / "checkpoint.pt"
        self.checkpoint.write_bytes(b"fixture, not a real checkpoint")
        for name in ("tokenizer.model", "tokenizer.vocab"):
            (self.assets / name).write_bytes(name.encode("utf-8"))

        sample_values = ["smoke_proxy", 32, 40, 16, 4, 2, 10, 0.1, 8, 3, 0.7]
        self.config = dict(zip(cli.INFERENCE_KEYS, sample_values))
        self.selection = {"ce_shard": 84, "scst_shard": 48, "score": 1.5, "selection": "SCST"}
        tokenizer_bytes = (self.assets / "tokenizer.model").read_bytes()
        self.meta = {
            "config": self.config,
            "selection": self.selection,
            "tokenizer_hash": hashlib.sha256(tokenizer_bytes).hexdigest(),
        }

    def args(self, *extra):
        return cli.parser().parse_args([
            "--checkpoint",
            str(self.checkpoint),
            "--assets-dir",
            str(self.assets),
            "--out",
            str(self.root / "onnx"),
            *extra,
        ])

    def test_paths_only_no_output(self):
        args = self.args("--check-only")
        plan = cli.preflight(args)
        self.assertEqual(plan["status"], "paths_checked_only")
        self.assertFalse(args.out.exists())
        self.assertFalse(args.reference_out.exists())

    def test_cli_check_only_does_not_import_exporter(self):
        argv = [
            "--checkpoint",
            str(self.checkpoint),
            "--assets-dir",
            str(self.assets),
            "--out",
            str(self.root / "onnx"),
            "--check-only",
        ]
        with patch.object(cli, "export_and_test") as export_mock:
            self.assertEqual(cli.main(argv), 0)
            export_mock.assert_not_called()

    def test_missing_tokenizer_fails(self):
        (self.assets / "tokenizer.model").unlink()
        with self.assertRaisesRegex(ValueError, "Missing file"):
            cli.preflight(self.args())

    def test_requires_real_checkpoint_file(self):
        self.checkpoint.unlink()
        with self.assertRaisesRegex(ValueError, "Missing file"):
            cli.preflight(self.args())

    def test_no_overwrite(self):
        (self.root / "onnx").mkdir()
        with self.assertRaises(FileExistsError):
            cli.preflight(self.args())

    def test_nested_reference_rejected(self):
        with self.assertRaisesRegex(ValueError, "non-overlapping"):
            cli.preflight(self.args("--reference-out", str(self.root / "onnx" / "ref")))

    def test_resume_requires_trust(self):
        with self.assertRaisesRegex(ValueError, "trusted-resume"):
            cli.preflight(self.args("--resume", str(self.root / "last.pt")))

    def test_manifest_requires_images(self):
        with self.assertRaisesRegex(ValueError, "requires --images"):
            cli.preflight(self.args("--manifest", str(self.root / "manifest.json")))

    def test_empty_images_rejected(self):
        folder = self.root / "images"
        folder.mkdir()
        with self.assertRaisesRegex(ValueError, "No JPEG"):
            cli.preflight(self.args("--images", str(folder)))

    def test_zip_duplicate_rejected(self):
        archive = self.root / "model.zip"
        with zipfile.ZipFile(archive, "w") as zip_out:
            for name in cli.MODEL_FILES:
                zip_out.writestr(name, b"fixture")
            zip_out.writestr("nested/model.pt", b"duplicate")
        with self.assertRaisesRegex(ValueError, "got 2"):
            cli.check_container(archive, cli.MODEL_FILES)

    def test_staging_preserves_nested_config_and_selection(self):
        sidecar = {
            "config": self.config,
            "scst_selection": self.selection,
            "logical_parameters": 123,
        }
        (self.assets / "model_config.json").write_text(json.dumps(sidecar), encoding="utf-8")
        (self.assets / "selection.json").write_text(json.dumps(self.selection), encoding="utf-8")
        args = self.args()
        cli.preflight(args)
        scratch = self.root / "scratch"
        scratch.mkdir()
        with patch.object(cli, "load_deployment_metadata", return_value=self.meta):
            source, resume = cli.stage_inputs(args, scratch)
        self.assertIsNone(resume)
        self.assertEqual((source / "model.pt").read_bytes(), self.checkpoint.read_bytes())
        self.assertEqual(json.loads((source / "model_config.json").read_text(encoding="utf-8")), sidecar)

    def test_tokenizer_hash_mismatch_rejected(self):
        args = self.args()
        cli.preflight(args)
        (self.assets / "tokenizer.model").write_text("wrong tokenizer", encoding="utf-8")
        with (
            patch.object(cli, "load_deployment_metadata", return_value=self.meta),
            self.assertRaisesRegex(ValueError, "SHA-256"),
        ):
            cli.stage_inputs(args, self.root)

    def test_selection_mismatch_rejected(self):
        mismatched = {**self.selection, "scst_shard": 24}
        (self.assets / "selection.json").write_text(json.dumps(mismatched), encoding="utf-8")
        args = self.args()
        cli.preflight(args)
        with (
            patch.object(cli, "load_deployment_metadata", return_value=self.meta),
            self.assertRaisesRegex(ValueError, "Selection metadata"),
        ):
            cli.stage_inputs(args, self.root)

    def test_wrong_architecture_rejected(self):
        bad_cfg = {"config": {**self.config, "image_size": 384}}
        (self.assets / "model_config.json").write_text(json.dumps(bad_cfg), encoding="utf-8")
        args = self.args()
        cli.preflight(args)
        with (
            patch.object(cli, "load_deployment_metadata", return_value=self.meta),
            self.assertRaisesRegex(ValueError, "image_size"),
        ):
            cli.stage_inputs(args, self.root)


if __name__ == "__main__":
    unittest.main()
