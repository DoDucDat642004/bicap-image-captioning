"""Real ONNX conversion of the small synthetic model fixture, not the trained checkpoint."""

import json

import pytest

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
pytest.importorskip("torch")
pytest.importorskip("sentencepiece")

from PIL import Image
from export_onnx import main
from test_deploy import fixture as fixture  # Reuse the synthetic bilingual model fixture.


def test_pt_export_and_caption_parity(fixture):
    root, ce, resume, _, _ = fixture
    image = root / "smoke.png"
    Image.new("RGB", (32, 48), "red").save(image)
    target = root / "onnx_fp32"
    report = root / "parity.json"

    exit_code = main([
        "--checkpoint",
        str(ce / "model.pt"),
        "--resume",
        str(resume / "last.pt"),
        "--trusted-resume",
        "--out",
        str(target),
        "--test-image",
        str(image),
        "--report",
        str(report),
        "--threads",
        "1",
    ])
    assert exit_code == 0
    assert {path.stem for path in target.glob("*.onnx")} == {
        "vision",
        "en_prefill",
        "en_step",
        "vi_prefill",
        "vi_step",
    }
    assert json.loads(report.read_text(encoding="utf-8"))["passed_on_supplied_images"] is True

    config = json.loads((target / "graph_config.json").read_text(encoding="utf-8"))
    assert config["selection"]["scst_shard"] == 24
    assert config["ort_graph_optimization"] == "extended"
