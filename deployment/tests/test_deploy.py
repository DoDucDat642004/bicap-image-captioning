from io import BytesIO
import json
import zipfile

import numpy as np
from PIL import Image
import pytest
import sentencepiece as spm
import torch

from bicap.artifacts import prepare, verify_bundle
from bicap.graphs import FixedStep, Prefill
from bicap.model import BilingualCaptioner, Vision, generate_language_memory, sha256_file
from bicap.runtime import TorchEngine, beam_decode, preprocess

torch.set_num_threads(1)


@pytest.fixture(scope="module")
def fixture(tmp_path_factory):
    root = tmp_path_factory.mktemp("fixture")
    ce = root / "ce"
    ce.mkdir()
    corpus = root / "text.txt"
    corpus.write_text(
        "a dog runs\na cat sits\nmột con chó chạy\nmột con mèo ngồi\n" * 20,
        encoding="utf-8",
    )

    spm.SentencePieceTrainer.train(
        input=str(corpus),
        model_prefix=str(ce / "tokenizer"),
        vocab_size=40,
        hard_vocab_limit=False,
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        user_defined_symbols=["<en>", "<vi>"],
        minloglevel=2,
    )
    sp = spm.SentencePieceProcessor(model_file=str(ce / "tokenizer.model"))
    config = {
        "vocab_size": sp.get_piece_size(),
        "d_model": 16,
        "heads": 4,
        "layers": 2,
        "max_len": 10,
        "dropout": 0.1,
        "backbone": "smoke_proxy",
        "image_size": 32,
        "text_dim": 8,
        "beam": 3,
        "length_penalty": 0.7,
    }

    torch.manual_seed(42)
    vision = Vision("smoke_proxy", 32, False, "dense", ckpt=False)
    net = BilingualCaptioner(config["vocab_size"], 0, 16, 4, 2, 10, 0.1, vision, 32, 8, False).eval()
    with torch.no_grad():
        net.languages["en"].allowed_vocab[6] = False
        net.languages["vi"].allowed_vocab[7] = False

    meta = {
        "config": config,
        "epoch": 84,
        "score": 1.391047937140114,
        "tokenizer_hash": sha256_file(ce / "tokenizer.model"),
        "manifest_hash": "synthetic",
    }
    torch.save({"model": net.state_dict(), **meta}, ce / "model.pt")
    (ce / "model_config.json").write_text(json.dumps(config), encoding="utf-8")

    identity = {
        "model_sha256": sha256_file(ce / "model.pt"),
        "manifest_hash": "synthetic",
        "tokenizer_hash": meta["tokenizer_hash"],
        "epoch": 84,
        "score": meta["score"],
    }
    with torch.no_grad():
        net.languages["en"].embedding.weight.add_(0.03)

    resume = root / "resume"
    resume.mkdir()
    (resume / "ce_identity.json").write_text(json.dumps(identity), encoding="utf-8")
    resume_payload = {
        "signature": {"algorithm": "scst-v1", "ce": identity},
        "best_shard": 24,
        "shard": 24,
        "best": 1.504942764785716,
        "best_weights": net.languages.state_dict(),
    }
    torch.save(resume_payload, resume / "last.pt")

    for folder in (ce, resume):
        with zipfile.ZipFile(root / f"{folder.name}.zip", "w") as archive:
            for item in folder.iterdir():
                archive.write(item, f"nested/{item.name}")
    return root, ce, resume, net, sp


def test_prepare_resume(fixture):
    root, ce, resume, net, _ = fixture
    out = root / "model"
    with pytest.raises(ValueError, match="pickle"):
        prepare(ce, out, resume)

    result = prepare(root / "ce.zip", out, root / "resume.zip", True)
    assert result["scst_shard"] == 24 and result["score"] == 1.504942764785716

    verify_bundle(out)
    engine = TorchEngine(out, threads=1)
    for key, val in engine.net.state_dict().items():
        torch.testing.assert_close(val, net.state_dict()[key], rtol=0, atol=0)

    captions, seconds = engine.caption(Image.new("RGB", (32, 48), "red"))
    assert set(captions) == {"en", "vi"} and seconds >= 0
    with pytest.raises(FileExistsError):
        prepare(ce, out)


def test_mismatch(fixture):
    root, ce, resume, _, _ = fixture
    bad = root / "bad"
    bad.mkdir()
    (bad / "ce_identity.json").write_text("{}", encoding="utf-8")
    (bad / "last.pt").write_bytes((resume / "last.pt").read_bytes())

    with pytest.raises(ValueError, match="does not match"):
        prepare(ce, root / "reject", bad, True)
    assert not (root / "reject").exists()


@pytest.mark.parametrize("lang", ["en", "vi"])
@torch.no_grad()
def test_fixed_cache_and_beam(fixture, lang):
    _, _, _, net, sp = fixture
    decoder = net.languages[lang]
    memory = net.encode(preprocess(Image.new("RGB", (32, 32), "blue"), 32))
    cross_k, cross_v = Prefill(decoder)(memory)
    fixed = FixedStep(decoder).eval()

    self_k = torch.zeros(2, 3, 4, 10, 4)
    self_v = self_k.clone()
    cache = decoder.init_cache(memory.repeat_interleave(3, 0))
    step_inputs = (
        torch.full((3,), 2, dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
        self_k,
        self_v,
        cross_k,
        cross_v,
    )
    trace = (
        torch.jit.trace(fixed, step_inputs, check_trace=False)
        if hasattr(torch.jit, "trace")
        else fixed
    )

    for pos in range(7):
        token = torch.tensor([2, 2, 2] if pos == 0 else [4, 5, 6], dtype=torch.int32)
        ref_logits, cache = decoder.decode_step(token.long(), pos, cache)
        traced_logits, self_k, self_v = trace(token, torch.tensor([pos], dtype=torch.int32), self_k, self_v, cross_k, cross_v)
        torch.testing.assert_close(ref_logits, traced_logits, atol=2e-6, rtol=2e-5)
        for idx, (dk, dv, _, _) in enumerate(cache):
            torch.testing.assert_close(dk, self_k[idx, :, :, : pos + 1, :], atol=2e-6, rtol=2e-5)
            torch.testing.assert_close(dv, self_v[idx, :, :, : pos + 1, :], atol=2e-6, rtol=2e-5)

    def step(token, pos, k, v):
        outputs = fixed(
            torch.from_numpy(token.astype(np.int32)),
            torch.tensor([pos], dtype=torch.int32),
            torch.from_numpy(k),
            torch.from_numpy(v),
            cross_k,
            cross_v,
        )
        return [item.numpy() for item in outputs]

    empty_cache = np.zeros((2, 3, 4, 10, 4), np.float32)
    expected = generate_language_memory(decoder, memory, [lang], 3, 10, 0.7, tokenizer=sp)[0]
    actual = beam_decode(step, empty_cache, empty_cache.copy(), decoder.allowed_vocab.numpy(), sp, lang, 3, 10, 0.7)
    assert expected == actual


def test_api():
    from fastapi.testclient import TestClient
    from bicap.server import create_app

    class Fake:
        def caption(self, im, langs):
            return dict.fromkeys(langs, "synthetic test"), 0.01

    client = TestClient(create_app(Fake()))
    assert client.get("/").status_code == 200 and client.get("/health").json()["status"] == "ready"
    buf = BytesIO()
    Image.new("RGB", (16, 16)).save(buf, format="PNG")
    response = client.post("/caption", files={"image": ("test.png", buf.getvalue(), "image/png")}, data={"language": "vi"})
    assert response.status_code == 200 and list(response.json()["captions"]) == ["vi"]
    assert client.post("/caption", files={"image": ("bad.png", b"not image", "image/png")}).status_code == 400


def test_quality_gate(tmp_path):
    from bicap.quality import validate

    Image.new("RGB", (16, 16)).save(tmp_path / "a.png")

    class EngineStub:
        def __init__(self, text):
            self.text = text

        def caption(self, im):
            return {"en": self.text, "vi": self.text}, 0.01

    assert validate(EngineStub("a"), EngineStub("a"), tmp_path, tmp_path / "ok.json")["passed_on_supplied_images"]
    assert not validate(EngineStub("a"), EngineStub("b"), tmp_path, tmp_path / "bad.json")["passed_on_supplied_images"]


def test_verify_bundle_fails_closed_when_manifest_missing(tmp_path):
    empty_dir = tmp_path / "unverified"
    empty_dir.mkdir()
    with pytest.raises((FileNotFoundError, ValueError)):
        verify_bundle(empty_dir)

    empty_manifest_dir = tmp_path / "empty_manifest"
    empty_manifest_dir.mkdir()
    (empty_manifest_dir / "sha256.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        verify_bundle(empty_manifest_dir)
