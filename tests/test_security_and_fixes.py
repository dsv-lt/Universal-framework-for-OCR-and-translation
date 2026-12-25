"""Comprehensive security and bug-fix regression tests (S1-S7, B2, B4-B9, Stage 5)."""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import httpx
import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient
from PIL import Image

from im_translator.app import server as server_mod
from im_translator.core.model_manager import ModelManager
from im_translator.core.pack_loader import (
    create_pack_from_templates,
    load_pack,
    validate_pack,
)
from im_translator.core.pipeline import TranslationPipeline
from im_translator.core.schemas import (
    AugmentationConfig,
    DetectedRegion,
    DetectorType,
    GlossaryEntry,
    GlyphMetaEntry,
    GlyphsMetaConfig,
    PackManifest,
    RecognizerBackend,
    RendererType,
    ScriptConfig,
    WritingDirection,
)
from im_translator.core.settings import AppSettings
from im_translator.detection.base import TextDetector
from im_translator.recognition.base import TextRecognizer
from im_translator.recognition.onnx_ocr import OnnxOCRRecognizer
from im_translator.synth.augmentations import _apply_geometric_warp
from im_translator.synth.generator import generate_dataset
from im_translator.synth.renderer_sprites import SpriteGlyphRenderer
from im_translator.training.schemas import TrainOnnxOCRConfig
from im_translator.training.train_onnx_ocr import (
    prepare_onnx_ocr_training,
    run_onnx_ocr_training,
)
from im_translator.translation.client import OpenAICompatibleClient
from im_translator.translation.pivot import PivotTranslator
from im_translator.translation.rag import GlossaryRAG

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_PACK = REPO_ROOT / "packs" / "_example_demo"


def _make_demo_client(tmp_path: Path, **settings_kwargs) -> TestClient:
    packs_dir = tmp_path / "packs"
    packs_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(DEMO_PACK, packs_dir / "_example_demo")
    settings = AppSettings(
        packs_dir=str(packs_dir),
        models_dir=str(tmp_path / "models"),
        datasets_dir=str(tmp_path / "datasets"),
        **settings_kwargs,
    )
    return TestClient(server_mod.create_app(settings_override=settings))


def test_s1_validate_and_list_do_not_execute_postprocess_and_untrusted_skipped(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("IM_TRANSLATOR_CONFIG", str(tmp_path / "config.yaml"))
    client = _make_demo_client(tmp_path)
    evil_dir = tmp_path / "packs" / "evil_pack"
    shutil.copytree(DEMO_PACK, evil_dir)

    manifest_raw = yaml.safe_load((evil_dir / "manifest.yaml").read_text(encoding="utf-8"))
    manifest_raw["id"] = "evil_pack"
    (evil_dir / "manifest.yaml").write_text(yaml.safe_dump(manifest_raw), encoding="utf-8")
    (evil_dir / "postprocess.py").write_text(
        'raise RuntimeError("must not run on validate")\n\ndef transform(raw_text, context=None):\n    return {"text": raw_text}\n',
        encoding="utf-8",
    )

    report = validate_pack(evil_dir)
    assert report.valid is True

    packs_resp = client.get("/api/packs")
    assert packs_resp.status_code == 200
    assert any(p["id"] == "evil_pack" for p in packs_resp.json()["packs"])

    # Untrusted pack postprocess must be skipped with a warning when allow_unsafe_postprocess=False
    untrusted_dir = tmp_path / "packs" / "untrusted_pack"
    shutil.copytree(DEMO_PACK, untrusted_dir)
    m2 = yaml.safe_load((untrusted_dir / "manifest.yaml").read_text(encoding="utf-8"))
    m2["id"] = "untrusted_pack"
    (untrusted_dir / "manifest.yaml").write_text(yaml.safe_dump(m2), encoding="utf-8")
    (untrusted_dir / "postprocess.py").write_text(
        'def transform(raw_text, context=None):\n    return {"text": "SHOULD_NOT_RUN"}\n',
        encoding="utf-8",
    )
    pack = load_pack(untrusted_dir)

    class _DummyRec(TextRecognizer):
        backend_name = RecognizerBackend.ONNX_OCR
        is_available = True

        def recognize(self, crops, pack):
            from im_translator.core.schemas import RecognitionOutput

            return [RecognitionOutput(text="raw_abc", backend=self.backend_name) for _ in crops]

    mgr = ModelManager()
    s = AppSettings(packs_dir=str(tmp_path / "packs"), allow_unsafe_postprocess=False)
    mgr._recognizers[
        (RecognizerBackend.ONNX_OCR, str(s.models_path.resolve()), s.device, s.llm_base_url, s.llm_model)
    ] = _DummyRec()

    pipeline = TranslationPipeline(settings=s, model_manager=mgr)
    res = pipeline.run(
        image=np.zeros((64, 128, 3), dtype=np.uint8),
        pack=pack,
        regions_override=[DetectedRegion(id=0, polygon=[(4, 4), (100, 4), (100, 40), (4, 40)])],
        skip_translation=True,
    )
    assert res.postprocess_applied is False
    assert res.postprocessed_full_text == "raw_abc"
    assert any("trusted_pack_ids" in w for w in res.warnings)


def test_s2_path_traversal_blocked_everywhere(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("IM_TRANSLATOR_CONFIG", str(tmp_path / "config.yaml"))
    packs_dir = tmp_path / "packs"
    packs_dir.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("TOP_SECRET_HOST_TOKEN", encoding="utf-8")

    # create_pack_from_templates rejects traversal BEFORE mkdir
    with pytest.raises(ValueError):
        create_pack_from_templates(packs_dir=packs_dir, pack_id="../escape", name="Escape")
    assert not (tmp_path / "escape").exists()

    # manifest.yaml grammar_path traversal rejected in load_pack & flagged in validate_pack
    trav_dir = packs_dir / "trav_pack"
    trav_dir.mkdir()
    manifest = PackManifest(
        id="trav_pack",
        name="Traversal",
        script=ScriptConfig(renderer=RendererType.SPRITES),
    )
    manifest.translation.grammar_path = "../../secret.txt"
    (trav_dir / "manifest.yaml").write_text(yaml.safe_dump(manifest.model_dump(mode="json")), encoding="utf-8")
    with pytest.raises(ValueError):
        load_pack(trav_dir)
    rep = validate_pack(trav_dir)
    assert rep.valid is False
    assert any(i.level == "error" and "escapes" in i.message for i in rep.issues)

    # glyphs_meta.yaml traversal flagged as error
    (trav_dir / "glyphs").mkdir()
    manifest.translation.grammar_path = None
    (trav_dir / "manifest.yaml").write_text(yaml.safe_dump(manifest.model_dump(mode="json")), encoding="utf-8")
    (trav_dir / "glyphs_meta.yaml").write_text(
        yaml.safe_dump({"glyphs": {"a": {"files": ["../../secret.txt"]}}}),
        encoding="utf-8",
    )
    rep_sprite = validate_pack(trav_dir)
    assert rep_sprite.valid is False
    assert any("Unsafe sprite path" in i.message for i in rep_sprite.issues)

    # POST /api/packs/validate rejects pack_dir outside packs_dir
    client = _make_demo_client(tmp_path)
    resp = client.post("/api/packs/validate", json={"pack_dir": str(tmp_path)})
    assert resp.status_code == 400


def test_s3_api_key_masking_and_ssrf_protection(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("IM_TRANSLATOR_CONFIG", str(tmp_path / "config.yaml"))
    client = _make_demo_client(
        tmp_path,
        llm_base_url="http://127.0.0.1:8080/v1",
        llm_api_key="super-secret-token",
    )

    assert client.get("/api/settings").json()["llm_api_key"] == "********"
    assert client.get("/api/capabilities").json()["settings"]["llm_api_key"] == "********"

    # Same origin + masked placeholder keeps existing secret
    cur = client.get("/api/settings").json()
    put_same = client.put("/api/settings", json=cur)
    assert put_same.status_code == 200
    assert put_same.json()["settings"]["llm_api_key"] == "********"

    # Capture api_key used by test-llm when pointing to a DIFFERENT origin
    seen_keys: list[str] = []

    def fake_health(self):
        seen_keys.append(self.api_key)
        return {"ok": False, "url": self.base_url, "models": [], "error": "mocked"}

    monkeypatch.setattr(OpenAICompatibleClient, "health_check", fake_health)
    r_diff = client.post("/api/settings/test-llm", json={"base_url": "http://127.0.0.1:9999/v1"})
    assert r_diff.status_code == 200
    assert seen_keys[-1] != "super-secret-token"

    # Same origin preserves secret
    r_same = client.post("/api/settings/test-llm", json={"base_url": "http://127.0.0.1:8080/v1"})
    assert r_same.status_code == 200
    assert seen_keys[-1] == "super-secret-token"

    # Rejects file:// and metadata IP
    assert client.post("/api/settings/test-llm", json={"base_url": "file:///etc/passwd"}).status_code == 400
    assert client.post("/api/settings/test-llm", json={"base_url": "http://169.254.169.254/latest"}).status_code == 400

    # Changing llm_base_url origin with masked placeholder clears stored secret
    cur["llm_base_url"] = "http://127.0.0.1:9999/v1"
    put_diff = client.put("/api/settings", json=cur)
    assert put_diff.status_code == 200
    assert put_diff.json()["settings"]["llm_api_key"] == "not-needed"


def test_s5_s6_origin_csrf_and_dos_limits(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("IM_TRANSLATOR_CONFIG", str(tmp_path / "config.yaml"))
    client = _make_demo_client(tmp_path)

    # S5: Cross-origin POST rejected with 403
    csrf = client.post(
        "/api/packs/create",
        headers={"Origin": "http://evil.example"},
        json={"pack_id": "x_pack", "name": "X"},
    )
    assert csrf.status_code == 403

    # S6: >500 chars synth preview text rejected with 422
    long_res = client.post("/api/synth/preview", json={"pack_id": "_example_demo", "text": "a" * 501})
    assert long_res.status_code == 422

    # S6: Oversized upload rejected with 413
    monkeypatch.setattr(server_mod, "MAX_UPLOAD_BYTES", 128)
    big_res = client.post(
        "/api/detect",
        files={"file": ("big.png", b"0" * 256, "image/png")},
        data={"pack_id": "_example_demo"},
    )
    assert big_res.status_code == 413


def test_b2_model_manager_caches_and_clears(tmp_path: Path) -> None:
    mgr = ModelManager()
    settings = AppSettings(
        packs_dir=str(tmp_path / "packs"),
        models_dir=str(tmp_path / "models"),
        datasets_dir=str(tmp_path / "datasets"),
    )
    d1 = mgr.get_detector(DetectorType.CRAFT, settings.models_path, device="cpu")
    d2 = mgr.get_detector(DetectorType.CRAFT, settings.models_path, device="cpu")
    assert d1 is d2

    r1 = mgr.get_recognizer(RecognizerBackend.ONNX_OCR, settings)
    r2 = mgr.get_recognizer(RecognizerBackend.ONNX_OCR, settings)
    assert r1 is r2

    mgr.clear()
    d3 = mgr.get_detector(DetectorType.CRAFT, settings.models_path, device="cpu")
    assert d3 is not d1


def test_b4_geometric_warp_retains_ink_at_high_rotation() -> None:
    rgba = np.zeros((64, 600, 4), dtype=np.uint8)
    rgba[10:54, 5:595, :] = 255
    before = int((rgba[:, :, 3] > 0).sum())
    cfg = AugmentationConfig(rotation_deg=25.0, shear_deg=0.0, perspective_strength=0.0, padding=18)
    for seed in range(10):
        warped = _apply_geometric_warp(rgba, cfg, np.random.default_rng(seed))
        after = int((warped[:, :, 3] > 0).sum())
        assert after / before >= 0.98, f"seed={seed} retained only {after}/{before}"


def test_b5_pipeline_preserves_original_script_and_forwards_decoder_notes(tmp_path: Path) -> None:
    pack = load_pack(DEMO_PACK)
    seen_sys_prompts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_sys_prompts.append(body["messages"][0]["content"])
        return httpx.Response(200, json={"choices": [{"message": {"content": "hello world"}}]})

    class _MockRec(TextRecognizer):
        backend_name = RecognizerBackend.ONNX_OCR
        is_available = True

        def recognize(self, crops, pack):
            from im_translator.core.schemas import RecognitionOutput

            return [RecognitionOutput(text="uryyb", backend=self.backend_name) for _ in crops]

    settings = AppSettings(packs_dir=str(DEMO_PACK.parent), models_dir=str(tmp_path / "models"))
    mgr = ModelManager()
    mgr._recognizers[
        (RecognizerBackend.ONNX_OCR, str(settings.models_path.resolve()), settings.device, settings.llm_base_url, settings.llm_model)
    ] = _MockRec()

    client = OpenAICompatibleClient(base_url="http://mock.local/v1", transport=httpx.MockTransport(handler))
    pipeline = TranslationPipeline(settings=settings, llm_client=client, model_manager=mgr)
    res = pipeline.run(
        image=np.zeros((64, 128, 3), dtype=np.uint8),
        pack=pack,
        regions_override=[DetectedRegion(id=0, polygon=[(4, 4), (100, 4), (100, 40), (4, 40)])],
        target_lang="en",
    )
    assert res.postprocessed_full_text == "hello"
    assert res.original_script_full_text == "uryyb"
    assert res.regions[0].original_script == "uryyb"
    assert res.regions[0].postprocess_metadata == {"cipher": "rot13"}
    assert "## Decoder Notes" in seen_sys_prompts[0]
    assert "ROT13" in seen_sys_prompts[0]


def test_b6_and_conlang_lora_routing_in_pivot_translator(tmp_path: Path) -> None:
    pack_dir = tmp_path / "my_conlang"
    pack_dir.mkdir()
    manifest = PackManifest(id="my_conlang", name="MyConlang")
    manifest.translation.pivot_via_en = False
    manifest.translation.conlang_lora_path = "my-conlang-lora"
    (pack_dir / "manifest.yaml").write_text(yaml.safe_dump(manifest.model_dump(mode="json")), encoding="utf-8")
    (pack_dir / "grammar.md").write_text("English-inspired glosses are allowed here.", encoding="utf-8")
    (pack_dir / "glossary.json").write_text(
        json.dumps([{"term": "Rudeus", "en": "Rudeus", "is_proper_noun": True}]),
        encoding="utf-8",
    )
    pack = load_pack(pack_dir)

    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        return httpx.Response(200, json={"choices": [{"message": {"content": "translated"}}]})

    client = OpenAICompatibleClient(
        base_url="http://mock.local/v1",
        model="base-multilingual",
        transport=httpx.MockTransport(handler),
    )
    translator = PivotTranslator(client)

    # Direct translation (pivot_via_en=False) must NOT corrupt "English" inside grammar.md and uses conlang_lora_path
    out_direct = translator.translate("Rudeus", pack, target_lang="ru")
    assert out_direct.target_text == "translated"
    assert calls[0]["model"] == "my-conlang-lora"
    assert "English-inspired glosses are allowed here." in calls[0]["messages"][0]["content"]
    assert "Russian-inspired" not in calls[0]["messages"][0]["content"]

    # Pivot enabled: Step 1 uses conlang_lora_path, Step 2 uses base model and includes PROPER_NOUN hits
    calls.clear()
    pack.manifest.translation.pivot_via_en = True
    out_pivot = translator.translate("Rudeus", pack, target_lang="ru")
    assert out_pivot.target_text == "translated"
    assert len(calls) == 2
    assert calls[0]["model"] == "my-conlang-lora"
    assert calls[1]["model"] == "base-multilingual"
    assert "Preserved Proper Nouns" in calls[1]["messages"][0]["content"]
    assert "Rudeus" in calls[1]["messages"][0]["content"]


def test_b8_autoregressive_decoder_and_tiny_crnn_trainer(tmp_path: Path) -> None:
    charset = "abcdefghijklmnopqrstuvwxyz"
    # EOS=0, h=8, e=5, l=12, o=15
    logits = np.full((6, len(charset) + 1), -10.0, dtype=np.float32)
    for t, idx in enumerate([8, 5, 12, 12, 15, 0]):
        logits[t, idx] = 5.0
    text, conf = OnnxOCRRecognizer.autoregressive_greedy_decode(logits, charset)
    assert text == "hello"
    assert conf > 0.99

    with pytest.raises(ValueError):
        OnnxOCRRecognizer.ctc_greedy_decode(np.zeros((4, 10), dtype=np.float32), charset)

    # End-to-end TinyCRNN CTC training on synthetic 4-sample dataset
    packs_dir = tmp_path / "packs"
    packs_dir.mkdir()
    shutil.copytree(DEMO_PACK, packs_dir / "_example_demo")
    pack = load_pack(packs_dir / "_example_demo")
    ds_dir = tmp_path / "ds"
    generate_dataset(pack, ["abc", "def"], ds_dir, num_samples=4, mode="line", seed=11, proper_noun_ratio=0.0)

    out_dir = tmp_path / "ocr_out"
    cfg = TrainOnnxOCRConfig(
        pack_id="_example_demo",
        dataset_path=str(ds_dir / "labels.jsonl"),
        output_dir=str(out_dir),
        epochs=2,
        batch_size=2,
        export_onnx=False,
    )
    if importlib.util.find_spec("torch") is None:
        plan = prepare_onnx_ocr_training(cfg, packs_dir=packs_dir)
        assert plan["ready"] is False
        assert "torch" in plan["missing_dependencies"]
        with pytest.raises(ImportError, match="im-translator"):
            run_onnx_ocr_training(cfg, packs_dir=packs_dir)
    else:
        summary = run_onnx_ocr_training(cfg, packs_dir=packs_dir)
        assert summary["train_samples"] == 4
        assert Path(summary["checkpoint_path"]).is_file()


def test_b9_rtl_combining_diacritics_and_rag_pua_and_prefix(tmp_path: Path) -> None:
    # B9.1: RTL combining diacritic attaches to its own base glyph (right-hand cluster), not left neighbor
    glyphs_dir = tmp_path / "glyphs"
    glyphs_dir.mkdir()
    base_img = Image.new("RGBA", (24, 32), (20, 20, 20, 255))
    mark_img = Image.new("RGBA", (10, 10), (200, 0, 0, 255))
    base_img.save(glyphs_dir / "a.png")
    base_img.save(glyphs_dir / "b.png")
    mark_img.save(glyphs_dir / "mark.png")

    meta = GlyphsMetaConfig(
        default_height=32,
        default_advance_ratio=1.0,
        glyphs={
            "a": GlyphMetaEntry(files=["a.png"]),
            "b": GlyphMetaEntry(files=["b.png"]),
            "^": GlyphMetaEntry(files=["mark.png"], is_combining=True, anchor="top", anchor_offset=(0.0, 0.0)),
        },
    )
    renderer = SpriteGlyphRenderer(glyphs_dir=glyphs_dir, meta=meta, direction=WritingDirection.RTL)
    # Logical string: "a^b" -> cluster 1 = "a^" (rendered on the RIGHT in RTL), cluster 2 = "b" (on the LEFT)
    canvas = renderer.render_text("a^b", letter_spacing_jitter=0.0, padding=10)
    arr = np.asarray(canvas)
    red_xs = np.where((arr[:, :, 0] > 150) & (arr[:, :, 1] < 50) & (arr[:, :, 3] > 0))[1]
    assert len(red_xs) > 0
    # Combined mark must sit in the right half of the canvas (over 'a'), not over 'b' on the left
    assert float(red_xs.mean()) > canvas.width / 2.0

    # B9.2: PUA tokenization + 70% prefix overlap guard
    rag = GlossaryRAG(
        glossary=[
            GlossaryEntry(term="\uE001\uE002", en="star-rune"),
            GlossaryEntry(term="mana", en="magical energy"),
        ]
    )
    hits_pua = rag.retrieve("text \uE001\uE002 here")
    assert [h.term for h in hits_pua] == ["\uE001\uE002"]

    hits_false = rag.retrieve("management")
    assert hits_false == []
