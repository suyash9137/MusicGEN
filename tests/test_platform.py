"""Automated tests for Violet Room Studio 1069: theory, REMI, PyTorch, synth, DB, and REST API."""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

import pretty_midi
import pytest
from fastapi.testclient import TestClient

# Isolate test storage before importing db/music/server
_TMP = tempfile.mkdtemp(prefix="violet_test_")
os.environ["DATA_DIR"] = _TMP
os.environ["DATABASE_URL"] = f"sqlite:///{Path(_TMP, 'test.db').as_posix()}"

import db  # noqa: E402
import music  # noqa: E402
from core.composer import (  # noqa: E402
    continue_composition,
    generate_composition,
    regenerate_target,
    transform_composition,
)
from core.metrics import evaluate_composition, summarize_dataset  # noqa: E402
from core.midi_io import (  # noqa: E402
    composition_to_midi,
    inspect_midi,
    load_midi_safe,
    midi_to_composition,
)
from core.model import load_checkpoint, save_checkpoint, train_model  # noqa: E402
from core.synth import render_composition_wav  # noqa: E402
from core.theory import detect_key_from_histogram, parse_roman_chord, voice_chord  # noqa: E402
from core.tokenizer import RemiTokenizer  # noqa: E402
from make_sample import build_demo_pack  # noqa: E402
from server import app  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def _cleanup():
    db.reset_engine_cache()
    yield
    shutil.rmtree(_TMP, ignore_errors=True)


def test_theory_key_and_chord_voice_leading():
    # C major pitch-class emphasis
    hist = [5, 0, 2, 0, 4, 2, 0, 4, 0, 2, 0, 1]
    key, scale, conf = detect_key_from_histogram(hist)
    assert key == "C" and scale == "major" and conf > 0.5
    rpc, qual, sym = parse_roman_chord("ii7", "C", "major")
    assert rpc == 2 and qual == "min7" and "Dm7" in sym
    v1 = voice_chord(0, "maj7", center_midi=60)
    v2 = voice_chord(rpc, qual, prev_voicing=v1, center_midi=60)
    assert len(v1) >= 3 and len(v2) >= 3


def test_multitrack_generation_export_and_wav():
    comp = generate_composition(
        title="Test Synthwave", genre="Synthwave", mood="Dreamy",
        key="A", scale="minor", bpm=106, structure_name="Compact Story (16 bars)", seed=42,
    )
    assert comp["total_bars"] == 16
    roles = {t["role"] for t in comp["tracks"]}
    assert {"melody", "chords", "bass", "drums"}.issubset(roles)
    metrics = evaluate_composition(comp)
    assert metrics["overall_score"] >= 50
    assert metrics["scale_adherence"] >= 0.7

    # Full multi-track MIDI export
    mid_full = Path(_TMP) / "full.mid"
    composition_to_midi(comp, mid_full)
    pm = pretty_midi.PrettyMIDI(str(mid_full))
    assert len(pm.instruments) >= 4

    # Single-track export
    mel_id = next(t["id"] for t in comp["tracks"] if t["role"] == "melody")
    mid_mel = Path(_TMP) / "mel.mid"
    composition_to_midi(comp, mid_mel, track_id=mel_id)
    pm_mel = pretty_midi.PrettyMIDI(str(mid_mel))
    assert len(pm_mel.instruments) == 1

    # Stereo WAV synthesis
    wav_bytes = render_composition_wav(comp, sr=22050)
    assert wav_bytes[:4] == b"RIFF" and len(wav_bytes) > 50000


def test_regeneration_continuation_and_transforms():
    comp = generate_composition(
        title="Regen Base", genre="Lo-Fi", mood="Chill",
        key="F", scale="major", structure_name="Compact Story (16 bars)", seed=7,
    )
    bass_trk = next(t for t in comp["tracks"] if t["role"] == "bass")
    mel_before = list(next(t for t in comp["tracks"] if t["role"] == "melody")["notes"])
    regen = regenerate_target(comp, target_track_id=bass_trk["id"], seed=99)
    mel_after = next(t for t in regen["tracks"] if t["role"] == "melody")["notes"]
    assert mel_before == mel_after  # untouched track preserved identically

    sec_id = comp["sections"][1]["id"]
    sec_regen = regenerate_target(comp, target_section_id=sec_id, seed=101)
    assert len(sec_regen["tracks"]) == len(comp["tracks"])

    ext = continue_composition(comp, extend_bars=8, seed=12)
    assert ext["total_bars"] == comp["total_bars"] + 8

    tr = transform_composition(comp, "transpose", semitones=2)
    assert tr["key"] == "G"
    qz = transform_composition(comp, "quantize", grid=0.25)
    assert qz["metrics"]["total_notes"] == comp["metrics"]["total_notes"]


def test_invalid_midi_rejected():
    bad = Path(_TMP) / "corrupt.mid"
    bad.write_bytes(b"NOT_A_MIDI_FILE_AT_ALL")
    with pytest.raises(ValueError):
        load_midi_safe(bad)


def test_remi_tokenizer_and_pytorch_training():
    demos = build_demo_pack(Path(_TMP) / "demos")
    comp = midi_to_composition(demos[0])
    tok = RemiTokenizer()
    ids, chords = tok.encode_composition(comp, max_bars=8)
    assert len(ids) > 20 and len(chords) >= 1
    decoded = tok.decode_to_notes(ids, bpb=4)
    assert sum(len(v) for v in decoded.values()) >= 4

    # Train both Transformer and LSTM briefly on CPU
    for arch in ("transformer", "lstm"):
        ckpt, hist = train_model(
            demos[:2], arch=arch, size_preset="lite",
            epochs=3, seq_len=48, batch_size=8, augment_transpose=False,
        )
        assert len(hist) == 3 and hist[-1]["train_loss"] > 0
        out_pt = Path(_TMP) / f"{arch}.pt"
        save_checkpoint(ckpt, out_pt)
        loaded = load_checkpoint(out_pt)
        gen = generate_composition(
            title=f"{arch} test", genre="Pop", mood="Euphoric",
            key="C", scale="major", structure_name="Quick Loop (8 bars)",
            model_ckpt=loaded, model_name=arch, seed=5,
        )
        assert gen["metrics"]["total_notes"] > 10


def test_db_persistence_versions_and_crud():
    comp = generate_composition(title="DB Track", structure_name="Quick Loop (8 bars)", seed=11)
    mid = Path(_TMP) / "db.mid"
    composition_to_midi(comp, mid)
    rec = db.create_composition(comp, str(mid), model_name="UnitTest")
    cid = rec["id"]

    # Edit & snapshot version 2
    edited = transform_composition(comp, "transpose", semitones=3)
    upd = db.update_composition(cid, comp_data=edited, title="DB Track v2", save_version=True, version_label="Up 3st")
    assert upd["version"] == 2 and upd["title"] == "DB Track v2"
    vers = db.list_versions(cid)
    assert len(vers) == 2

    # Restore v1
    v1 = next(v for v in vers if v["version_num"] == 1)
    restored = db.restore_version(cid, v1["id"])
    assert restored["version"] == 3 and restored["key_sig"] == comp["key"]

    # Duplicate, filter, delete
    dup = db.duplicate_composition(cid)
    assert dup["id"] != cid and "(Copy)" in dup["title"]
    found = db.list_compositions(search="DB Track")
    assert len(found) >= 2
    ok, _, _ = db.delete_composition(dup["id"])
    assert ok


def test_health_and_keepalive_config(monkeypatch):
    import json, yaml
    client = TestClient(app)

    # /health must NEVER invoke db.backend_info() or leak sensitive fields
    def _boom():
        raise AssertionError("DB must not be touched by /health")

    monkeypatch.setattr(db, "backend_info", _boom)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}
    assert "no-store" in r.headers.get("cache-control", "")
    assert client.head("/health").status_code == 200

    ar = client.get("/api/health")
    assert ar.status_code == 200
    body = ar.json()
    assert body["status"] == "ok" and "db" not in body and "url_masked" not in json.dumps(body)

    cfg_js = client.get("/config.js")
    assert cfg_js.status_code == 200 and "window.__APP_CONFIG__" in cfg_js.text and "/health" in cfg_js.text

    cfg_json = json.loads((Path(__file__).resolve().parents[1] / "config" / "backend.json").read_text(encoding="utf-8"))
    assert cfg_json["health_path"] == "/health" and 10 <= cfg_json["interval_minutes"] <= 14

    wf_path = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "render-keepalive.yml"
    wf = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    triggers = wf.get("on") if "on" in wf else wf.get(True)  # PyYAML 1.1 maps bare 'on' -> True
    assert "schedule" in triggers and "workflow_dispatch" in triggers
    assert wf["concurrency"]["group"] == "render-keepalive"
    assert wf["concurrency"]["cancel-in-progress"] is False
    assert "vars.BACKEND_URL" in wf_path.read_text(encoding="utf-8")


def test_production_readiness_config_and_security():
    import yaml
    from fastapi import HTTPException
    from server import _resolve_inside

    # URL normalization for Render / Neon / Supabase
    assert db.normalize_database_url("postgres://u:p@h:5432/db?sslmode=require") == "postgresql+psycopg://u:p@h:5432/db?sslmode=require"
    assert db.normalize_database_url("postgresql://u:p@h:5432/db") == "postgresql+psycopg://u:p@h:5432/db"

    # Safe public DB status (no paths, URLs, or credentials)
    pinfo = db.public_backend_info()
    assert set(pinfo.keys()) == {"engine", "connected"}

    client = TestClient(app)
    dash = client.get("/api/dashboard")
    assert dash.status_code == 200
    assert dash.headers.get("x-content-type-options") == "nosniff"
    assert dash.headers.get("x-frame-options") == "DENY"
    dash_text = dash.text
    assert "url_masked" not in dash_text and "fallback_reason" not in dash_text

    # Path traversal guard
    with pytest.raises(HTTPException):
        _resolve_inside(music.MODELS, "../secret.txt")

    # Render Blueprint validity
    ry_path = Path(__file__).resolve().parents[1] / "render.yaml"
    ry = yaml.safe_load(ry_path.read_text(encoding="utf-8"))
    svc = ry["services"][0]
    assert svc["healthCheckPath"] == "/health"
    assert "0.0.0.0" in svc["startCommand"] and "$PORT" in svc["startCommand"]
    assert "requirements-prod.txt" in svc["buildCommand"]


def test_fastapi_endpoints():
    client = TestClient(app)
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/catalog").status_code == 200
    assert client.get("/").status_code == 200

    # Load demo pack
    r = client.post("/api/dataset-files/load-demo")
    assert r.status_code == 200 and len(r.json()["added"]) >= 4
    files = client.get("/api/dataset-files").json()["files"]
    fid = files[0]["id"]
    assert client.get(f"/api/dataset-files/{fid}").status_code == 200

    # Generate -> Fetch -> Export MIDI & WAV -> Continue -> Delete
    gen_res = client.post("/api/generate", json={
        "title": "API Track", "genre": "Lo-Fi", "mood": "Chill",
        "key": "F", "scale": "major", "structure_name": "Quick Loop (8 bars)",
    })
    assert gen_res.status_code == 200
    cid = gen_res.json()["record"]["id"]
    assert client.get(f"/api/compositions/{cid}").status_code == 200
    mid_resp = client.get(f"/api/compositions/{cid}/export/midi")
    assert mid_resp.status_code == 200 and mid_resp.content[:4] == b"MThd"
    wav_resp = client.get(f"/api/compositions/{cid}/export/wav")
    assert wav_resp.status_code == 200 and wav_resp.content[:4] == b"RIFF"

    cont_res = client.post("/api/continue", json={"file_id": fid, "extend_bars": 4, "save_to_library": False})
    assert cont_res.status_code == 200 and cont_res.json()["composition"]["total_bars"] > 4

    assert client.delete(f"/api/compositions/{cid}").status_code == 200
    # Upload invalid MIDI rejected cleanly
    bad = client.post("/api/dataset-files/upload", files=[("files", ("bad.mid", b"garbage", "audio/midi"))])
    assert bad.status_code == 200 and len(bad.json()["rejected"]) == 1
