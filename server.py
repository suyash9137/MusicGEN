"""Violet Room Studio — FastAPI DAW backend."""
from __future__ import annotations

import io
import json
import logging
import os
import re
import shutil
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import db
import music
from core.composer import (
    continue_composition,
    generate_composition,
    regenerate_target,
    transform_composition,
)
from core.metrics import evaluate_composition, summarize_dataset
from core.midi_io import (
    composition_to_midi,
    file_sha256,
    inspect_midi,
    midi_to_composition,
    render_svg_piano_roll,
)
from core.model import load_checkpoint, save_checkpoint, train_model
from core.synth import compute_waveform_from_composition, render_composition_wav
from core.theory import get_catalog
from make_sample import build_demo_pack

BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"
BACKEND_CONFIG_PATH = BASE_DIR / "config" / "backend.json"
IS_PROD = os.getenv("APP_ENV", "").lower() == "production" or bool(os.getenv("RENDER"))
MAX_UPLOAD_MB = max(1, min(100, int(os.getenv("MAX_UPLOAD_MB", "20"))))
ENABLE_API_DOCS = os.getenv("ENABLE_API_DOCS", "0" if IS_PROD else "1") == "1"

logging.basicConfig(
    level=getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("violet_room.server")


def _load_backend_config() -> dict[str, Any]:
    try:
        return json.loads(BACKEND_CONFIG_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _resolve_inside(base_dir: Path, raw_path: str | Path) -> Path:
    """Resolve a path strictly inside `base_dir` to block traversal outside storage."""
    base = base_dir.resolve()
    cand = Path(raw_path)
    if not cand.is_absolute():
        cand = base / cand
    resolved = cand.resolve()
    if resolved == base or base not in resolved.parents:
        raise HTTPException(400, "Invalid file path.")
    return resolved


def _resolve_existing_path(raw_path: str | None, fallback_dir: Path) -> Path | None:
    """Resolve stored file path portably (supports both absolute paths and Data-Dir-relative names)."""
    if not raw_path:
        return None
    p = Path(raw_path)
    if p.exists():
        return p
    cand = fallback_dir / p.name
    if cand.exists():
        return cand
    return None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Startup: ensure storage directories exist and warm DB schema safely
    for d in (music.UPLOADS, music.MODELS, music.OUTPUTS, music.EXPORTS, music.AUDIO, music.CHECKPOINTS):
        d.mkdir(parents=True, exist_ok=True)
    try:
        db.engine()
        info = db.public_backend_info()
        logger.info("Violet Room Studio started (env=%s, db=%s, connected=%s)",
                    "production" if IS_PROD else "development", info["engine"], info["connected"])
    except Exception as e:
        logger.error("Startup DB initialization failed (%s). Check DATABASE_URL.", type(e).__name__)
    yield
    # Shutdown: cancel active training job cleanly and dispose DB pool
    _CANCEL_EVENT.set()
    try:
        db.engine().dispose()
    except Exception:
        pass
    logger.info("Violet Room Studio shutdown complete.")


app = FastAPI(
    title="Violet Room Studio",
    version="2.0.0",
    lifespan=lifespan,
    docs_url="/docs" if ENABLE_API_DOCS else None,
    redoc_url="/redoc" if ENABLE_API_DOCS else None,
    openapi_url="/openapi.json" if ENABLE_API_DOCS else None,
)

# Production CORS — configure explicit comma-separated origins via CORS_ORIGINS env var
_cors_origins = [o.strip().rstrip("/") for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()]
if _cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
    )


@app.middleware("http")
async def security_headers_middleware(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    return response


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse({"detail": "Internal server error."}, status_code=500)

# In-memory live training coordinator (single lightweight laptop trainer)
_TRAIN_LOCK = threading.Lock()
_TRAIN_STATE: dict[str, Any] = {
    "active": False,
    "run_id": None,
    "model_name": None,
    "arch": "transformer",
    "status": "idle",
    "progress": 0.0,
    "current_epoch": 0,
    "total_epochs": 0,
    "history": [],
    "error": None,
    "saved_model": None,
}
_CANCEL_EVENT = threading.Event()


def _safe_filename(name: str, default_ext: str = ".mid") -> str:
    stem = Path(name).stem
    ext = Path(name).suffix.lower() or default_ext
    clean = re.sub(r"[^\w\-]+", "_", stem).strip("_") or "track"
    return f"{clean[:64]}{ext}"


def _sync_disk_uploads() -> None:
    """Register any MIDI files sitting in data/uploads not yet tracked in DB."""
    existing_paths = {Path(r["stored_path"]).resolve() for r in db.list_dataset_files()}
    for p in sorted(music.UPLOADS.iterdir()):
        if p.suffix.lower() not in (".mid", ".midi"):
            continue
        if p.resolve() in existing_paths:
            continue
        try:
            info = inspect_midi(p)
            db.upsert_dataset_file(
                filename=p.name,
                stored_path=str(p.resolve()),
                file_hash=file_sha256(p),
                size_bytes=p.stat().st_size,
                info=info,
            )
        except Exception:
            continue


def _sync_disk_models() -> None:
    """Register any .pt checkpoints on disk not yet in trained_models table."""
    existing_fns = {m["filename"] for m in db.list_models()}
    for p in sorted(music.MODELS.glob("*.pt")):
        if p.name in existing_fns:
            continue
        try:
            ckpt = load_checkpoint(p)
            is_v2 = ckpt.get("format") == "violet_remi_v2"
            db.register_model(
                name=p.stem,
                filename=p.name,
                ckpt={
                    "arch": ckpt.get("arch", "legacy-lstm") if is_v2 else "legacy-lstm",
                    "size_preset": ckpt.get("size_preset", "legacy"),
                    "train_files": ckpt.get("train_files", []),
                    "epochs_completed": ckpt.get("epochs_completed", len(ckpt.get("history", []))),
                    "vocab_size": ckpt.get("vocab_size", len(ckpt.get("vocab", []))),
                    "param_count": ckpt.get("param_count", 0),
                    "final_train_loss": ckpt.get("final_train_loss"),
                    "final_val_loss": ckpt.get("final_val_loss"),
                    "best_val_loss": ckpt.get("best_val_loss"),
                    "perplexity": ckpt.get("perplexity"),
                },
                history=ckpt.get("history", []),
                hyperparams={"seq_len": ckpt.get("seq_len", 24)},
                metrics={},
            )
        except Exception:
            continue


def _resolve_model_ckpt(model_id: int | None) -> tuple[dict[str, Any] | None, str]:
    if not model_id:
        return None, "Theory+AI Hybrid"
    rec = db.get_model_record(model_id)
    if not rec:
        raise HTTPException(404, "Selected model checkpoint was not found.")
    mpath = _resolve_inside(music.MODELS, Path(rec["filename"]).name)
    if not mpath.exists():
        raise HTTPException(404, f"Checkpoint file '{Path(rec['filename']).name}' is missing on disk.")
    try:
        ckpt = load_checkpoint(mpath)
        return ckpt, rec["name"]
    except Exception as e:
        raise HTTPException(500, f"Could not load checkpoint: {e}")


# ---------- Request Models ----------
class DatasetCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    description: str = ""
    genre: str = "Mixed"


class AssignDatasetReq(BaseModel):
    dataset_id: int | None = None


class TrainReq(BaseModel):
    model_name: str = ""
    dataset_id: int | None = None
    file_ids: list[int] = Field(default_factory=list)
    arch: str = "transformer"
    size_preset: str = "balanced"
    epochs: int = Field(default=25, ge=2, le=200)
    seq_len: int = Field(default=96, ge=32, le=256)
    batch_size: int = Field(default=16, ge=4, le=64)
    lr: float = Field(default=0.0015, gt=0.00005, le=0.05)
    val_split: float = Field(default=0.15, ge=0.05, le=0.4)
    augment_transpose: bool = True
    checkpoint_every: int = Field(default=0, ge=0, le=50)
    notes: str = ""


class GenerateReq(BaseModel):
    title: str = "Untitled Composition"
    genre: str = "Synthwave"
    mood: str = "Dreamy"
    key: str = "A"
    scale: str | None = None
    bpm: int | None = Field(default=None, ge=50, le=200)
    structure_name: str = "Standard Song"
    custom_sections: list[dict[str, Any]] | None = None
    complexity: float = Field(default=0.65, ge=0.0, le=1.0)
    creativity: float = Field(default=0.90, ge=0.2, le=1.8)
    variation: float = Field(default=0.45, ge=0.0, le=1.0)
    consistency: float = Field(default=0.78, ge=0.0, le=1.0)
    enabled_roles: list[str] | None = None
    instrument_overrides: dict[str, int] | None = None
    model_id: int | None = None
    seed: int | None = None
    save_to_library: bool = True
    tags: str = ""


class ContinueReq(BaseModel):
    file_id: int | None = None
    composition_id: int | None = None
    comp_data: dict[str, Any] | None = None
    extend_bars: int = Field(default=8, ge=2, le=32)
    model_id: int | None = None
    creativity: float = Field(default=0.88, ge=0.2, le=1.8)
    consistency: float = Field(default=0.78, ge=0.0, le=1.0)
    variation: float = Field(default=0.42, ge=0.0, le=1.0)
    title: str | None = None
    save_to_library: bool = True


class SaveCompositionReq(BaseModel):
    title: str | None = None
    data: dict[str, Any]
    tags: str | None = None
    notes_text: str | None = None
    save_version: bool = True
    version_label: str = "Studio edit"


class MetaUpdateReq(BaseModel):
    title: str | None = None
    tags: str | None = None
    notes_text: str | None = None
    is_favorite: bool | None = None


class RegenerateReq(BaseModel):
    comp_data: dict[str, Any] | None = None
    target_track_id: str | None = None
    target_section_id: str | None = None
    creativity: float | None = None
    variation: float | None = None
    consistency: float | None = None
    model_id: int | None = None
    seed: int | None = None


class TransformReq(BaseModel):
    comp_data: dict[str, Any] | None = None
    action: str
    semitones: int = 0
    grid: float = 0.25


# ---------- Health / Client Config / Catalog / Dashboard ----------
@app.api_route("/health", methods=["GET", "HEAD"])
def root_health():
    """Ultra-lightweight liveness probe: zero DB queries, zero model/disk I/O, no sensitive data."""
    return JSONResponse({"status": "ok"}, status_code=200, headers={"Cache-Control": "no-store"})


@app.get("/api/health")
def health():
    """Lightweight API health endpoint without exposing DB paths, URLs, or credentials."""
    return JSONResponse(
        {"status": "ok", "training_active": bool(_TRAIN_STATE["active"])},
        status_code=200,
        headers={"Cache-Control": "no-store"},
    )


@app.get("/config.js")
def client_config():
    """Serve non-secret runtime frontend settings from central config/backend.json."""
    cfg = _load_backend_config()
    fe = cfg.get("frontend") if isinstance(cfg.get("frontend"), dict) else {}
    public_cfg = {
        "apiBaseUrl": (os.getenv("PUBLIC_API_BASE_URL") or fe.get("api_base_url") or "").rstrip("/"),
        "healthPath": "/" + str(cfg.get("health_path") or "/health").lstrip("/"),
        "requestTimeoutMs": int(fe.get("request_timeout_ms") or 25000),
        "maxRetries": int(fe.get("max_retries") or 2),
        "retryDelayMs": int(fe.get("retry_delay_ms") or 1200),
        "retryBackoff": float(fe.get("retry_backoff") or 2.0),
    }
    body = f"window.__APP_CONFIG__ = {json.dumps(public_cfg)};\n"
    return Response(content=body, media_type="application/javascript", headers={"Cache-Control": "no-store"})


@app.get("/api/catalog")
def catalog():
    return get_catalog()


@app.get("/api/dashboard")
def dashboard():
    _sync_disk_uploads()
    _sync_disk_models()
    comps = db.list_compositions(limit=200)
    files = db.list_dataset_files()
    models = db.list_models()
    runs = db.list_training_runs(limit=6)
    avg_score = 0.0
    scored = [c["metrics"].get("overall_score") for c in comps if (c.get("metrics") or {}).get("overall_score")]
    if scored:
        avg_score = round(sum(scored) / len(scored), 1)
    best_model = None
    with_val = [m for m in models if m.get("best_val_loss") is not None]
    if with_val:
        best_model = min(with_val, key=lambda m: m["best_val_loss"])
    return {
        "db": db.public_backend_info(),
        "counts": {
            "compositions": len(comps),
            "dataset_files": len(files),
            "datasets": len(db.list_datasets()),
            "models": len(models),
            "favorites": sum(1 for c in comps if c.get("is_favorite")),
            "total_notes": sum(c.get("length", 0) for c in comps),
        },
        "avg_quality_score": avg_score,
        "best_model": best_model,
        "recent_compositions": comps[:6],
        "dataset_summary": summarize_dataset(files),
        "recent_runs": runs,
    }


# ---------- Datasets & Files ----------
@app.get("/api/datasets")
def get_datasets():
    return {"datasets": db.list_datasets()}


@app.post("/api/datasets")
def create_dataset(req: DatasetCreate):
    try:
        return db.create_dataset(req.name, req.description, req.genre)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.delete("/api/datasets/{dataset_id}")
def delete_dataset(dataset_id: int):
    if not db.delete_dataset(dataset_id):
        raise HTTPException(404, "Dataset not found.")
    return {"ok": True}


@app.get("/api/dataset-files")
def get_dataset_files(dataset_id: int | None = Query(default=None)):
    _sync_disk_uploads()
    files = db.list_dataset_files(dataset_id=dataset_id)
    return {"files": files, "summary": summarize_dataset(files)}


@app.post("/api/dataset-files/upload")
async def upload_midi_files(files: list[UploadFile] = File(...), dataset_id: str | None = Form(default=None)):
    ds_id = int(dataset_id) if (dataset_id and dataset_id.isdigit()) else None
    added = []
    rejected = []
    for uf in files:
        orig = uf.filename or "upload.mid"
        if Path(orig).suffix.lower() not in (".mid", ".midi"):
            rejected.append({"filename": orig, "reason": "Only .mid / .midi files are supported."})
            continue
        raw = await uf.read()
        if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
            rejected.append({"filename": orig, "reason": f"File exceeds {MAX_UPLOAD_MB} MB limit."})
            continue
        safe = _safe_filename(orig, ".mid")
        dest = music.UPLOADS / safe
        if dest.exists():
            # Avoid silently clobbering unrelated file with same name
            dest = music.UPLOADS / f"{Path(safe).stem}_{int(time.time() * 1000) % 100000}.mid"
        dest.write_bytes(raw)
        try:
            info = inspect_midi(dest)
            rec = db.upsert_dataset_file(
                filename=dest.name,
                stored_path=str(dest.resolve()),
                file_hash=file_sha256(dest),
                size_bytes=len(raw),
                info=info,
                dataset_id=ds_id,
            )
            added.append(rec)
        except Exception as e:
            dest.unlink(missing_ok=True)
            rejected.append({"filename": orig, "reason": str(e) or "Invalid MIDI file."})
    return {"added": added, "rejected": rejected}


@app.post("/api/dataset-files/load-demo")
def load_demo_pack():
    """Populate 4 rich multi-track demo MIDIs + sample.mid into uploads for instant exploration."""
    paths = build_demo_pack(music.UPLOADS)
    sample_src = BASE_DIR / "samples" / "sample.mid"
    if sample_src.exists():
        dst = music.UPLOADS / "sample.mid"
        if not dst.exists():
            shutil.copy(sample_src, dst)
        paths.append(dst)
    try:
        ds = db.create_dataset("Starter Pack", "Curated multi-track demos across Synthwave, Lo-Fi, Jazz & Cinematic.", "Mixed")
        ds_id = ds["id"]
    except ValueError:
        ds_id = next((d["id"] for d in db.list_datasets() if d["name"] == "Starter Pack"), None)
    added = []
    for p in paths:
        try:
            info = inspect_midi(p)
            added.append(db.upsert_dataset_file(
                filename=p.name, stored_path=str(p.resolve()),
                file_hash=file_sha256(p), size_bytes=p.stat().st_size,
                info=info, dataset_id=ds_id,
            ))
        except Exception:
            continue
    return {"added": added, "dataset_id": ds_id}


@app.get("/api/dataset-files/{file_id}")
def inspect_dataset_file(file_id: int):
    rec = db.get_dataset_file(file_id)
    if not rec:
        raise HTTPException(404, "File not found.")
    p = _resolve_existing_path(rec["stored_path"], music.UPLOADS)
    if not p:
        raise HTTPException(404, "MIDI file is missing from disk.")
    comp = midi_to_composition(p, title=p.stem)
    return {
        "file": rec,
        "svg": render_svg_piano_roll(comp, height=160),
        "composition": comp,
    }


@app.patch("/api/dataset-files/{file_id}")
def assign_dataset_file(file_id: int, req: AssignDatasetReq):
    rec = db.assign_file_dataset(file_id, req.dataset_id)
    if not rec:
        raise HTTPException(404, "File not found.")
    return rec


@app.delete("/api/dataset-files/{file_id}")
def remove_dataset_file(file_id: int):
    ok, sp = db.delete_dataset_file(file_id)
    if not ok:
        raise HTTPException(404, "File not found.")
    p = _resolve_existing_path(sp, music.UPLOADS)
    if p:
        try:
            _resolve_inside(music.UPLOADS, p).unlink(missing_ok=True)
        except HTTPException:
            pass
    return {"ok": True}


@app.get("/api/dataset-files/{file_id}/midi")
def download_dataset_file_midi(file_id: int):
    rec = db.get_dataset_file(file_id)
    if not rec:
        raise HTTPException(404, "MIDI file not found.")
    p = _resolve_existing_path(rec["stored_path"], music.UPLOADS)
    if not p:
        raise HTTPException(404, "MIDI file not found.")
    return FileResponse(str(p), media_type="audio/midi", filename=Path(rec["filename"]).name)


@app.post("/api/studio/open-midi/{file_id}")
def open_midi_in_studio(file_id: int):
    rec = db.get_dataset_file(file_id)
    if not rec:
        raise HTTPException(404, "MIDI file not found.")
    p = _resolve_existing_path(rec["stored_path"], music.UPLOADS)
    if not p:
        raise HTTPException(404, "MIDI file not found.")
    comp = midi_to_composition(p, title=Path(rec["filename"]).stem)
    comp["metrics"] = evaluate_composition(comp)
    comp["waveform"] = compute_waveform_from_composition(comp, bins=120)
    return {"composition": comp}


# ---------- Training & Models ----------
def _run_training_job(run_id: int, req: TrainReq, paths: list[Path], model_name: str) -> None:
    try:
        ckpt_dir = music.CHECKPOINTS / f"run_{run_id}"

        def on_progress(entry: dict[str, Any]) -> None:
            with _TRAIN_LOCK:
                _TRAIN_STATE["history"].append(entry)
                _TRAIN_STATE["current_epoch"] = entry["epoch"]
                _TRAIN_STATE["progress"] = entry["epoch"] / max(1, req.epochs)
            db.update_training_run(
                run_id,
                progress=entry["epoch"] / max(1, req.epochs),
                current_epoch=entry["epoch"],
                history=_TRAIN_STATE["history"],
            )

        ckpt, history = train_model(
            midi_paths=paths,
            arch=req.arch,
            size_preset=req.size_preset,
            epochs=req.epochs,
            seq_len=req.seq_len,
            batch_size=req.batch_size,
            lr=req.lr,
            val_split=req.val_split,
            augment_transpose=req.augment_transpose,
            checkpoint_dir=ckpt_dir if req.checkpoint_every > 0 else None,
            checkpoint_every=req.checkpoint_every,
            progress_cb=on_progress,
            cancel_event=_CANCEL_EVENT,
        )

        if _CANCEL_EVENT.is_set() and len(history) < 2:
            db.update_training_run(run_id, status="cancelled", error_message="Cancelled by user.")
            with _TRAIN_LOCK:
                _TRAIN_STATE["status"] = "cancelled"
                _TRAIN_STATE["active"] = False
            return

        slug = _safe_filename(model_name, "")
        fname = f"{slug}-{datetime.now():%Y%m%d-%H%M%S}.pt"
        save_checkpoint(ckpt, music.MODELS / fname)

        # Evaluate generation quality on a quick 8-bar sample!
        sample_metrics = {}
        try:
            sample = generate_composition(
                title="Eval Sample", genre="Pop", mood="Dreamy", key="C", scale="major",
                structure_name="Quick Loop (8 bars)", model_ckpt=ckpt, model_name=model_name,
                creativity=0.85, consistency=0.75,
            )
            sample_metrics = sample.get("metrics", {})
        except Exception:
            pass

        saved = db.register_model(
            name=model_name,
            filename=fname,
            ckpt=ckpt,
            history=history,
            hyperparams=req.model_dump(),
            metrics=sample_metrics,
            dataset_id=req.dataset_id,
            notes=req.notes,
        )
        final_status = "cancelled" if _CANCEL_EVENT.is_set() else "completed"
        db.update_training_run(
            run_id, status=final_status, progress=1.0 if final_status == "completed" else _TRAIN_STATE["progress"],
            current_epoch=len(history), history=history,
        )
        with _TRAIN_LOCK:
            _TRAIN_STATE["status"] = final_status
            _TRAIN_STATE["saved_model"] = saved
            _TRAIN_STATE["active"] = False
    except Exception as e:
        db.update_training_run(run_id, status="failed", error_message=str(e))
        with _TRAIN_LOCK:
            _TRAIN_STATE["status"] = "failed"
            _TRAIN_STATE["error"] = str(e)
            _TRAIN_STATE["active"] = False


@app.post("/api/training/start")
def start_training(req: TrainReq):
    with _TRAIN_LOCK:
        if _TRAIN_STATE["active"]:
            raise HTTPException(409, "A training job is already running. Wait for it to finish or cancel it.")

    _sync_disk_uploads()
    if req.file_ids:
        all_files = {f["id"]: f for f in db.list_dataset_files()}
        selected = [all_files[fid] for fid in req.file_ids if fid in all_files]
    elif req.dataset_id is not None:
        selected = db.list_dataset_files(dataset_id=req.dataset_id)
    else:
        selected = db.list_dataset_files()

    paths = [Path(f["stored_path"]) for f in selected if Path(f["stored_path"]).exists()]
    if not paths:
        raise HTTPException(400, "No valid MIDI files selected. Upload MIDI files or load the Starter Pack first.")

    model_name = req.model_name.strip() or f"{req.arch.title()} {datetime.now():%b %d %H:%M}"
    run_id = db.create_training_run(model_name, req.arch, req.model_dump(), req.epochs)
    _CANCEL_EVENT.clear()
    with _TRAIN_LOCK:
        _TRAIN_STATE.update({
            "active": True, "run_id": run_id, "model_name": model_name,
            "arch": req.arch, "status": "running", "progress": 0.0,
            "current_epoch": 0, "total_epochs": req.epochs,
            "history": [], "error": None, "saved_model": None,
        })
    t = threading.Thread(target=_run_training_job, args=(run_id, req, paths, model_name), daemon=True)
    t.start()
    return {"run_id": run_id, "model_name": model_name, "file_count": len(paths)}


@app.post("/api/training/cancel")
def cancel_training():
    _CANCEL_EVENT.set()
    return {"ok": True}


@app.get("/api/training/status")
def training_status():
    with _TRAIN_LOCK:
        state = dict(_TRAIN_STATE)
        state["history"] = list(_TRAIN_STATE["history"])
    state["runs"] = db.list_training_runs(limit=12)
    return state


@app.get("/api/models")
def list_models_api():
    _sync_disk_models()
    return {"models": db.list_models()}


@app.get("/api/models/{model_id}/download")
def download_model(model_id: int):
    rec = db.get_model_record(model_id)
    if not rec:
        raise HTTPException(404, "Model not found.")
    p = _resolve_inside(music.MODELS, Path(rec["filename"]).name)
    if not p.exists():
        raise HTTPException(404, "Checkpoint file missing from disk.")
    return FileResponse(str(p), media_type="application/octet-stream", filename=p.name)


@app.delete("/api/models/{model_id}")
def delete_model(model_id: int):
    ok, fn = db.delete_model_record(model_id)
    if not ok:
        raise HTTPException(404, "Model not found.")
    if fn:
        try:
            _resolve_inside(music.MODELS, Path(fn).name).unlink(missing_ok=True)
        except HTTPException:
            pass
    return {"ok": True}


# ---------- Composition Generation, Continuation, Editing & Persistence ----------
@app.post("/api/generate")
def generate_api(req: GenerateReq):
    ckpt, mname = _resolve_model_ckpt(req.model_id)
    try:
        comp = generate_composition(
            title=req.title,
            genre=req.genre,
            mood=req.mood,
            key=req.key,
            scale=req.scale,
            bpm=req.bpm,
            structure_name=req.structure_name,
            custom_sections=req.custom_sections,
            complexity=req.complexity,
            creativity=req.creativity,
            variation=req.variation,
            consistency=req.consistency,
            enabled_roles=req.enabled_roles,
            instrument_overrides=req.instrument_overrides,
            model_ckpt=ckpt,
            model_name=mname,
            seed=req.seed,
        )
    except Exception:
        logger.exception("Composition generation failed")
        raise HTTPException(500, "Composition generation failed.")

    saved = None
    if req.save_to_library:
        slug = _safe_filename(comp["title"], "")
        mid_path = music.OUTPUTS / f"{slug}-{datetime.now():%Y%m%d-%H%M%S-%f}.mid"
        composition_to_midi(comp, mid_path)
        saved = db.create_composition(
            comp_data=comp,
            midi_path=str(mid_path.resolve()),
            model_name=mname,
            tags=req.tags or f"{comp['genre']}, {comp['mood']}",
        )
    return {"composition": comp, "record": saved}


@app.post("/api/continue")
def continue_api(req: ContinueReq):
    base = None
    if req.comp_data:
        base = req.comp_data
    elif req.composition_id:
        rec = db.get_composition(req.composition_id, include_data=True)
        if not rec or not rec.get("data"):
            raise HTTPException(404, "Composition not found.")
        base = rec["data"]
    elif req.file_id:
        f = db.get_dataset_file(req.file_id)
        if not f or not Path(f["stored_path"]).exists():
            raise HTTPException(404, "MIDI file not found.")
        base = midi_to_composition(f["stored_path"], title=f"{Path(f['filename']).stem} (Extended)")
    else:
        raise HTTPException(400, "Provide a file_id, composition_id, or active comp_data to continue.")

    ckpt, mname = _resolve_model_ckpt(req.model_id)
    try:
        extended = continue_composition(
            base_comp=base,
            extend_bars=req.extend_bars,
            model_ckpt=ckpt,
            creativity=req.creativity,
            consistency=req.consistency,
            variation=req.variation,
        )
        if req.title:
            extended["title"] = req.title.strip()
        elif not extended.get("title", "").endswith("(Extended)"):
            extended["title"] = f"{extended.get('title', 'Track')} (Extended)"
        extended["model_name"] = mname
    except Exception:
        logger.exception("Continuation failed")
        raise HTTPException(500, "Continuation failed.")

    saved = None
    if req.save_to_library:
        slug = _safe_filename(extended["title"], "")
        mid_path = music.OUTPUTS / f"{slug}-{datetime.now():%Y%m%d-%H%M%S-%f}.mid"
        composition_to_midi(extended, mid_path)
        saved = db.create_composition(
            comp_data=extended,
            midi_path=str(mid_path.resolve()),
            model_name=mname,
            tags=f"Continuation, {extended.get('genre', 'Custom')}",
        )
    return {"composition": extended, "record": saved}


@app.get("/api/compositions")
def list_compositions_api(
    search: str = "",
    genre: str = "All",
    mood: str = "All",
    key_sig: str = "All",
    favorites: bool = False,
    sort: str = "newest",
):
    return {"compositions": db.list_compositions(search, genre, mood, key_sig, favorites, sort)}


@app.get("/api/compositions/{comp_id}")
def get_composition_api(comp_id: int):
    rec = db.get_composition(comp_id, include_data=True)
    if not rec:
        raise HTTPException(404, "Composition not found.")
    if not rec.get("data") and rec.get("path") and Path(rec["path"]).exists():
        # Legacy v1 composition row — seamlessly hydrate from its MIDI file!
        comp = midi_to_composition(rec["path"], title=rec["title"])
        comp["metrics"] = evaluate_composition(comp)
        comp["waveform"] = compute_waveform_from_composition(comp, bins=120)
        rec["data"] = comp
    rec["versions"] = db.list_versions(comp_id)
    return rec


@app.post("/api/compositions")
def save_new_composition(req: SaveCompositionReq):
    comp = dict(req.data)
    if req.title:
        comp["title"] = req.title.strip()
    comp["metrics"] = evaluate_composition(comp)
    comp["waveform"] = compute_waveform_from_composition(comp, bins=120)
    slug = _safe_filename(comp.get("title", "composition"), "")
    mid_path = music.OUTPUTS / f"{slug}-{datetime.now():%Y%m%d-%H%M%S-%f}.mid"
    composition_to_midi(comp, mid_path)
    saved = db.create_composition(
        comp_data=comp,
        midi_path=str(mid_path.resolve()),
        model_name=comp.get("model_name", "Studio Session"),
        tags=req.tags or f"{comp.get('genre', 'Custom')}, {comp.get('mood', '')}".strip(", "),
        notes_text=req.notes_text or "",
    )
    return saved


@app.put("/api/compositions/{comp_id}")
def save_composition_update(comp_id: int, req: SaveCompositionReq):
    existing = db.get_composition(comp_id, include_data=False)
    if not existing:
        raise HTTPException(404, "Composition not found.")
    comp = dict(req.data)
    if req.title:
        comp["title"] = req.title.strip()
    comp["metrics"] = evaluate_composition(comp)
    comp["waveform"] = compute_waveform_from_composition(comp, bins=120)
    slug = _safe_filename(comp.get("title", "composition"), "")
    mid_path = music.OUTPUTS / f"{slug}-{datetime.now():%Y%m%d-%H%M%S-%f}.mid"
    composition_to_midi(comp, mid_path)
    updated = db.update_composition(
        comp_id=comp_id,
        comp_data=comp,
        midi_path=str(mid_path.resolve()),
        title=req.title,
        tags=req.tags,
        notes_text=req.notes_text,
        save_version=req.save_version,
        version_label=req.version_label,
    )
    updated["versions"] = db.list_versions(comp_id)
    return updated


@app.patch("/api/compositions/{comp_id}")
def update_composition_meta(comp_id: int, req: MetaUpdateReq):
    updated = db.update_composition(
        comp_id=comp_id,
        title=req.title,
        tags=req.tags,
        notes_text=req.notes_text,
        is_favorite=req.is_favorite,
        save_version=False,
    )
    if not updated:
        raise HTTPException(404, "Composition not found.")
    return updated


@app.post("/api/compositions/{comp_id}/duplicate")
def duplicate_composition_api(comp_id: int):
    src = db.get_composition(comp_id, include_data=True)
    if not src:
        raise HTTPException(404, "Composition not found.")
    new_path = None
    if src.get("path") and Path(src["path"]).exists():
        dst = music.OUTPUTS / f"{_safe_filename(src['title'], '')}-copy-{int(time.time() * 1000) % 100000}.mid"
        shutil.copy(src["path"], dst)
        new_path = str(dst.resolve())
    return db.duplicate_composition(comp_id, new_midi_path=new_path)


@app.delete("/api/compositions/{comp_id}")
def delete_composition_api(comp_id: int):
    ok, mp, wp = db.delete_composition(comp_id)
    if not ok:
        raise HTTPException(404, "Composition not found.")
    for raw_p, base_d in ((mp, music.OUTPUTS), (wp, music.AUDIO)):
        resolved = _resolve_existing_path(raw_p, base_d)
        if resolved:
            try:
                _resolve_inside(base_d, resolved).unlink(missing_ok=True)
            except HTTPException:
                pass
    return {"ok": True}


@app.get("/api/compositions/{comp_id}/versions")
def list_versions_api(comp_id: int):
    return {"versions": db.list_versions(comp_id)}


@app.post("/api/compositions/{comp_id}/versions/{version_id}/restore")
def restore_version_api(comp_id: int, version_id: int):
    res = db.restore_version(comp_id, version_id)
    if not res:
        raise HTTPException(404, "Version not found.")
    res["versions"] = db.list_versions(comp_id)
    return res


@app.post("/api/studio/regenerate")
def regenerate_api(req: RegenerateReq):
    if not req.comp_data:
        raise HTTPException(400, "No active composition supplied.")
    ckpt, _ = _resolve_model_ckpt(req.model_id)
    updated = regenerate_target(
        comp=req.comp_data,
        target_track_id=req.target_track_id,
        target_section_id=req.target_section_id,
        creativity=req.creativity,
        variation=req.variation,
        consistency=req.consistency,
        model_ckpt=ckpt,
        seed=req.seed,
    )
    return {"composition": updated}


@app.post("/api/studio/transform")
def transform_api(req: TransformReq):
    if not req.comp_data:
        raise HTTPException(400, "No active composition supplied.")
    if req.action not in ("transpose", "quantize", "humanize"):
        raise HTTPException(400, "Unknown transform action.")
    updated = transform_composition(req.comp_data, req.action, req.semitones, req.grid)
    return {"composition": updated}


@app.post("/api/studio/metrics")
def metrics_api(payload: dict[str, Any]):
    return {
        "metrics": evaluate_composition(payload),
        "waveform": compute_waveform_from_composition(payload, bins=120),
    }


# ---------- Exports (MIDI & WAV, Full & Per-Track) ----------
@app.get("/api/compositions/{comp_id}/export/midi")
def export_comp_midi(comp_id: int, track_id: str | None = Query(default=None)):
    rec = db.get_composition(comp_id, include_data=True)
    if not rec:
        raise HTTPException(404, "Composition not found.")
    if rec.get("data"):
        slug = _safe_filename(rec["title"], "")
        suffix = f"-{track_id}" if track_id else ""
        tmp = music.EXPORTS / f"{slug}{suffix}.mid"
        composition_to_midi(rec["data"], tmp, track_id=track_id)
        return FileResponse(str(tmp), media_type="audio/midi", filename=f"{slug}{suffix}.mid")
    if rec.get("path") and Path(rec["path"]).exists():
        return FileResponse(rec["path"], media_type="audio/midi", filename=f"{_safe_filename(rec['title'], '.mid')}")
    raise HTTPException(404, "MIDI file missing.")


@app.get("/api/compositions/{comp_id}/export/wav")
def export_comp_wav(comp_id: int, track_id: str | None = Query(default=None)):
    rec = db.get_composition(comp_id, include_data=True)
    if not rec:
        raise HTTPException(404, "Composition not found.")
    comp = rec.get("data")
    if not comp and rec.get("path") and Path(rec["path"]).exists():
        comp = midi_to_composition(rec["path"], title=rec["title"])
    if not comp:
        raise HTTPException(404, "Composition notes not found.")
    slug = _safe_filename(rec["title"], "")
    suffix = f"-{track_id}" if track_id else ""
    out_wav = music.AUDIO / f"{slug}{suffix}.wav"
    data = render_composition_wav(comp, out_path=out_wav, sr=44100, track_id=track_id)
    if not track_id:
        db.update_composition(comp_id, wav_path=str(out_wav.resolve()), save_version=False)
    return Response(
        content=data,
        media_type="audio/wav",
        headers={"Content-Disposition": f'attachment; filename="{slug}{suffix}.wav"'},
    )


class LiveExportReq(BaseModel):
    comp_data: dict[str, Any]
    track_id: str | None = None


@app.post("/api/studio/export/midi")
def export_live_midi(req: LiveExportReq):
    slug = _safe_filename(req.comp_data.get("title", "composition"), "")
    suffix = f"-{req.track_id}" if req.track_id else ""
    tmp = music.EXPORTS / f"{slug}{suffix}.mid"
    composition_to_midi(req.comp_data, tmp, track_id=req.track_id)
    return Response(
        content=tmp.read_bytes(),
        media_type="audio/midi",
        headers={"Content-Disposition": f'attachment; filename="{slug}{suffix}.mid"'},
    )


@app.post("/api/studio/export/wav")
def export_live_wav(req: LiveExportReq):
    slug = _safe_filename(req.comp_data.get("title", "composition"), "")
    suffix = f"-{req.track_id}" if req.track_id else ""
    data = render_composition_wav(req.comp_data, sr=44100, track_id=req.track_id)
    return Response(
        content=data,
        media_type="audio/wav",
        headers={"Content-Disposition": f'attachment; filename="{slug}{suffix}.wav"'},
    )


# ---------- Static Web DAW ----------
if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/")
def serve_index():
    index_file = WEB_DIR / "index.html"
    if not index_file.exists():
        return JSONResponse({"message": "Violet Room API running. Web UI not found."})
    return FileResponse(str(index_file))
