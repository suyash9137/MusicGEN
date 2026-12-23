"""PostgreSQL + SQLAlchemy 2.0 persistence layer with additive schema migration and full CRUD.

Preserves all original Violet Room tables/functions (Composition, engine, add, recent, count).
Connects to PostgreSQL via DATABASE_URL first; falls back gracefully to local SQLite ONLY when
PostgreSQL is unreachable and LOCAL_DB_FALLBACK != "0", reporting active backend clearly.
"""
from __future__ import annotations

import json
import logging
import os
import re
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    desc,
    func,
    inspect,
    or_,
    select,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

load_dotenv()
logger = logging.getLogger("violet_room.db")


class Base(DeclarativeBase):
    pass


class Composition(Base):
    __tablename__ = "compositions"
    # Original v1 columns preserved identically
    id: Mapped[int] = mapped_column(primary_key=True)
    title: Mapped[str] = mapped_column(String(200))
    path: Mapped[str] = mapped_column(Text, default="")
    model: Mapped[str] = mapped_column(String(200), default="Theory+AI Hybrid")
    length: Mapped[int] = mapped_column(Integer, default=0)
    temperature: Mapped[float] = mapped_column(Float, default=0.9)
    tempo: Mapped[int] = mapped_column(Integer, default=110)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    # Upgraded v1069 columns
    genre: Mapped[str | None] = mapped_column(String(64), default="Synthwave", nullable=True)
    mood: Mapped[str | None] = mapped_column(String(64), default="Dreamy", nullable=True)
    key_sig: Mapped[str | None] = mapped_column(String(16), default="C", nullable=True)
    scale: Mapped[str | None] = mapped_column(String(32), default="minor", nullable=True)
    structure: Mapped[str | None] = mapped_column(String(64), default="Standard Song", nullable=True)
    complexity: Mapped[float | None] = mapped_column(Float, default=0.65, nullable=True)
    consistency: Mapped[float | None] = mapped_column(Float, default=0.78, nullable=True)
    variation: Mapped[float | None] = mapped_column(Float, default=0.45, nullable=True)
    total_bars: Mapped[int | None] = mapped_column(Integer, default=16, nullable=True)
    data_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    wav_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    waveform_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    metrics_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    tags: Mapped[str | None] = mapped_column(String(255), default="", nullable=True)
    notes_text: Mapped[str | None] = mapped_column(Text, default="", nullable=True)
    is_favorite: Mapped[bool | None] = mapped_column(Boolean, default=False, nullable=True)
    version: Mapped[int | None] = mapped_column(Integer, default=1, nullable=True)
    parent_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    source_midi: Mapped[str | None] = mapped_column(String(255), nullable=True)
    updated_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


class CompositionVersion(Base):
    __tablename__ = "composition_versions"
    id: Mapped[int] = mapped_column(primary_key=True)
    composition_id: Mapped[int] = mapped_column(ForeignKey("compositions.id", ondelete="CASCADE"), index=True)
    version_num: Mapped[int] = mapped_column(Integer, default=1)
    label: Mapped[str] = mapped_column(String(120), default="Saved version")
    midi_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    data_json: Mapped[str] = mapped_column(Text)
    tempo: Mapped[int] = mapped_column(Integer, default=110)
    key_sig: Mapped[str] = mapped_column(String(16), default="C")
    scale: Mapped[str] = mapped_column(String(32), default="minor")
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class Dataset(Base):
    __tablename__ = "datasets"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(120), unique=True)
    description: Mapped[str | None] = mapped_column(Text, default="")
    genre: Mapped[str | None] = mapped_column(String(64), default="Mixed")
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class DatasetFile(Base):
    __tablename__ = "dataset_files"
    id: Mapped[int] = mapped_column(primary_key=True)
    dataset_id: Mapped[int | None] = mapped_column(ForeignKey("datasets.id", ondelete="SET NULL"), nullable=True, index=True)
    filename: Mapped[str] = mapped_column(String(255))
    stored_path: Mapped[str] = mapped_column(Text, unique=True)
    file_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    size_bytes: Mapped[int] = mapped_column(Integer, default=0)
    note_count: Mapped[int] = mapped_column(Integer, default=0)
    track_count: Mapped[int] = mapped_column(Integer, default=0)
    duration_sec: Mapped[float] = mapped_column(Float, default=0.0)
    bpm: Mapped[float] = mapped_column(Float, default=120.0)
    key_sig: Mapped[str] = mapped_column(String(16), default="C")
    scale: Mapped[str] = mapped_column(String(32), default="major")
    roles_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    stats_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class TrainedModel(Base):
    __tablename__ = "trained_models"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(160))
    filename: Mapped[str] = mapped_column(String(255), unique=True)
    arch: Mapped[str] = mapped_column(String(40), default="transformer")
    size_preset: Mapped[str] = mapped_column(String(32), default="balanced")
    dataset_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    dataset_files_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    hyperparams_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    history_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    metrics_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    final_train_loss: Mapped[float | None] = mapped_column(Float, nullable=True)
    final_val_loss: Mapped[float | None] = mapped_column(Float, nullable=True)
    best_val_loss: Mapped[float | None] = mapped_column(Float, nullable=True)
    perplexity: Mapped[float | None] = mapped_column(Float, nullable=True)
    epochs_completed: Mapped[int] = mapped_column(Integer, default=0)
    vocab_size: Mapped[int] = mapped_column(Integer, default=0)
    param_count: Mapped[int] = mapped_column(Integer, default=0)
    notes: Mapped[str | None] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class TrainingRun(Base):
    __tablename__ = "training_runs"
    id: Mapped[int] = mapped_column(primary_key=True)
    model_name: Mapped[str] = mapped_column(String(160))
    status: Mapped[str] = mapped_column(String(32), default="running")  # running|completed|failed|cancelled
    arch: Mapped[str] = mapped_column(String(40), default="transformer")
    config_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    history_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    current_epoch: Mapped[int] = mapped_column(Integer, default=0)
    total_epochs: Mapped[int] = mapped_column(Integer, default=20)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    finished_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


_BACKEND_INFO: dict[str, Any] = {
    "engine": "unknown",
    "connected": False,
    "url_masked": "",
    "fallback_reason": None,
}


def _is_production() -> bool:
    return os.getenv("APP_ENV", "").lower() == "production" or bool(os.getenv("RENDER"))


def normalize_database_url(raw_url: str) -> str:
    """Normalize Render/Neon/Supabase postgres:// and postgresql:// URLs for psycopg v3."""
    url = raw_url.strip()
    if url.startswith("postgres://"):
        url = "postgresql+psycopg://" + url[len("postgres://"):]
    elif url.startswith("postgresql://"):
        url = "postgresql+psycopg://" + url[len("postgresql://"):]
    return url


def _mask_url(url: str) -> str:
    return re.sub(r"://([^:]+):([^@]+)@", r"://\1:****@", url)


def _sync_additive_columns(eng) -> None:
    """Safely add new v1069 columns to an existing v1 `compositions` table if missing."""
    try:
        insp = inspect(eng)
        if "compositions" not in insp.get_table_names():
            return
        existing = {c["name"] for c in insp.get_columns("compositions")}
        is_pg = eng.dialect.name == "postgresql"
        col_defs = [
            ("genre", "VARCHAR(64)"),
            ("mood", "VARCHAR(64)"),
            ("key_sig", "VARCHAR(16)"),
            ("scale", "VARCHAR(32)"),
            ("structure", "VARCHAR(64)"),
            ("complexity", "FLOAT"),
            ("consistency", "FLOAT"),
            ("variation", "FLOAT"),
            ("total_bars", "INTEGER"),
            ("data_json", "TEXT"),
            ("wav_path", "TEXT"),
            ("waveform_json", "TEXT"),
            ("metrics_json", "TEXT"),
            ("tags", "VARCHAR(255)"),
            ("notes_text", "TEXT"),
            ("is_favorite", "BOOLEAN" if is_pg else "INTEGER"),
            ("version", "INTEGER"),
            ("parent_id", "INTEGER"),
            ("source_midi", "VARCHAR(255)"),
            ("updated_at", "TIMESTAMP" if is_pg else "DATETIME"),
        ]
        with eng.begin() as conn:
            for col_name, col_type in col_defs:
                if col_name not in existing:
                    conn.execute(text(f"ALTER TABLE compositions ADD COLUMN {col_name} {col_type}"))
    except Exception as e:
        logger.warning("Additive column sync skipped: %s", e)


@lru_cache(maxsize=1)
def engine():
    raw_url = os.getenv("DATABASE_URL", "").strip()
    prod = _is_production()
    allow_fallback = os.getenv("LOCAL_DB_FALLBACK", "0" if prod else "1") != "0"

    if not raw_url:
        if prod and not allow_fallback:
            _BACKEND_INFO.update({
                "engine": "postgresql",
                "connected": False,
                "url_masked": "",
                "fallback_reason": "DATABASE_URL is not set",
            })
            raise RuntimeError("DATABASE_URL must be configured in production (or set LOCAL_DB_FALLBACK=1).")
        if not allow_fallback:
            raise RuntimeError("DATABASE_URL is not set and LOCAL_DB_FALLBACK=0.")
        url = ""
    else:
        url = normalize_database_url(raw_url)

    if url:
        try:
            is_pg = url.startswith("postgresql")
            kw: dict[str, Any] = {"pool_pre_ping": True}
            if is_pg:
                kw["connect_args"] = {"connect_timeout": 5}
                kw["pool_recycle"] = 300
                kw["pool_size"] = 5
                kw["max_overflow"] = 5
            elif url.startswith("sqlite"):
                kw["connect_args"] = {"check_same_thread": False}
            eng = create_engine(url, **kw)
            with eng.connect() as conn:
                conn.execute(text("SELECT 1"))
            Base.metadata.create_all(eng)
            _sync_additive_columns(eng)
            _BACKEND_INFO.update({
                "engine": eng.dialect.name,
                "connected": True,
                "url_masked": _mask_url(url),
                "fallback_reason": None,
            })
            return eng
        except Exception as e:
            if not allow_fallback or url.startswith("sqlite"):
                _BACKEND_INFO.update({
                    "engine": "postgresql" if url.startswith("postgresql") else "sqlite",
                    "connected": False,
                    "url_masked": _mask_url(url),
                    "fallback_reason": f"Database connection failed ({type(e).__name__})",
                })
                logger.error("Database connection failed (%s).", type(e).__name__)
                raise
            logger.warning("PostgreSQL unreachable (%s). Falling back to local SQLite.", type(e).__name__)

    data_dir = Path(os.getenv("DATA_DIR", "data"))
    data_dir.mkdir(parents=True, exist_ok=True)
    sqlite_path = (data_dir / "violet_room.db").resolve()
    fb_url = f"sqlite:///{sqlite_path.as_posix()}"
    if prod:
        logger.warning("Running on SQLite in production; configure DATABASE_URL for durable storage.")
    else:
        logger.info("Using local SQLite store at %s", sqlite_path)
    eng = create_engine(fb_url, connect_args={"check_same_thread": False})
    Base.metadata.create_all(eng)
    _sync_additive_columns(eng)
    _BACKEND_INFO.update({
        "engine": "sqlite",
        "connected": True,
        "url_masked": str(sqlite_path),
        "fallback_reason": "Using local SQLite fallback" if raw_url else "DATABASE_URL not set",
    })
    return eng


def public_backend_info() -> dict[str, Any]:
    """Safe DB status payload for API responses — never exposes URLs, paths, or credentials."""
    info = backend_info()
    return {
        "engine": info["engine"],
        "connected": bool(info["connected"]),
    }


def backend_info() -> dict[str, Any]:
    if not _BACKEND_INFO["connected"]:
        try:
            engine()
        except Exception:
            pass
    return dict(_BACKEND_INFO)


def reset_engine_cache() -> None:
    engine.cache_clear()


# ---------- JSON helpers ----------
def _jload(raw: str | None, default: Any = None) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except Exception:
        return default


def _jdumps(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"))


def serialize_composition(c: Composition, include_data: bool = False) -> dict[str, Any]:
    d = {
        "id": c.id,
        "title": c.title,
        "path": c.path,
        "wav_path": c.wav_path,
        "model": c.model,
        "length": c.length,
        "temperature": c.temperature,
        "tempo": c.tempo,
        "genre": c.genre or "Custom",
        "mood": c.mood or "Dreamy",
        "key_sig": c.key_sig or "C",
        "scale": c.scale or "minor",
        "structure": c.structure or "Standard Song",
        "complexity": c.complexity if c.complexity is not None else 0.65,
        "consistency": c.consistency if c.consistency is not None else 0.78,
        "variation": c.variation if c.variation is not None else 0.45,
        "total_bars": c.total_bars or 0,
        "waveform": _jload(c.waveform_json, []),
        "metrics": _jload(c.metrics_json, {}),
        "tags": c.tags or "",
        "notes_text": c.notes_text or "",
        "is_favorite": bool(c.is_favorite),
        "version": c.version or 1,
        "parent_id": c.parent_id,
        "source_midi": c.source_midi,
        "created_at": c.created_at.isoformat() if c.created_at else None,
        "updated_at": c.updated_at.isoformat() if c.updated_at else (c.created_at.isoformat() if c.created_at else None),
    }
    if include_data:
        d["data"] = _jload(c.data_json, None)
    return d


# ---------- Legacy v1 compatible functions ----------
def add(**fields) -> Composition:
    with Session(engine()) as s:
        row = Composition(**fields)
        s.add(row)
        s.commit()
        s.refresh(row)
        return row


def recent(limit: int = 100) -> list[Composition]:
    with Session(engine()) as s:
        return list(s.scalars(select(Composition).order_by(Composition.id.desc()).limit(limit)))


def count() -> int:
    with Session(engine()) as s:
        return int(s.scalar(select(func.count(Composition.id))) or 0)


# ---------- Compositions CRUD & Versions ----------
def create_composition(comp_data: dict[str, Any], midi_path: str, wav_path: str | None = None,
                       model_name: str = "Theory+AI Hybrid", tags: str = "", notes_text: str = "") -> dict[str, Any]:
    total_notes = sum(len(t.get("notes", [])) for t in comp_data.get("tracks", []))
    with Session(engine()) as s:
        row = Composition(
            title=comp_data.get("title", "Untitled Composition"),
            path=str(midi_path),
            wav_path=str(wav_path) if wav_path else None,
            model=model_name,
            length=total_notes,
            temperature=float(comp_data.get("creativity", 0.9)),
            tempo=int(comp_data.get("bpm", 110)),
            genre=comp_data.get("genre", "Synthwave"),
            mood=comp_data.get("mood", "Dreamy"),
            key_sig=comp_data.get("key", "C"),
            scale=comp_data.get("scale", "minor"),
            structure=comp_data.get("structure", "Standard Song"),
            complexity=float(comp_data.get("complexity", 0.65)),
            consistency=float(comp_data.get("consistency", 0.78)),
            variation=float(comp_data.get("variation", 0.45)),
            total_bars=int(comp_data.get("total_bars", 0)),
            data_json=_jdumps(comp_data),
            waveform_json=_jdumps(comp_data.get("waveform", [])),
            metrics_json=_jdumps(comp_data.get("metrics", {})),
            tags=tags,
            notes_text=notes_text,
            is_favorite=False,
            version=1,
            source_midi=comp_data.get("source_midi"),
            updated_at=datetime.now(UTC),
        )
        s.add(row)
        s.commit()
        s.refresh(row)
        ver = CompositionVersion(
            composition_id=row.id,
            version_num=1,
            label="Initial creation",
            midi_path=str(midi_path),
            data_json=row.data_json or "{}",
            tempo=row.tempo,
            key_sig=row.key_sig or "C",
            scale=row.scale or "minor",
        )
        s.add(ver)
        s.commit()
        return serialize_composition(row, include_data=True)


def get_composition(comp_id: int, include_data: bool = True) -> dict[str, Any] | None:
    with Session(engine()) as s:
        row = s.get(Composition, comp_id)
        return serialize_composition(row, include_data=include_data) if row else None


def list_compositions(search: str = "", genre: str = "", mood: str = "",
                      key_sig: str = "", favorites_only: bool = False,
                      sort: str = "newest", limit: int = 200) -> list[dict[str, Any]]:
    with Session(engine()) as s:
        q = select(Composition)
        if search.strip():
            term = f"%{search.strip()}%"
            q = q.where(or_(
                Composition.title.ilike(term),
                Composition.tags.ilike(term),
                Composition.genre.ilike(term),
                Composition.mood.ilike(term),
                Composition.model.ilike(term),
            ))
        if genre and genre != "All":
            q = q.where(Composition.genre == genre)
        if mood and mood != "All":
            q = q.where(Composition.mood == mood)
        if key_sig and key_sig != "All":
            q = q.where(Composition.key_sig == key_sig)
        if favorites_only:
            q = q.where(Composition.is_favorite == True)  # noqa: E712

        if sort == "title":
            q = q.order_by(Composition.title.asc())
        elif sort == "tempo_desc":
            q = q.order_by(desc(Composition.tempo))
        elif sort == "oldest":
            q = q.order_by(Composition.id.asc())
        else:
            q = q.order_by(desc(Composition.id))

        rows = list(s.scalars(q.limit(limit)))
        return [serialize_composition(r, include_data=False) for r in rows]


def update_composition(comp_id: int, comp_data: dict[str, Any] | None = None,
                       midi_path: str | None = None, wav_path: str | None = None,
                       title: str | None = None, tags: str | None = None,
                       notes_text: str | None = None, is_favorite: bool | None = None,
                       save_version: bool = False, version_label: str = "Edited snapshot") -> dict[str, Any] | None:
    with Session(engine()) as s:
        row = s.get(Composition, comp_id)
        if not row:
            return None
        if title is not None:
            row.title = title.strip() or row.title
        if tags is not None:
            row.tags = tags
        if notes_text is not None:
            row.notes_text = notes_text
        if is_favorite is not None:
            row.is_favorite = bool(is_favorite)
        if midi_path is not None:
            row.path = str(midi_path)
        if wav_path is not None:
            row.wav_path = str(wav_path)
        if comp_data is not None:
            row.data_json = _jdumps(comp_data)
            row.tempo = int(comp_data.get("bpm", row.tempo))
            row.key_sig = comp_data.get("key", row.key_sig)
            row.scale = comp_data.get("scale", row.scale)
            row.genre = comp_data.get("genre", row.genre)
            row.mood = comp_data.get("mood", row.mood)
            row.total_bars = int(comp_data.get("total_bars", row.total_bars or 0))
            row.length = sum(len(t.get("notes", [])) for t in comp_data.get("tracks", []))
            if "waveform" in comp_data:
                row.waveform_json = _jdumps(comp_data["waveform"])
            if "metrics" in comp_data:
                row.metrics_json = _jdumps(comp_data["metrics"])
        row.updated_at = datetime.now(UTC)
        if save_version:
            row.version = (row.version or 1) + 1
            s.add(CompositionVersion(
                composition_id=row.id,
                version_num=row.version,
                label=version_label,
                midi_path=row.path,
                data_json=row.data_json or "{}",
                tempo=row.tempo,
                key_sig=row.key_sig or "C",
                scale=row.scale or "minor",
            ))
        s.commit()
        s.refresh(row)
        return serialize_composition(row, include_data=True)


def duplicate_composition(comp_id: int, new_midi_path: str | None = None) -> dict[str, Any] | None:
    with Session(engine()) as s:
        src = s.get(Composition, comp_id)
        if not src:
            return None
        dup = Composition(
            title=f"{src.title} (Copy)",
            path=new_midi_path or src.path,
            wav_path=None,
            model=src.model,
            length=src.length,
            temperature=src.temperature,
            tempo=src.tempo,
            genre=src.genre,
            mood=src.mood,
            key_sig=src.key_sig,
            scale=src.scale,
            structure=src.structure,
            complexity=src.complexity,
            consistency=src.consistency,
            variation=src.variation,
            total_bars=src.total_bars,
            data_json=src.data_json,
            waveform_json=src.waveform_json,
            metrics_json=src.metrics_json,
            tags=src.tags,
            notes_text=src.notes_text,
            is_favorite=False,
            version=1,
            parent_id=src.id,
            source_midi=src.source_midi,
            updated_at=datetime.now(UTC),
        )
        s.add(dup)
        s.commit()
        s.refresh(dup)
        if dup.data_json:
            s.add(CompositionVersion(
                composition_id=dup.id, version_num=1, label=f"Duplicated from #{src.id}",
                midi_path=dup.path, data_json=dup.data_json, tempo=dup.tempo,
                key_sig=dup.key_sig or "C", scale=dup.scale or "minor",
            ))
            s.commit()
        return serialize_composition(dup, include_data=True)


def delete_composition(comp_id: int) -> tuple[bool, str | None, str | None]:
    with Session(engine()) as s:
        row = s.get(Composition, comp_id)
        if not row:
            return False, None, None
        mpath, wpath = row.path, row.wav_path
        # Also remove versions explicitly for SQLite without PRAGMA foreign_keys
        for v in s.scalars(select(CompositionVersion).where(CompositionVersion.composition_id == comp_id)):
            s.delete(v)
        s.delete(row)
        s.commit()
        return True, mpath, wpath


def list_versions(comp_id: int) -> list[dict[str, Any]]:
    with Session(engine()) as s:
        rows = list(s.scalars(
            select(CompositionVersion)
            .where(CompositionVersion.composition_id == comp_id)
            .order_by(desc(CompositionVersion.version_num))
        ))
        return [
            {
                "id": v.id,
                "composition_id": v.composition_id,
                "version_num": v.version_num,
                "label": v.label,
                "tempo": v.tempo,
                "key_sig": v.key_sig,
                "scale": v.scale,
                "created_at": v.created_at.isoformat() if v.created_at else None,
            }
            for v in rows
        ]


def restore_version(comp_id: int, version_id: int) -> dict[str, Any] | None:
    with Session(engine()) as s:
        row = s.get(Composition, comp_id)
        ver = s.get(CompositionVersion, version_id)
        if not row or not ver or ver.composition_id != comp_id:
            return None
        data = _jload(ver.data_json, None)
        if not data:
            return None
        row.data_json = ver.data_json
        row.tempo = ver.tempo
        row.key_sig = ver.key_sig
        row.scale = ver.scale
        row.total_bars = int(data.get("total_bars", row.total_bars or 0))
        row.length = sum(len(t.get("notes", [])) for t in data.get("tracks", []))
        row.version = (row.version or 1) + 1
        row.updated_at = datetime.now(UTC)
        s.add(CompositionVersion(
            composition_id=row.id, version_num=row.version,
            label=f"Restored v{ver.version_num}",
            midi_path=row.path, data_json=row.data_json,
            tempo=row.tempo, key_sig=row.key_sig or "C", scale=row.scale or "minor",
        ))
        s.commit()
        s.refresh(row)
        return serialize_composition(row, include_data=True)


# ---------- Datasets & Dataset Files ----------
def list_datasets() -> list[dict[str, Any]]:
    with Session(engine()) as s:
        ds_rows = list(s.scalars(select(Dataset).order_by(Dataset.id.desc())))
        out = []
        for d in ds_rows:
            cnt = int(s.scalar(select(func.count(DatasetFile.id)).where(DatasetFile.dataset_id == d.id)) or 0)
            notes = int(s.scalar(select(func.coalesce(func.sum(DatasetFile.note_count), 0)).where(DatasetFile.dataset_id == d.id)) or 0)
            out.append({
                "id": d.id, "name": d.name, "description": d.description or "",
                "genre": d.genre or "Mixed", "file_count": cnt, "total_notes": notes,
                "created_at": d.created_at.isoformat() if d.created_at else None,
            })
        return out


def create_dataset(name: str, description: str = "", genre: str = "Mixed") -> dict[str, Any]:
    with Session(engine()) as s:
        existing = s.scalar(select(Dataset).where(Dataset.name == name.strip()))
        if existing:
            raise ValueError(f"Dataset '{name}' already exists.")
        d = Dataset(name=name.strip(), description=description.strip(), genre=genre)
        s.add(d)
        s.commit()
        s.refresh(d)
        return {"id": d.id, "name": d.name, "description": d.description, "genre": d.genre, "file_count": 0, "total_notes": 0}


def delete_dataset(dataset_id: int) -> bool:
    with Session(engine()) as s:
        d = s.get(Dataset, dataset_id)
        if not d:
            return False
        for f in s.scalars(select(DatasetFile).where(DatasetFile.dataset_id == dataset_id)):
            f.dataset_id = None
        s.delete(d)
        s.commit()
        return True


def upsert_dataset_file(filename: str, stored_path: str, file_hash: str, size_bytes: int,
                        info: dict[str, Any], dataset_id: int | None = None) -> dict[str, Any]:
    with Session(engine()) as s:
        row = s.scalar(select(DatasetFile).where(DatasetFile.stored_path == str(stored_path)))
        if row is None:
            row = DatasetFile(filename=filename, stored_path=str(stored_path))
            s.add(row)
        row.filename = filename
        row.dataset_id = dataset_id
        row.file_hash = file_hash
        row.size_bytes = size_bytes
        row.note_count = int(info.get("note_count", 0))
        row.track_count = int(info.get("track_count", 0))
        row.duration_sec = float(info.get("duration_sec", 0.0))
        row.bpm = float(info.get("bpm", 120.0))
        row.key_sig = info.get("key_sig", "C")
        row.scale = info.get("scale", "major")
        row.roles_json = _jdumps(info.get("roles", []))
        row.stats_json = _jdumps(info)
        s.commit()
        s.refresh(row)
        return _serialize_dataset_file(row)


def _serialize_dataset_file(r: DatasetFile) -> dict[str, Any]:
    return {
        "id": r.id,
        "dataset_id": r.dataset_id,
        "filename": r.filename,
        "stored_path": r.stored_path,
        "size_bytes": r.size_bytes,
        "note_count": r.note_count,
        "track_count": r.track_count,
        "duration_sec": r.duration_sec,
        "bpm": r.bpm,
        "key_sig": r.key_sig,
        "scale": r.scale,
        "roles": _jload(r.roles_json, []),
        "stats": _jload(r.stats_json, {}),
        "created_at": r.created_at.isoformat() if r.created_at else None,
    }


def list_dataset_files(dataset_id: int | None = None) -> list[dict[str, Any]]:
    with Session(engine()) as s:
        q = select(DatasetFile).order_by(desc(DatasetFile.id))
        if dataset_id is not None:
            q = q.where(DatasetFile.dataset_id == dataset_id)
        return [_serialize_dataset_file(r) for r in s.scalars(q)]


def get_dataset_file(file_id: int) -> dict[str, Any] | None:
    with Session(engine()) as s:
        r = s.get(DatasetFile, file_id)
        return _serialize_dataset_file(r) if r else None


def assign_file_dataset(file_id: int, dataset_id: int | None) -> dict[str, Any] | None:
    with Session(engine()) as s:
        r = s.get(DatasetFile, file_id)
        if not r:
            return None
        r.dataset_id = dataset_id
        s.commit()
        s.refresh(r)
        return _serialize_dataset_file(r)


def delete_dataset_file(file_id: int) -> tuple[bool, str | None]:
    with Session(engine()) as s:
        r = s.get(DatasetFile, file_id)
        if not r:
            return False, None
        sp = r.stored_path
        s.delete(r)
        s.commit()
        return True, sp


# ---------- Trained Models & Training Runs ----------
def register_model(
    name: str,
    filename: str,
    ckpt: dict[str, Any],
    history: list[dict[str, Any]],
    hyperparams: dict[str, Any],
    metrics: dict[str, Any] | None = None,
    dataset_id: int | None = None,
    notes: str = "",
) -> dict[str, Any]:
    with Session(engine()) as s:
        row = TrainedModel(
            name=name,
            filename=filename,
            arch=ckpt.get("arch", "transformer"),
            size_preset=ckpt.get("size_preset", "balanced"),
            dataset_id=dataset_id,
            dataset_files_json=_jdumps(ckpt.get("train_files", [])),
            hyperparams_json=_jdumps(hyperparams),
            history_json=_jdumps(history),
            metrics_json=_jdumps(metrics or {}),
            final_train_loss=ckpt.get("final_train_loss"),
            final_val_loss=ckpt.get("final_val_loss"),
            best_val_loss=ckpt.get("best_val_loss"),
            perplexity=ckpt.get("perplexity"),
            epochs_completed=int(ckpt.get("epochs_completed", len(history))),
            vocab_size=int(ckpt.get("vocab_size", 0)),
            param_count=int(ckpt.get("param_count", 0)),
            notes=notes,
        )
        s.add(row)
        s.commit()
        s.refresh(row)
        return _serialize_model(row)


def _serialize_model(m: TrainedModel) -> dict[str, Any]:
    return {
        "id": m.id,
        "name": m.name,
        "filename": m.filename,
        "arch": m.arch,
        "size_preset": m.size_preset,
        "dataset_id": m.dataset_id,
        "dataset_files": _jload(m.dataset_files_json, []),
        "hyperparams": _jload(m.hyperparams_json, {}),
        "history": _jload(m.history_json, []),
        "metrics": _jload(m.metrics_json, {}),
        "final_train_loss": m.final_train_loss,
        "final_val_loss": m.final_val_loss,
        "best_val_loss": m.best_val_loss,
        "perplexity": m.perplexity,
        "epochs_completed": m.epochs_completed,
        "vocab_size": m.vocab_size,
        "param_count": m.param_count,
        "notes": m.notes or "",
        "created_at": m.created_at.isoformat() if m.created_at else None,
    }


def list_models() -> list[dict[str, Any]]:
    with Session(engine()) as s:
        return [_serialize_model(m) for m in s.scalars(select(TrainedModel).order_by(desc(TrainedModel.id)))]


def get_model_record(model_id: int) -> dict[str, Any] | None:
    with Session(engine()) as s:
        m = s.get(TrainedModel, model_id)
        return _serialize_model(m) if m else None


def delete_model_record(model_id: int) -> tuple[bool, str | None]:
    with Session(engine()) as s:
        m = s.get(TrainedModel, model_id)
        if not m:
            return False, None
        fn = m.filename
        s.delete(m)
        s.commit()
        return True, fn


def create_training_run(model_name: str, arch: str, config: dict[str, Any], total_epochs: int) -> int:
    with Session(engine()) as s:
        r = TrainingRun(
            model_name=model_name, status="running", arch=arch,
            config_json=_jdumps(config), history_json="[]",
            progress=0.0, current_epoch=0, total_epochs=total_epochs,
        )
        s.add(r)
        s.commit()
        s.refresh(r)
        return r.id


def update_training_run(run_id: int, status: str | None = None, progress: float | None = None,
                        current_epoch: int | None = None, history: list[dict[str, Any]] | None = None,
                        error_message: str | None = None) -> None:
    with Session(engine()) as s:
        r = s.get(TrainingRun, run_id)
        if not r:
            return
        if status is not None:
            r.status = status
            if status in ("completed", "failed", "cancelled"):
                r.finished_at = datetime.now(UTC)
        if progress is not None:
            r.progress = float(progress)
        if current_epoch is not None:
            r.current_epoch = int(current_epoch)
        if history is not None:
            r.history_json = _jdumps(history)
        if error_message is not None:
            r.error_message = error_message
        s.commit()


def list_training_runs(limit: int = 20) -> list[dict[str, Any]]:
    with Session(engine()) as s:
        rows = list(s.scalars(select(TrainingRun).order_by(desc(TrainingRun.id)).limit(limit)))
        return [
            {
                "id": r.id, "model_name": r.model_name, "status": r.status,
                "arch": r.arch, "progress": r.progress,
                "current_epoch": r.current_epoch, "total_epochs": r.total_epochs,
                "error_message": r.error_message,
                "history": _jload(r.history_json, []),
                "started_at": r.started_at.isoformat() if r.started_at else None,
                "finished_at": r.finished_at.isoformat() if r.finished_at else None,
            }
            for r in rows
        ]
