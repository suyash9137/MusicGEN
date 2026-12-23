"""Violet Room — Upgraded Streamlit interface sharing the full core AI engine & DB.

Note: For the full interactive 60fps Canvas Piano Roll DAW, launch `python run.py` (FastAPI + Web DAW).
This Streamlit app preserves full `streamlit run app.py` compatibility with elevated styling and features.
"""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

import streamlit as st

import db
import music
from core.composer import continue_composition, generate_composition
from core.midi_io import composition_to_midi, file_sha256, inspect_midi, midi_to_composition, render_svg_piano_roll
from core.model import load_checkpoint, save_checkpoint, train_model
from core.synth import render_composition_wav
from core.theory import GENRES, MOODS, NOTE_NAMES, SCALES, STRUCTURE_TEMPLATES

st.set_page_config(page_title="Violet Room Studio", page_icon="🎹", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');
.stApp{background:radial-gradient(ellipse 65% 40% at 80% -10%, rgba(139,92,246,.16), transparent), #0b0c10; color:#eef0f6; font-family:'Inter',sans-serif}
[data-testid="stSidebar"]{background:#11131a; border-right:1px solid #252a39}
[data-testid="stHeader"]{background:transparent}
h1,h2,h3,.brand{font-family:'Space Grotesk',sans-serif!important; letter-spacing:-.025em}
.brand{font-size:1.45rem; font-weight:700; background:linear-gradient(90deg,#c4b5fd,#38bdf8); -webkit-background-clip:text; -webkit-text-fill-color:transparent; margin-bottom:1rem}
.stButton button,.stDownloadButton button{border-radius:8px; border:1px solid #363d54; background:#1c202c; color:#eef0f6}
.stButton button[kind="primary"]{background:linear-gradient(135deg,#8b5cf6,#6d28d9); border-color:#a78bfa; color:#fff}
.roll{display:block; border-radius:10px; border:1px solid #252a39; margin:.5rem 0 1rem; background:#0d0f15}
.stats{display:grid; grid-template-columns:repeat(4,1fr); gap:14px; margin:1rem 0 1.8rem}
.stat{background:#151821; border:1px solid #252a39; border-radius:12px; padding:1rem 1.2rem}
.stat b{display:block; font:700 1.9rem 'JetBrains Mono'; color:#a78bfa}
.stat span{color:#9ba3b8; font-size:.82rem}
</style>""", unsafe_allow_html=True)

def midi_files():
    return sorted(p for p in music.UPLOADS.iterdir() if p.suffix.lower() in (".mid", ".midi"))

def saved_models():
    return db.list_models()

st.sidebar.markdown('<div class="brand">Violet Room · 1069</div>', unsafe_allow_html=True)
bi = db.backend_info()
st.sidebar.caption(f"DB: {'PostgreSQL' if bi['engine'] == 'postgresql' else 'SQLite (local fallback)'}")
page = st.sidebar.radio("Navigate", ["Dashboard", "Dataset", "Studio", "Training", "Library"], label_visibility="collapsed")
st.sidebar.caption("Tip: run `python run.py` for the full interactive DAW Piano Roll.")

def show_comp_card(rec, key_prefix):
    st.subheader(rec["title"])
    sc = (rec.get("metrics") or {}).get("overall_score")
    st.caption(f"{rec['genre']} · {rec['mood']} · {rec['tempo']} BPM · {rec['key_sig']} {rec['scale']} · "
               f"{rec['length']} notes · model: {rec['model']}" + (f" · Score {sc}/100" if sc else ""))
    p = Path(rec["path"]) if rec.get("path") else None
    if p and p.exists():
        st.markdown(render_svg_piano_roll(p, 128), unsafe_allow_html=True)
        c1, c2, c3 = st.columns([1, 1, 2])
        with c1:
            st.download_button("Download MIDI", p.read_bytes(), p.name, "audio/midi", key=f"mid-{key_prefix}")
        with c2:
            if st.button("Render WAV", key=f"rw-{key_prefix}"):
                wav = render_composition_wav(midi_to_composition(p), sr=44100)
                st.audio(wav, format="audio/wav")
                st.download_button("Save WAV", wav, f"{p.stem}.wav", "audio/wav", key=f"dw-{key_prefix}")
    else:
        st.warning("MIDI file not found on disk.")

if page == "Dashboard":
    st.title("Violet Room Studio")
    comps = db.list_compositions(limit=200)
    st.markdown(
        f'<div class="stats">'
        f'<div class="stat"><b>{len(comps)}</b><span>compositions</span></div>'
        f'<div class="stat"><b>{len(midi_files())}</b><span>training MIDIs</span></div>'
        f'<div class="stat"><b>{len(saved_models())}</b><span>saved models</span></div>'
        f'<div class="stat"><b>{sum(1 for c in comps if c.get("is_favorite"))}</b><span>favorites</span></div>'
        f'</div>', unsafe_allow_html=True,
    )
    for c in comps[:4]:
        show_comp_card(c, f"d{c['id']}")
    if not comps:
        st.info("Nothing composed yet. Head to Studio to generate your first multi-track piece.")

elif page == "Dataset":
    st.title("MIDI Datasets")
    uploads = st.file_uploader("Upload MIDI files", type=["mid", "midi"], accept_multiple_files=True)
    for f in uploads or []:
        name = re.sub(r"[^\w.-]", "_", Path(f.name).name)
        target = music.UPLOADS / name
        target.write_bytes(f.getvalue())
        try:
            info = inspect_midi(target)
            db.upsert_dataset_file(name, str(target.resolve()), file_sha256(target), len(f.getvalue()), info)
        except Exception as e:
            target.unlink(missing_ok=True)
            st.error(f"Rejected {f.name}: {e}")
    files = midi_files()
    if not files:
        st.info("Upload .mid files or load samples/sample.mid.")
    else:
        rows = [inspect_midi(p) for p in files]
        st.dataframe([
            {"File": r["filename"], "Key": f"{r['key_sig']} {r['scale']}", "BPM": r["bpm"],
             "Notes": r["note_count"], "Tracks": r["track_count"], "Roles": ", ".join(r["roles"])}
            for r in rows
        ], hide_index=True, use_container_width=True)
        chosen = st.selectbox("Inspect", files, format_func=lambda p: p.name)
        st.markdown(render_svg_piano_roll(chosen, 170), unsafe_allow_html=True)
        if st.button("Remove selected file"):
            chosen.unlink(missing_ok=True)
            st.rerun()

elif page == "Studio":
    st.title("AI Composition Studio")
    c1, c2, c3, c4 = st.columns(4)
    title = c1.text_input("Title", "Neon Horizon")
    genre = c2.selectbox("Genre", list(GENRES.keys()), index=2)
    mood = c3.selectbox("Mood", list(MOODS.keys()), index=0)
    structure = c4.selectbox("Structure", list(STRUCTURE_TEMPLATES.keys()))
    k1, k2, k3, k4 = st.columns(4)
    key = k1.selectbox("Key", NOTE_NAMES, index=9)
    scale = k2.selectbox("Scale", list(SCALES.keys()), index=1)
    bpm = k3.slider("BPM", 55, 180, GENRES[genre]["default_bpm"])
    model_opts = {"Theory+AI Hybrid": None, **{m["name"]: m for m in saved_models()}}
    picked_m = k4.selectbox("Engine", list(model_opts.keys()))
    s1, s2, s3, s4 = st.columns(4)
    complexity = s1.slider("Complexity", 0.0, 1.0, 0.65, 0.05)
    creativity = s2.slider("Creativity", 0.2, 1.8, 0.90, 0.05)
    variation = s3.slider("Variation", 0.0, 1.0, 0.45, 0.05)
    consistency = s4.slider("Consistency", 0.0, 1.0, 0.78, 0.05)
    if st.button("Generate Multi-Track Composition", type="primary"):
        mrec = model_opts[picked_m]
        ckpt = load_checkpoint(music.MODELS / mrec["filename"]) if mrec else None
        comp = generate_composition(
            title=title, genre=genre, mood=mood, key=key, scale=scale, bpm=bpm,
            structure_name=structure, complexity=complexity, creativity=creativity,
            variation=variation, consistency=consistency, model_ckpt=ckpt, model_name=picked_m,
        )
        out = music.OUTPUTS / f"take-{datetime.now():%Y%m%d-%H%M%S-%f}.mid"
        composition_to_midi(comp, out)
        rec = db.create_composition(comp, str(out.resolve()), model_name=picked_m)
        st.session_state["last_comp"] = rec
        st.success(f"Generated '{comp['title']}' — Quality Score {comp['metrics']['overall_score']}/100")
    if "last_comp" in st.session_state:
        show_comp_card(st.session_state["last_comp"], "studio")

elif page == "Training":
    st.title("PyTorch Model Training")
    files = midi_files()
    picked = st.multiselect("Training MIDIs", files, default=files, format_func=lambda p: p.name)
    a1, a2, a3 = st.columns(3)
    arch = a1.selectbox("Architecture", ["transformer", "lstm"])
    preset = a2.selectbox("Capacity", ["lite", "balanced", "deep"], index=1)
    epochs = a3.slider("Epochs", 5, 100, 25)
    seq_len = st.slider("Sequence length", 32, 192, 96, 16)
    if st.button("Train Model", type="primary", disabled=not picked):
        bar = st.progress(0.0)
        ckpt, hist = train_model(
            picked, arch=arch, size_preset=preset, epochs=epochs, seq_len=seq_len,
            progress_cb=lambda e: bar.progress(e["epoch"] / e["total_epochs"], f"Epoch {e['epoch']} · val {e['val_loss']:.3f}"),
        )
        fname = f"{arch}-{datetime.now():%Y%m%d-%H%M%S}.pt"
        save_checkpoint(ckpt, music.MODELS / fname)
        db.register_model(f"{arch.title()} {datetime.now():%H:%M}", fname, ckpt, hist, {"epochs": epochs, "seq_len": seq_len})
        st.success(f"Saved {fname} (best val loss {ckpt['best_val_loss']:.3f})")
        st.line_chart({"train": [h["train_loss"] for h in hist], "val": [h["val_loss"] for h in hist]})

else:
    st.title("Composition Library")
    q = st.text_input("Search compositions", "")
    rows = db.list_compositions(search=q)
    for c in rows:
        show_comp_card(c, f"lib{c['id']}")
    if not rows:
        st.info("No compositions found.")
