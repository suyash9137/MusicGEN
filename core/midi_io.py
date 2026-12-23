"""Robust multi-track MIDI parsing, validation, normalization, CompositionData conversion, and export."""
from __future__ import annotations

import hashlib
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

import pretty_midi

from core.theory import (
    NOTE_NAMES,
    PROGRAM_TO_PATCH,
    TRACK_COLORS,
    compact_chord_id,
    detect_key_from_histogram,
    recognize_chord,
)


def classify_track_role(inst: pretty_midi.Instrument) -> str:
    """Heuristically label a MIDI instrument track as melody/chords/bass/arp/pad/drums."""
    if inst.is_drum:
        return "drums"
    if not inst.notes:
        return "other"
    p = inst.program
    avg_pitch = sum(n.pitch for n in inst.notes) / len(inst.notes)
    avg_dur = sum(n.end - n.start for n in inst.notes) / len(inst.notes)
    # Name hints
    name = (inst.name or "").lower()
    for role in ("melody", "lead", "vocal", "bass", "chord", "piano", "pad", "string", "arp", "drum"):
        if role in name:
            if role in ("lead", "vocal"):
                return "melody"
            if role in ("chord", "piano"):
                return "chords"
            if role == "string":
                return "pad"
            if role == "drum":
                return "drums"
            return role
    if 32 <= p <= 39 or avg_pitch < 48:
        return "bass"
    if 88 <= p <= 103 or 48 <= p <= 55:
        return "pad" if avg_dur >= 0.6 else "arp"
    # Check polyphony (average simultaneous notes on same onset)
    onsets = Counter(round(n.start * 8) for n in inst.notes)
    poly_ratio = sum(1 for c in onsets.values() if c >= 2) / max(1, len(onsets))
    if poly_ratio >= 0.35:
        return "chords"
    if avg_pitch >= 60:
        return "melody"
    return "chords" if avg_dur >= 0.45 else "arp"


def _safe_bpm(pm: pretty_midi.PrettyMIDI) -> float:
    try:
        _, tempi = pm.get_tempo_changes()
        if len(tempi) and 30 <= float(tempi[0]) <= 260:
            return round(float(tempi[0]), 1)
    except Exception:
        pass
    try:
        est = float(pm.estimate_tempo())
        if 40 <= est <= 240:
            return round(est, 1)
    except Exception:
        pass
    return 120.0


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_midi_safe(path: str | Path, max_mb: float = 20.0) -> pretty_midi.PrettyMIDI:
    p = Path(path)
    if not p.exists():
        raise ValueError(f"MIDI file not found: {p.name}")
    size_mb = p.stat().st_size / (1024 * 1024)
    if size_mb > max_mb:
        raise ValueError(f"MIDI file exceeds {max_mb:.0f} MB limit ({size_mb:.1f} MB).")
    if p.stat().st_size < 14:
        raise ValueError("File is too small to be a valid MIDI file.")
    try:
        pm = pretty_midi.PrettyMIDI(str(p))
    except Exception as e:
        raise ValueError(f"Invalid or corrupted MIDI file: {e}") from e
    total_notes = sum(len(i.notes) for i in pm.instruments)
    if total_notes == 0:
        raise ValueError("MIDI file contains no notes.")
    return pm


def inspect_midi(path: str | Path) -> dict[str, Any]:
    """Extract comprehensive musical statistics from a MIDI file."""
    pm = load_midi_safe(path)
    bpm = _safe_bpm(pm)
    sec_per_beat = 60.0 / bpm
    duration_sec = round(float(pm.get_end_time()), 2)
    ts = [4, 4]
    if pm.time_signature_changes:
        t0 = pm.time_signature_changes[0]
        ts = [int(t0.numerator), int(t0.denominator)]

    pc_hist = [0.0] * 12
    pitches = []
    velocities = []
    roles = []
    total_notes = 0
    drum_notes = 0
    tracks_summary = []

    for inst in pm.instruments:
        if not inst.notes:
            continue
        role = classify_track_role(inst)
        roles.append(role)
        total_notes += len(inst.notes)
        if inst.is_drum:
            drum_notes += len(inst.notes)
        else:
            for n in inst.notes:
                dur = max(0.05, n.end - n.start)
                pc_hist[n.pitch % 12] += dur
                pitches.append(n.pitch)
                velocities.append(n.velocity)
        tracks_summary.append({
            "name": inst.name or role.title(),
            "role": role,
            "program": int(inst.program),
            "is_drum": bool(inst.is_drum),
            "notes": len(inst.notes),
        })

    if not pitches:
        key_sig, scale, key_conf = "C", "major", 0.0
        pitch_range = [0, 0]
    else:
        key_sig, scale, key_conf = detect_key_from_histogram(pc_hist)
        pitch_range = [min(pitches), max(pitches)]

    # Chord progression snapshot (first 8 bars)
    bars_total = max(1, int(round(duration_sec / (sec_per_beat * ts[0]))))
    chords_preview = []
    for b in range(min(16, bars_total)):
        bs = b * ts[0] * sec_per_beat
        be = bs + ts[0] * sec_per_beat
        weights: dict[int, float] = {}
        for inst in pm.instruments:
            if inst.is_drum:
                continue
            for n in inst.notes:
                ov = max(0.0, min(n.end, be) - max(n.start, bs))
                if ov > 0.01:
                    weights[n.pitch % 12] = weights.get(n.pitch % 12, 0.0) + ov
        if weights:
            _, _, sym = recognize_chord(weights)
            chords_preview.append(sym)

    # Rhythm/polyphony ratio
    non_drum_onsets = Counter()
    for inst in pm.instruments:
        if not inst.is_drum:
            for n in inst.notes:
                non_drum_onsets[round(n.start / (sec_per_beat * 0.25))] += 1
    poly_ratio = sum(1 for c in non_drum_onsets.values() if c >= 2) / max(1, len(non_drum_onsets))

    return {
        "filename": Path(path).name,
        "bpm": bpm,
        "time_signature": ts,
        "duration_sec": duration_sec,
        "bars": bars_total,
        "track_count": len(tracks_summary),
        "note_count": total_notes,
        "pitched_note_count": len(pitches),
        "drum_note_count": drum_notes,
        "unique_pitches": len(set(pitches)),
        "pitch_range": pitch_range,
        "avg_velocity": round(sum(velocities) / len(velocities), 1) if velocities else 90.0,
        "polyphony_ratio": round(poly_ratio, 3),
        "key_sig": key_sig,
        "scale": scale,
        "key_confidence": key_conf,
        "roles": sorted(set(roles)),
        "tracks": tracks_summary,
        "chords_preview": chords_preview,
        "pitch_class_hist": [round(x, 2) for x in pc_hist],
        "pitch_class_labels": NOTE_NAMES,
    }


def midi_to_composition(path: str | Path, title: str | None = None) -> dict[str, Any]:
    """Convert any MIDI file into an editable multi-track CompositionData dict (in beats)."""
    pm = load_midi_safe(path)
    info = inspect_midi(path)
    bpm = info["bpm"]
    sec_per_beat = 60.0 / bpm
    bpb = info["time_signature"][0]

    tracks = []
    role_counts: Counter = Counter()
    max_beat = bpb * 4.0
    for idx, inst in enumerate(pm.instruments):
        if not inst.notes:
            continue
        role = classify_track_role(inst)
        role_counts[role] += 1
        suffix = f" {role_counts[role]}" if role_counts[role] > 1 else ""
        tname = (inst.name.strip() if inst.name and inst.name.strip() else f"{role.title()}{suffix}")
        notes = []
        for n in sorted(inst.notes, key=lambda x: (x.start, x.pitch)):
            s = max(0.0, round(n.start / sec_per_beat, 4))
            d = max(0.125, round((n.end - n.start) / sec_per_beat, 4))
            if s + d > max_beat:
                max_beat = s + d
            notes.append({
                "id": f"n{uuid.uuid4().hex[:8]}",
                "pitch": int(n.pitch),
                "start": s,
                "duration": d,
                "velocity": max(1, min(127, int(n.velocity))),
            })
        tracks.append({
            "id": f"trk_{role}_{idx}",
            "name": tname,
            "role": role,
            "program": 0 if inst.is_drum else int(inst.program),
            "channel": 9 if inst.is_drum else (idx % 9 if idx < 9 else (idx % 6) + 10),
            "patch": "drums" if inst.is_drum else PROGRAM_TO_PATCH.get(int(inst.program), "piano"),
            "is_drum": bool(inst.is_drum),
            "color": TRACK_COLORS.get(role, TRACK_COLORS["other"]),
            "volume": 0.85,
            "pan": 0.0,
            "muted": False,
            "solo": False,
            "notes": notes,
        })

    total_bars = max(1, int((max_beat + bpb - 0.01) // bpb))
    # Build chord annotations per bar
    chords = []
    for b in range(total_bars):
        bs, be = b * bpb, (b + 1) * bpb
        weights: dict[int, float] = {}
        for trk in tracks:
            if trk["is_drum"]:
                continue
            for n in trk["notes"]:
                ov = max(0.0, min(n["start"] + n["duration"], be) - max(n["start"], bs))
                if ov > 0.02:
                    weights[n["pitch"] % 12] = weights.get(n["pitch"] % 12, 0.0) + ov
        if weights:
            rpc, qual, sym = recognize_chord(weights)
            chords.append({"bar": b, "symbol": sym, "root_pc": rpc, "quality": qual,
                           "chord_id": compact_chord_id(rpc, qual), "pcs": []})
        else:
            chords.append({"bar": b, "symbol": info["key_sig"], "root_pc": 0, "quality": "maj",
                           "chord_id": "0_maj", "pcs": []})

    sections = []
    chunk = 8 if total_bars >= 16 else total_bars
    names_cycle = ["Intro", "Verse", "Chorus", "Bridge", "Outro"]
    sb = 0
    si = 0
    while sb < total_bars:
        bars = min(chunk, total_bars - sb)
        sname = "Main" if total_bars <= 8 else names_cycle[min(si, len(names_cycle) - 1)]
        if sb + bars == total_bars and si >= 2:
            sname = "Outro"
        sections.append({
            "id": f"sec_{si}",
            "name": sname,
            "start_bar": sb,
            "bars": bars,
            "energy": 0.75,
            "tracks": [t["role"] for t in tracks],
            "chords": chords[sb:sb + bars],
        })
        sb += bars
        si += 1

    return {
        "title": title or Path(path).stem,
        "bpm": int(round(bpm)),
        "time_signature": info["time_signature"],
        "key": info["key_sig"],
        "scale": info["scale"],
        "genre": "Custom",
        "mood": "Neutral",
        "complexity": 0.6,
        "swing": 0.0,
        "total_bars": total_bars,
        "sections": sections,
        "tracks": tracks,
        "source_midi": Path(path).name,
    }


def composition_to_midi(comp: dict[str, Any], out_path: str | Path,
                        track_id: str | None = None) -> Path:
    """Export full CompositionData or a single track to a clean multi-track MIDI file."""
    bpm = max(30.0, float(comp.get("bpm", 110)))
    sec_per_beat = 60.0 / bpm
    ts = comp.get("time_signature") or [4, 4]
    pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    pm.time_signature_changes.append(pretty_midi.TimeSignature(int(ts[0]), int(ts[1]), 0.0))

    # Add section markers as MIDI lyrics/text
    for sec in comp.get("sections", []):
        t = float(sec.get("start_bar", 0)) * int(ts[0]) * sec_per_beat
        pm.lyrics.append(pretty_midi.Lyric(f"[{sec.get('name', 'Section')}]", t))

    tracks = comp.get("tracks", [])
    if track_id:
        tracks = [t for t in tracks if t.get("id") == track_id]
    for trk in tracks:
        if not track_id and trk.get("muted"):
            continue
        notes = trk.get("notes", [])
        if not notes:
            continue
        is_drum = bool(trk.get("is_drum"))
        inst = pretty_midi.Instrument(
            program=0 if is_drum else max(0, min(127, int(trk.get("program", 0)))),
            is_drum=is_drum,
            name=str(trk.get("name", trk.get("role", "Track")))[:40],
        )
        for n in notes:
            pitch = max(0, min(127, int(n["pitch"])))
            vel = max(1, min(127, int(n.get("velocity", 90))))
            start = max(0.0, float(n["start"]) * sec_per_beat)
            dur = max(0.03, float(n["duration"]) * sec_per_beat)
            inst.notes.append(pretty_midi.Note(velocity=vel, pitch=pitch, start=start, end=start + dur))
        pm.instruments.append(inst)

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    pm.write(str(p))
    return p


def extract_melody_events(path: str | Path) -> list[tuple[int, int, int]]:
    """Backwards-compatible Violet Room v1 melody extraction (pitch, dur, gap) in 16th notes."""
    pm = load_midi_safe(path)
    bpm = _safe_bpm(pm)
    step = 60.0 / bpm / 4.0
    top: dict[int, tuple[int, int]] = {}
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        for n in inst.notes:
            onset = round(n.start / step)
            dur = min(16, max(1, round((n.end - n.start) / step)))
            if onset not in top or n.pitch > top[onset][0]:
                top[onset] = (int(n.pitch), dur)
    onsets = sorted(top)
    if not onsets:
        return []
    out = [(*top[o], max(1, min(16, b - o))) for o, b in zip(onsets, onsets[1:])]
    out.append((*top[onsets[-1]], top[onsets[-1]][1]))
    return out


def render_svg_piano_roll(comp_or_path: dict[str, Any] | str | Path, height: int = 128) -> str:
    """Multi-track color-coded inline SVG piano roll (supports path or CompositionData)."""
    if isinstance(comp_or_path, (str, Path)):
        try:
            comp = midi_to_composition(comp_or_path)
        except Exception:
            return ""
    else:
        comp = comp_or_path
    all_notes = []
    for trk in comp.get("tracks", []):
        if trk.get("is_drum"):
            continue
        col = trk.get("color") or TRACK_COLORS.get(trk.get("role", "other"), "#a78bfa")
        for n in trk.get("notes", []):
            all_notes.append((n["start"], n["duration"], n["pitch"], n.get("velocity", 90), col))
    if not all_notes:
        return ""
    end = max(s + d for s, d, _, _, _ in all_notes) or 1.0
    lo = min(p for _, _, p, _, _ in all_notes)
    hi = max(p for _, _, p, _, _ in all_notes)
    span = max(8, hi - lo + 1)
    row = (height - 14) / span
    rects = []
    for s, d, p, v, col in all_notes[:2200]:
        x = s / end * 1000.0
        w = max(2.2, d / end * 1000.0 - 1.2)
        y = 7.0 + (hi - p) * row
        op = 0.45 + 0.55 * (v / 127.0)
        rects.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{max(2.6, row - 1.0):.1f}" rx="1.5" fill="{col}" fill-opacity="{op:.2f}"/>')
    return (f'<svg class="roll" viewBox="0 0 1000 {height}" preserveAspectRatio="none" '
            f'width="100%" height="{height}">{"".join(rects)}</svg>')
