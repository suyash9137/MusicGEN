"""Musical quality metrics & dataset analytics."""
from __future__ import annotations

import math
from collections import Counter
from typing import Any

from core.theory import NOTE_NAMES, get_scale_pcs

# Interval consonance weights (pitch class difference mod 12)
_CONSONANCE = {
    0: 1.0,   # unison / octave
    7: 1.0,   # fifth
    4: 0.9,   # major 3rd
    3: 0.85,  # minor 3rd
    5: 0.85,  # fourth
    9: 0.8,   # major 6th
    8: 0.75,  # minor 6th
    2: 0.45,  # major 2nd
    10: 0.5,  # minor 7th
    11: 0.3,  # major 7th
    1: 0.12,  # minor 2nd
    6: 0.25,  # tritone
}


def shannon_entropy(counts: Counter) -> float:
    total = sum(counts.values())
    if total <= 0:
        return 0.0
    ent = 0.0
    for c in counts.values():
        p = c / total
        if p > 0:
            ent -= p * math.log2(p)
    return ent


def evaluate_composition(comp: dict[str, Any]) -> dict[str, Any]:
    """Compute interpretable musical quality metrics (0..100 score + breakdowns)."""
    key = comp.get("key", "C")
    scale = comp.get("scale", "major")
    scale_pcs = get_scale_pcs(key, scale)
    tracks = comp.get("tracks", [])
    pitched_notes = []
    melody_notes = []
    for t in tracks:
        if t.get("is_drum"):
            continue
        for n in t.get("notes", []):
            pitched_notes.append((n, t.get("role", "other")))
            if t.get("role") == "melody":
                melody_notes.append(n)

    if not pitched_notes:
        return {
            "overall_score": 0,
            "scale_adherence": 0.0,
            "pitch_entropy": 0.0,
            "rhythmic_diversity": 0.0,
            "repetition_ratio": 0.0,
            "consonance_score": 0.0,
            "chord_alignment": 0.0,
            "note_density": 0.0,
            "total_notes": 0,
            "pitch_range": [0, 0],
            "pitch_class_hist": [0] * 12,
        }

    pitches = [n["pitch"] for n, _ in pitched_notes]
    in_scale = sum(1 for p in pitches if p % 12 in scale_pcs)
    scale_adherence = in_scale / len(pitches)

    pc_counts = Counter(p % 12 for p in pitches)
    pc_hist = [pc_counts.get(i, 0) for i in range(12)]
    pitch_ent = shannon_entropy(Counter(p for p in pitches))

    # Melody-specific metrics (fall back to all pitched if no melody role)
    ref_notes = sorted(melody_notes if len(melody_notes) >= 4 else [n for n, _ in pitched_notes],
                       key=lambda x: (x["start"], x["pitch"]))
    durs = Counter(round(n["duration"] * 4) / 4 for n in ref_notes)
    dur_ent = shannon_entropy(durs)
    rhythmic_diversity = min(1.0, dur_ent / 2.2)

    # Repetition / motif coherence (4-note interval n-grams)
    if len(ref_notes) >= 6:
        intervals = [ref_notes[i + 1]["pitch"] - ref_notes[i]["pitch"] for i in range(len(ref_notes) - 1)]
        grams = [tuple(intervals[i:i + 3]) for i in range(len(intervals) - 2)]
        g_counts = Counter(grams)
        repeated = sum(c - 1 for c in g_counts.values() if c > 1)
        repetition_ratio = repeated / max(1, len(grams))
    else:
        repetition_ratio = 0.0

    # Vertical consonance across simultaneous notes quantized to 1/2 beat slots
    slots: dict[int, list[int]] = {}
    for n, _ in pitched_notes:
        s0 = int(round(n["start"] * 2))
        s1 = max(s0 + 1, int(round((n["start"] + min(n["duration"], 4.0)) * 2)))
        for s in range(s0, min(s1, s0 + 8)):
            slots.setdefault(s, []).append(n["pitch"])
    cons_sum, cons_n = 0.0, 0
    for ps in slots.values():
        if len(ps) < 2:
            continue
        uniq = sorted(set(ps))[:6]
        for i in range(len(uniq)):
            for j in range(i + 1, len(uniq)):
                cons_sum += _CONSONANCE.get((uniq[j] - uniq[i]) % 12, 0.5)
                cons_n += 1
    consonance_score = (cons_sum / cons_n) if cons_n else 0.85

    # Strong-beat chord alignment from section chord symbols if present
    bar_chord_pcs: dict[int, set[int]] = {}
    beats_per_bar = (comp.get("time_signature") or [4, 4])[0]
    for sec in comp.get("sections", []):
        sb = sec.get("start_bar", 0)
        for ci, ch in enumerate(sec.get("chords", [])):
            if isinstance(ch, dict) and "pcs" in ch:
                bar_chord_pcs[sb + ci] = set(ch["pcs"])
    if bar_chord_pcs and ref_notes:
        aligned = 0
        checked = 0
        for n in ref_notes:
            beat_in_bar = n["start"] % beats_per_bar
            if beat_in_bar in (0.0, 2.0) or abs(beat_in_bar - round(beat_in_bar)) < 0.08:
                bar_idx = int(n["start"] // beats_per_bar)
                cpcs = bar_chord_pcs.get(bar_idx)
                if cpcs:
                    checked += 1
                    if n["pitch"] % 12 in cpcs or n["pitch"] % 12 in scale_pcs:
                        aligned += 1
        chord_alignment = (aligned / checked) if checked else scale_adherence
    else:
        chord_alignment = scale_adherence

    total_bars = max(1, comp.get("total_bars", 1))
    total_notes = sum(len(t.get("notes", [])) for t in tracks)
    note_density = total_notes / (total_bars * beats_per_bar)

    # Composite quality score (sweet spots: entropy 2.5..4.6, repetition 0.18..0.68)
    ent_score = max(0.0, 1.0 - abs(pitch_ent - 3.6) / 3.2)
    rep_score = 1.0 if 0.18 <= repetition_ratio <= 0.68 else max(0.25, 1.0 - min(abs(repetition_ratio - 0.18), abs(repetition_ratio - 0.68)) * 1.8)
    overall = round(100 * (
        0.28 * scale_adherence
        + 0.22 * consonance_score
        + 0.18 * chord_alignment
        + 0.14 * ent_score
        + 0.10 * rep_score
        + 0.08 * rhythmic_diversity
    ))

    return {
        "overall_score": max(0, min(100, overall)),
        "scale_adherence": round(scale_adherence, 3),
        "pitch_entropy": round(pitch_ent, 3),
        "rhythmic_diversity": round(rhythmic_diversity, 3),
        "repetition_ratio": round(repetition_ratio, 3),
        "consonance_score": round(consonance_score, 3),
        "chord_alignment": round(chord_alignment, 3),
        "note_density": round(note_density, 2),
        "total_notes": total_notes,
        "pitch_range": [min(pitches), max(pitches)],
        "pitch_class_hist": pc_hist,
        "pitch_class_labels": NOTE_NAMES,
    }


def summarize_dataset(file_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate dataset statistics across multiple imported MIDI file records."""
    if not file_records:
        return {
            "file_count": 0, "total_notes": 0, "total_duration_sec": 0.0,
            "avg_bpm": 0.0, "key_distribution": {}, "role_distribution": {},
            "pitch_class_hist": [0] * 12, "pitch_class_labels": NOTE_NAMES,
            "bpm_buckets": {},
        }
    total_notes = sum(r.get("note_count", 0) for r in file_records)
    total_dur = sum(r.get("duration_sec", 0.0) for r in file_records)
    bpms = [r.get("bpm", 120.0) for r in file_records if r.get("bpm")]
    keys = Counter(f"{r.get('key_sig', 'C')} {r.get('scale', 'major')}" for r in file_records)
    roles: Counter = Counter()
    pc_hist = [0] * 12
    for r in file_records:
        for role in r.get("roles", []):
            roles[role] += 1
        stats = r.get("stats") or {}
        for i, v in enumerate(stats.get("pitch_class_hist", [])):
            if i < 12:
                pc_hist[i] += v
    bpm_buckets = {"Slow (<90)": 0, "Mid (90-115)": 0, "Upbeat (115-135)": 0, "Fast (135+)": 0}
    for b in bpms:
        if b < 90:
            bpm_buckets["Slow (<90)"] += 1
        elif b < 115:
            bpm_buckets["Mid (90-115)"] += 1
        elif b < 135:
            bpm_buckets["Upbeat (115-135)"] += 1
        else:
            bpm_buckets["Fast (135+)"] += 1
    return {
        "file_count": len(file_records),
        "total_notes": total_notes,
        "total_duration_sec": round(total_dur, 1),
        "avg_bpm": round(sum(bpms) / len(bpms), 1) if bpms else 0.0,
        "key_distribution": dict(keys.most_common(8)),
        "role_distribution": dict(roles),
        "pitch_class_hist": pc_hist,
        "pitch_class_labels": NOTE_NAMES,
        "bpm_buckets": bpm_buckets,
    }
