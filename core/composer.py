"""High-level coherent multi-track composition, neural conditioning, MIDI continuation,
and surgical section/track regeneration engine.
"""
from __future__ import annotations

import copy
import random
import uuid
from typing import Any

from core.metrics import evaluate_composition
from core.model import generate_remi_tokens
from core.synth import compute_waveform_from_composition
from core.theory import (
    GENRES,
    INSTRUMENTS,
    MOODS,
    NOTE_TO_PC,
    PROGRAM_TO_PATCH,
    STRUCTURE_TEMPLATES,
    TRACK_COLORS,
    get_scale_notes,
    get_scale_pcs,
    pick_progression,
    section_chord_plan,
    snap_to_scale,
)
from core.tokenizer import RemiTokenizer

ROLE_DISPLAY = {
    "melody": "Lead Melody",
    "chords": "Harmony Chords",
    "bass": "Bassline",
    "arp": "Arpeggio",
    "pad": "Atmosphere Pad",
    "drums": "Drum Kit",
}

ROLE_MIX_DEFAULTS = {
    "melody": (0.90, 0.05),
    "chords": (0.76, -0.15),
    "bass": (0.92, 0.0),
    "arp": (0.64, 0.25),
    "pad": (0.58, 0.0),
    "drums": (0.86, 0.0),
}


def _nid() -> str:
    return f"n{uuid.uuid4().hex[:8]}"


def _swing_beat(beat: float, swing: float) -> float:
    """Apply subtle musical swing to offbeat 8th notes."""
    if swing <= 0.001:
        return round(beat, 4)
    frac = beat - int(beat)
    if abs(frac - 0.5) < 0.02:
        return round(beat + swing * 0.22, 4)
    if abs(frac - 0.25) < 0.02 or abs(frac - 0.75) < 0.02:
        return round(beat + swing * 0.08, 4)
    return round(beat, 4)


def _clamp_vel(v: float) -> int:
    return max(24, min(124, int(round(v))))


def _generate_melody_motif(key: str, scale: str, chord_plan: list[dict[str, Any]],
                           complexity: float, density: float, octave_shift: int,
                           rng: random.Random) -> list[dict[str, Any]]:
    """Create a memorable 2-4 bar melodic motif aligned with scale & active chords."""
    lo = 60 + octave_shift * 12
    hi = 81 + octave_shift * 12
    scale_notes = get_scale_notes(key, scale, lo, hi)
    if not scale_notes:
        scale_notes = list(range(60, 79))
    motif_bars = 2 if rng.random() < 0.55 else 4
    rhythm_choices = [
        [(0.0, 0.75), (1.0, 0.5), (1.5, 1.0), (2.5, 0.5), (3.0, 1.0)],
        [(0.0, 1.0), (1.0, 0.5), (1.5, 0.5), (2.0, 1.5), (3.5, 0.5)],
        [(0.0, 0.5), (0.5, 0.5), (1.0, 1.0), (2.0, 0.5), (2.5, 1.0), (3.5, 0.5)],
        [(0.0, 1.5), (1.5, 0.5), (2.0, 1.0), (3.0, 0.5), (3.5, 0.5)],
        [(0.5, 0.5), (1.0, 0.75), (2.0, 0.75), (3.0, 1.0)],
        [(0.0, 0.5), (0.75, 0.75), (1.5, 0.5), (2.0, 1.0), (3.0, 0.5), (3.5, 0.5)],
    ]
    if complexity < 0.35:
        rhythm_choices = rhythm_choices[:2] + [[(0.0, 2.0), (2.0, 1.5)]]
    elif complexity > 0.75:
        rhythm_choices.append([(0.0, 0.5), (0.5, 0.25), (0.75, 0.5), (1.5, 0.5), (2.0, 0.5), (2.5, 0.5), (3.0, 0.5), (3.5, 0.5)])

    events = []
    cur_idx = len(scale_notes) // 2 + rng.randint(-2, 2)
    cur_idx = max(0, min(len(scale_notes) - 1, cur_idx))
    for b in range(motif_bars):
        ch = chord_plan[b % len(chord_plan)]
        cpcs = set(ch["pcs"])
        pat = rng.choice(rhythm_choices)
        for beat, dur in pat:
            if rng.random() > min(0.98, density + 0.15):
                continue
            # Prefer chord tones on strong beats, stepwise motion on passing beats
            strong = beat in (0.0, 2.0)
            max_step = 4 if complexity > 0.65 else 2
            lo_i = max(0, cur_idx - max_step)
            hi_i = min(len(scale_notes) - 1, cur_idx + max_step)
            cands = list(range(lo_i, hi_i + 1))
            if strong:
                chord_cands = [i for i in cands if scale_notes[i] % 12 in cpcs]
                if chord_cands:
                    cands = chord_cands
            # Slight contour arch (rise in first half, settle at end)
            if b == motif_bars - 1 and beat >= 2.0:
                cands.sort(key=lambda i: abs(scale_notes[i] - (67 + octave_shift * 12)))
                pick = cands[0] if rng.random() < 0.65 else rng.choice(cands[:3])
            else:
                # Favor small musical steps over huge leaps
                weights = [1.0 / (1.0 + abs(i - cur_idx) * 0.7) for i in cands]
                pick = rng.choices(cands, weights=weights, k=1)[0]
            cur_idx = pick
            events.append({
                "bar": b,
                "beat": beat,
                "pitch": scale_notes[pick],
                "dur": dur,
                "vel_mult": 1.08 if strong else 0.88,
            })
    return events


def _neural_melody_for_section(
    ckpt: dict[str, Any],
    key: str,
    scale: str,
    chords: list[dict[str, Any]],
    start_bar: int,
    bars: int,
    bpb: int,
    creativity: float,
    consistency: float,
    octave_shift: int,
    vel_base: float,
    swing: float,
) -> list[dict[str, Any]]:
    """Query trained PyTorch REMI model for coherent bar-by-bar melody phrasing."""
    tok = RemiTokenizer()
    scale_pcs = get_scale_pcs(key, scale)
    # Build chord-aware conditioning prompt for the model
    first_chord = chords[0]["chord_id"] if chords else "0_maj"
    prompt = [tok.bos_id, tok.bar_id, tok.tok2id.get(f"CHORD_{first_chord}", tok.tok2id["CHORD_N"])]
    chord_pcs = set(chords[0]["pcs"]) if chords else scale_pcs
    gen_tokens = generate_remi_tokens(
        ckpt=ckpt,
        seed_tokens=prompt,
        max_new_tokens=max(80, bars * 26),
        temperature=max(0.25, min(1.8, creativity)),
        top_k=max(6, int(12 + creativity * 18)),
        top_p=0.90,
        repetition_penalty=1.08 + (1.0 - consistency) * 0.05,
        scale_pcs=scale_pcs,
        chord_pcs=chord_pcs,
        consistency=consistency,
        target_role="melody",
    )
    decoded = tok.decode_to_notes(gen_tokens, bpb=bpb, start_bar=0)
    raw = decoded.get("melody", [])
    if not raw:
        return []
    # Clamp strictly within this section's bars and refine pitch range + key adherence
    max_local_beat = bars * bpb
    notes = []
    for n in raw:
        s = float(n["start"]) % max_local_beat
        d = max(0.25, min(2.0, float(n["duration"])))
        if s + d > max_local_beat:
            d = max(0.25, max_local_beat - s)
        p = int(n["pitch"]) + octave_shift * 12
        while p < 55:
            p += 12
        while p > 86:
            p -= 12
        if consistency >= 0.45:
            p = snap_to_scale(p, key, scale)
        notes.append({
            "id": _nid(),
            "pitch": p,
            "start": _swing_beat(start_bar * bpb + s, swing),
            "duration": round(d, 4),
            "velocity": _clamp_vel(vel_base * 0.55 + n.get("velocity", 90) * 0.45),
        })
    # De-duplicate colliding identical start times (keep highest pitch for crisp lead)
    by_slot: dict[float, dict[str, Any]] = {}
    for n in notes:
        slot = round(n["start"] * 4) / 4
        if slot not in by_slot or n["pitch"] > by_slot[slot]["pitch"]:
            by_slot[slot] = n
    return sorted(by_slot.values(), key=lambda x: x["start"])


def _build_melody_track(sec: dict[str, Any], motif: list[dict[str, Any]], key: str, scale: str,
                        bpb: int, energy: float, variation: float, vel_shift: int,
                        octave_shift: int, rng: random.Random,
                        ckpt: dict[str, Any] | None = None,
                        creativity: float = 0.85, consistency: float = 0.75,
                        swing: float = 0.0) -> list[dict[str, Any]]:
    sb = sec["start_bar"]
    bars = sec["bars"]
    chords = sec["chords"]
    sname = sec["name"]
    vel_base = 80 + energy * 30 + vel_shift

    # Use trained neural model directly when supplied and consistency allows blend
    if ckpt and ckpt.get("format") == "violet_remi_v2":
        neural_notes = _neural_melody_for_section(
            ckpt, key, scale, chords, sb, bars, bpb,
            creativity, consistency, octave_shift, vel_base, swing
        )
        if len(neural_notes) >= max(4, bars):
            return neural_notes

    # Legacy v1 LSTM checkpoint support
    if ckpt and "vocab" in ckpt and "state" in ckpt:
        try:
            import torch
            from core.model import count_parameters  # noqa
            from music import Net, SEQ
            net = Net(len(ckpt["vocab"]))
            net.load_state_dict(ckpt["state"])
            net.eval()
            ids = list(rng.choice(ckpt["seeds"]))
            notes = []
            t = 0.0
            limit = bars * bpb
            with torch.no_grad():
                while t < limit - 0.25:
                    logits = net(torch.tensor([ids[-SEQ:]]))[0, -1]
                    probs = torch.softmax(logits / max(0.2, creativity), 0)
                    nxt = int(torch.multinomial(probs, 1))
                    ids.append(nxt)
                    pitch, dur, gap = ckpt["vocab"][nxt]
                    p = int(pitch) + octave_shift * 12
                    if consistency >= 0.45:
                        p = snap_to_scale(p, key, scale)
                    d = max(0.25, min(2.0, dur / 4.0))
                    notes.append({
                        "id": _nid(), "pitch": max(48, min(90, p)),
                        "start": _swing_beat(sb * bpb + t, swing),
                        "duration": round(min(d, limit - t), 4),
                        "velocity": _clamp_vel(vel_base + rng.randint(-8, 10)),
                    })
                    t += max(0.25, gap / 4.0)
            if notes:
                return notes
        except Exception:
            pass

    # Theory-aware motif development across sections!
    scale_notes = get_scale_notes(key, scale, 55 + octave_shift * 12, 86 + octave_shift * 12)
    motif_bars = max(e["bar"] for e in motif) + 1 if motif else 2
    lift = 1 if sname in ("Chorus", "Drop") else (0 if sname != "Outro" else -1)
    notes = []
    for b in range(bars):
        ch = chords[b % len(chords)]
        cpcs = set(ch["pcs"])
        bar_events = [e for e in motif if e["bar"] == (b % motif_bars)]
        for ev in bar_events:
            p = ev["pitch"]
            # Octave lift on Chorus/Drop for instant hook impact
            if lift > 0 and p < 72 and rng.random() < 0.72:
                p += 12
            elif lift < 0 and p > 72:
                p -= 12
            # Subtle controlled variation on repeats
            if b >= motif_bars and rng.random() < variation * 0.45:
                if p in scale_notes:
                    idx = scale_notes.index(p)
                    idx = max(0, min(len(scale_notes) - 1, idx + rng.choice([-2, -1, 1, 2])))
                    p = scale_notes[idx]
            # Keep strong beats consonant with active chord
            if ev["beat"] in (0.0, 2.0) and p % 12 not in cpcs and rng.random() < consistency:
                cands = [n for n in scale_notes if n % 12 in cpcs]
                if cands:
                    p = min(cands, key=lambda x: abs(x - p))
            p = snap_to_scale(p, key, scale) if consistency >= 0.4 else p
            if sname == "Outro" and b == bars - 1 and ev["beat"] >= 2.0:
                continue
            notes.append({
                "id": _nid(),
                "pitch": max(48, min(92, p)),
                "start": _swing_beat((sb + b) * bpb + ev["beat"], swing),
                "duration": round(min(ev["dur"], bpb - ev["beat"]), 4),
                "velocity": _clamp_vel(vel_base * ev["vel_mult"] + rng.randint(-6, 7)),
            })
        # Resolve cleanly on tonic in final Outro bar
        if sname == "Outro" and b == bars - 1:
            tonic_pc = NOTE_TO_PC.get(key, 0)
            cands = [n for n in range(60, 76) if n % 12 == tonic_pc]
            notes.append({
                "id": _nid(), "pitch": cands[0] if cands else 60,
                "start": round((sb + b) * bpb, 4), "duration": float(bpb - 0.1),
                "velocity": _clamp_vel(vel_base * 0.8),
            })
    return notes


def _build_chords_track(sec: dict[str, Any], genre_cfg: dict[str, Any], bpb: int,
                        energy: float, vel_shift: int, swing: float, rng: random.Random) -> list[dict[str, Any]]:
    sb, bars, chords = sec["start_bar"], sec["bars"], sec["chords"]
    style = genre_cfg.get("chord_style", "sustained")
    vel_base = 60 + energy * 26 + vel_shift
    notes = []
    for b in range(bars):
        voicing = chords[b]["voicing"]
        bar_start = (sb + b) * bpb
        if style == "sustained" or sec["name"] in ("Intro", "Outro", "Bridge"):
            for i, p in enumerate(voicing):
                strum = i * 0.03 if genre_cfg.get("drum_style") in ("lofi", "bossa") else 0.0
                notes.append({
                    "id": _nid(), "pitch": p, "start": round(bar_start + strum, 4),
                    "duration": round(bpb - 0.12 - strum, 4),
                    "velocity": _clamp_vel(vel_base + rng.randint(-5, 5)),
                })
        elif style == "rhythmic":
            hits = [(0.0, 1.5), (1.5, 1.0), (2.5, 1.25)] if energy > 0.7 else [(0.0, 1.9), (2.0, 1.9)]
            for h, d in hits:
                for p in voicing:
                    notes.append({
                        "id": _nid(), "pitch": p, "start": _swing_beat(bar_start + h, swing),
                        "duration": round(min(d, bpb - h), 4),
                        "velocity": _clamp_vel(vel_base * (1.05 if h == 0 else 0.88) + rng.randint(-4, 4)),
                    })
        elif style == "stabs":
            hits = [0.0, 0.75, 2.0, 3.0] if energy > 0.65 else [0.0, 2.5]
            for h in hits:
                for p in voicing:
                    notes.append({
                        "id": _nid(), "pitch": p, "start": _swing_beat(bar_start + h, swing),
                        "duration": 0.42,
                        "velocity": _clamp_vel(vel_base * 1.08 + rng.randint(-5, 6)),
                    })
        elif style == "comping":
            hits = rng.choice([[0.0, 1.5, 3.0], [0.5, 2.0, 3.5], [0.0, 2.5]])
            for h in hits:
                for p in voicing:
                    notes.append({
                        "id": _nid(), "pitch": p, "start": _swing_beat(bar_start + h, swing),
                        "duration": 0.85,
                        "velocity": _clamp_vel(vel_base + rng.randint(-7, 7)),
                    })
        elif style == "bossa":
            for h, d in [(0.0, 0.9), (1.5, 0.8), (2.5, 0.7), (3.5, 0.45)]:
                for p in voicing:
                    notes.append({
                        "id": _nid(), "pitch": p, "start": round(bar_start + h, 4),
                        "duration": round(min(d, bpb - h), 4),
                        "velocity": _clamp_vel(vel_base + rng.randint(-4, 5)),
                    })
        else:  # arpeggiated piano block
            seq = voicing + list(reversed(voicing[1:-1]))
            step = bpb / max(4, min(8, len(seq) * 2))
            t = 0.0
            i = 0
            while t < bpb - 0.05:
                notes.append({
                    "id": _nid(), "pitch": seq[i % len(seq)],
                    "start": round(bar_start + t, 4), "duration": round(step * 1.4, 4),
                    "velocity": _clamp_vel(vel_base + (6 if i % 4 == 0 else -4)),
                })
                t += step
                i += 1
    return notes


def _build_bass_track(sec: dict[str, Any], genre_cfg: dict[str, Any], key: str, scale: str,
                      bpb: int, energy: float, vel_shift: int, swing: float, rng: random.Random) -> list[dict[str, Any]]:
    sb, bars, chords = sec["start_bar"], sec["bars"], sec["chords"]
    style = genre_cfg.get("bass_style", "driving")
    vel_base = 82 + energy * 24 + vel_shift
    notes = []
    for b in range(bars):
        ch = chords[b]
        nxt_ch = chords[(b + 1) % len(chords)]
        root = 36 + ch["root_pc"]
        if root > 45:
            root -= 12
        fifth = root + 7
        oct_up = root + 12
        nxt_root = 36 + nxt_ch["root_pc"]
        if nxt_root > 45:
            nxt_root -= 12
        bar_start = (sb + b) * bpb

        if style == "pedal":
            notes.append({"id": _nid(), "pitch": root, "start": bar_start, "duration": bpb - 0.15, "velocity": _clamp_vel(vel_base)})
        elif style == "pulse8":
            for i in range(bpb * 2):
                p = oct_up if (i % 4 == 3 and energy > 0.7) else root
                notes.append({"id": _nid(), "pitch": p, "start": round(bar_start + i * 0.5, 4), "duration": 0.4,
                              "velocity": _clamp_vel(vel_base * (1.06 if i % 2 == 0 else 0.84))})
        elif style == "offbeat":
            for i in range(bpb):
                notes.append({"id": _nid(), "pitch": root, "start": round(bar_start + i + 0.5, 4), "duration": 0.42,
                              "velocity": _clamp_vel(vel_base * 1.02)})
        elif style == "walking":
            scale_bass = get_scale_notes(key, scale, 32, 52)
            approach = nxt_root - 1 if rng.random() < 0.5 else nxt_root + 1
            step_pitches = [root, rng.choice(ch["voicing"]) - 12 if ch["voicing"] else fifth, fifth, approach]
            for i in range(bpb):
                p = step_pitches[i % len(step_pitches)]
                while p < 30:
                    p += 12
                while p > 55:
                    p -= 12
                notes.append({"id": _nid(), "pitch": p, "start": _swing_beat(bar_start + i, swing),
                              "duration": 0.9, "velocity": _clamp_vel(vel_base + (5 if i == 0 else -4))})
        elif style == "funk":
            pattern = [(0.0, root, 0.5), (0.75, root, 0.25), (1.5, fifth, 0.5), (2.25, oct_up, 0.25), (3.0, root, 0.5), (3.5, fifth, 0.4)]
            for h, p, d in pattern:
                notes.append({"id": _nid(), "pitch": p, "start": _swing_beat(bar_start + h, swing),
                              "duration": d, "velocity": _clamp_vel(vel_base + (8 if h in (0.0, 2.25) else -5))})
        elif style == "bossa":
            for h, p, d in [(0.0, root, 1.3), (1.5, fifth, 0.4), (2.0, fifth, 1.3), (3.5, root, 0.4)]:
                notes.append({"id": _nid(), "pitch": p, "start": round(bar_start + h, 4),
                              "duration": d, "velocity": _clamp_vel(vel_base)})
        elif style in ("syncopated", "chill"):
            hits = [(0.0, root, 1.4), (1.5, root, 0.75), (2.5, fifth if energy > 0.55 else root, 1.0), (3.5, nxt_root if rng.random() < 0.35 else root, 0.45)]
            for h, p, d in hits:
                notes.append({"id": _nid(), "pitch": p, "start": _swing_beat(bar_start + h, swing),
                              "duration": min(d, bpb - h), "velocity": _clamp_vel(vel_base + rng.randint(-5, 6))})
        else:  # driving
            hits = [(0.0, root, 0.9), (1.0, root, 0.45), (1.5, fifth, 0.45), (2.0, root, 0.9), (3.0, fifth, 0.45), (3.5, oct_up if energy > 0.7 else root, 0.45)]
            for h, p, d in hits:
                notes.append({"id": _nid(), "pitch": p, "start": _swing_beat(bar_start + h, swing),
                              "duration": min(d, bpb - h), "velocity": _clamp_vel(vel_base + (6 if h in (0.0, 2.0) else -4))})
    return notes


def _build_arp_track(sec: dict[str, Any], genre_cfg: dict[str, Any], bpb: int,
                     energy: float, vel_shift: int, swing: float, rng: random.Random) -> list[dict[str, Any]]:
    sb, bars, chords = sec["start_bar"], sec["bars"], sec["chords"]
    style = genre_cfg.get("arp_style", "eighth")
    vel_base = 54 + energy * 24 + vel_shift
    notes = []
    for b in range(bars):
        voicing = [p + 12 if p < 60 else p for p in chords[b]["voicing"]]
        if not voicing:
            continue
        bar_start = (sb + b) * bpb
        if style == "alberti" and len(voicing) >= 3:
            pat = [voicing[0], voicing[2], voicing[1], voicing[2]]
            step = 0.5
        elif style == "sixteenth":
            pat = voicing + list(reversed(voicing[1:-1])) if len(voicing) > 2 else voicing
            step = 0.25
        elif style == "sparse":
            pat = voicing
            step = 1.0
        else:
            pat = voicing + ([voicing[0] + 12] if len(voicing) < 4 else [])
            step = 0.5
        t = 0.0
        i = 0
        while t < bpb - 0.02:
            if style == "sparse" and rng.random() > 0.65:
                t += step
                i += 1
                continue
            notes.append({
                "id": _nid(), "pitch": min(96, pat[i % len(pat)]),
                "start": _swing_beat(bar_start + t, swing),
                "duration": round(step * (1.35 if style == "sparse" else 0.85), 4),
                "velocity": _clamp_vel(vel_base + (7 if i % 4 == 0 else -5) + rng.randint(-4, 4)),
            })
            t += step
            i += 1
    return notes


def _build_pad_track(sec: dict[str, Any], bpb: int, energy: float, vel_shift: int) -> list[dict[str, Any]]:
    sb, bars, chords = sec["start_bar"], sec["bars"], sec["chords"]
    vel_base = 46 + energy * 22 + vel_shift
    notes = []
    for b in range(bars):
        voicing = chords[b]["voicing"][:4]
        for p in voicing:
            notes.append({
                "id": _nid(), "pitch": p, "start": round((sb + b) * bpb, 4),
                "duration": round(bpb - 0.05, 4),
                "velocity": _clamp_vel(vel_base),
            })
    return notes


def _build_drums_track(sec: dict[str, Any], genre_cfg: dict[str, Any], bpb: int,
                       energy: float, swing: float, rng: random.Random) -> list[dict[str, Any]]:
    style = genre_cfg.get("drum_style", "pop")
    if style == "none":
        return []
    sb, bars, sname = sec["start_bar"], sec["bars"], sec["name"]
    KICK, SNARE, RIM, CLAP, HAT, OHAT, CRASH, RIDE, TOM_L, TOM_M, TOM_H = 36, 38, 37, 39, 42, 46, 49, 51, 45, 47, 50
    notes = []
    for b in range(bars):
        bar_start = (sb + b) * bpb
        def hit(pitch: int, beat: float, vel: float) -> None:
            notes.append({
                "id": _nid(), "pitch": pitch, "start": _swing_beat(bar_start + beat, swing),
                "duration": 0.25, "velocity": _clamp_vel(vel * (0.72 + 0.35 * energy) + rng.randint(-5, 5)),
            })
        # Crash on section downbeat
        if b == 0 and sname in ("Chorus", "Drop") and style != "ambient":
            hit(CRASH, 0.0, 92)

        if style in ("edm", "synthwave"):
            for i in range(bpb):
                hit(KICK, float(i), 112)
            hit(SNARE if style == "synthwave" else CLAP, 1.0, 102)
            hit(SNARE if style == "synthwave" else CLAP, 3.0, 106)
            for i in range(bpb * 2):
                hit(OHAT if i % 2 == 1 else HAT, i * 0.5, 78 if i % 2 == 1 else 62)
        elif style == "lofi":
            for k in (0.0, 1.75, 2.5):
                hit(KICK, k, 96)
            hit(SNARE, 1.0, 86); hit(SNARE, 3.0, 88)
            for i in range(bpb * 2):
                hit(HAT, i * 0.5, 68 if i % 2 == 0 else 50)
        elif style == "hiphop":
            for k in (0.0, 1.75, 2.5 if b % 2 == 0 else 2.75):
                hit(KICK, k, 112)
            hit(SNARE, 1.0, 98); hit(CLAP, 1.0, 68)
            hit(SNARE, 3.0, 102); hit(CLAP, 3.0, 72)
            for i in range(bpb * 2):
                hit(HAT, i * 0.5, 72 if i % 2 == 0 else 54)
            if energy > 0.72:
                hit(HAT, 3.25, 58); hit(HAT, 3.75, 64)
        elif style == "jazz":
            hit(KICK, 0.0, 68); hit(KICK, 2.5, 60)
            for i in range(bpb):
                hit(RIDE, float(i), 80 if i in (0, 2) else 72)
                if i in (1, 3):
                    hit(RIDE, i + 0.5, 66)
                    hit(HAT, float(i), 56)
            if rng.random() < 0.65:
                hit(SNARE, 2.5, 58)
        elif style == "funk":
            for k in (0.0, 0.75, 2.5):
                hit(KICK, k, 104)
            hit(SNARE, 1.0, 96); hit(SNARE, 3.0, 98); hit(SNARE, 2.25, 52)
            for i in range(bpb * 4):
                if rng.random() < 0.85:
                    hit(OHAT if i == 14 else HAT, i * 0.25, 74 if i % 4 == 0 else 48)
        elif style == "bossa":
            for k in (0.0, 1.5, 2.0, 3.5):
                hit(KICK, k, 74)
            for r in (0.0, 0.75, 1.5, 2.5, 3.25):
                hit(RIM, r, 72)
            for i in range(bpb * 2):
                hit(HAT, i * 0.5, 48)
        elif style == "ambient":
            hit(KICK, 0.0, 58)
            hit(RIDE, 2.0, 44)
        elif style == "cinematic":
            for k in (0.0, 1.5, 2.0, 3.0):
                hit(KICK, k, 108)
            hit(TOM_L, 2.5, 86); hit(TOM_M, 3.5, 90)
        else:  # pop / rock
            for k in (0.0, 2.0, 2.5 if energy > 0.7 else 2.0):
                hit(KICK, k, 106)
            hit(SNARE, 1.0, 96); hit(SNARE, 3.0, 100)
            for i in range(bpb * 2):
                hit(OHAT if (energy > 0.85 and i == 7) else HAT, i * 0.5, 76 if i % 2 == 0 else 58)

        # Musical drum fill on the last bar before next section
        if b == bars - 1 and bars >= 4 and sname in ("Verse", "Pre-Chorus", "Bridge") and style not in ("ambient", "bossa", "jazz"):
            hit(TOM_H, 2.5, 84)
            hit(TOM_M, 3.0, 88)
            hit(TOM_L, 3.5, 94)
            hit(SNARE, 3.75, 98)
    return notes


def generate_composition(
    title: str = "Untitled Composition",
    genre: str = "Synthwave",
    mood: str = "Dreamy",
    key: str = "C",
    scale: str | None = None,
    bpm: int | None = None,
    structure_name: str = "Standard Song",
    custom_sections: list[dict[str, Any]] | None = None,
    complexity: float = 0.65,
    creativity: float = 0.90,
    variation: float = 0.45,
    consistency: float = 0.78,
    enabled_roles: list[str] | None = None,
    instrument_overrides: dict[str, int] | None = None,
    model_ckpt: dict[str, Any] | None = None,
    model_name: str = "Theory+AI Hybrid",
    seed: int | None = None,
) -> dict[str, Any]:
    """Generate a complete coherent multi-track arranged composition."""
    if seed is None:
        seed = random.randint(1, 9999999)
    rng = random.Random(seed)
    gcfg = GENRES.get(genre, GENRES["Synthwave"])
    mcfg = MOODS.get(mood, MOODS["Dreamy"])
    eff_scale = scale or gcfg.get("default_scale") or mcfg.get("scale_hint", "minor")
    eff_bpm = int(bpm) if bpm else int(gcfg.get("default_bpm", 110))
    eff_bpm = max(50, min(200, eff_bpm))
    bpb = 4
    swing = float(gcfg.get("swing", 0.0))
    octave_shift = int(mcfg.get("octave_shift", 0))
    vel_shift = int(mcfg.get("vel_shift", 0))
    density = max(0.3, min(1.0, float(gcfg.get("density", 0.75)) * float(mcfg.get("density_mult", 1.0))))

    template = custom_sections if custom_sections else STRUCTURE_TEMPLATES.get(structure_name, STRUCTURE_TEMPLATES["Standard Song"])
    base_prog = pick_progression(genre, eff_scale, mood, rng)

    sections = []
    cur_bar = 0
    for idx, st_sec in enumerate(template):
        bars = max(2, min(16, int(st_sec.get("bars", 4))))
        sname = str(st_sec.get("name", "Verse"))
        energy = max(0.2, min(1.0, float(st_sec.get("energy", 0.7))))
        active = list(st_sec.get("tracks", ["melody", "chords", "bass", "drums"]))
        if enabled_roles is not None:
            active = [r for r in active if r in enabled_roles]
            if not active and enabled_roles:
                active = list(enabled_roles)
        chords = section_chord_plan(sname, base_prog, bars, key, eff_scale, genre, mood, rng)
        sections.append({
            "id": f"sec_{idx}",
            "name": sname,
            "start_bar": cur_bar,
            "bars": bars,
            "energy": energy,
            "tracks": active,
            "chords": chords,
        })
        cur_bar += bars

    roles_list = enabled_roles or ["melody", "chords", "bass", "arp", "pad", "drums"]
    if gcfg.get("drum_style") == "none" and not enabled_roles:
        roles_list = [r for r in roles_list if r != "drums"]

    # Shared melodic motif creates genuine song coherence across sections!
    ref_chords = sections[0]["chords"]
    for s in sections:
        if s["name"] in ("Verse", "Chorus", "Drop"):
            ref_chords = s["chords"]
            break
    motif = _generate_melody_motif(key, eff_scale, ref_chords, complexity, density, octave_shift, rng)

    tracks: list[dict[str, Any]] = []
    for t_idx, role in enumerate(roles_list):
        is_drum = role == "drums"
        prog = int((instrument_overrides or {}).get(role, gcfg["instruments"].get(role, 0)))
        notes: list[dict[str, Any]] = []
        for sec in sections:
            if role not in sec["tracks"]:
                continue
            energy = sec["energy"]
            if role == "melody":
                notes.extend(_build_melody_track(
                    sec, motif, key, eff_scale, bpb, energy, variation, vel_shift,
                    octave_shift, rng, ckpt=model_ckpt, creativity=creativity,
                    consistency=consistency, swing=swing,
                ))
            elif role == "chords":
                notes.extend(_build_chords_track(sec, gcfg, bpb, energy, vel_shift, swing, rng))
            elif role == "bass":
                notes.extend(_build_bass_track(sec, gcfg, key, eff_scale, bpb, energy, vel_shift, swing, rng))
            elif role == "arp":
                notes.extend(_build_arp_track(sec, gcfg, bpb, energy, vel_shift, swing, rng))
            elif role == "pad":
                notes.extend(_build_pad_track(sec, bpb, energy, vel_shift))
            elif role == "drums":
                notes.extend(_build_drums_track(sec, gcfg, bpb, energy, swing, rng))

        vol, pan = ROLE_MIX_DEFAULTS.get(role, (0.8, 0.0))
        notes.sort(key=lambda n: (n["start"], n["pitch"]))
        tracks.append({
            "id": f"trk_{role}",
            "name": ROLE_DISPLAY.get(role, role.title()),
            "role": role,
            "program": 0 if is_drum else prog,
            "channel": 9 if is_drum else t_idx,
            "patch": "drums" if is_drum else PROGRAM_TO_PATCH.get(prog, "piano"),
            "is_drum": is_drum,
            "color": TRACK_COLORS.get(role, TRACK_COLORS["other"]),
            "volume": vol,
            "pan": pan,
            "muted": False,
            "solo": False,
            "notes": notes,
        })

    comp = {
        "title": title.strip() or "Untitled Composition",
        "bpm": eff_bpm,
        "time_signature": [bpb, 4],
        "key": key,
        "scale": eff_scale,
        "genre": genre,
        "mood": mood,
        "structure": structure_name,
        "complexity": round(complexity, 2),
        "creativity": round(creativity, 2),
        "variation": round(variation, 2),
        "consistency": round(consistency, 2),
        "swing": round(swing, 2),
        "seed": seed,
        "model_name": model_name,
        "total_bars": cur_bar,
        "sections": sections,
        "tracks": tracks,
    }
    comp["metrics"] = evaluate_composition(comp)
    comp["waveform"] = compute_waveform_from_composition(comp, bins=120)
    return comp


def regenerate_target(
    comp: dict[str, Any],
    target_track_id: str | None = None,
    target_section_id: str | None = None,
    creativity: float | None = None,
    variation: float | None = None,
    consistency: float | None = None,
    model_ckpt: dict[str, Any] | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Surgically regenerate a single track, a single section, or one (section, track) cell."""
    updated = copy.deepcopy(comp)
    rng = random.Random(seed if seed is not None else random.randint(1, 9999999))
    genre = updated.get("genre", "Synthwave")
    mood = updated.get("mood", "Dreamy")
    key = updated.get("key", "C")
    scale = updated.get("scale", "minor")
    gcfg = GENRES.get(genre, GENRES["Synthwave"])
    mcfg = MOODS.get(mood, MOODS["Dreamy"])
    bpb = int((updated.get("time_signature") or [4, 4])[0])
    swing = float(updated.get("swing", gcfg.get("swing", 0.0)))
    complexity = float(updated.get("complexity", 0.65))
    eff_creat = float(creativity if creativity is not None else updated.get("creativity", 0.9))
    eff_var = float(variation if variation is not None else updated.get("variation", 0.45))
    eff_cons = float(consistency if consistency is not None else updated.get("consistency", 0.78))
    vel_shift = int(mcfg.get("vel_shift", 0))
    oct_shift = int(mcfg.get("octave_shift", 0))
    density = max(0.3, min(1.0, float(gcfg.get("density", 0.75)) * float(mcfg.get("density_mult", 1.0))))

    sections = updated.get("sections", [])
    if not sections:
        return updated

    target_secs = [s for s in sections if s["id"] == target_section_id] if target_section_id else sections
    ref_chords = target_secs[0].get("chords") or section_chord_plan(
        "Verse", pick_progression(genre, scale, mood, rng), 4, key, scale, genre, mood, rng
    )
    motif = _generate_melody_motif(key, scale, ref_chords, complexity, density, oct_shift, rng)

    for trk in updated.get("tracks", []):
        if target_track_id and trk["id"] != target_track_id:
            continue
        role = trk.get("role", "melody")
        if target_section_id:
            # Remove only notes inside the targeted section bar window
            sec_obj = target_secs[0]
            s0 = sec_obj["start_bar"] * bpb
            s1 = (sec_obj["start_bar"] + sec_obj["bars"]) * bpb
            kept = [n for n in trk["notes"] if not (s0 <= n["start"] < s1)]
        else:
            kept = []

        new_notes = []
        for sec in target_secs:
            energy = float(sec.get("energy", 0.78))
            chords = sec.get("chords") or ref_chords
            sec_for_gen = {**sec, "chords": chords}
            if role == "melody":
                new_notes.extend(_build_melody_track(
                    sec_for_gen, motif, key, scale, bpb, energy, eff_var, vel_shift,
                    oct_shift, rng, ckpt=model_ckpt, creativity=eff_creat,
                    consistency=eff_cons, swing=swing,
                ))
            elif role == "chords":
                new_notes.extend(_build_chords_track(sec_for_gen, gcfg, bpb, energy, vel_shift, swing, rng))
            elif role == "bass":
                new_notes.extend(_build_bass_track(sec_for_gen, gcfg, key, scale, bpb, energy, vel_shift, swing, rng))
            elif role == "arp":
                new_notes.extend(_build_arp_track(sec_for_gen, gcfg, bpb, energy, vel_shift, swing, rng))
            elif role == "pad":
                new_notes.extend(_build_pad_track(sec_for_gen, bpb, energy, vel_shift))
            elif role == "drums":
                new_notes.extend(_build_drums_track(sec_for_gen, gcfg, bpb, energy, swing, rng))

        trk["notes"] = sorted(kept + new_notes, key=lambda n: (n["start"], n["pitch"]))

    updated["metrics"] = evaluate_composition(updated)
    updated["waveform"] = compute_waveform_from_composition(updated, bins=120)
    return updated


def continue_composition(
    base_comp: dict[str, Any],
    extend_bars: int = 8,
    model_ckpt: dict[str, Any] | None = None,
    creativity: float = 0.88,
    consistency: float = 0.78,
    variation: float = 0.40,
    seed: int | None = None,
) -> dict[str, Any]:
    """Continue an uploaded or active MIDI composition smoothly by `extend_bars` bars."""
    updated = copy.deepcopy(base_comp)
    rng = random.Random(seed if seed is not None else random.randint(1, 9999999))
    bpb = int((updated.get("time_signature") or [4, 4])[0])
    start_bar = int(updated.get("total_bars", 4))
    key = updated.get("key", "C")
    scale = updated.get("scale", "minor")
    genre = updated.get("genre", "Custom")
    mood = updated.get("mood", "Dreamy")
    gcfg = GENRES.get(genre, GENRES["Lo-Fi" if updated.get("bpm", 110) < 95 else "Pop"])
    scale_pcs = get_scale_pcs(key, scale)
    swing = float(updated.get("swing", gcfg.get("swing", 0.0)))

    # Analyze existing chord progression for continuation
    existing_chords = []
    for s in updated.get("sections", []):
        existing_chords.extend(s.get("chords", []))
    if existing_chords:
        prog_tail = [c.get("roman", "I") for c in existing_chords[-4:]]
        if any(p not in ("I", "i", "V", "v") for p in prog_tail):
            base_prog = pick_progression(genre if genre in GENRES else "Pop", scale, mood, rng)
        else:
            base_prog = pick_progression(genre if genre in GENRES else "Pop", scale, mood, rng)
    else:
        base_prog = pick_progression("Pop", scale, mood, rng)

    ext_chords = section_chord_plan("Chorus", base_prog, extend_bars, key, scale, genre, mood, rng)
    new_sec = {
        "id": f"sec_cont_{uuid.uuid4().hex[:5]}",
        "name": "Continuation",
        "start_bar": start_bar,
        "bars": extend_bars,
        "energy": 0.85,
        "tracks": [t.get("role", "melody") for t in updated.get("tracks", [])],
        "chords": ext_chords,
    }

    # Try genuine neural REMI continuation from the last few bars!
    neural_by_role: dict[str, list[dict[str, Any]]] = {}
    if model_ckpt and model_ckpt.get("format") == "violet_remi_v2":
        tok = RemiTokenizer()
        prefix_ids, _ = tok.encode_composition(updated, transpose=0, max_bars=start_bar)
        seed_slice = prefix_ids[-min(72, len(prefix_ids)):]
        if seed_slice and seed_slice[-1] == tok.eos_id:
            seed_slice = seed_slice[:-1]
        gen_toks = generate_remi_tokens(
            ckpt=model_ckpt,
            seed_tokens=seed_slice,
            max_new_tokens=max(120, extend_bars * 36),
            temperature=creativity,
            top_k=24,
            top_p=0.92,
            repetition_penalty=1.10,
            scale_pcs=scale_pcs,
            chord_pcs=set(ext_chords[0]["pcs"]),
            consistency=consistency,
        )
        decoded = tok.decode_to_notes(gen_toks, bpb=bpb, start_bar=start_bar)
        max_end = (start_bar + extend_bars) * bpb
        for r, ns in decoded.items():
            clipped = []
            for n in ns:
                if n["start"] >= max_end:
                    continue
                n["id"] = _nid()
                n["duration"] = round(min(n["duration"], max_end - n["start"]), 4)
                if r != "drums" and consistency >= 0.45:
                    n["pitch"] = snap_to_scale(n["pitch"], key, scale)
                clipped.append(n)
            if clipped:
                neural_by_role[r] = clipped

    # Extract motif from the tail of the original melody so theory continuation stays faithful!
    tail_motif = []
    for trk in updated.get("tracks", []):
        if trk.get("role") == "melody" and trk.get("notes"):
            cutoff = max(0, (start_bar - 4) * bpb)
            for n in trk["notes"]:
                if n["start"] >= cutoff:
                    rel_beat = n["start"] - cutoff
                    tail_motif.append({
                        "bar": int(rel_beat // bpb) % 4,
                        "beat": round(rel_beat % bpb, 3),
                        "pitch": n["pitch"],
                        "dur": min(2.0, max(0.25, n["duration"])),
                        "vel_mult": 1.0,
                    })
    if not tail_motif:
        tail_motif = _generate_melody_motif(key, scale, ext_chords, 0.65, 0.8, 0, rng)

    for trk in updated.get("tracks", []):
        role = trk.get("role", "melody")
        if role in neural_by_role and len(neural_by_role[role]) >= max(3, extend_bars):
            trk["notes"].extend(neural_by_role[role])
        else:
            if role == "melody":
                add = _build_melody_track(new_sec, tail_motif, key, scale, bpb, 0.85, variation, 0, 0, rng,
                                          creativity=creativity, consistency=consistency, swing=swing)
            elif role == "chords":
                add = _build_chords_track(new_sec, gcfg, bpb, 0.80, 0, swing, rng)
            elif role == "bass":
                add = _build_bass_track(new_sec, gcfg, key, scale, bpb, 0.82, 0, swing, rng)
            elif role == "arp":
                add = _build_arp_track(new_sec, gcfg, bpb, 0.78, 0, swing, rng)
            elif role == "pad":
                add = _build_pad_track(new_sec, bpb, 0.70, 0)
            elif role == "drums":
                add = _build_drums_track(new_sec, gcfg, bpb, 0.84, swing, rng)
            else:
                add = []
            trk["notes"].extend(add)
        trk["notes"].sort(key=lambda n: (n["start"], n["pitch"]))

    updated.setdefault("sections", []).append(new_sec)
    updated["total_bars"] = start_bar + extend_bars
    updated["metrics"] = evaluate_composition(updated)
    updated["waveform"] = compute_waveform_from_composition(updated, bins=120)
    return updated


def transform_composition(comp: dict[str, Any], action: str, semitones: int = 0,
                          grid: float = 0.25) -> dict[str, Any]:
    """Quick musical utilities: transpose, quantize, humanize."""
    out = copy.deepcopy(comp)
    from core.theory import NOTE_NAMES
    if action == "transpose" and semitones:
        old_pc = NOTE_TO_PC.get(out.get("key", "C"), 0)
        out["key"] = NOTE_NAMES[(old_pc + semitones) % 12]
        for trk in out.get("tracks", []):
            if trk.get("is_drum"):
                continue
            for n in trk.get("notes", []):
                n["pitch"] = max(21, min(108, int(n["pitch"]) + semitones))
    elif action == "quantize":
        g = max(0.125, float(grid))
        for trk in out.get("tracks", []):
            for n in trk.get("notes", []):
                n["start"] = round(round(n["start"] / g) * g, 4)
                n["duration"] = max(g, round(round(n["duration"] / g) * g, 4))
    elif action == "humanize":
        rng = random.Random()
        for trk in out.get("tracks", []):
            for n in trk.get("notes", []):
                jitter = rng.uniform(-0.025, 0.025)
                n["start"] = max(0.0, round(n["start"] + jitter, 4))
                n["velocity"] = _clamp_vel(n.get("velocity", 90) + rng.randint(-9, 9))
    out["metrics"] = evaluate_composition(out)
    out["waveform"] = compute_waveform_from_composition(out, bins=120)
    return out
