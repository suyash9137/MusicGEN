"""Music theory, key detection, chord voice-leading, genre/mood/instrument profiles, and song structure."""
from __future__ import annotations

import math
import random
import re
from typing import Any

NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
NOTE_TO_PC: dict[str, int] = {
    "C": 0, "B#": 0,
    "C#": 1, "DB": 1, "Db": 1,
    "D": 2,
    "D#": 3, "EB": 3, "Eb": 3,
    "E": 4, "FB": 4, "Fb": 4,
    "F": 5, "E#": 5,
    "F#": 6, "GB": 6, "Gb": 6,
    "G": 7,
    "G#": 8, "AB": 8, "Ab": 8,
    "A": 9,
    "A#": 10, "BB": 10, "Bb": 10,
    "B": 11, "CB": 11, "Cb": 11,
}

SCALES: dict[str, list[int]] = {
    "major": [0, 2, 4, 5, 7, 9, 11],
    "minor": [0, 2, 3, 5, 7, 8, 10],
    "harmonic_minor": [0, 2, 3, 5, 7, 8, 11],
    "melodic_minor": [0, 2, 3, 5, 7, 9, 11],
    "dorian": [0, 2, 3, 5, 7, 9, 10],
    "phrygian": [0, 1, 3, 5, 7, 8, 10],
    "lydian": [0, 2, 4, 6, 7, 9, 11],
    "mixolydian": [0, 2, 4, 5, 7, 9, 10],
    "pentatonic_major": [0, 2, 4, 7, 9],
    "pentatonic_minor": [0, 3, 5, 7, 10],
    "blues": [0, 3, 5, 6, 7, 10],
}

# Krumhansl-Schmuckler tonal hierarchy profiles
_KS_MAJOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
_KS_MINOR = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]

CHORD_TEMPLATES: dict[str, list[int]] = {
    "maj": [0, 4, 7],
    "min": [0, 3, 7],
    "dim": [0, 3, 6],
    "aug": [0, 4, 8],
    "sus2": [0, 2, 7],
    "sus4": [0, 5, 7],
    "maj7": [0, 4, 7, 11],
    "min7": [0, 3, 7, 10],
    "7": [0, 4, 7, 10],
    "m7b5": [0, 3, 6, 10],
    "dim7": [0, 3, 6, 9],
    "add9": [0, 4, 7, 14],
    "min9": [0, 3, 7, 10, 14],
    "maj9": [0, 4, 7, 11, 14],
    "9": [0, 4, 7, 10, 14],
}

# Canonical compact chord vocab for neural conditioning (12 roots * 4 qualities + N)
CHORD_VOCAB_QUALITIES = ["maj", "min", "7", "dim"]

INSTRUMENTS: list[dict[str, Any]] = [
    {"id": "grand_piano", "name": "Grand Piano", "program": 0, "category": "Keys", "patch": "piano", "role": "chords"},
    {"id": "bright_piano", "name": "Bright Piano", "program": 1, "category": "Keys", "patch": "piano", "role": "melody"},
    {"id": "electric_piano", "name": "Electric Piano", "program": 4, "category": "Keys", "patch": "epiano", "role": "chords"},
    {"id": "rhodes_fm", "name": "Lo-Fi Rhodes", "program": 5, "category": "Keys", "patch": "epiano", "role": "chords"},
    {"id": "vibraphone", "name": "Vibraphone / Bell", "program": 11, "category": "Mallet", "patch": "bell", "role": "arp"},
    {"id": "organ", "name": "Warm Organ", "program": 16, "category": "Keys", "patch": "organ", "role": "pad"},
    {"id": "acoustic_guitar", "name": "Acoustic Guitar", "program": 24, "category": "Guitar", "patch": "pluck", "role": "chords"},
    {"id": "electric_guitar", "name": "Clean Guitar", "program": 27, "category": "Guitar", "patch": "pluck", "role": "arp"},
    {"id": "muted_guitar", "name": "Funk Guitar", "program": 28, "category": "Guitar", "patch": "pluck", "role": "chords"},
    {"id": "acoustic_bass", "name": "Acoustic Bass", "program": 32, "category": "Bass", "patch": "bass", "role": "bass"},
    {"id": "finger_bass", "name": "Finger Bass", "program": 33, "category": "Bass", "patch": "bass", "role": "bass"},
    {"id": "synth_bass", "name": "Synth Bass", "program": 38, "category": "Bass", "patch": "subbass", "role": "bass"},
    {"id": "sub_bass", "name": "Sub Bass", "program": 39, "category": "Bass", "patch": "subbass", "role": "bass"},
    {"id": "strings", "name": "String Ensemble", "program": 48, "category": "Strings", "patch": "strings", "role": "pad"},
    {"id": "violin", "name": "Solo Violin", "program": 40, "category": "Strings", "patch": "strings", "role": "melody"},
    {"id": "cello", "name": "Warm Cello", "program": 42, "category": "Strings", "patch": "strings", "role": "bass"},
    {"id": "choir_pad", "name": "Vocal Choir Pad", "program": 52, "category": "Pad", "patch": "pad", "role": "pad"},
    {"id": "brass", "name": "Synth Brass", "program": 62, "category": "Brass", "patch": "brass", "role": "chords"},
    {"id": "sax", "name": "Tenor Sax", "program": 66, "category": "Wind", "patch": "lead", "role": "melody"},
    {"id": "flute", "name": "Concert Flute", "program": 73, "category": "Wind", "patch": "bell", "role": "melody"},
    {"id": "synth_lead", "name": "Analog Lead", "program": 80, "category": "Synth", "patch": "lead", "role": "melody"},
    {"id": "saw_lead", "name": "Detuned Saw Lead", "program": 81, "category": "Synth", "patch": "lead", "role": "melody"},
    {"id": "warm_pad", "name": "Warm Analog Pad", "program": 89, "category": "Pad", "patch": "pad", "role": "pad"},
    {"id": "halo_pad", "name": "Shimmer Halo Pad", "program": 94, "category": "Pad", "patch": "pad", "role": "pad"},
    {"id": "synth_arp", "name": "Crystal Arp", "program": 99, "category": "Synth", "patch": "pluck", "role": "arp"},
    {"id": "kalimba", "name": "Kalimba Pluck", "program": 108, "category": "Mallet", "patch": "bell", "role": "arp"},
    {"id": "drums", "name": "Drum Kit", "program": 0, "category": "Drums", "patch": "drums", "role": "drums", "is_drum": True},
]

PROGRAM_TO_PATCH: dict[int, str] = {inst["program"]: inst["patch"] for inst in INSTRUMENTS if not inst.get("is_drum")}

TRACK_COLORS: dict[str, str] = {
    "melody": "#a78bfa",   # violet lead
    "chords": "#38bdf8",   # cyan harmony
    "bass": "#f59e0b",     # amber low-end
    "arp": "#34d399",      # emerald texture
    "pad": "#e879f9",      # orchid wash
    "drums": "#fb7185",    # coral rhythm
    "other": "#94a3b8",    # slate
}

SECTION_COLORS: dict[str, str] = {
    "Intro": "#64748b",
    "Verse": "#38bdf8",
    "Pre-Chorus": "#818cf8",
    "Chorus": "#a78bfa",
    "Drop": "#f43f5e",
    "Bridge": "#f59e0b",
    "Solo": "#34d399",
    "Outro": "#475569",
}

GENRES: dict[str, dict[str, Any]] = {
    "Lo-Fi": {
        "bpm_range": [70, 92], "default_bpm": 82, "default_scale": "major", "swing": 0.18,
        "description": "Dusty seventh chords, laid-back swing drums, mellow melodies.",
        "progressions": {
            "major": [["Imaj7", "vi7", "ii7", "V7"], ["IVmaj7", "iii7", "ii7", "Imaj7"], ["Imaj7", "iii7", "IVmaj7", "V7"]],
            "minor": [["i7", "iv7", "VII7", "III"], ["i7", "VI", "ii7b5", "V7"], ["iv7", "i7", "VI", "V7"]],
        },
        "instruments": {"melody": 4, "chords": 5, "bass": 33, "arp": 11, "pad": 89, "drums": 0},
        "drum_style": "lofi", "bass_style": "chill", "chord_style": "sustained", "arp_style": "sparse",
        "density": 0.65,
    },
    "Pop": {
        "bpm_range": [100, 128], "default_bpm": 118, "default_scale": "major", "swing": 0.0,
        "description": "Catchy hooks, tight four-on-the-floor or backbeat groove, wide chorus lift.",
        "progressions": {
            "major": [["I", "V", "vi", "IV"], ["vi", "IV", "I", "V"], ["I", "vi", "IV", "V"], ["IV", "V", "iii", "vi"]],
            "minor": [["i", "VI", "III", "VII"], ["i", "VII", "VI", "VII"], ["VI", "VII", "i", "v"]],
        },
        "instruments": {"melody": 0, "chords": 1, "bass": 33, "arp": 99, "pad": 89, "drums": 0},
        "drum_style": "pop", "bass_style": "driving", "chord_style": "rhythmic", "arp_style": "eighth",
        "density": 0.85,
    },
    "Synthwave": {
        "bpm_range": [86, 124], "default_bpm": 104, "default_scale": "minor", "swing": 0.0,
        "description": "Retro neon arpeggios, pulsing eighth-note bass, wide analog pads.",
        "progressions": {
            "minor": [["i", "VI", "III", "VII"], ["vi", "IV", "I", "V"], ["i", "VII", "VI", "V"], ["i", "iv", "VI", "V"]],
            "major": [["I", "iii", "IV", "V"], ["vi", "IV", "I", "V"]],
        },
        "instruments": {"melody": 81, "chords": 62, "bass": 38, "arp": 99, "pad": 94, "drums": 0},
        "drum_style": "synthwave", "bass_style": "pulse8", "chord_style": "sustained", "arp_style": "sixteenth",
        "density": 0.9,
    },
    "Jazz": {
        "bpm_range": [92, 160], "default_bpm": 124, "default_scale": "major", "swing": 0.28,
        "description": "Extended ii-V-I harmony, walking basslines, swung ride rhythms.",
        "progressions": {
            "major": [["ii7", "V7", "Imaj7", "vi7"], ["Imaj7", "vi7", "ii7", "V7"], ["iii7", "vi7", "ii7", "V7"]],
            "minor": [["ii7b5", "V7", "i7", "i7"], ["i7", "iv7", "ii7b5", "V7"]],
        },
        "instruments": {"melody": 66, "chords": 4, "bass": 32, "arp": 11, "pad": 16, "drums": 0},
        "drum_style": "jazz", "bass_style": "walking", "chord_style": "comping", "arp_style": "sparse",
        "density": 0.78,
    },
    "Classical": {
        "bpm_range": [72, 136], "default_bpm": 98, "default_scale": "minor", "swing": 0.0,
        "description": "Balanced counterpoint, Alberti accompaniment, expressive string swells.",
        "progressions": {
            "major": [["I", "IV", "V", "I"], ["I", "vi", "IV", "V"], ["I", "V", "vi", "iii"]],
            "minor": [["i", "iv", "V", "i"], ["i", "VI", "ii7b5", "V"], ["i", "VII", "VI", "V"]],
        },
        "instruments": {"melody": 40, "chords": 0, "bass": 42, "arp": 0, "pad": 48, "drums": 0},
        "drum_style": "none", "bass_style": "pedal", "chord_style": "arpeggiated", "arp_style": "alberti",
        "density": 0.72,
    },
    "Ambient": {
        "bpm_range": [55, 80], "default_bpm": 66, "default_scale": "lydian", "swing": 0.0,
        "description": "Atmospheric washes, slow harmonic drift, spacious bell motifs.",
        "progressions": {
            "major": [["Imaj9", "IVmaj7", "Imaj9", "V"], ["Imaj7", "iii7", "IVmaj7", "ii7"]],
            "minor": [["i7", "VI", "III", "VII"], ["i7", "iv7", "VI", "v7"]],
        },
        "instruments": {"melody": 73, "chords": 89, "bass": 39, "arp": 108, "pad": 94, "drums": 0},
        "drum_style": "ambient", "bass_style": "pedal", "chord_style": "sustained", "arp_style": "sparse",
        "density": 0.35,
    },
    "EDM": {
        "bpm_range": [122, 140], "default_bpm": 128, "default_scale": "minor", "swing": 0.0,
        "description": "Driving four-on-the-floor kick, euphoric builds, high-energy drops.",
        "progressions": {
            "minor": [["i", "VI", "III", "VII"], ["vi", "IV", "I", "V"], ["i", "VII", "VI", "VII"]],
            "major": [["I", "V", "vi", "IV"], ["IV", "V", "vi", "I"]],
        },
        "instruments": {"melody": 81, "chords": 62, "bass": 39, "arp": 99, "pad": 89, "drums": 0},
        "drum_style": "edm", "bass_style": "offbeat", "chord_style": "stabs", "arp_style": "sixteenth",
        "density": 0.95,
    },
    "Hip-Hop": {
        "bpm_range": [76, 102], "default_bpm": 90, "default_scale": "minor", "swing": 0.14,
        "description": "Boom-bap or trap pocket, deep sub bass, moody minor keys.",
        "progressions": {
            "minor": [["i7", "VI", "iv7", "V7"], ["i7", "VII", "VI", "v7"], ["i", "bII", "i", "V"]],
            "major": [["IVmaj7", "iii7", "ii7", "I"], ["vi7", "IVmaj7", "I", "V"]],
        },
        "instruments": {"melody": 0, "chords": 5, "bass": 39, "arp": 11, "pad": 52, "drums": 0},
        "drum_style": "hiphop", "bass_style": "syncopated", "chord_style": "sustained", "arp_style": "sparse",
        "density": 0.72,
    },
    "Rock": {
        "bpm_range": [108, 148], "default_bpm": 126, "default_scale": "minor", "swing": 0.0,
        "description": "Punchy backbeat drums, driving root bass, anthemic hook melodies.",
        "progressions": {
            "major": [["I", "IV", "V", "IV"], ["I", "V", "vi", "IV"], ["I", "VII", "IV", "I"]],
            "minor": [["i", "VII", "VI", "VII"], ["i", "iv", "VII", "III"], ["i", "VI", "iv", "V"]],
        },
        "instruments": {"melody": 80, "chords": 27, "bass": 33, "arp": 24, "pad": 16, "drums": 0},
        "drum_style": "rock", "bass_style": "driving", "chord_style": "rhythmic", "arp_style": "eighth",
        "density": 0.88,
    },
    "Cinematic": {
        "bpm_range": [68, 118], "default_bpm": 88, "default_scale": "harmonic_minor", "swing": 0.0,
        "description": "Wide string harmonies, heroic brass lifts, dramatic dynamic arcs.",
        "progressions": {
            "minor": [["i", "VI", "III", "VII"], ["i", "iv", "VI", "V"], ["i", "v", "VI", "VII"]],
            "major": [["I", "V", "vi", "IV"], ["IV", "I", "V", "vi"]],
        },
        "instruments": {"melody": 40, "chords": 48, "bass": 42, "arp": 0, "pad": 52, "drums": 0},
        "drum_style": "cinematic", "bass_style": "pedal", "chord_style": "sustained", "arp_style": "eighth",
        "density": 0.74,
    },
    "Funk": {
        "bpm_range": [98, 122], "default_bpm": 110, "default_scale": "dorian", "swing": 0.12,
        "description": "Syncopated bass pocket, crisp chord stabs, groovy hi-hat patterns.",
        "progressions": {
            "minor": [["i7", "IV7", "i7", "IV7"], ["i7", "ii7", "III", "IV7"]],
            "major": [["I7", "IV7", "I7", "V7"], ["ii7", "V7", "I7", "vi7"]],
        },
        "instruments": {"melody": 66, "chords": 28, "bass": 33, "arp": 4, "pad": 62, "drums": 0},
        "drum_style": "funk", "bass_style": "funk", "chord_style": "stabs", "arp_style": "sixteenth",
        "density": 0.88,
    },
    "Bossa Nova": {
        "bpm_range": [112, 144], "default_bpm": 128, "default_scale": "major", "swing": 0.06,
        "description": "Warm nylon guitar syncopation, silky seventh harmony, gentleclave groove.",
        "progressions": {
            "major": [["Imaj7", "ii7", "V7", "Imaj7"], ["Imaj7", "VI7", "ii7", "V7"]],
            "minor": [["i7", "iv7", "VII7", "IIImaj7"], ["i7", "ii7b5", "V7", "i7"]],
        },
        "instruments": {"melody": 73, "chords": 24, "bass": 32, "arp": 11, "pad": 89, "drums": 0},
        "drum_style": "bossa", "bass_style": "bossa", "chord_style": "bossa", "arp_style": "sparse",
        "density": 0.68,
    },
}

MOODS: dict[str, dict[str, Any]] = {
    "Dreamy": {"scale_hint": "lydian", "vel_shift": -10, "octave_shift": 0, "density_mult": 0.82, "extension_prob": 0.85},
    "Euphoric": {"scale_hint": "major", "vel_shift": 10, "octave_shift": 0, "density_mult": 1.08, "extension_prob": 0.55},
    "Melancholic": {"scale_hint": "minor", "vel_shift": -8, "octave_shift": 0, "density_mult": 0.78, "extension_prob": 0.70},
    "Dark": {"scale_hint": "phrygian", "vel_shift": 2, "octave_shift": -1, "density_mult": 0.88, "extension_prob": 0.45},
    "Chill": {"scale_hint": "dorian", "vel_shift": -14, "octave_shift": 0, "density_mult": 0.70, "extension_prob": 0.90},
    "Energetic": {"scale_hint": "mixolydian", "vel_shift": 14, "octave_shift": 0, "density_mult": 1.15, "extension_prob": 0.35},
    "Tense": {"scale_hint": "harmonic_minor", "vel_shift": 6, "octave_shift": 0, "density_mult": 0.95, "extension_prob": 0.60},
    "Nostalgic": {"scale_hint": "major", "vel_shift": -6, "octave_shift": 0, "density_mult": 0.80, "extension_prob": 0.80},
    "Epic": {"scale_hint": "minor", "vel_shift": 16, "octave_shift": 0, "density_mult": 1.05, "extension_prob": 0.45},
    "Groovy": {"scale_hint": "dorian", "vel_shift": 4, "octave_shift": 0, "density_mult": 1.00, "extension_prob": 0.75},
}

STRUCTURE_TEMPLATES: dict[str, list[dict[str, Any]]] = {
    "Standard Song": [
        {"name": "Intro", "bars": 4, "energy": 0.35, "tracks": ["chords", "pad", "arp"]},
        {"name": "Verse", "bars": 8, "energy": 0.60, "tracks": ["melody", "chords", "bass", "drums"]},
        {"name": "Chorus", "bars": 8, "energy": 0.95, "tracks": ["melody", "chords", "bass", "arp", "pad", "drums"]},
        {"name": "Bridge", "bars": 4, "energy": 0.55, "tracks": ["chords", "pad", "melody", "bass"]},
        {"name": "Outro", "bars": 4, "energy": 0.30, "tracks": ["chords", "pad", "melody"]},
    ],
    "Extended Arrangement": [
        {"name": "Intro", "bars": 4, "energy": 0.30, "tracks": ["pad", "arp"]},
        {"name": "Verse", "bars": 8, "energy": 0.55, "tracks": ["melody", "chords", "bass", "drums"]},
        {"name": "Pre-Chorus", "bars": 4, "energy": 0.75, "tracks": ["melody", "chords", "bass", "arp", "drums"]},
        {"name": "Chorus", "bars": 8, "energy": 0.98, "tracks": ["melody", "chords", "bass", "arp", "pad", "drums"]},
        {"name": "Verse", "bars": 4, "energy": 0.62, "tracks": ["melody", "chords", "bass", "drums"]},
        {"name": "Bridge", "bars": 4, "energy": 0.52, "tracks": ["chords", "pad", "arp", "bass"]},
        {"name": "Chorus", "bars": 8, "energy": 1.00, "tracks": ["melody", "chords", "bass", "arp", "pad", "drums"]},
        {"name": "Outro", "bars": 4, "energy": 0.28, "tracks": ["chords", "pad"]},
    ],
    "Electronic Drop": [
        {"name": "Intro", "bars": 4, "energy": 0.40, "tracks": ["pad", "arp", "drums"]},
        {"name": "Pre-Chorus", "bars": 4, "energy": 0.78, "tracks": ["chords", "arp", "pad", "drums"]},
        {"name": "Drop", "bars": 8, "energy": 1.00, "tracks": ["melody", "chords", "bass", "arp", "drums"]},
        {"name": "Bridge", "bars": 4, "energy": 0.45, "tracks": ["chords", "pad", "melody"]},
        {"name": "Drop", "bars": 8, "energy": 1.00, "tracks": ["melody", "chords", "bass", "arp", "pad", "drums"]},
        {"name": "Outro", "bars": 4, "energy": 0.30, "tracks": ["pad", "bass", "drums"]},
    ],
    "Quick Loop (8 bars)": [
        {"name": "Chorus", "bars": 8, "energy": 0.88, "tracks": ["melody", "chords", "bass", "arp", "pad", "drums"]},
    ],
    "Compact Story (16 bars)": [
        {"name": "Intro", "bars": 4, "energy": 0.40, "tracks": ["chords", "pad", "arp"]},
        {"name": "Verse", "bars": 4, "energy": 0.68, "tracks": ["melody", "chords", "bass", "drums"]},
        {"name": "Chorus", "bars": 4, "energy": 0.96, "tracks": ["melody", "chords", "bass", "arp", "pad", "drums"]},
        {"name": "Outro", "bars": 4, "energy": 0.35, "tracks": ["chords", "pad", "melody"]},
    ],
}


def normalize_note_name(name: str) -> str:
    pc = NOTE_TO_PC.get(name.strip(), 0)
    return NOTE_NAMES[pc]


def get_scale_pcs(key: str, scale: str) -> set[int]:
    root = NOTE_TO_PC.get(key.strip(), 0)
    intervals = SCALES.get(scale, SCALES["major"])
    return {(root + i) % 12 for i in intervals}


def get_scale_notes(key: str, scale: str, low: int = 36, high: int = 96) -> list[int]:
    pcs = get_scale_pcs(key, scale)
    return [p for p in range(low, high + 1) if p % 12 in pcs]


def snap_to_scale(pitch: int, key: str, scale: str) -> int:
    pcs = get_scale_pcs(key, scale)
    if pitch % 12 in pcs:
        return pitch
    for offset in (1, -1, 2, -2):
        cand = pitch + offset
        if 12 <= cand <= 108 and cand % 12 in pcs:
            return cand
    return max(12, min(108, pitch))


def _pearson(a: list[float], b: list[float]) -> float:
    ma = sum(a) / len(a)
    mb = sum(b) / len(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    den = math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
    return num / den if den > 1e-12 else 0.0


def detect_key_from_histogram(hist: list[float]) -> tuple[str, str, float]:
    """Fast Krumhansl-Schmuckler key detection returning (key, scale, confidence 0..1)."""
    if sum(hist) <= 1e-9:
        return "C", "major", 0.0
    best_score = -2.0
    second_score = -2.0
    best = ("C", "major")
    for tonic in range(12):
        rot = [hist[(tonic + i) % 12] for i in range(12)]
        for scale_name, profile in (("major", _KS_MAJOR), ("minor", _KS_MINOR)):
            r = _pearson(rot, profile)
            if r > best_score:
                second_score = best_score
                best_score = r
                best = (NOTE_NAMES[tonic], scale_name)
            elif r > second_score:
                second_score = r
    conf = max(0.0, min(1.0, (best_score + 0.2) * 0.75 + max(0.0, best_score - second_score)))
    return best[0], best[1], round(conf, 3)


def recognize_chord(pcs_weights: dict[int, float]) -> tuple[int, str, str]:
    """Return (root_pc, quality, display_symbol) matching weighted pitch classes."""
    if not pcs_weights:
        return 0, "maj", "C"
    total = sum(pcs_weights.values()) or 1.0
    best_score = -1.0
    best_root = 0
    best_qual = "maj"
    for root in range(12):
        for qual in ("maj", "min", "maj7", "min7", "7", "dim", "sus4", "sus2"):
            tmpl = CHORD_TEMPLATES[qual]
            tmpl_pcs = {(root + i) % 12 for i in tmpl}
            in_weight = sum(w for pc, w in pcs_weights.items() if pc in tmpl_pcs)
            out_weight = total - in_weight
            root_bonus = pcs_weights.get(root, 0.0) * 0.35
            # slight preference for triads over ambiguous extensions unless 7th strongly present
            simplicity = 0.06 if len(tmpl) == 3 else 0.0
            score = (in_weight - 0.55 * out_weight + root_bonus) / total + simplicity
            if score > best_score:
                best_score = score
                best_root = root
                best_qual = qual
    suffix = "" if best_qual == "maj" else ("m" if best_qual == "min" else best_qual.replace("min", "m"))
    return best_root, best_qual, f"{NOTE_NAMES[best_root]}{suffix}"


def compact_chord_id(root_pc: int, qual: str) -> str:
    """Map rich chord quality into compact canonical token string."""
    if qual in ("min", "min7", "min9"):
        q = "min"
    elif qual in ("7", "9", "sus4", "sus2"):
        q = "7"
    elif qual in ("dim", "dim7", "m7b5"):
        q = "dim"
    else:
        q = "maj"
    return f"{root_pc % 12}_{q}"


_ROMAN_RE = re.compile(r"^(b|#)?(IV|VI|VII|III|II|V|I|iv|vi|vii|iii|ii|v|i)(.*)$")
_ROMAN_DEGREE = {"i": 0, "ii": 1, "iii": 2, "iv": 3, "v": 4, "vi": 5, "vii": 6}


def parse_roman_chord(symbol: str, key: str, scale: str) -> tuple[int, str, str]:
    """Parse a Roman numeral chord symbol in (key, scale) -> (root_pc, quality, chord_symbol)."""
    m = _ROMAN_RE.match(symbol.strip())
    if not m:
        r = NOTE_TO_PC.get(key, 0)
        q = "min" if "minor" in scale or scale in ("dorian", "phrygian") else "maj"
        return r, q, f"{NOTE_NAMES[r]}{'m' if q == 'min' else ''}"
    acc, rom, ext = m.groups()
    key_pc = NOTE_TO_PC.get(key, 0)
    intervals = SCALES.get(scale, SCALES["major"])
    # For pentatonic/blues map onto parent diatonic scale
    if len(intervals) < 7:
        intervals = SCALES["minor"] if "minor" in scale or scale == "blues" else SCALES["major"]
    deg = _ROMAN_DEGREE[rom.lower()]
    shift = -1 if acc == "b" else (1 if acc == "#" else 0)
    root_pc = (key_pc + intervals[deg] + shift) % 12
    is_minor = rom == rom.lower()
    if ext == "7b5" or ext == "m7b5":
        qual = "m7b5"
    elif ext == "dim7":
        qual = "dim7"
    elif ext == "dim" or ext == "o":
        qual = "dim"
    elif ext == "maj9":
        qual = "maj9"
    elif ext == "maj7":
        qual = "maj7"
    elif ext == "add9":
        qual = "add9"
    elif ext == "sus2":
        qual = "sus2"
    elif ext == "sus4":
        qual = "sus4"
    elif ext == "9":
        qual = "min9" if is_minor else "9"
    elif ext == "7":
        qual = "min7" if is_minor else "7"
    else:
        qual = "min" if is_minor else "maj"
    disp_suffix = "" if qual == "maj" else ("m" if qual == "min" else qual.replace("min", "m"))
    return root_pc, qual, f"{NOTE_NAMES[root_pc]}{disp_suffix}"


def voice_chord(root_pc: int, qual: str, prev_voicing: list[int] | None = None,
                center_midi: int = 60, allow_extensions: bool = True) -> list[int]:
    """Generate smooth voice-led chord MIDI pitches around center_midi."""
    tmpl = CHORD_TEMPLATES.get(qual, CHORD_TEMPLATES["maj"])
    if not allow_extensions and len(tmpl) > 3:
        tmpl = tmpl[:3]
    pcs = [(root_pc + i) % 12 for i in tmpl]
    if not prev_voicing:
        notes = []
        base = center_midi - 6
        for i, offset in enumerate(tmpl):
            p = base + ((root_pc - base % 12 + 12) % 12) + offset
            while p < center_midi - 9:
                p += 12
            while p > center_midi + 10:
                p -= 12
            notes.append(p)
        return sorted(set(notes))
    # Place each pitch class closest to the previous voicing's centroid / nearest note
    target_avg = sum(prev_voicing) / len(prev_voicing)
    best: list[int] = []
    for pc in pcs:
        cands = [p for p in range(center_midi - 14, center_midi + 15) if p % 12 == pc]
        chosen = min(cands, key=lambda p: (abs(p - target_avg) * 0.4 + min(abs(p - pv) for pv in prev_voicing)))
        best.append(chosen)
    best = sorted(set(best))
    # Avoid super muddy clusters below C3
    while best and best[0] < 48:
        best[0] += 12
        best.sort()
    return best


def pick_progression(genre: str, scale: str, mood: str, rng: random.Random) -> list[str]:
    g = GENRES.get(genre, GENRES["Pop"])
    bucket = "minor" if scale in ("minor", "harmonic_minor", "melodic_minor", "dorian", "phrygian", "pentatonic_minor", "blues") else "major"
    progs = g["progressions"].get(bucket) or next(iter(g["progressions"].values()))
    prog = list(rng.choice(progs))
    ext_prob = MOODS.get(mood, {}).get("extension_prob", 0.5)
    upgraded = []
    for ch in prog:
        if rng.random() < ext_prob and len(ch) <= 3 and "dim" not in ch and "sus" not in ch and "7" not in ch and "9" not in ch:
            if ch in ("I", "IV", "III", "VI"):
                ch = ch + ("maj7" if rng.random() < 0.7 else "add9")
            elif ch in ("ii", "iii", "vi", "i", "iv"):
                ch = ch + ("7" if rng.random() < 0.8 else "")
            elif ch == "V":
                ch = "V7"
        upgraded.append(ch)
    return upgraded


def section_chord_plan(section_name: str, base_prog: list[str], bars: int, key: str, scale: str,
                       genre: str, mood: str, rng: random.Random) -> list[dict[str, Any]]:
    """Build per-bar chord plan for a song section with harmonic movement for Bridge/Chorus/Outro."""
    prog = list(base_prog)
    if section_name == "Bridge" and len(prog) >= 4:
        # Rotate/contrast starting chord for lift and tension
        prog = [prog[1], prog[2], prog[0], prog[3]]
    elif section_name == "Pre-Chorus" and len(prog) >= 4:
        # End on dominant/subdominant tension
        prog = [prog[2], prog[1], prog[3], "V7" if "minor" not in scale else "V"]
    elif section_name == "Outro" and bars >= 2:
        tonic = "i" if "minor" in scale or scale in ("dorian", "phrygian") else "I"
        prog = prog[: max(1, bars - 1)] + [tonic]

    result = []
    prev_voicing: list[int] | None = None
    allow_ext = MOODS.get(mood, {}).get("extension_prob", 0.5) > 0.35 or genre in ("Jazz", "Lo-Fi", "Bossa Nova", "Ambient")
    for b in range(bars):
        rom = prog[b % len(prog)]
        root_pc, qual, sym = parse_roman_chord(rom, key, scale)
        voicing = voice_chord(root_pc, qual, prev_voicing, center_midi=60, allow_extensions=allow_ext)
        prev_voicing = voicing
        result.append({
            "bar": b,
            "roman": rom,
            "symbol": sym,
            "root_pc": root_pc,
            "quality": qual,
            "chord_id": compact_chord_id(root_pc, qual),
            "voicing": voicing,
            "pcs": sorted({p % 12 for p in voicing}),
        })
    return result


def get_catalog() -> dict[str, Any]:
    """Return UI-friendly catalogs for genres, moods, scales, keys, instruments, and structures."""
    return {
        "keys": NOTE_NAMES,
        "scales": list(SCALES.keys()),
        "genres": {k: {fk: fv for fk, fv in v.items() if fk != "progressions"} for k, v in GENRES.items()},
        "moods": MOODS,
        "instruments": INSTRUMENTS,
        "structures": STRUCTURE_TEMPLATES,
        "track_colors": TRACK_COLORS,
        "section_colors": SECTION_COLORS,
    }
