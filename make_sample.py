"""Generate starter MIDI samples (preserves samples/sample.mid plus multi-track demo helper)."""
from __future__ import annotations

from pathlib import Path
import music
from core.composer import generate_composition
from core.midi_io import composition_to_midi


DEMO_SPECS = [
    {"filename": "demo_neon_synthwave.mid", "title": "Neon Horizon", "genre": "Synthwave", "mood": "Dreamy",
     "key": "A", "scale": "minor", "bpm": 106, "structure_name": "Compact Story (16 bars)", "seed": 101},
    {"filename": "demo_midnight_lofi.mid", "title": "Midnight Tape", "genre": "Lo-Fi", "mood": "Chill",
     "key": "F", "scale": "major", "bpm": 82, "structure_name": "Compact Story (16 bars)", "seed": 202},
    {"filename": "demo_velvet_jazz.mid", "title": "Velvet Alley", "genre": "Jazz", "mood": "Groovy",
     "key": "Bb", "scale": "major", "bpm": 122, "structure_name": "Compact Story (16 bars)", "seed": 303},
    {"filename": "demo_starlight_cinematic.mid", "title": "Starlight Rise", "genre": "Cinematic", "mood": "Epic",
     "key": "D", "scale": "harmonic_minor", "bpm": 90, "structure_name": "Compact Story (16 bars)", "seed": 404},
]


def build_demo_pack(target_dir: str | Path) -> list[Path]:
    """Write 4 rich multi-track MIDI files into target_dir (idempotent)."""
    out_dir = Path(target_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for spec in DEMO_SPECS:
        dest = out_dir / spec["filename"]
        comp = generate_composition(
            title=spec["title"], genre=spec["genre"], mood=spec["mood"],
            key=spec["key"], scale=spec["scale"], bpm=spec["bpm"],
            structure_name=spec["structure_name"], seed=spec["seed"],
        )
        composition_to_midi(comp, dest)
        paths.append(dest)
    return paths


if __name__ == "__main__":
    scale = [60, 62, 64, 67, 69, 72]
    motif = [0, 1, 2, 3, 2, 4, 3, 1, 2, 5, 4, 3, 1, 2, 0, 0]
    events = [(scale[(i + shift) % 6], d, d) for shift in (0, 1, 0, 2)
              for n, i in enumerate(motif) for d in [4 if n % 8 == 7 else 2]]
    Path("samples").mkdir(exist_ok=True)
    music.to_midi(events, "samples/sample.mid")
    print("Wrote samples/sample.mid")
