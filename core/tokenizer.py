"""Compact REMI-inspired structured multi-track MIDI tokenizer (~270 tokens).

Encodes: BAR, POS (16th-note position in bar), CHORD (root_quality), TRACK (role),
PITCH (0..127, pitched or GM drum), DUR (quantized 16ths), VEL (8 dynamic bins).
Supports key-transposition augmentation on pitched notes without touching drums.
"""
from __future__ import annotations

from collections import Counter
from typing import Any

from core.theory import CHORD_VOCAB_QUALITIES, compact_chord_id, recognize_chord

# Quantized duration buckets in 16th-note steps (1 = 16th, 4 = quarter, 16 = whole bar, 32 = 2 bars)
DUR_BINS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]
VEL_BINS = [32, 48, 64, 78, 92, 104, 116, 127]
ROLES = ["melody", "chords", "bass", "arp", "pad", "drums"]

SPECIAL_TOKENS = ["<PAD>", "<BOS>", "<EOS>", "<UNK>"]


class RemiTokenizer:
    def __init__(self) -> None:
        self.tokens: list[str] = list(SPECIAL_TOKENS)
        self.tokens.append("BAR")
        self.tokens.extend([f"POS_{i}" for i in range(16)])
        self.tokens.append("CHORD_N")
        for r in range(12):
            for q in CHORD_VOCAB_QUALITIES:
                self.tokens.append(f"CHORD_{r}_{q}")
        self.tokens.extend([f"TRK_{r}" for r in ROLES])
        self.tokens.extend([f"PITCH_{p}" for p in range(24, 109)])      # piano range C1..C8
        self.tokens.extend([f"DRUM_{p}" for p in [35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 53, 57]])
        self.tokens.extend([f"DUR_{d}" for d in DUR_BINS])
        self.tokens.extend([f"VEL_{i}" for i in range(len(VEL_BINS))])

        self.tok2id = {t: i for i, t in enumerate(self.tokens)}
        self.id2tok = {i: t for i, t in enumerate(self.tokens)}
        self.pad_id = self.tok2id["<PAD>"]
        self.bos_id = self.tok2id["<BOS>"]
        self.eos_id = self.tok2id["<EOS>"]
        self.unk_id = self.tok2id["<UNK>"]

        self.pitch_ids = [self.tok2id[f"PITCH_{p}"] for p in range(24, 109)]
        self.drum_ids = [self.tok2id[t] for t in self.tokens if t.startswith("DRUM_")]
        self.dur_ids = [self.tok2id[f"DUR_{d}"] for d in DUR_BINS]
        self.vel_ids = [self.tok2id[f"VEL_{i}"] for i in range(len(VEL_BINS))]
        self.pos_ids = [self.tok2id[f"POS_{i}"] for i in range(16)]
        self.chord_ids = [self.tok2id[t] for t in self.tokens if t.startswith("CHORD_")]
        self.trk_ids = [self.tok2id[f"TRK_{r}"] for r in ROLES]
        self.bar_id = self.tok2id["BAR"]

    @property
    def vocab_size(self) -> int:
        return len(self.tokens)

    @staticmethod
    def quantize_dur(steps_16th: float) -> int:
        return min(DUR_BINS, key=lambda b: abs(b - max(1.0, steps_16th)))

    @staticmethod
    def quantize_vel(velocity: int) -> int:
        v = max(1, min(127, int(velocity)))
        return min(range(len(VEL_BINS)), key=lambda i: abs(VEL_BINS[i] - v))

    def _map_drum(self, pitch: int) -> str:
        tok = f"DRUM_{pitch}"
        if tok in self.tok2id:
            return tok
        # Map rare percussion to nearest standard GM voice
        if pitch < 37:
            return "DRUM_36"
        if pitch in (38, 40):
            return "DRUM_38"
        if pitch <= 44:
            return "DRUM_42"
        if pitch <= 48:
            return "DRUM_46"
        return "DRUM_49"

    def encode_composition(self, comp: dict[str, Any], transpose: int = 0,
                           include_roles: set[str] | None = None,
                           max_bars: int = 64) -> tuple[list[int], list[str]]:
        """Encode CompositionData into (token_ids, chord_ids_per_bar)."""
        bpb = int((comp.get("time_signature") or [4, 4])[0])
        steps_per_bar = min(16, bpb * 4)
        by_bar: dict[int, list[tuple[int, str, int, int, int]]] = {}
        bar_pc_weights: dict[int, dict[int, float]] = {}

        for trk in comp.get("tracks", []):
            role = trk.get("role", "melody")
            if role == "other":
                role = "melody" if not trk.get("is_drum") else "drums"
            if role not in ROLES:
                role = "melody"
            if include_roles and role not in include_roles:
                continue
            is_drum = bool(trk.get("is_drum"))
            for n in trk.get("notes", []):
                step_abs = int(round(float(n["start"]) * 4))
                bar = step_abs // max(1, bpb * 4)
                if bar >= max_bars:
                    continue
                pos = min(steps_per_bar - 1, step_abs % max(1, bpb * 4))
                pitch = int(n["pitch"])
                if not is_drum:
                    pitch = pitch + transpose
                    while pitch < 24:
                        pitch += 12
                    while pitch > 108:
                        pitch -= 12
                    dur_w = max(0.25, float(n["duration"]))
                    w = bar_pc_weights.setdefault(bar, {})
                    w[pitch % 12] = w.get(pitch % 12, 0.0) + dur_w
                dur_q = self.quantize_dur(float(n["duration"]) * 4)
                vel_q = self.quantize_vel(int(n.get("velocity", 90)))
                by_bar.setdefault(bar, []).append((pos, role, pitch, dur_q, vel_q))

        if not by_bar:
            return [self.bos_id, self.eos_id], []

        role_order = {r: i for i, r in enumerate(ROLES)}
        ids = [self.bos_id]
        chords_seq: list[str] = []
        last_bar = min(max_bars - 1, max(by_bar.keys()))
        for bar in range(last_bar + 1):
            ids.append(self.bar_id)
            weights = bar_pc_weights.get(bar)
            if weights:
                rpc, qual, _ = recognize_chord(weights)
                cid = compact_chord_id(rpc, qual)
                chords_seq.append(cid)
                ctok = f"CHORD_{cid}"
                ids.append(self.tok2id.get(ctok, self.tok2id["CHORD_N"]))
            else:
                ids.append(self.tok2id["CHORD_N"])

            events = sorted(by_bar.get(bar, []), key=lambda e: (e[0], role_order.get(e[1], 9), -e[2]))
            # Cap dense bars so sequences stay lean & musical
            if len(events) > 48:
                events = events[:48]
            last_pos = -1
            last_role = None
            for pos, role, pitch, dur_q, vel_q in events:
                if pos != last_pos:
                    ids.append(self.tok2id[f"POS_{pos}"])
                    last_pos = pos
                    last_role = None
                if role != last_role:
                    ids.append(self.tok2id[f"TRK_{role}"])
                    last_role = role
                if role == "drums":
                    ids.append(self.tok2id[self._map_drum(pitch)])
                else:
                    ids.append(self.tok2id.get(f"PITCH_{pitch}", self.unk_id))
                ids.append(self.tok2id[f"DUR_{dur_q}"])
                ids.append(self.tok2id[f"VEL_{vel_q}"])

        ids.append(self.eos_id)
        return ids, chords_seq

    def decode_to_notes(self, token_ids: list[int], bpb: int = 4,
                        start_bar: int = 0) -> dict[str, list[dict[str, Any]]]:
        """Decode REMI token stream into {role: [note dicts]} in musical beats."""
        out: dict[str, list[dict[str, Any]]] = {r: [] for r in ROLES}
        bar = start_bar - 1
        pos = 0
        role = "melody"
        pending_pitch: int | None = None
        pending_dur: int = 4
        pending_is_drum = False
        note_counter = 0

        def flush(vel_bin: int | None = None) -> None:
            nonlocal pending_pitch, pending_dur, note_counter
            if pending_pitch is None:
                return
            effective_bar = max(start_bar, bar)
            start_beat = effective_bar * bpb + (pos / 4.0)
            dur_beat = max(0.25, pending_dur / 4.0)
            vel = VEL_BINS[vel_bin] if vel_bin is not None and 0 <= vel_bin < len(VEL_BINS) else 92
            target_role = "drums" if pending_is_drum else role
            note_counter += 1
            out[target_role].append({
                "id": f"gn{note_counter}",
                "pitch": int(pending_pitch),
                "start": round(start_beat, 4),
                "duration": round(dur_beat if not pending_is_drum else 0.25, 4),
                "velocity": int(vel),
            })
            pending_pitch = None
            pending_dur = 4

        for tid in token_ids:
            tok = self.id2tok.get(int(tid), "<UNK>")
            if tok == "BAR":
                flush()
                bar += 1
                pos = 0
            elif tok.startswith("POS_"):
                flush()
                pos = int(tok.split("_")[1])
            elif tok.startswith("TRK_"):
                flush()
                r = tok.split("_")[1]
                if r in ROLES:
                    role = r
            elif tok.startswith("PITCH_"):
                flush()
                pending_pitch = int(tok.split("_")[1])
                pending_is_drum = False
                pending_dur = 4
            elif tok.startswith("DRUM_"):
                flush()
                pending_pitch = int(tok.split("_")[1])
                pending_is_drum = True
                pending_dur = 1
            elif tok.startswith("DUR_"):
                pending_dur = int(tok.split("_")[1])
            elif tok.startswith("VEL_"):
                vbin = int(tok.split("_")[1])
                flush(vbin)
            elif tok == "<EOS>":
                flush()
                break
        flush()
        return {r: ns for r, ns in out.items() if ns}

    def chord_transition_matrix(self, chord_sequences: list[list[str]]) -> dict[str, dict[str, int]]:
        trans: dict[str, dict[str, int]] = {}
        for seq in chord_sequences:
            for a, b in zip(seq, seq[1:]):
                if a == b:
                    continue
                bucket = trans.setdefault(a, {})
                bucket[b] = bucket.get(b, 0) + 1
        return trans


def extract_melody_tokens(comp: dict[str, Any]) -> list[tuple[int, int, int]]:
    """Lightweight helper summarizing melody intervals for diagnostics."""
    mel = []
    for t in comp.get("tracks", []):
        if t.get("role") == "melody" and not t.get("is_drum"):
            mel.extend(t.get("notes", []))
    mel.sort(key=lambda n: (n["start"], -n["pitch"]))
    if not mel:
        return []
    out = []
    for i, n in enumerate(mel):
        gap = max(1, round((mel[i + 1]["start"] - n["start"]) * 4)) if i + 1 < len(mel) else max(1, round(n["duration"] * 4))
        out.append((n["pitch"], max(1, min(16, round(n["duration"] * 4))), min(16, gap)))
    return out
