"""Violet Room music intelligence facade — preserves full v1 API while exposing upgraded core."""
from __future__ import annotations

import io
import os
import random
import wave
from pathlib import Path

import numpy as np
import pretty_midi
import torch
from torch import nn

from core.midi_io import (
    composition_to_midi,
    extract_melody_events,
    inspect_midi,
    midi_to_composition,
    render_svg_piano_roll,
)
from core.synth import render_composition_wav
from core.theory import detect_key_from_histogram

DATA = Path(os.getenv("DATA_DIR", "data"))
UPLOADS = DATA / "uploads"
MODELS = DATA / "models"
OUTPUTS = DATA / "outputs"
EXPORTS = DATA / "exports"
AUDIO = DATA / "audio"
CHECKPOINTS = DATA / "checkpoints"

for d in (UPLOADS, MODELS, OUTPUTS, EXPORTS, AUDIO, CHECKPOINTS):
    d.mkdir(parents=True, exist_ok=True)

SEQ = 24
torch.set_num_threads(max(1, min(6, (os.cpu_count() or 2) // 2)))


def extract(path):
    """Melody as (pitch, duration, gap) events in 16th notes; highest note per onset (v1 compatible)."""
    return extract_melody_events(path)


def key_of(path):
    """Fast Krumhansl-Schmuckler key detection with music21 fallback."""
    try:
        info = inspect_midi(path)
        return f"{info['key_sig']} {info['scale']}"
    except Exception:
        try:
            from music21 import converter
            return str(converter.parse(str(path)).analyze("key"))
        except Exception:
            return "unknown"


class Net(nn.Module):
    """Legacy v1 single-line LSTM preserved for backward compatibility with old checkpoints."""

    def __init__(self, size):
        super().__init__()
        self.emb = nn.Embedding(size, 64)
        self.lstm = nn.LSTM(64, 128, batch_first=True)
        self.out = nn.Linear(128, size)

    def forward(self, x):
        return self.out(self.lstm(self.emb(x))[0])


def train(sequences, epochs=30, progress=None):
    """Legacy v1 training API preserved for test_e2e.py and existing scripts."""
    sequences = [s for s in sequences if len(s) > 4]
    if not sequences:
        raise ValueError("Need at least one MIDI file with 5 or more melody notes.")
    vocab = sorted({e for s in sequences for e in s})
    index = {e: i for i, e in enumerate(vocab)}
    xs, ys = [], []
    for s in sequences:
        ids = [index[e] for e in s]
        length = min(SEQ, len(ids) - 1)
        for i in range(0, len(ids) - length, 2):
            pad = [ids[0]] * (SEQ - length)
            xs.append(pad + ids[i:i + length])
            ys.append(pad + ids[i + 1:i + length + 1])
    x, y = torch.tensor(xs), torch.tensor(ys)
    if len(x) > 20000:
        keep = torch.randperm(len(x))[:20000]
        x, y = x[keep], y[keep]
    net = Net(len(vocab))
    opt = torch.optim.Adam(net.parameters(), lr=0.005)
    losses = []
    for epoch in range(epochs):
        total = 0.0
        for batch in torch.randperm(len(x)).split(32):
            loss = nn.functional.cross_entropy(net(x[batch]).flatten(0, 1), y[batch].flatten())
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(batch)
        losses.append(total / len(x))
        if progress:
            progress((epoch + 1) / epochs, losses[-1])
    seeds = [[index[e] for e in s[:8]] for s in sequences]
    return {"state": net.state_dict(), "vocab": [list(v) for v in vocab], "seeds": seeds}, losses


def save_model(ckpt, path):
    torch.save(ckpt, path)


def load_model(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def generate(ckpt, length=64, temperature=1.0, seed=None):
    if seed is not None:
        random.seed(seed)
        torch.manual_seed(seed)
    net = Net(len(ckpt["vocab"]))
    net.load_state_dict(ckpt["state"])
    net.eval()
    ids = list(random.choice(ckpt["seeds"]))
    out = []
    with torch.no_grad():
        while len(out) < length:
            logits = net(torch.tensor([ids[-SEQ:]]))[0, -1]
            probs = torch.softmax(logits / max(temperature, 0.05), 0)
            ids.append(int(torch.multinomial(probs, 1)))
            out.append(tuple(ckpt["vocab"][ids[-1]]))
    return out


def to_midi(events, path, tempo=110):
    pm = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    piano = pretty_midi.Instrument(program=0)
    step, t = 60 / tempo / 4, 0.0
    for pitch, dur, gap in events:
        piano.notes.append(pretty_midi.Note(90, int(pitch), t, t + dur * step))
        t += gap * step
    pm.instruments.append(piano)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pm.write(str(path))


def to_wav(path):
    """Upgraded polyphonic built-in synth WAV bytes (no external SoundFont required)."""
    try:
        comp = midi_to_composition(path)
        return render_composition_wav(comp, sr=22050)
    except Exception:
        audio = pretty_midi.PrettyMIDI(str(path)).synthesize(fs=22050)
        audio = (audio / (np.abs(audio).max() or 1) * 0.8 * 32767).astype("<i2")
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(22050)
            w.writeframes(audio.tobytes())
        return buf.getvalue()


def piano_roll(path, height=120):
    """Upgraded multi-track color-coded inline SVG piano roll."""
    return render_svg_piano_roll(path, height=height)
