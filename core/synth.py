"""Polyphonic built-in stereo synthesizer & WAV/waveform renderer (zero external SoundFonts)."""
from __future__ import annotations

import io
import math
import wave
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import butter, lfilter

from core.theory import PROGRAM_TO_PATCH

SAMPLE_RATE = 44100


def _midi_to_hz(pitch: int) -> float:
    return 440.0 * (2.0 ** ((pitch - 69) / 12.0))


def _adsr(n: int, sr: int, attack: float, decay: float, sustain: float, release: float) -> np.ndarray:
    a = max(1, int(attack * sr))
    d = max(1, int(decay * sr))
    r = max(1, int(release * sr))
    env = np.empty(n, dtype=np.float32)
    if a + d + r >= n:
        # Short note: scale down gracefully
        scale = n / (a + d + r)
        a = max(1, int(a * scale))
        d = max(1, int(d * scale))
        r = max(1, n - a - d)
    s = max(0, n - a - d - r)
    idx = 0
    env[idx:idx + a] = np.linspace(0.0, 1.0, a, dtype=np.float32)
    idx += a
    env[idx:idx + d] = np.linspace(1.0, sustain, d, dtype=np.float32)
    idx += d
    if s:
        env[idx:idx + s] = sustain
        idx += s
    if r and idx < n:
        end_len = n - idx
        env[idx:] = np.linspace(env[idx - 1] if idx > 0 else sustain, 0.0, end_len, dtype=np.float32)
    return env


def _lowpass(sig: np.ndarray, cutoff_hz: float, sr: int) -> np.ndarray:
    nyq = sr * 0.5
    norm = max(0.01, min(0.95, cutoff_hz / nyq))
    b, a = butter(2, norm, btype="low")
    return lfilter(b, a, sig).astype(np.float32)


def _highpass(sig: np.ndarray, cutoff_hz: float, sr: int) -> np.ndarray:
    nyq = sr * 0.5
    norm = max(0.01, min(0.95, cutoff_hz / nyq))
    b, a = butter(2, norm, btype="high")
    return lfilter(b, a, sig).astype(np.float32)


def _bandpass(sig: np.ndarray, lo_hz: float, hi_hz: float, sr: int) -> np.ndarray:
    nyq = sr * 0.5
    lo = max(0.005, min(0.9, lo_hz / nyq))
    hi = max(lo + 0.01, min(0.96, hi_hz / nyq))
    b, a = butter(2, [lo, hi], btype="band")
    return lfilter(b, a, sig).astype(np.float32)


def _synth_note(pitch: int, dur_sec: float, velocity: int, patch: str, sr: int) -> np.ndarray:
    vel = max(0.05, min(1.0, velocity / 127.0))
    freq = _midi_to_hz(pitch)
    # Add natural release tail
    tail = {"piano": 0.25, "epiano": 0.22, "pad": 0.45, "strings": 0.35, "bell": 0.55,
            "pluck": 0.2, "bass": 0.08, "subbass": 0.08, "lead": 0.14, "organ": 0.08, "brass": 0.16}.get(patch, 0.18)
    n = max(64, int((dur_sec + tail) * sr))
    t = np.arange(n, dtype=np.float32) / sr
    w = 2.0 * math.pi * freq

    if patch == "piano":
        # Rich harmonic piano tone with decay weighting and hammer click
        bright = 0.35 + 0.65 * vel
        sig = (
            1.00 * np.sin(w * t) * np.exp(-2.2 * t)
            + 0.48 * bright * np.sin(2.001 * w * t) * np.exp(-3.4 * t)
            + 0.26 * bright * np.sin(3.003 * w * t) * np.exp(-5.0 * t)
            + 0.13 * bright * np.sin(4.006 * w * t) * np.exp(-7.0 * t)
            + 0.06 * bright * np.sin(5.012 * w * t) * np.exp(-9.5 * t)
        )
        hammer = np.sin(w * 7.2 * t) * np.exp(-65.0 * t) * 0.12 * vel
        env = _adsr(n, sr, 0.004, 0.18, 0.55, tail)
        return (sig + hammer) * env * vel * 0.55

    if patch == "epiano":
        # FM Rhodes tine with gentle tremolo
        mod = (1.6 * vel) * np.exp(-4.5 * t) * np.sin(2.0 * w * t)
        tine = 0.32 * vel * np.exp(-8.0 * t) * np.sin(4.0 * w * t)
        trem = 0.88 + 0.12 * np.sin(2.0 * math.pi * 4.2 * t)
        env = _adsr(n, sr, 0.006, 0.22, 0.62, tail)
        return (np.sin(w * t + mod) + tine) * trem * env * vel * 0.50

    if patch == "bell":
        mod = 2.2 * np.exp(-3.8 * t) * np.sin(3.5 * w * t)
        sig = (np.sin(w * t + mod) + 0.35 * np.sin(2.0 * w * t) * np.exp(-2.5 * t)) * np.exp(-1.9 * t)
        env = _adsr(n, sr, 0.003, 0.35, 0.35, tail)
        return sig * env * vel * 0.42

    if patch == "pluck":
        # Warm guitar/harp pluck with fast high-harmonic decay
        sig = (
            1.00 * np.sin(w * t) * np.exp(-2.8 * t)
            + 0.55 * np.sin(2.0 * w * t) * np.exp(-4.5 * t)
            + 0.30 * np.sin(3.0 * w * t) * np.exp(-7.0 * t)
            + 0.18 * np.sin(4.0 * w * t) * np.exp(-11.0 * t)
        )
        env = _adsr(n, sr, 0.003, 0.12, 0.42, tail)
        return _lowpass(sig * env, min(6000, freq * (5.0 + 4.0 * vel)), sr) * vel * 0.52

    if patch == "bass":
        saw = 2.0 * ((freq * t) % 1.0) - 1.0
        sig = 0.65 * np.sin(w * t) + 0.35 * saw + 0.15 * np.sin(2.0 * w * t)
        sig = np.tanh(sig * (1.2 + 0.6 * vel))
        sig = _lowpass(sig, min(1400, max(220, freq * 4.5)), sr)
        env = _adsr(n, sr, 0.008, 0.14, 0.68, tail)
        return sig * env * vel * 0.60

    if patch == "subbass":
        saw = 2.0 * ((freq * t) % 1.0) - 1.0
        sig = 0.80 * np.sin(w * t) + 0.25 * _lowpass(saw, max(180, freq * 3.2), sr)
        sig = np.tanh(sig * 1.15)
        env = _adsr(n, sr, 0.007, 0.12, 0.78, tail)
        return sig * env * vel * 0.62

    if patch in ("pad", "strings"):
        d1 = 2.0 * ((freq * 0.994 * t) % 1.0) - 1.0
        d2 = 2.0 * ((freq * 1.006 * t) % 1.0) - 1.0
        d3 = np.sin(w * t)
        sig = 0.34 * d1 + 0.34 * d2 + 0.42 * d3
        cutoff = 1300 + 900 * vel if patch == "pad" else 2400 + 1200 * vel
        sig = _lowpass(sig, cutoff, sr)
        att = 0.22 if patch == "pad" else 0.11
        env = _adsr(n, sr, att, 0.25, 0.82, tail)
        return sig * env * vel * 0.36

    if patch == "brass":
        d1 = 2.0 * ((freq * 0.997 * t) % 1.0) - 1.0
        d2 = 2.0 * ((freq * 1.003 * t) % 1.0) - 1.0
        sig = 0.5 * (d1 + d2)
        sig = _lowpass(sig, min(4200, freq * (4.0 + 3.5 * vel)), sr)
        env = _adsr(n, sr, 0.035, 0.14, 0.76, tail)
        return sig * env * vel * 0.38

    if patch == "organ":
        sig = (
            0.70 * np.sin(w * t)
            + 0.35 * np.sin(2.0 * w * t)
            + 0.22 * np.sin(3.0 * w * t)
            + 0.12 * np.sin(4.0 * w * t)
        )
        env = _adsr(n, sr, 0.015, 0.05, 0.92, tail)
        return sig * env * vel * 0.36

    # Analog lead default
    vib = 1.0 + 0.004 * np.sin(2.0 * math.pi * 5.2 * t) * np.clip(t * 2.5, 0.0, 1.0)
    phase = np.cumsum(freq * vib / sr)
    saw1 = 2.0 * (phase % 1.0) - 1.0
    saw2 = 2.0 * ((phase * 1.005) % 1.0) - 1.0
    sig = _lowpass(0.5 * (saw1 + saw2), min(5200, freq * (4.5 + 4.0 * vel)), sr)
    env = _adsr(n, sr, 0.012, 0.12, 0.74, tail)
    return sig * env * vel * 0.42


def _synth_drum(pitch: int, velocity: int, sr: int) -> np.ndarray:
    vel = max(0.08, min(1.0, velocity / 127.0))
    rng = np.random.default_rng(pitch * 1337 + velocity)

    # Kick (35, 36)
    if pitch in (35, 36):
        n = int(0.32 * sr)
        t = np.arange(n, dtype=np.float32) / sr
        f = 48.0 + 110.0 * np.exp(-28.0 * t)
        body = np.sin(2.0 * math.pi * np.cumsum(f / sr)) * np.exp(-9.5 * t)
        click = rng.standard_normal(n).astype(np.float32) * np.exp(-160.0 * t) * 0.28
        return np.tanh((body + click) * 1.3) * vel * 0.85

    # Snare (38, 40)
    if pitch in (38, 40):
        n = int(0.24 * sr)
        t = np.arange(n, dtype=np.float32) / sr
        tone = np.sin(2.0 * math.pi * (185.0 + 40.0 * np.exp(-35.0 * t)) * t) * np.exp(-18.0 * t)
        noise = _bandpass(rng.standard_normal(n).astype(np.float32), 1200, 7500, sr) * np.exp(-14.0 * t)
        return (0.45 * tone + 0.75 * noise) * vel * 0.65

    # Clap (39)
    if pitch == 39:
        n = int(0.22 * sr)
        t = np.arange(n, dtype=np.float32) / sr
        env = (
            np.exp(-55.0 * np.abs(t - 0.008))
            + 0.8 * np.exp(-55.0 * np.abs(t - 0.019))
            + 1.0 * np.exp(-15.0 * np.maximum(0.0, t - 0.025)) * (t >= 0.022)
        )
        noise = _bandpass(rng.standard_normal(n).astype(np.float32), 900, 5500, sr)
        return noise * env * vel * 0.55

    # Rimshot / side-stick (37)
    if pitch == 37:
        n = int(0.08 * sr)
        t = np.arange(n, dtype=np.float32) / sr
        return (np.sin(2.0 * math.pi * 880 * t) * 0.5 + rng.standard_normal(n).astype(np.float32) * 0.4) * np.exp(-55 * t) * vel * 0.45

    # Closed Hi-hat (42, 44)
    if pitch in (42, 44):
        n = int(0.075 * sr)
        t = np.arange(n, dtype=np.float32) / sr
        noise = _highpass(rng.standard_normal(n).astype(np.float32), 6800, sr)
        return noise * np.exp(-48.0 * t) * vel * 0.36

    # Open Hi-hat (46)
    if pitch == 46:
        n = int(0.28 * sr)
        t = np.arange(n, dtype=np.float32) / sr
        noise = _highpass(rng.standard_normal(n).astype(np.float32), 6200, sr)
        return noise * np.exp(-10.5 * t) * vel * 0.34

    # Crash / Ride (49, 51, 57)
    if pitch in (49, 51, 57):
        dur = 0.9 if pitch == 49 else 0.45
        n = int(dur * sr)
        t = np.arange(n, dtype=np.float32) / sr
        noise = _highpass(rng.standard_normal(n).astype(np.float32), 4500, sr)
        shimmer = 0.25 * np.sin(2 * math.pi * 3200 * t) + 0.2 * np.sin(2 * math.pi * 4650 * t)
        return (noise + shimmer) * np.exp(-(3.4 if pitch == 49 else 6.0) * t) * vel * 0.30

    # Toms & congas default
    base_f = 95.0 + max(0, pitch - 41) * 14.0
    n = int(0.26 * sr)
    t = np.arange(n, dtype=np.float32) / sr
    f = base_f + base_f * 0.8 * np.exp(-24.0 * t)
    return np.sin(2.0 * math.pi * np.cumsum(f / sr)) * np.exp(-11.0 * t) * vel * 0.58


def _apply_reverb(stereo: np.ndarray, sr: int, mix: float = 0.14) -> np.ndarray:
    """Lightweight lush stereo feedback-delay reverb."""
    if mix <= 0.001 or stereo.shape[0] < 100:
        return stereo
    out = stereo.copy()
    delays_ms = [(29.7, 0.36), (37.1, 0.31), (43.3, 0.27), (53.9, 0.22)]
    wet = np.zeros_like(stereo)
    for idx, (ms, gain) in enumerate(delays_ms):
        d = int(ms * sr / 1000)
        if d < stereo.shape[0]:
            ch_l = idx % 2
            ch_r = 1 - ch_l
            wet[d:, 0] += stereo[:-d, ch_l] * gain
            wet[d:, 1] += stereo[:-d, ch_r] * gain * 0.92
    # One-pass gentle diffusion
    d2 = int(89 * sr / 1000)
    if d2 < stereo.shape[0]:
        wet[d2:, 0] += wet[:-d2, 1] * 0.28
        wet[d2:, 1] += wet[:-d2, 0] * 0.28
    out[:, 0] = stereo[:, 0] * (1.0 - mix * 0.4) + _lowpass(wet[:, 0], 4200, sr) * mix
    out[:, 1] = stereo[:, 1] * (1.0 - mix * 0.4) + _lowpass(wet[:, 1], 4200, sr) * mix
    return out


def render_composition_audio(comp: dict[str, Any], sr: int = SAMPLE_RATE,
                             track_id: str | None = None, max_sec: float = 180.0) -> np.ndarray:
    """Render a CompositionData dict into float32 stereo audio shaped (N, 2)."""
    bpm = max(30.0, float(comp.get("bpm", 110)))
    sec_per_beat = 60.0 / bpm
    tracks = comp.get("tracks", [])
    if track_id:
        tracks = [t for t in tracks if t.get("id") == track_id]
    else:
        any_solo = any(t.get("solo") for t in tracks)
        tracks = [t for t in tracks if (t.get("solo") if any_solo else not t.get("muted"))]

    max_end = 1.0
    for t in tracks:
        for n in t.get("notes", []):
            end = (n["start"] + n["duration"]) * sec_per_beat
            if end > max_end:
                max_end = end
    total_sec = min(max_sec, max_end + 1.1)
    buf = np.zeros((int(total_sec * sr), 2), dtype=np.float32)

    for trk in tracks:
        vol = max(0.0, min(1.5, float(trk.get("volume", 0.85))))
        if vol <= 0.001:
            continue
        pan = max(-1.0, min(1.0, float(trk.get("pan", 0.0))))
        # Equal-power pan law
        ang = (pan + 1.0) * math.pi * 0.25
        gl, gr = math.cos(ang) * vol, math.sin(ang) * vol
        is_drum = bool(trk.get("is_drum"))
        patch = "drums" if is_drum else (trk.get("patch") or PROGRAM_TO_PATCH.get(int(trk.get("program", 0)), "piano"))
        # Gentle per-role mix scaling
        role_gain = {"melody": 0.90, "chords": 0.58, "bass": 0.88, "arp": 0.52, "pad": 0.44, "drums": 0.92}.get(trk.get("role", "other"), 0.65)
        for n in trk.get("notes", []):
            s_idx = int(n["start"] * sec_per_beat * sr)
            if s_idx >= buf.shape[0] or s_idx < 0:
                continue
            vel = int(n.get("velocity", 90))
            if is_drum:
                wave_n = _synth_drum(int(n["pitch"]), vel, sr)
            else:
                dur_sec = max(0.04, min(8.0, float(n["duration"]) * sec_per_beat))
                wave_n = _synth_note(int(n["pitch"]), dur_sec, vel, patch, sr)
            end_idx = min(buf.shape[0], s_idx + len(wave_n))
            seg = wave_n[:end_idx - s_idx] * role_gain
            buf[s_idx:end_idx, 0] += seg * gl
            buf[s_idx:end_idx, 1] += seg * gr

    buf = _apply_reverb(buf, sr, mix=0.14)
    # Remove DC, gentle soft limiter, normalize peak to -1 dBFS
    buf -= np.mean(buf, axis=0, keepdims=True)
    peak = float(np.max(np.abs(buf))) if buf.size else 0.0
    if peak > 1e-5:
        buf = np.tanh(buf / max(peak, 0.9) * 1.15)
        new_peak = float(np.max(np.abs(buf))) or 1.0
        buf = buf / new_peak * 0.89
    return buf


def audio_to_wav_bytes(audio: np.ndarray, sr: int = SAMPLE_RATE) -> bytes:
    """Encode float32 stereo (N, 2) or mono (N,) audio to 16-bit PCM WAV bytes."""
    clipped = np.clip(audio, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    channels = 2 if pcm.ndim == 2 and pcm.shape[1] == 2 else 1
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return out.getvalue()


def render_composition_wav(comp: dict[str, Any], out_path: str | Path | None = None,
                           sr: int = SAMPLE_RATE, track_id: str | None = None) -> bytes:
    audio = render_composition_audio(comp, sr=sr, track_id=track_id)
    data = audio_to_wav_bytes(audio, sr=sr)
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return data


def compute_waveform_peaks(audio: np.ndarray, bins: int = 120) -> list[float]:
    """Compute normalized RMS/peak envelope array of length `bins` for UI waveforms."""
    if audio.size == 0:
        return [0.0] * bins
    mono = audio.mean(axis=1) if audio.ndim == 2 else audio
    n = len(mono)
    if n < bins:
        vals = [float(abs(x)) for x in mono]
        vals.extend([0.0] * (bins - len(vals)))
        peak = max(vals) or 1.0
        return [round(v / peak, 3) for v in vals]
    chunks = np.array_split(np.abs(mono), bins)
    peaks = [float(np.percentile(c, 92)) if len(c) else 0.0 for c in chunks]
    mx = max(peaks) or 1.0
    return [round(p / mx, 3) for p in peaks]


def compute_waveform_from_composition(comp: dict[str, Any], bins: int = 120) -> list[float]:
    """Fast visual waveform envelope directly from note energy (no full 44kHz synth required)."""
    bpm = max(30.0, float(comp.get("bpm", 110)))
    total_beats = max(4.0, float(comp.get("total_bars", 8)) * ((comp.get("time_signature") or [4, 4])[0]))
    peaks = np.zeros(bins, dtype=np.float32)
    tracks = comp.get("tracks", [])
    any_solo = any(t.get("solo") for t in tracks)
    for trk in tracks:
        if (any_solo and not trk.get("solo")) or (not any_solo and trk.get("muted")):
            continue
        vol = float(trk.get("volume", 0.85))
        is_drum = bool(trk.get("is_drum"))
        for n in trk.get("notes", []):
            b0 = int(n["start"] / total_beats * bins)
            dur_b = 0.25 if is_drum else float(n["duration"])
            b1 = min(bins, max(b0 + 1, int((n["start"] + dur_b) / total_beats * bins)))
            amp = (n.get("velocity", 90) / 127.0) * vol * (1.2 if is_drum else 0.75)
            for idx in range(max(0, b0), b1):
                decay = math.exp(-0.45 * (idx - b0)) if is_drum else math.exp(-0.12 * (idx - b0))
                peaks[idx] += amp * decay
    mx = float(peaks.max()) if peaks.size else 0.0
    if mx > 1e-6:
        peaks = np.power(peaks / mx, 0.85)
    return [round(float(x), 3) for x in peaks]
