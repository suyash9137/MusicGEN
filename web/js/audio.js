/**
 * Real-time Web Audio API Polyphonic Synthesizer & Look-Ahead Transport Sequencer.
 * Zero external SoundFonts. Live mute/solo/volume/pan/instrument switching during playback.
 */

const midiToHz = (p) => 440 * Math.pow(2, (p - 69) / 12);

export class DawAudioEngine {
  constructor() {
    this.ctx = null;
    this.masterGain = null;
    this.reverbSend = null;
    this.analyser = null;
    this.noiseBuffer = null;
    this.playing = false;
    this.loopEnabled = true;
    this.loopStartBeat = 0;
    this.loopEndBeat = 32;
    this.bpm = 110;
    this.comp = null;
    this.currentBeat = 0;
    this._startTime = 0;
    this._startBeat = 0;
    this._scheduledBeat = 0;
    this._timer = null;
    this._raf = null;
    this._trackBuses = new Map();
    this.onBeat = null;
    this.onStop = null;
    this.masterVol = 0.85;
  }

  ensureContext() {
    if (!this.ctx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      this.ctx = new AC();
      const comp = this.ctx.createDynamicsCompressor();
      comp.threshold.value = -10;
      comp.knee.value = 18;
      comp.ratio.value = 4;
      comp.attack.value = 0.005;
      comp.release.value = 0.16;

      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.value = this.masterVol;

      this.analyser = this.ctx.createAnalyser();
      this.analyser.fftSize = 256;
      this.analyser.smoothingTimeConstant = 0.72;

      // Procedural impulse response reverb (warm short studio room)
      const irLen = Math.floor(this.ctx.sampleRate * 1.45);
      const irBuf = this.ctx.createBuffer(2, irLen, this.ctx.sampleRate);
      for (let ch = 0; ch < 2; ch++) {
        const d = irBuf.getChannelData(ch);
        for (let i = 0; i < irLen; i++) {
          d[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / irLen, 3.2) * 0.25;
        }
      }
      const convolver = this.ctx.createConvolver();
      convolver.buffer = irBuf;
      this.reverbSend = this.ctx.createGain();
      this.reverbSend.gain.value = 0.18;

      this.reverbSend.connect(convolver);
      convolver.connect(comp);
      comp.connect(this.masterGain);
      this.masterGain.connect(this.analyser);
      this.analyser.connect(this.ctx.destination);

      // Shared white noise buffer for drums
      const nLen = Math.floor(this.ctx.sampleRate * 1.0);
      this.noiseBuffer = this.ctx.createBuffer(1, nLen, this.ctx.sampleRate);
      const nd = this.noiseBuffer.getChannelData(0);
      for (let i = 0; i < nLen; i++) nd[i] = Math.random() * 2 - 1;
    }
    if (this.ctx.state === 'suspended') {
      this.ctx.resume().catch(() => {});
    }
  }

  setMasterVolume(v) {
    this.masterVol = Math.max(0, Math.min(1.2, v));
    if (this.masterGain && this.ctx) {
      this.masterGain.gain.setTargetAtTime(this.masterVol, this.ctx.currentTime, 0.02);
    }
  }

  setComposition(comp) {
    this.comp = comp;
    if (comp) {
      this.bpm = Math.max(30, Number(comp.bpm || 110));
      const bpb = (comp.time_signature && comp.time_signature[0]) || 4;
      const totalBeats = Math.max(bpb, (comp.total_bars || 8) * bpb);
      this.loopEndBeat = totalBeats;
      if (this.loopStartBeat >= this.loopEndBeat) this.loopStartBeat = 0;
      this.syncTrackBuses();
    }
  }

  setLoopRange(startBeat, endBeat) {
    this.loopStartBeat = Math.max(0, startBeat);
    this.loopEndBeat = Math.max(this.loopStartBeat + 4, endBeat);
  }

  setBpm(newBpm) {
    newBpm = Math.max(40, Math.min(220, Number(newBpm)));
    if (this.playing && this.ctx) {
      const nowBeat = this.getBeat();
      this._startBeat = nowBeat;
      this._startTime = this.ctx.currentTime;
      this._scheduledBeat = nowBeat;
    }
    this.bpm = newBpm;
  }

  syncTrackBuses() {
    if (!this.ctx || !this.comp) return;
    const tracks = this.comp.tracks || [];
    const anySolo = tracks.some((t) => t.solo);
    for (const trk of tracks) {
      let bus = this._trackBuses.get(trk.id);
      if (!bus) {
        const gain = this.ctx.createGain();
        const pan = this.ctx.createStereoPanner();
        gain.connect(pan);
        pan.connect(this.masterGain);
        pan.connect(this.reverbSend);
        bus = { gain, pan };
        this._trackBuses.set(trk.id, bus);
      }
      const active = anySolo ? !!trk.solo : !trk.muted;
      const targetVol = active ? Math.max(0, Math.min(1.4, trk.volume ?? 0.85)) : 0;
      bus.gain.gain.setTargetAtTime(targetVol, this.ctx.currentTime, 0.015);
      bus.pan.pan.setTargetAtTime(Math.max(-1, Math.min(1, trk.pan ?? 0)), this.ctx.currentTime, 0.015);
    }
  }

  getBeat() {
    if (!this.playing || !this.ctx) return this.currentBeat;
    const elapsed = Math.max(0, this.ctx.currentTime - this._startTime);
    let beat = this._startBeat + elapsed * (this.bpm / 60);
    if (this.loopEnabled && this.loopEndBeat > this.loopStartBeat) {
      const len = this.loopEndBeat - this.loopStartBeat;
      if (beat >= this.loopEndBeat) {
        beat = this.loopStartBeat + ((beat - this.loopStartBeat) % len);
      }
    }
    return beat;
  }

  play(fromBeat = null) {
    if (!this.comp) return;
    this.ensureContext();
    this.syncTrackBuses();
    if (fromBeat !== null) this.currentBeat = Math.max(0, fromBeat);
    const total = this._totalBeats();
    if (this.currentBeat >= total - 0.05) this.currentBeat = 0;
    this._startBeat = this.currentBeat;
    this._scheduledBeat = this.currentBeat;
    this._startTime = this.ctx.currentTime + 0.03;
    this.playing = true;
    this._startScheduler();
  }

  pause() {
    if (!this.playing) return;
    this.currentBeat = this.getBeat();
    this.playing = false;
    this._stopScheduler();
  }

  stop() {
    this.playing = false;
    this._stopScheduler();
    this.currentBeat = this.loopEnabled ? this.loopStartBeat : 0;
    if (this.onBeat) this.onBeat(this.currentBeat);
    if (this.onStop) this.onStop();
  }

  seek(beat) {
    const total = this._totalBeats();
    this.currentBeat = Math.max(0, Math.min(total, beat));
    if (this.playing && this.ctx) {
      this._startBeat = this.currentBeat;
      this._scheduledBeat = this.currentBeat;
      this._startTime = this.ctx.currentTime + 0.02;
    }
    if (this.onBeat) this.onBeat(this.currentBeat);
  }

  audition(pitch, patch = 'piano', isDrum = false, velocity = 96) {
    this.ensureContext();
    const now = this.ctx.currentTime + 0.005;
    if (isDrum) {
      this._triggerDrum(pitch, now, velocity / 127, this.masterGain);
    } else {
      this._triggerNote(pitch, now, 0.35, velocity / 127, patch, this.masterGain);
    }
  }

  _totalBeats() {
    if (!this.comp) return 32;
    const bpb = (this.comp.time_signature && this.comp.time_signature[0]) || 4;
    return Math.max(bpb, (this.comp.total_bars || 8) * bpb);
  }

  _startScheduler() {
    this._stopScheduler();
    const lookAheadBeats = () => 0.14 * (this.bpm / 60);

    this._timer = setInterval(() => {
      if (!this.playing || !this.comp || !this.ctx) return;
      const now = this.ctx.currentTime;
      const spb = 60 / this.bpm;
      const absBeatNow = this._startBeat + (now - this._startTime) / spb;
      const horizon = absBeatNow + lookAheadBeats();
      const tracks = this.comp.tracks || [];
      const anySolo = tracks.some((t) => t.solo);
      const totalBeats = this._totalBeats();
      const lStart = this.loopStartBeat;
      const lEnd = Math.min(totalBeats, Math.max(lStart + 4, this.loopEndBeat));
      const lLen = lEnd - lStart;

      while (this._scheduledBeat < horizon) {
        const wStart = this._scheduledBeat;
        const wEnd = Math.min(horizon, wStart + 0.25);

        if (!this.loopEnabled && wStart >= totalBeats) {
          this.stop();
          return;
        }

        for (const trk of tracks) {
          if (anySolo ? !trk.solo : trk.muted) continue;
          const bus = this._trackBuses.get(trk.id);
          const dest = bus ? bus.gain : this.masterGain;
          const patch = trk.patch || 'piano';
          const isDrum = !!trk.is_drum;
          const roleGain = { melody: 0.55, chords: 0.24, bass: 0.58, arp: 0.26, pad: 0.20, drums: 0.72 }[trk.role] ?? 0.35;

          for (const n of trk.notes || []) {
            let ns = n.start;
            let hitTime = null;
            if (this.loopEnabled && ns >= lStart && ns < lEnd) {
              const offset = ns - lStart;
              const cycle = Math.floor((wStart - lStart) / lLen);
              const cand = lStart + Math.max(0, cycle) * lLen + offset;
              const candNext = cand + lLen;
              if (cand >= wStart && cand < wEnd) hitTime = cand;
              else if (candNext >= wStart && candNext < wEnd) hitTime = candNext;
            } else if (!this.loopEnabled) {
              if (ns >= wStart && ns < wEnd) hitTime = ns;
            }
            if (hitTime !== null) {
              const when = this._startTime + (hitTime - this._startBeat) * spb;
              if (when >= now - 0.02) {
                const vel = ((n.velocity || 90) / 127) * roleGain;
                if (isDrum) {
                  this._triggerDrum(n.pitch, Math.max(now, when), vel, dest);
                } else {
                  const durSec = Math.max(0.05, Math.min(6.0, (n.duration || 0.5) * spb));
                  this._triggerNote(n.pitch, Math.max(now, when), durSec, vel, patch, dest);
                }
              }
            }
          }
        }
        this._scheduledBeat = wEnd;
      }
    }, 25);

    const tick = () => {
      if (!this.playing) return;
      this.currentBeat = this.getBeat();
      if (this.onBeat) this.onBeat(this.currentBeat);
      this._raf = requestAnimationFrame(tick);
    };
    this._raf = requestAnimationFrame(tick);
  }

  _stopScheduler() {
    if (this._timer) { clearInterval(this._timer); this._timer = null; }
    if (this._raf) { cancelAnimationFrame(this._raf); this._raf = null; }
  }

  _triggerNote(pitch, when, dur, gainVal, patch, dest) {
    const ctx = this.ctx;
    const freq = midiToHz(pitch);
    const out = ctx.createGain();
    out.connect(dest);

    if (patch === 'pad' || patch === 'strings') {
      const filter = ctx.createBiquadFilter();
      filter.type = 'lowpass';
      filter.frequency.setValueAtTime(patch === 'pad' ? 1200 : 2300, when);
      filter.connect(out);
      const att = patch === 'pad' ? 0.18 : 0.09;
      out.gain.setValueAtTime(0.0001, when);
      out.gain.linearRampToValueAtTime(gainVal, when + att);
      out.gain.setValueAtTime(gainVal * 0.85, when + Math.max(att, dur - 0.05));
      out.gain.exponentialRampToValueAtTime(0.0001, when + dur + 0.35);
      for (const det of [-7, 0, 7]) {
        const osc = ctx.createOscillator();
        osc.type = det === 0 ? 'triangle' : 'sawtooth';
        osc.frequency.setValueAtTime(freq, when);
        osc.detune.setValueAtTime(det, when);
        osc.connect(filter);
        osc.start(when);
        osc.stop(when + dur + 0.38);
      }
      return;
    }

    if (patch === 'bass' || patch === 'subbass') {
      const filter = ctx.createBiquadFilter();
      filter.type = 'lowpass';
      filter.frequency.setValueAtTime(patch === 'subbass' ? 420 : 950, when);
      filter.frequency.exponentialRampToValueAtTime(220, when + Math.min(0.25, dur));
      filter.connect(out);
      out.gain.setValueAtTime(0.0001, when);
      out.gain.linearRampToValueAtTime(gainVal, when + 0.008);
      out.gain.exponentialRampToValueAtTime(0.0001, when + dur + 0.09);
      const o1 = ctx.createOscillator();
      o1.type = 'sine';
      o1.frequency.setValueAtTime(freq, when);
      const o2 = ctx.createOscillator();
      o2.type = 'sawtooth';
      o2.frequency.setValueAtTime(freq, when);
      const g2 = ctx.createGain();
      g2.gain.value = 0.25;
      o1.connect(filter);
      o2.connect(g2);
      g2.connect(filter);
      o1.start(when); o2.start(when);
      o1.stop(when + dur + 0.11); o2.stop(when + dur + 0.11);
      return;
    }

    if (patch === 'bell') {
      const osc = ctx.createOscillator();
      const mod = ctx.createOscillator();
      const mg = ctx.createGain();
      osc.type = 'sine';
      mod.type = 'sine';
      osc.frequency.setValueAtTime(freq, when);
      mod.frequency.setValueAtTime(freq * 3.5, when);
      mg.gain.setValueAtTime(freq * 1.4, when);
      mg.gain.exponentialRampToValueAtTime(1, when + 0.35);
      mod.connect(mg); mg.connect(osc.frequency);
      osc.connect(out);
      out.gain.setValueAtTime(0.0001, when);
      out.gain.linearRampToValueAtTime(gainVal, when + 0.004);
      out.gain.exponentialRampToValueAtTime(0.0001, when + Math.max(0.4, dur + 0.45));
      osc.start(when); mod.start(when);
      osc.stop(when + dur + 0.5); mod.stop(when + dur + 0.5);
      return;
    }

    if (patch === 'epiano') {
      const o1 = ctx.createOscillator();
      const o2 = ctx.createOscillator();
      o1.type = 'sine'; o1.frequency.setValueAtTime(freq, when);
      o2.type = 'triangle'; o2.frequency.setValueAtTime(freq * 2, when);
      const g2 = ctx.createGain();
      g2.gain.setValueAtTime(0.28, when);
      g2.gain.exponentialRampToValueAtTime(0.02, when + 0.25);
      o1.connect(out); o2.connect(g2); g2.connect(out);
      out.gain.setValueAtTime(0.0001, when);
      out.gain.linearRampToValueAtTime(gainVal, when + 0.006);
      out.gain.exponentialRampToValueAtTime(0.0001, when + dur + 0.22);
      o1.start(when); o2.start(when);
      o1.stop(when + dur + 0.25); o2.stop(when + dur + 0.25);
      return;
    }

    if (patch === 'lead' || patch === 'brass') {
      const filter = ctx.createBiquadFilter();
      filter.type = 'lowpass';
      filter.frequency.setValueAtTime(patch === 'brass' ? 2800 : 3800, when);
      filter.frequency.exponentialRampToValueAtTime(1400, when + dur);
      filter.connect(out);
      out.gain.setValueAtTime(0.0001, when);
      out.gain.linearRampToValueAtTime(gainVal, when + (patch === 'brass' ? 0.035 : 0.01));
      out.gain.exponentialRampToValueAtTime(0.0001, when + dur + 0.14);
      for (const det of [-5, 5]) {
        const osc = ctx.createOscillator();
        osc.type = 'sawtooth';
        osc.frequency.setValueAtTime(freq, when);
        osc.detune.setValueAtTime(det, when);
        osc.connect(filter);
        osc.start(when);
        osc.stop(when + dur + 0.18);
      }
      return;
    }

    // Piano / pluck / organ clean harmonic voice
    const filter = ctx.createBiquadFilter();
    filter.type = 'lowpass';
    filter.frequency.setValueAtTime(patch === 'pluck' ? 3200 : 4800, when);
    filter.frequency.exponentialRampToValueAtTime(patch === 'pluck' ? 650 : 1800, when + dur + 0.15);
    filter.connect(out);
    const osc = ctx.createOscillator();
    osc.type = patch === 'organ' ? 'triangle' : 'sawtooth';
    osc.frequency.setValueAtTime(freq, when);
    const sub = ctx.createOscillator();
    sub.type = 'sine';
    sub.frequency.setValueAtTime(freq, when);
    const gs = ctx.createGain();
    gs.gain.value = patch === 'piano' ? 0.55 : 0.3;
    osc.connect(filter);
    sub.connect(gs); gs.connect(out);
    out.gain.setValueAtTime(0.0001, when);
    out.gain.linearRampToValueAtTime(gainVal * 0.72, when + 0.005);
    out.gain.exponentialRampToValueAtTime(gainVal * (patch === 'organ' ? 0.65 : 0.25), when + Math.min(dur, 0.25));
    out.gain.exponentialRampToValueAtTime(0.0001, when + dur + 0.2);
    osc.start(when); sub.start(when);
    osc.stop(when + dur + 0.23); sub.stop(when + dur + 0.23);
  }

  _triggerDrum(pitch, when, vel, dest) {
    const ctx = this.ctx;
    if (pitch === 35 || pitch === 36) {
      const osc = ctx.createOscillator();
      const g = ctx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(155, when);
      osc.frequency.exponentialRampToValueAtTime(46, when + 0.11);
      g.gain.setValueAtTime(vel * 1.1, when);
      g.gain.exponentialRampToValueAtTime(0.001, when + 0.28);
      osc.connect(g); g.connect(dest);
      osc.start(when); osc.stop(when + 0.3);
      return;
    }
    if (pitch === 38 || pitch === 39 || pitch === 40) {
      const src = ctx.createBufferSource();
      src.buffer = this.noiseBuffer;
      const bp = ctx.createBiquadFilter();
      bp.type = 'bandpass'; bp.frequency.value = pitch === 39 ? 1900 : 2600; bp.Q.value = 0.8;
      const g = ctx.createGain();
      g.gain.setValueAtTime(vel * 0.8, when);
      g.gain.exponentialRampToValueAtTime(0.001, when + (pitch === 39 ? 0.16 : 0.18));
      src.connect(bp); bp.connect(g); g.connect(dest);
      src.start(when); src.stop(when + 0.2);
      if (pitch !== 39) {
        const tone = ctx.createOscillator();
        const tg = ctx.createGain();
        tone.frequency.setValueAtTime(190, when);
        tone.frequency.exponentialRampToValueAtTime(110, when + 0.08);
        tg.gain.setValueAtTime(vel * 0.45, when);
        tg.gain.exponentialRampToValueAtTime(0.001, when + 0.11);
        tone.connect(tg); tg.connect(dest);
        tone.start(when); tone.stop(when + 0.13);
      }
      return;
    }
    if (pitch === 42 || pitch === 44 || pitch === 46 || pitch === 49 || pitch === 51) {
      const src = ctx.createBufferSource();
      src.buffer = this.noiseBuffer;
      const hp = ctx.createBiquadFilter();
      hp.type = 'highpass'; hp.frequency.value = pitch >= 49 ? 4800 : 7200;
      const dur = pitch === 49 ? 0.7 : (pitch === 46 ? 0.24 : (pitch === 51 ? 0.34 : 0.055));
      const g = ctx.createGain();
      g.gain.setValueAtTime(vel * (pitch >= 49 ? 0.36 : 0.42), when);
      g.gain.exponentialRampToValueAtTime(0.001, when + dur);
      src.connect(hp); hp.connect(g); g.connect(dest);
      src.start(when); src.stop(when + dur + 0.02);
      return;
    }
    // Toms / rimshot
    const osc = ctx.createOscillator();
    const g = ctx.createGain();
    osc.type = 'sine';
    const bf = pitch === 37 ? 880 : 110 + Math.max(0, pitch - 41) * 18;
    osc.frequency.setValueAtTime(bf * 1.4, when);
    osc.frequency.exponentialRampToValueAtTime(bf * 0.85, when + 0.12);
    g.gain.setValueAtTime(vel * 0.65, when);
    g.gain.exponentialRampToValueAtTime(0.001, when + (pitch === 37 ? 0.05 : 0.22));
    osc.connect(g); g.connect(dest);
    osc.start(when); osc.stop(when + 0.24);
  }

  getMeterLevel() {
    if (!this.analyser || !this.playing) return 0;
    const data = new Uint8Array(this.analyser.frequencyBinCount);
    this.analyser.getByteTimeDomainData(data);
    let peak = 0;
    for (let i = 0; i < data.length; i++) {
      const v = Math.abs((data[i] - 128) / 128);
      if (v > peak) peak = v;
    }
    return Math.min(1, peak * 1.8);
  }
}
