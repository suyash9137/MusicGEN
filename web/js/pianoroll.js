/**
 * Interactive 60fps HTML5 Canvas Piano Roll, Timeline Ruler, Piano Keys/Drum Pads, & Velocity Lane.
 * Supports click-to-add, drag-to-move, right-edge resize, right-click/Delete erase, ghost notes,
 * in-scale highlighting, live playhead scrubbing, and click-drag velocity editing.
 */

const NOTE_NAMES = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B'];
const BLACK_PCS = new Set([1, 3, 6, 8, 10]);

const DRUM_ROWS = [
  { pitch: 49, name: 'Crash' },
  { pitch: 51, name: 'Ride' },
  { pitch: 46, name: 'Open Hat' },
  { pitch: 42, name: 'Closed Hat' },
  { pitch: 50, name: 'Hi Tom' },
  { pitch: 47, name: 'Mid Tom' },
  { pitch: 45, name: 'Low Tom' },
  { pitch: 39, name: 'Clap' },
  { pitch: 37, name: 'Rimshot' },
  { pitch: 38, name: 'Snare' },
  { pitch: 36, name: 'Kick' },
];

const SCALE_INTERVALS = {
  major: [0, 2, 4, 5, 7, 9, 11],
  minor: [0, 2, 3, 5, 7, 8, 10],
  harmonic_minor: [0, 2, 3, 5, 7, 8, 11],
  melodic_minor: [0, 2, 3, 5, 7, 9, 11],
  dorian: [0, 2, 3, 5, 7, 9, 10],
  phrygian: [0, 1, 3, 5, 7, 8, 10],
  lydian: [0, 2, 4, 6, 7, 9, 11],
  mixolydian: [0, 2, 4, 5, 7, 9, 10],
  pentatonic_major: [0, 2, 4, 7, 9],
  pentatonic_minor: [0, 3, 5, 7, 10],
  blues: [0, 3, 5, 6, 7, 10],
};

const NOTE_TO_PC = { C: 0, 'C#': 1, Db: 1, D: 2, 'D#': 3, Eb: 3, E: 4, F: 5, 'F#': 6, Gb: 6, G: 7, 'G#': 8, Ab: 8, A: 9, 'A#': 10, Bb: 10, B: 11 };

export const pitchName = (p) => `${NOTE_NAMES[((p % 12) + 12) % 12]}${Math.floor(p / 12) - 1}`;

export class PianoRollEditor {
  constructor(els, callbacks) {
    this.ruler = els.ruler;
    this.keys = els.keys;
    this.canvas = els.canvas;
    this.velCanvas = els.velCanvas;
    this.scrollEl = els.scrollEl;
    this.velScrollEl = els.velScrollEl;
    this.cb = callbacks || {};

    this.comp = null;
    this.activeTrackId = null;
    this.selectedSectionId = null;
    this.selectedNoteId = null;
    this.playheadBeat = 0;
    this.pxPerBeat = 42;
    this.rowH = 16;
    this.minPitch = 30;
    this.maxPitch = 90;
    this.snap = 0.25;
    this.tool = 'edit';
    this.showGhosts = true;
    this.showScale = true;
    this.loopStart = 0;
    this.loopEnd = 32;
    this.loopEnabled = true;

    this._drag = null;
    this._velDrag = false;
    this._bindEvents();
  }

  setState(comp, activeTrackId, selectedSectionId = null) {
    this.comp = comp;
    this.activeTrackId = activeTrackId;
    this.selectedSectionId = selectedSectionId;
    const trk = this.getActiveTrack();
    if (trk && trk.is_drum) {
      this.rowH = 34;
    } else {
      this.rowH = 16;
      this.minPitch = 30;
      this.maxPitch = 90;
    }
    this.resizeAndDraw();
  }

  getActiveTrack() {
    if (!this.comp || !this.comp.tracks) return null;
    return this.comp.tracks.find((t) => t.id === this.activeTrackId) || this.comp.tracks[0] || null;
  }

  totalBeats() {
    if (!this.comp) return 32;
    const bpb = (this.comp.time_signature && this.comp.time_signature[0]) || 4;
    return Math.max(bpb * 4, (this.comp.total_bars || 8) * bpb);
  }

  rowsCount() {
    const trk = this.getActiveTrack();
    return (trk && trk.is_drum) ? DRUM_ROWS.length : (this.maxPitch - this.minPitch + 1);
  }

  pitchToY(pitch) {
    const trk = this.getActiveTrack();
    if (trk && trk.is_drum) {
      const idx = DRUM_ROWS.findIndex((r) => r.pitch === pitch);
      if (idx >= 0) return idx * this.rowH;
      // Fallback nearest drum row
      let best = DRUM_ROWS.length - 1, bd = 999;
      DRUM_ROWS.forEach((r, i) => {
        const d = Math.abs(r.pitch - pitch);
        if (d < bd) { bd = d; best = i; }
      });
      return best * this.rowH;
    }
    return (this.maxPitch - pitch) * this.rowH;
  }

  yToPitch(y) {
    const trk = this.getActiveTrack();
    const row = Math.max(0, Math.min(this.rowsCount() - 1, Math.floor(y / this.rowH)));
    if (trk && trk.is_drum) return DRUM_ROWS[row].pitch;
    return this.maxPitch - row;
  }

  snapBeat(beat) {
    if (!this.snap || this.snap <= 0) return Math.max(0, Number(beat.toFixed(4)));
    return Math.max(0, Math.round(beat / this.snap) * this.snap);
  }

  centerViewOnActiveNotes() {
    const trk = this.getActiveTrack();
    if (!trk) return;
    if (trk.is_drum) {
      this.scrollEl.scrollTop = 0;
    } else if (!trk.notes || !trk.notes.length) {
      const y = this.pitchToY(68) - this.scrollEl.clientHeight / 2;
      this.scrollEl.scrollTop = Math.max(0, y);
    } else {
      const avg = trk.notes.reduce((a, n) => a + n.pitch, 0) / trk.notes.length;
      const y = this.pitchToY(Math.round(avg)) - this.scrollEl.clientHeight / 2;
      this.scrollEl.scrollTop = Math.max(0, y);
    }
    if (trk.notes && trk.notes.length) {
      const firstBeat = Math.min(...trk.notes.map((n) => n.start));
      if (firstBeat >= 8 && (this.scrollEl.scrollLeft < 20)) {
        this.scrollEl.scrollLeft = Math.max(0, firstBeat * this.pxPerBeat - 48);
      }
    }
  }

  fitZoom() {
    const cw = Math.max(400, this.scrollEl.clientWidth - 16);
    this.pxPerBeat = Math.max(18, Math.min(88, cw / this.totalBeats()));
    this.resizeAndDraw();
  }

  resizeAndDraw() {
    const tb = this.totalBeats();
    const w = Math.max(this.scrollEl.clientWidth || 600, Math.ceil(tb * this.pxPerBeat) + 40);
    const h = Math.max(this.scrollEl.clientHeight || 300, this.rowsCount() * this.rowH);
    const dpr = window.devicePixelRatio || 1;

    // Main roll
    this.canvas.width = w * dpr;
    this.canvas.height = h * dpr;
    this.canvas.style.width = `${w}px`;
    this.canvas.style.height = `${h}px`;

    // Keys gutter
    const kh = this.scrollEl.clientHeight || 320;
    this.keys.width = 64 * dpr;
    this.keys.height = kh * dpr;
    this.keys.style.height = `${kh}px`;

    // Ruler
    const rw = this.scrollEl.clientWidth || 600;
    this.ruler.width = rw * dpr;
    this.ruler.height = 28 * dpr;

    // Velocity lane
    this.velCanvas.width = w * dpr;
    this.velCanvas.height = 68 * dpr;
    this.velCanvas.style.width = `${w}px`;
    this.velCanvas.style.height = '68px';

    this.draw();
  }

  setPlayhead(beat) {
    this.playheadBeat = beat;
    // Gentle auto-scroll when playhead nears right edge
    if (this.scrollEl && beat > 0) {
      const px = beat * this.pxPerBeat;
      const sl = this.scrollEl.scrollLeft;
      const vw = this.scrollEl.clientWidth;
      if (px > sl + vw * 0.92 || px < sl) {
        this.scrollEl.scrollLeft = Math.max(0, px - vw * 0.15);
      }
    }
    this.draw();
  }

  _scaleSet() {
    if (!this.comp) return new Set([0, 2, 4, 5, 7, 9, 11]);
    const root = NOTE_TO_PC[this.comp.key] ?? 0;
    const ivs = SCALE_INTERVALS[this.comp.scale] || SCALE_INTERVALS.major;
    return new Set(ivs.map((i) => (root + i) % 12));
  }

  draw() {
    const dpr = window.devicePixelRatio || 1;
    const trk = this.getActiveTrack();
    const isDrum = !!(trk && trk.is_drum);
    const bpb = (this.comp && this.comp.time_signature && this.comp.time_signature[0]) || 4;
    const tb = this.totalBeats();
    const scalePcs = this._scaleSet();

    // ----- 1. Piano Roll Canvas -----
    const ctx = this.canvas.getContext('2d');
    const w = this.canvas.width / dpr;
    const h = this.canvas.height / dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = '#0c0e14';
    ctx.fillRect(0, 0, w, h);

    // Row backgrounds (scale highlight / black keys / zebra drums)
    const rows = this.rowsCount();
    for (let r = 0; r < rows; r++) {
      const y = r * this.rowH;
      if (isDrum) {
        ctx.fillStyle = r % 2 === 0 ? '#11141d' : '#0e1118';
        ctx.fillRect(0, y, w, this.rowH);
      } else {
        const pitch = this.maxPitch - r;
        const pc = ((pitch % 12) + 12) % 12;
        const inScale = scalePcs.has(pc);
        if (this.showScale && inScale) {
          ctx.fillStyle = pc === (NOTE_TO_PC[this.comp?.key] ?? 0) ? 'rgba(139,92,246,0.11)' : 'rgba(139,92,246,0.045)';
          ctx.fillRect(0, y, w, this.rowH);
        } else if (BLACK_PCS.has(pc)) {
          ctx.fillStyle = 'rgba(0,0,0,0.28)';
          ctx.fillRect(0, y, w, this.rowH);
        }
      }
      ctx.strokeStyle = 'rgba(255,255,255,0.04)';
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
      if (!isDrum && (this.maxPitch - r) % 12 === 0) {
        ctx.strokeStyle = 'rgba(167,139,250,0.18)';
        ctx.beginPath(); ctx.moveTo(0, y + this.rowH); ctx.lineTo(w, y + this.rowH); ctx.stroke();
      }
    }

    // Selected section subtle tint
    if (this.selectedSectionId && this.comp?.sections) {
      const sec = this.comp.sections.find((s) => s.id === this.selectedSectionId);
      if (sec) {
        ctx.fillStyle = 'rgba(139,92,246,0.06)';
        ctx.fillRect(sec.start_bar * bpb * this.pxPerBeat, 0, sec.bars * bpb * this.pxPerBeat, h);
      }
    }

    // Vertical grid lines (16th / beat / bar)
    const stepSub = this.pxPerBeat >= 36 ? 0.25 : (this.pxPerBeat >= 22 ? 0.5 : 1);
    for (let b = 0; b <= tb; b += stepSub) {
      const x = b * this.pxPerBeat;
      const isBar = Math.abs(b % bpb) < 0.001;
      const isBeat = Math.abs(b - Math.round(b)) < 0.001;
      ctx.strokeStyle = isBar ? 'rgba(255,255,255,0.14)' : (isBeat ? 'rgba(255,255,255,0.06)' : 'rgba(255,255,255,0.022)');
      ctx.lineWidth = isBar ? 1.2 : 1;
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
    }

    // Ghost notes from other unmuted pitched tracks
    if (this.showGhosts && !isDrum && this.comp?.tracks) {
      for (const other of this.comp.tracks) {
        if (other.id === trk?.id || other.is_drum || other.muted) continue;
        ctx.fillStyle = other.color || '#64748b';
        ctx.globalAlpha = 0.16;
        for (const n of other.notes || []) {
          const x = n.start * this.pxPerBeat;
          const nw = Math.max(4, n.duration * this.pxPerBeat - 1);
          const y = this.pitchToY(n.pitch) + 2;
          ctx.beginPath(); ctx.roundRect(x, y, nw, this.rowH - 4, 2); ctx.fill();
        }
      }
      ctx.globalAlpha = 1;
    }

    // Active track notes
    if (trk && trk.notes) {
      const color = trk.color || '#a78bfa';
      for (const n of trk.notes) {
        const x = n.start * this.pxPerBeat;
        const nw = isDrum ? Math.max(10, Math.min(20, this.pxPerBeat * 0.34)) : Math.max(6, n.duration * this.pxPerBeat - 1.5);
        const y = this.pitchToY(n.pitch) + (isDrum ? 4 : 1.5);
        const nh = isDrum ? this.rowH - 8 : this.rowH - 3;
        const velFrac = 0.45 + 0.55 * ((n.velocity || 90) / 127);
        const isSel = n.id === this.selectedNoteId;

        ctx.fillStyle = color;
        ctx.globalAlpha = isSel ? 1 : velFrac;
        ctx.beginPath();
        ctx.roundRect(x, y, nw, nh, isDrum ? 5 : 3);
        ctx.fill();

        // Crisp top highlight sheen
        ctx.fillStyle = 'rgba(255,255,255,0.22)';
        ctx.fillRect(x + 2, y + 1, Math.max(2, nw - 4), 2);

        if (isSel) {
          ctx.strokeStyle = '#ffffff';
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.roundRect(x, y, nw, nh, isDrum ? 5 : 3);
          ctx.stroke();
        } else {
          ctx.strokeStyle = 'rgba(0,0,0,0.45)';
          ctx.lineWidth = 0.8;
          ctx.stroke();
        }
        ctx.globalAlpha = 1;

        if (!isDrum && nw > 30) {
          ctx.fillStyle = '#090a10';
          ctx.font = '600 9.5px "JetBrains Mono", monospace';
          ctx.fillText(pitchName(n.pitch), x + 4, y + nh - 3.5);
        }
      }
    }

    // Playhead line
    const phX = this.playheadBeat * this.pxPerBeat;
    ctx.strokeStyle = '#c4b5fd';
    ctx.lineWidth = 2;
    ctx.shadowColor = '#8b5cf6';
    ctx.shadowBlur = 10;
    ctx.beginPath(); ctx.moveTo(phX, 0); ctx.lineTo(phX, h); ctx.stroke();
    ctx.shadowBlur = 0;

    // ----- 2. Sticky Piano Keys / Drum Labels -----
    const kctx = this.keys.getContext('2d');
    const kw = 64;
    const kh = this.keys.height / dpr;
    kctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    kctx.fillStyle = '#0e1017';
    kctx.fillRect(0, 0, kw, kh);
    const sy = this.scrollEl.scrollTop || 0;
    kctx.save();
    kctx.translate(0, -sy);
    for (let r = 0; r < rows; r++) {
      const y = r * this.rowH;
      if (y + this.rowH < sy || y > sy + kh) continue;
      if (isDrum) {
        kctx.fillStyle = r % 2 === 0 ? '#181c28' : '#131620';
        kctx.fillRect(0, y, kw, this.rowH - 1);
        kctx.fillStyle = '#cbd5e1';
        kctx.font = '600 9.5px Inter, sans-serif';
        kctx.textAlign = 'right';
        kctx.fillText(DRUM_ROWS[r].name, kw - 6, y + this.rowH / 2 + 3.5);
      } else {
        const pitch = this.maxPitch - r;
        const pc = ((pitch % 12) + 12) % 12;
        const isBlack = BLACK_PCS.has(pc);
        const isRoot = pc === (NOTE_TO_PC[this.comp?.key] ?? 0);
        kctx.fillStyle = isBlack ? '#171a24' : '#e4e7f0';
        kctx.fillRect(0, y, isBlack ? 40 : kw - 2, this.rowH - 0.8);
        if (isBlack) {
          kctx.fillStyle = '#252a38';
          kctx.fillRect(40, y, kw - 42, this.rowH - 0.8);
        }
        if (isRoot) {
          kctx.fillStyle = 'rgba(139,92,246,0.55)';
          kctx.fillRect(0, y, 4, this.rowH - 0.8);
        }
        if (pc === 0 || isRoot) {
          kctx.fillStyle = isBlack ? '#a78bfa' : '#1f2937';
          kctx.font = '600 9px "JetBrains Mono", monospace';
          kctx.textAlign = 'right';
          kctx.fillText(pitchName(pitch), kw - 6, y + this.rowH - 4);
        }
      }
    }
    kctx.restore();

    // ----- 3. Ruler Canvas -----
    const rctx = this.ruler.getContext('2d');
    const rw = this.ruler.width / dpr;
    const sl = this.scrollEl.scrollLeft || 0;
    rctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    rctx.fillStyle = '#0f1118';
    rctx.fillRect(0, 0, rw, 28);
    rctx.save();
    rctx.translate(-sl, 0);

    // Loop bracket highlight
    if (this.loopEnabled) {
      rctx.fillStyle = 'rgba(139,92,246,0.22)';
      rctx.fillRect(this.loopStart * this.pxPerBeat, 0, (this.loopEnd - this.loopStart) * this.pxPerBeat, 28);
      rctx.fillStyle = '#a78bfa';
      rctx.fillRect(this.loopStart * this.pxPerBeat, 0, (this.loopEnd - this.loopStart) * this.pxPerBeat, 2.5);
    }

    const totalBars = Math.ceil(tb / bpb);
    for (let bar = 0; bar <= totalBars; bar++) {
      const x = bar * bpb * this.pxPerBeat;
      rctx.strokeStyle = 'rgba(255,255,255,0.22)';
      rctx.beginPath(); rctx.moveTo(x, 12); rctx.lineTo(x, 28); rctx.stroke();
      rctx.fillStyle = '#9ba3b8';
      rctx.font = '600 10px "JetBrains Mono", monospace';
      rctx.fillText(String(bar + 1), x + 4, 15);
    }
    // Chord symbol strip along ruler
    if (this.comp?.sections) {
      rctx.font = '500 9.5px "JetBrains Mono", monospace';
      for (const sec of this.comp.sections) {
        (sec.chords || []).forEach((ch, idx) => {
          const x = (sec.start_bar + idx) * bpb * this.pxPerBeat;
          if (bpb * this.pxPerBeat >= 44 && ch.symbol) {
            rctx.fillStyle = '#7dd3fc';
            rctx.fillText(ch.symbol, x + 22, 24);
          }
        });
      }
    }
    // Playhead triangle
    rctx.fillStyle = '#c4b5fd';
    rctx.beginPath();
    rctx.moveTo(phX - 5, 0); rctx.lineTo(phX + 5, 0); rctx.lineTo(phX, 9); rctx.closePath();
    rctx.fill();
    rctx.restore();

    // ----- 4. Velocity Lane -----
    const vctx = this.velCanvas.getContext('2d');
    const vw = this.velCanvas.width / dpr;
    const vh = 68;
    vctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    vctx.fillStyle = '#0c0e14';
    vctx.fillRect(0, 0, vw, vh);
    vctx.strokeStyle = 'rgba(255,255,255,0.06)';
    vctx.beginPath(); vctx.moveTo(0, vh * 0.5); vctx.lineTo(vw, vh * 0.5); vctx.stroke();

    if (trk && trk.notes) {
      for (const n of trk.notes) {
        const x = n.start * this.pxPerBeat;
        const barH = Math.max(4, ((n.velocity || 90) / 127) * (vh - 10));
        const isSel = n.id === this.selectedNoteId;
        vctx.fillStyle = isSel ? '#fff' : (trk.color || '#a78bfa');
        vctx.globalAlpha = isSel ? 1 : 0.78;
        vctx.fillRect(x, vh - barH, 6, barH);
        vctx.beginPath(); vctx.arc(x + 3, vh - barH, 3.2, 0, Math.PI * 2); vctx.fill();
      }
      vctx.globalAlpha = 1;
    }
    vctx.strokeStyle = '#c4b5fd';
    vctx.lineWidth = 1.5;
    vctx.beginPath(); vctx.moveTo(phX, 0); vctx.lineTo(phX, vh); vctx.stroke();
  }

  _hitTestNote(x, y) {
    const trk = this.getActiveTrack();
    if (!trk || !trk.notes) return null;
    const isDrum = !!trk.is_drum;
    for (let i = trk.notes.length - 1; i >= 0; i--) {
      const n = trk.notes[i];
      const nx = n.start * this.pxPerBeat;
      const nw = isDrum ? Math.max(12, Math.min(20, this.pxPerBeat * 0.34)) : Math.max(8, n.duration * this.pxPerBeat);
      const ny = this.pitchToY(n.pitch);
      if (x >= nx - 2 && x <= nx + nw + 3 && y >= ny && y <= ny + this.rowH) {
        const onResize = !isDrum && x >= nx + nw - 7;
        return { note: n, edge: onResize };
      }
    }
    return null;
  }

  _canvasPos(el, e) {
    const r = el.getBoundingClientRect();
    return { x: e.clientX - r.left, y: e.clientY - r.top };
  }

  _bindEvents() {
    // Keep ruler, keys & velocity horizontally/vertically synced!
    this.scrollEl.addEventListener('scroll', () => {
      this.velScrollEl.scrollLeft = this.scrollEl.scrollLeft;
      this.draw();
    });
    this.velScrollEl.addEventListener('scroll', () => {
      this.scrollEl.scrollLeft = this.velScrollEl.scrollLeft;
    });

    // Ruler scrub
    this.ruler.addEventListener('pointerdown', (e) => {
      const p = this._canvasPos(this.ruler, e);
      const beat = Math.max(0, (p.x + this.scrollEl.scrollLeft) / this.pxPerBeat);
      if (this.cb.onSeek) this.cb.onSeek(this.snapBeat(beat));
    });

    // Piano keys audition
    this.keys.addEventListener('pointerdown', (e) => {
      const p = this._canvasPos(this.keys, e);
      const pitch = this.yToPitch(p.y + this.scrollEl.scrollTop);
      const trk = this.getActiveTrack();
      if (this.cb.onAudition) this.cb.onAudition(pitch, trk);
    });

    // Right-click erase
    this.canvas.addEventListener('contextmenu', (e) => {
      e.preventDefault();
      const { x, y } = this._canvasPos(this.canvas, e);
      const hit = this._hitTestNote(x, y);
      if (hit && this.cb.onDeleteNote) this.cb.onDeleteNote(hit.note.id);
    });

    // Note create / select / move / resize / erase
    this.canvas.addEventListener('pointerdown', (e) => {
      if (e.button === 2) return;
      const trk = this.getActiveTrack();
      if (!trk) return;
      const { x, y } = this._canvasPos(this.canvas, e);
      const hit = this._hitTestNote(x, y);

      if (hit) {
        if (this.tool === 'erase') {
          if (this.cb.onDeleteNote) this.cb.onDeleteNote(hit.note.id);
          return;
        }
        this.selectedNoteId = hit.note.id;
        if (this.cb.onSelectNote) this.cb.onSelectNote(hit.note);
        if (this.cb.onAudition) this.cb.onAudition(hit.note.pitch, trk);
        if (this.cb.onBeforeEdit) this.cb.onBeforeEdit();
        this._drag = {
          mode: hit.edge ? 'resize' : 'move',
          note: hit.note,
          startX: x,
          origStart: hit.note.start,
          origDur: hit.note.duration,
          origPitch: hit.note.pitch,
          lastPitch: hit.note.pitch,
        };
        this.canvas.setPointerCapture(e.pointerId);
        this.draw();
        return;
      }

      // Click empty space -> add note!
      if (this.tool !== 'erase') {
        const beat = this.snapBeat(x / this.pxPerBeat);
        const pitch = this.yToPitch(y);
        const dur = trk.is_drum ? 0.25 : Math.max(0.25, this.snap || 0.5);
        const created = {
          id: `n${Math.random().toString(36).slice(2, 9)}`,
          pitch, start: beat, duration: dur, velocity: 96,
        };
        if (this.cb.onAddNote) this.cb.onAddNote(created);
        this.selectedNoteId = created.id;
        if (this.cb.onSelectNote) this.cb.onSelectNote(created);
        if (this.cb.onAudition) this.cb.onAudition(pitch, trk);
        this.draw();
      }
    });

    this.canvas.addEventListener('pointermove', (e) => {
      const { x, y } = this._canvasPos(this.canvas, e);
      if (!this._drag) {
        const hit = this._hitTestNote(x, y);
        this.canvas.style.cursor = this.tool === 'erase' ? 'not-allowed' : (hit ? (hit.edge ? 'ew-resize' : 'grab') : 'crosshair');
        return;
      }
      const d = this._drag;
      const trk = this.getActiveTrack();
      if (d.mode === 'resize') {
        const newEnd = this.snapBeat(x / this.pxPerBeat);
        d.note.duration = Math.max(0.125, Number((newEnd - d.origStart).toFixed(4)));
      } else {
        const dxBeats = (x - d.startX) / this.pxPerBeat;
        d.note.start = this.snapBeat(Math.max(0, d.origStart + dxBeats));
        const newPitch = this.yToPitch(y);
        if (newPitch !== d.lastPitch) {
          d.note.pitch = newPitch;
          d.lastPitch = newPitch;
          if (this.cb.onAudition) this.cb.onAudition(newPitch, trk);
        }
      }
      if (this.cb.onSelectNote) this.cb.onSelectNote(d.note);
      this.draw();
    });

    this.canvas.addEventListener('pointerup', () => {
      if (this._drag) {
        this._drag = null;
        if (this.cb.onEditCommit) this.cb.onEditCommit();
      }
    });

    // Velocity lane click/drag edit
    const editVel = (e) => {
      const trk = this.getActiveTrack();
      if (!trk || !trk.notes?.length) return;
      const { x, y } = this._canvasPos(this.velCanvas, e);
      const targetBeat = x / this.pxPerBeat;
      let best = null, bd = 0.5;
      for (const n of trk.notes) {
        const d = Math.abs(n.start - targetBeat);
        if (d < bd) { bd = d; best = n; }
      }
      if (best) {
        best.velocity = Math.max(12, Math.min(127, Math.round((1 - y / 68) * 127)));
        this.selectedNoteId = best.id;
        if (this.cb.onSelectNote) this.cb.onSelectNote(best);
        this.draw();
      }
    };
    this.velCanvas.addEventListener('pointerdown', (e) => {
      if (this.cb.onBeforeEdit) this.cb.onBeforeEdit();
      this._velDrag = true;
      editVel(e);
      this.velCanvas.setPointerCapture(e.pointerId);
    });
    this.velCanvas.addEventListener('pointermove', (e) => {
      if (this._velDrag) editVel(e);
    });
    this.velCanvas.addEventListener('pointerup', () => {
      if (this._velDrag) {
        this._velDrag = false;
        if (this.cb.onEditCommit) this.cb.onEditCommit();
      }
    });
  }
}
