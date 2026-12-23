/** Violet Room Studio 1069 — Main Application Controller */
import { DawAudioEngine } from './audio.js';
import { PianoRollEditor, pitchName } from './pianoroll.js';
import { drawBarChart, drawHeroScope, drawLineChart, drawScoreRing, drawWaveform } from './charts.js';

const audio = new DawAudioEngine();
let catalog = null;
let state = {
  view: 'dashboard',
  comp: null,
  compId: null,
  dirty: false,
  activeTrackId: null,
  selectedSectionId: null,
  activeModelId: null,
  activeModelName: 'Theory+AI Hybrid',
  models: [],
  datasets: [],
  datasetFiles: [],
  activeDatasetFilter: null,
  libFavOnly: false,
  undoStack: [],
  redoStack: [],
  trainPollTimer: null,
};

const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];

const fmtTime = (sec) => {
  const m = Math.floor(sec / 60);
  const s = (sec % 60).toFixed(1).padStart(4, '0');
  return `${String(m).padStart(2, '0')}:${s}`;
};

const fmtClock = (beat, bpb = 4) => {
  const bar = Math.floor(beat / bpb) + 1;
  const beatInBar = Math.floor(beat % bpb) + 1;
  const tick = Math.floor(((beat % 1) * 96));
  return `${String(bar).padStart(3, '0')}:${beatInBar}:${String(tick).padStart(2, '0')}`;
};

function toast(msg, kind = 'info') {
  const el = document.createElement('div');
  el.className = `toast ${kind}`;
  el.textContent = msg;
  $('#toastStack').appendChild(el);
  setTimeout(() => el.remove(), 3600);
}

const APP_CFG = Object.assign({
  apiBaseUrl: '',
  healthPath: '/health',
  requestTimeoutMs: 25000,
  maxRetries: 2,
  retryDelayMs: 1200,
  retryBackoff: 2,
}, window.__APP_CONFIG__ || {});

const RETRY_STATUSES = new Set([408, 429, 502, 503, 504]);
const IDEMPOTENT_METHODS = new Set(['GET', 'HEAD']);
let _activeRequests = 0;

function setLoadingBar(delta) {
  _activeRequests = Math.max(0, _activeRequests + delta);
  const bar = $('#apiProgress');
  if (bar) bar.classList.toggle('active', _activeRequests > 0);
}

function showBackendBanner(mode, message, showRetry = false) {
  const banner = $('#backendBanner');
  if (!banner) return;
  banner.hidden = false;
  banner.className = `backend-banner ${mode}`;
  $('#backendBannerText').textContent = message;
  $('#btnRetryBackend').hidden = !showRetry;
}

function hideBackendBanner() {
  const banner = $('#backendBanner');
  if (banner) banner.hidden = true;
}

const apiUrl = (path) => /^https?:\/\//i.test(path) ? path : `${APP_CFG.apiBaseUrl}${path}`;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function api(path, opts = {}) {
  const method = String(opts.method || 'GET').toUpperCase();
  const maxRetries = opts.retries ?? (IDEMPOTENT_METHODS.has(method) ? APP_CFG.maxRetries : 0);
  const timeoutMs = opts.timeoutMs ?? APP_CFG.requestTimeoutMs;
  const fullUrl = apiUrl(path);
  let lastErr = null;

  setLoadingBar(1);
  try {
    for (let attempt = 0; attempt <= maxRetries; attempt++) {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), timeoutMs);
      try {
        const mergedHeaders = opts.body instanceof FormData
          ? (opts.headers || undefined)
          : { 'Content-Type': 'application/json', ...(opts.headers || {}) };
        const fetchOpts = { ...opts, headers: mergedHeaders, signal: controller.signal };
        delete fetchOpts.retries;
        delete fetchOpts.timeoutMs;
        const res = await fetch(fullUrl, fetchOpts);
        clearTimeout(timer);

        if (res.ok) {
          hideBackendBanner();
          const ct = res.headers.get('content-type') || '';
          return ct.includes('application/json') ? res.json() : res;
        }

        if (RETRY_STATUSES.has(res.status) && attempt < maxRetries) {
          const waitMs = Math.round(APP_CFG.retryDelayMs * Math.pow(APP_CFG.retryBackoff, attempt));
          showBackendBanner('waking', `Backend is waking up (HTTP ${res.status}) — retrying (${attempt + 1}/${maxRetries})…`);
          await sleep(waitMs);
          continue;
        }

        let msg = `Request failed (${res.status})`;
        try { const j = await res.json(); if (j.detail) msg = j.detail; } catch {}
        if (RETRY_STATUSES.has(res.status)) {
          showBackendBanner('offline', 'Backend is temporarily unavailable. Please try again shortly.', true);
        }
        throw new Error(msg);
      } catch (err) {
        clearTimeout(timer);
        const isAbort = err && err.name === 'AbortError';
        const isNet = err instanceof TypeError || isAbort;
        lastErr = isAbort
          ? new Error('Backend took too long to respond. It may be starting up.')
          : (isNet ? new Error('Cannot reach backend server.') : err);

        if (isNet && attempt < maxRetries) {
          const waitMs = Math.round(APP_CFG.retryDelayMs * Math.pow(APP_CFG.retryBackoff, attempt));
          showBackendBanner('waking', `Reconnecting to backend (${attempt + 1}/${maxRetries})…`);
          await sleep(waitMs);
          continue;
        }
        if (isNet) {
          showBackendBanner('offline', 'Backend is temporarily unavailable. Free-tier hosts may need a moment to wake up.', true);
        }
        throw lastErr;
      }
    }
    throw lastErr || new Error('Request failed');
  } finally {
    setLoadingBar(-1);
  }
}

async function checkBackendAndRetry() {
  showBackendBanner('waking', 'Checking backend availability…');
  try {
    await api(APP_CFG.healthPath, { retries: 0, timeoutMs: 10000 });
    hideBackendBanner();
    toast('Backend is back online', 'ok');
    if (!catalog) {
      await boot();
    } else if (state.view === 'dashboard') {
      loadDashboard();
    }
  } catch {
    showBackendBanner('offline', 'Backend is still unavailable. Wait a moment and click Retry.', true);
  }
}

function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url; a.download = filename;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function openModal(title, bodyHtml, buttons) {
  $('#modalTitle').textContent = title;
  $('#modalBody').innerHTML = bodyHtml;
  const foot = $('#modalFoot');
  foot.innerHTML = '';
  buttons.forEach((b) => {
    const btn = document.createElement('button');
    btn.className = `btn ${b.cls || 'btn-secondary'}`;
    btn.textContent = b.label;
    btn.onclick = () => { if (b.onClick) b.onClick(); closeModal(); };
    foot.appendChild(btn);
  });
  $('#modalBackdrop').hidden = false;
}
const closeModal = () => { $('#modalBackdrop').hidden = true; };

// ---------- Piano Roll Instance ----------
const roll = new PianoRollEditor({
  ruler: $('#rulerCanvas'),
  keys: $('#pianoKeysCanvas'),
  canvas: $('#pianoRollCanvas'),
  velCanvas: $('#velocityCanvas'),
  scrollEl: $('#rollScroll'),
  velScrollEl: $('#velScroll'),
}, {
  onSeek: (beat) => { audio.seek(beat); updateClock(beat); },
  onAudition: (pitch, trk) => {
    if (!trk) return;
    audio.audition(pitch, trk.patch || 'piano', !!trk.is_drum, 96);
  },
  onBeforeEdit: () => pushUndo(),
  onSelectNote: (note) => {
    if (!note) { $('#noteInspector').textContent = 'Edit ready'; return; }
    $('#noteInspector').textContent = `${pitchName(note.pitch)} · ${note.duration.toFixed(2)}b · v${note.velocity}`;
  },
  onAddNote: (note) => {
    const trk = roll.getActiveTrack();
    if (!trk) return;
    pushUndo();
    trk.notes.push(note);
    trk.notes.sort((a, b) => a.start - b.start);
    markDirty();
    refreshMetricsDebounced();
  },
  onDeleteNote: (noteId) => {
    const trk = roll.getActiveTrack();
    if (!trk) return;
    pushUndo();
    trk.notes = trk.notes.filter((n) => n.id !== noteId);
    if (roll.selectedNoteId === noteId) roll.selectedNoteId = null;
    markDirty();
    roll.draw();
    refreshMetricsDebounced();
  },
  onEditCommit: () => {
    markDirty();
    roll.draw();
    refreshMetricsDebounced();
  },
});

function pushUndo() {
  if (!state.comp) return;
  state.undoStack.push(JSON.stringify(state.comp));
  if (state.undoStack.length > 35) state.undoStack.shift();
  state.redoStack = [];
}

function undo() {
  if (!state.undoStack.length) return;
  state.redoStack.push(JSON.stringify(state.comp));
  state.comp = JSON.parse(state.undoStack.pop());
  loadCompIntoUi(state.comp, state.compId, false);
  toast('Undid last edit');
}

function redo() {
  if (!state.redoStack.length) return;
  state.undoStack.push(JSON.stringify(state.comp));
  state.comp = JSON.parse(state.redoStack.pop());
  loadCompIntoUi(state.comp, state.compId, false);
  toast('Redid edit');
}

function markDirty(val = true) {
  state.dirty = val;
  $('#studioDirtyDot').hidden = !val;
}

let _metricsTimer = null;
function refreshMetricsDebounced() {
  clearTimeout(_metricsTimer);
  _metricsTimer = setTimeout(async () => {
    if (!state.comp) return;
    try {
      const res = await api('/api/studio/metrics', { method: 'POST', body: JSON.stringify(state.comp) });
      state.comp.metrics = res.metrics;
      state.comp.waveform = res.waveform;
      renderQualityTab();
    } catch {}
  }, 450);
}

// ---------- Navigation ----------
function goto(view) {
  state.view = view;
  $$('.nav-item').forEach((b) => b.classList.toggle('active', b.dataset.view === view));
  $$('.view').forEach((v) => v.classList.toggle('active', v.id === `view-${view}`));
  if (view === 'dashboard') loadDashboard();
  if (view === 'dataset') loadDatasetsView();
  if (view === 'training') {
    loadTrainingView();
    setTimeout(() => pollTrainingStatus(), 60);
  }
  if (view === 'library') loadLibraryView();
  if (view === 'studio') {
    setTimeout(() => { roll.resizeAndDraw(); roll.centerViewOnActiveNotes(); }, 40);
  }
}

// ---------- Populate Catalog Selects ----------
function populateCatalog() {
  const fill = (sel, items, getVal = (x) => x, getLbl = (x) => x) => {
    if (!sel) return;
    sel.innerHTML = items.map((x) => `<option value="${getVal(x)}">${getLbl(x)}</option>`).join('');
  };
  const genres = Object.keys(catalog.genres);
  const moods = Object.keys(catalog.moods);
  fill($('#genGenre'), genres);
  $('#genGenre').value = 'Synthwave';
  fill($('#genMood'), moods);
  $('#genMood').value = 'Dreamy';
  fill($('#genKey'), catalog.keys);
  $('#genKey').value = 'A';
  fill($('#genScale'), catalog.scales, (s) => s, (s) => s.replace('_', ' '));
  $('#genScale').value = 'minor';
  fill($('#genStructure'), Object.keys(catalog.structures));

  $('#libGenre').innerHTML = `<option value="All">All Genres</option>` + genres.map((g) => `<option value="${g}">${g}</option>`).join('');
  $('#libMood').innerHTML = `<option value="All">All Moods</option>` + moods.map((m) => `<option value="${m}">${m}</option>`).join('');
  $('#libKey').innerHTML = `<option value="All">All Keys</option>` + catalog.keys.map((k) => `<option value="${k}">${k}</option>`).join('');

  const roles = ['melody', 'chords', 'bass', 'arp', 'pad', 'drums'];
  $('#genRolesGrid').innerHTML = roles.map((r) => `<button type="button" class="stem-chip on" data-role="${r}">${r[0].toUpperCase() + r.slice(1)}</button>`).join('');
  $$('#genRolesGrid .stem-chip').forEach((ch) => ch.onclick = () => ch.classList.toggle('on'));
}

async function refreshModelsDropdowns() {
  const res = await api('/api/models');
  state.models = res.models || [];
  const opts = `<option value="">Theory+AI Hybrid (Built-in)</option>` + state.models.map((m) =>
    `<option value="${m.id}">${m.name} (${m.arch}${m.best_val_loss != null ? ` · val ${m.best_val_loss.toFixed(2)}` : ''})</option>`
  ).join('');
  $('#genModel').innerHTML = opts;
  $('#contModel').innerHTML = opts;
  if (state.activeModelId) {
    $('#genModel').value = String(state.activeModelId);
    $('#contModel').value = String(state.activeModelId);
  }
  $('#sidebarActiveModel').textContent = state.activeModelName;
}

async function refreshContinueSources() {
  try {
    const res = await api('/api/dataset-files');
    state.datasetFiles = res.files || [];
    $('#contSource').innerHTML = `<option value="active">Current Studio Composition</option>` +
      state.datasetFiles.map((f) => `<option value="file:${f.id}">MIDI: ${f.filename} (${f.key_sig} ${f.scale})</option>`).join('');
  } catch {}
}

// ---------- Dashboard ----------
async function loadDashboard() {
  try {
    const data = await api('/api/dashboard');
    const dbInfo = data.db || {};
    const dot = $('#dbBadge .dot');
    dot.className = `dot ${dbInfo.engine === 'postgresql' ? 'ok' : 'warn'}`;
    $('#dbBadgeText').textContent = dbInfo.engine === 'postgresql' ? 'PostgreSQL Live' : 'Local SQLite';
    $('#dbBadge').title = dbInfo.connected ? `Connected (${dbInfo.engine})` : 'Database unavailable';

    $('#kpiComps').textContent = data.counts.compositions;
    $('#kpiFavs').textContent = `${data.counts.favorites} favorites · ${data.counts.total_notes.toLocaleString()} notes`;
    $('#kpiScore').textContent = data.avg_quality_score ? `${data.avg_quality_score}` : '—';
    $('#kpiFiles').textContent = data.counts.dataset_files;
    $('#kpiDsCount').textContent = `${data.counts.datasets} ${data.counts.datasets === 1 ? 'collection' : 'collections'}`;
    $('#kpiModels').textContent = data.counts.models;
    $('#kpiBestVal').textContent = data.best_model ? `best val ${data.best_model.best_val_loss?.toFixed(3)}` : 'no loss logged';

    // Recent compositions
    const grid = $('#dashRecentGrid');
    const recs = data.recent_compositions || [];
    if (!recs.length) {
      grid.innerHTML = `<div class="empty-state"><h3>Studio is quiet</h3><p>Hit <strong>Compose in Studio</strong> to generate a full multi-track arrangement instantly.</p></div>`;
    } else {
      grid.innerHTML = recs.map((c) => compCardHtml(c)).join('');
      bindCompCards(grid, recs);
    }

    // Dataset pitch class chart
    const dsSum = data.dataset_summary || {};
    drawBarChart($('#dashPcCanvas'), dsSum.pitch_class_labels || ['C','C#','D','Eb','E','F','F#','G','Ab','A','Bb','B'], dsSum.pitch_class_hist || Array(12).fill(0));
    $('#dashDatasetMeta').innerHTML = `
      <div class="run-item"><span class="muted">Total MIDI Notes</span><b class="mono">${(dsSum.total_notes || 0).toLocaleString()}</b></div>
      <div class="run-item"><span class="muted">Avg Tempo</span><b class="mono">${dsSum.avg_bpm || 0} BPM</b></div>
      <div class="run-item"><span class="muted">Total Audio Time</span><b class="mono">${Math.round(dsSum.total_duration_sec || 0)}s</b></div>
    `;

    // Recent runs
    const runsEl = $('#dashRunsList');
    const runs = data.recent_runs || [];
    if (!runs.length) {
      runsEl.innerHTML = `<div class="empty-mini">No training runs yet.</div>`;
    } else {
      runsEl.innerHTML = runs.slice(0, 4).map((r) => `
        <div class="run-item">
          <div><strong>${r.model_name}</strong><div class="muted small mono">${r.arch} · ep ${r.current_epoch}/${r.total_epochs}</div></div>
          <span class="tag ${r.status === 'completed' ? 'green' : (r.status === 'running' ? 'cyan' : 'amber')}">${r.status}</span>
        </div>
      `).join('');
    }
  } catch (e) {
    toast(`Dashboard load error: ${e.message}`, 'err');
  }
}

function compCardHtml(c) {
  const score = c.metrics?.overall_score;
  return `
    <div class="comp-card" data-id="${c.id}">
      <div class="comp-card-top">
        <div>
          <div class="comp-title">${escapeHtml(c.title)}</div>
          <div class="muted small mono">${c.tempo} BPM · ${c.key_sig} ${c.scale} · ${c.total_bars || 8} bars</div>
        </div>
        <button class="fav-btn ${c.is_favorite ? 'on' : ''}" data-act="fav" title="Favorite">★</button>
      </div>
      <canvas class="wave-canvas" data-wave-id="${c.id}"></canvas>
      <div class="comp-meta">
        <span class="tag purple">${c.genre || 'Custom'}</span>
        <span class="tag cyan">${c.mood || 'Dreamy'}</span>
        ${score ? `<span class="tag green">Q ${score}</span>` : ''}
        <span class="tag">${c.length} notes</span>
      </div>
      <div class="comp-actions">
        <button class="btn btn-xs btn-primary" data-act="open">Open in Studio</button>
        <button class="btn btn-xs btn-secondary" data-act="midi">MIDI</button>
        <button class="btn btn-xs btn-secondary" data-act="wav">WAV</button>
        <button class="btn btn-xs btn-ghost" data-act="more">⋯</button>
      </div>
    </div>
  `;
}

function bindCompCards(container, list) {
  list.forEach((c) => {
    const cv = container.querySelector(`canvas[data-wave-id="${c.id}"]`);
    drawWaveform(cv, c.waveform);
  });
  container.querySelectorAll('.comp-card').forEach((card) => {
    const id = Number(card.dataset.id);
    const rec = list.find((x) => x.id === id);
    card.querySelector('[data-act="open"]').onclick = () => openCompositionInStudio(id);
    card.querySelector('[data-act="midi"]').onclick = () => window.open(apiUrl(`/api/compositions/${id}/export/midi`), '_blank');
    card.querySelector('[data-act="wav"]').onclick = () => {
      toast('Rendering 44.1 kHz stereo WAV…');
      window.open(apiUrl(`/api/compositions/${id}/export/wav`), '_blank');
    };
    card.querySelector('[data-act="fav"]').onclick = async () => {
      await api(`/api/compositions/${id}`, { method: 'PATCH', body: JSON.stringify({ is_favorite: !rec.is_favorite }) });
      if (state.view === 'dashboard') loadDashboard(); else loadLibraryView();
    };
    card.querySelector('[data-act="more"]').onclick = () => {
      openModal(rec.title, `
        <div class="field"><label>Rename</label><input type="text" id="modRename" value="${escapeAttr(rec.title)}" /></div>
        <div class="field"><label>Tags</label><input type="text" id="modTags" value="${escapeAttr(rec.tags || '')}" /></div>
        <div class="field"><label>Notes</label><textarea id="modNotes" rows="3">${escapeHtml(rec.notes_text || '')}</textarea></div>
      `, [
        { label: 'Delete', cls: 'btn-danger', onClick: async () => {
          await api(`/api/compositions/${id}`, { method: 'DELETE' });
          toast('Composition deleted', 'ok');
          if (state.compId === id) state.compId = null;
          state.view === 'dashboard' ? loadDashboard() : loadLibraryView();
        }},
        { label: 'Duplicate', cls: 'btn-secondary', onClick: async () => {
          await api(`/api/compositions/${id}/duplicate`, { method: 'POST' });
          toast('Duplicated composition', 'ok');
          state.view === 'dashboard' ? loadDashboard() : loadLibraryView();
        }},
        { label: 'Save Changes', cls: 'btn-primary', onClick: async () => {
          await api(`/api/compositions/${id}`, { method: 'PATCH', body: JSON.stringify({
            title: $('#modRename').value, tags: $('#modTags').value, notes_text: $('#modNotes').value
          })});
          toast('Updated metadata', 'ok');
          state.view === 'dashboard' ? loadDashboard() : loadLibraryView();
        }},
      ]);
    };
  });
}

// ---------- Studio Loading & Rendering ----------
async function openCompositionInStudio(id) {
  try {
    const rec = await api(`/api/compositions/${id}`);
    state.compId = rec.id;
    loadCompIntoUi(rec.data, rec.id, false);
    renderVersions(rec.versions || []);
    goto('studio');
    toast(`Loaded “${rec.title}”`, 'ok');
  } catch (e) {
    toast(e.message, 'err');
  }
}

function loadCompIntoUi(comp, compId = null, markUnsaved = false) {
  state.comp = comp;
  state.compId = compId;
  markDirty(markUnsaved);

  $('#studioTitle').value = comp.title || 'Untitled Composition';
  $('#studioBpm').value = comp.bpm || 110;
  $('#genBpm').value = comp.bpm || 110;
  $('#genBpmVal').textContent = comp.bpm || 110;
  $('#studioKeyLabel').textContent = `${comp.key || 'C'} ${(comp.scale || 'minor').slice(0, 3)}`;
  $('#studioBadges').innerHTML = `<span>${comp.genre || 'Custom'}</span>·<span>${comp.mood || ''}</span>·<span>${comp.total_bars || 8} bars</span>`;

  if (!state.activeTrackId || !comp.tracks.some((t) => t.id === state.activeTrackId)) {
    state.activeTrackId = comp.tracks[0]?.id || null;
  }
  if (state.selectedSectionId && !comp.sections?.some((s) => s.id === state.selectedSectionId)) {
    state.selectedSectionId = null;
  }

  audio.setComposition(comp);
  audio.setLoopRange(0, (comp.total_bars || 8) * ((comp.time_signature && comp.time_signature[0]) || 4));
  roll.loopStart = audio.loopStartBeat;
  roll.loopEnd = audio.loopEndBeat;
  roll.loopEnabled = audio.loopEnabled;

  renderSections();
  renderTrackRack();
  renderQualityTab();
  roll.setState(comp, state.activeTrackId, state.selectedSectionId);
  const trk = roll.getActiveTrack();
  $('#activeTrackTag').textContent = trk ? trk.role.toUpperCase() : '—';
}

function renderSections() {
  const wrap = $('#sectionBlocks');
  if (!state.comp?.sections?.length) { wrap.innerHTML = ''; return; }
  const cols = catalog?.section_colors || {};
  const bpb = (state.comp.time_signature && state.comp.time_signature[0]) || 4;
  wrap.innerHTML = state.comp.sections.map((s) => {
    const bg = cols[s.name] || '#6366f1';
    const sel = s.id === state.selectedSectionId ? 'selected' : '';
    return `<div class="sec-block ${sel}" data-sec="${s.id}" style="background:${bg}cc;flex:${s.bars} 0 auto;">
      <span>${s.name}</span><span class="bars-badge">${s.bars}b</span>
    </div>`;
  }).join('');
  wrap.querySelectorAll('.sec-block').forEach((el) => {
    el.onclick = () => {
      const sid = el.dataset.sec;
      const sec = state.comp.sections.find((s) => s.id === sid);
      if (state.selectedSectionId === sid) {
        state.selectedSectionId = null;
        audio.setLoopRange(0, state.comp.total_bars * bpb);
      } else {
        state.selectedSectionId = sid;
        audio.setLoopRange(sec.start_bar * bpb, (sec.start_bar + sec.bars) * bpb);
        audio.seek(sec.start_bar * bpb);
      }
      roll.loopStart = audio.loopStartBeat;
      roll.loopEnd = audio.loopEndBeat;
      roll.selectedSectionId = state.selectedSectionId;
      renderSections();
      roll.draw();
    };
  });
}

function renderTrackRack() {
  const list = $('#trackList');
  const tracks = state.comp?.tracks || [];
  $('#trackCountLabel').textContent = tracks.length;
  const instList = catalog?.instruments || [];

  list.innerHTML = tracks.map((t) => {
    const sel = t.id === state.activeTrackId ? 'selected' : '';
    const opts = t.is_drum
      ? `<option value="0" selected>Drum Kit (GM Ch 10)</option>`
      : instList.filter((i) => !i.is_drum).map((i) =>
          `<option value="${i.program}" data-patch="${i.patch}" ${Number(t.program) === Number(i.program) ? 'selected' : ''}>${i.name}</option>`
        ).join('');
    return `
      <div class="track-card ${sel}" data-tid="${t.id}" style="border-left-color:${t.color || '#a78bfa'}">
        <div class="track-top">
          <span class="track-name">${escapeHtml(t.name)}</span>
          <div class="track-ms">
            <button class="ms-btn mute ${t.muted ? 'on' : ''}" data-act="mute" title="Mute">M</button>
            <button class="ms-btn solo ${t.solo ? 'on' : ''}" data-act="solo" title="Solo">S</button>
          </div>
        </div>
        <select class="track-inst" data-act="inst">${opts}</select>
        <div class="track-sliders">
          <span>VOL</span>
          <input type="range" min="0" max="1.2" step="0.02" value="${t.volume ?? 0.85}" data-act="vol" />
          <span class="mono">${Math.round((t.volume ?? 0.85) * 100)}</span>
        </div>
        <div class="track-foot-actions">
          <span class="muted small mono">${t.notes.length} notes</span>
          <button class="btn btn-xs btn-ghost" data-act="regen" title="Regenerate this track">↻</button>
        </div>
      </div>
    `;
  }).join('');

  list.querySelectorAll('.track-card').forEach((card) => {
    const tid = card.dataset.tid;
    const trk = tracks.find((x) => x.id === tid);
    card.onclick = (e) => {
      if (e.target.closest('button, select, input')) return;
      state.activeTrackId = tid;
      renderTrackRack();
      roll.setState(state.comp, tid, state.selectedSectionId);
      roll.centerViewOnActiveNotes();
      $('#activeTrackTag').textContent = trk.role.toUpperCase();
    };
    card.querySelector('[data-act="mute"]').onclick = () => {
      trk.muted = !trk.muted;
      audio.syncTrackBuses();
      renderTrackRack();
      roll.draw();
    };
    card.querySelector('[data-act="solo"]').onclick = () => {
      trk.solo = !trk.solo;
      audio.syncTrackBuses();
      renderTrackRack();
    };
    card.querySelector('[data-act="vol"]').oninput = (e) => {
      trk.volume = parseFloat(e.target.value);
      e.target.nextElementSibling.textContent = Math.round(trk.volume * 100);
      audio.syncTrackBuses();
    };
    card.querySelector('[data-act="inst"]').onchange = (e) => {
      if (trk.is_drum) return;
      const opt = e.target.selectedOptions[0];
      trk.program = Number(e.target.value);
      trk.patch = opt.dataset.patch || 'piano';
      markDirty();
      audio.audition(trk.role === 'bass' ? 40 : 64, trk.patch, false, 95);
    };
    card.querySelector('[data-act="regen"]').onclick = () => regenerate(tid, state.selectedSectionId);
  });
}

function renderQualityTab() {
  const m = state.comp?.metrics || {};
  const sc = m.overall_score || 0;
  drawScoreRing($('#scoreRingCanvas'), sc);
  $('#scoreGrade').textContent = sc >= 82 ? 'Studio Grade' : sc >= 68 ? 'Cohesive' : sc >= 50 ? 'Balanced' : sc > 0 ? 'Experimental' : '—';
  $('#scoreSummary').textContent = `${m.total_notes || 0} notes · ${(m.note_density || 0)} n/beat`;

  const bars = [
    ['Scale Adherence', (m.scale_adherence || 0) * 100],
    ['Harmonic Consonance', (m.consonance_score || 0) * 100],
    ['Chord Alignment', (m.chord_alignment || 0) * 100],
    ['Rhythmic Diversity', (m.rhythmic_diversity || 0) * 100],
    ['Motif Coherence', Math.min(100, (m.repetition_ratio || 0) * 180)],
  ];
  $('#qualityBars').innerHTML = bars.map(([lbl, pct]) => `
    <div class="m-bar-row">
      <div class="m-bar-head"><span>${lbl}</span><span class="mono">${Math.round(pct)}%</span></div>
      <div class="m-bar-track"><div class="m-bar-fill" style="width:${Math.max(2, Math.min(100, pct))}%"></div></div>
    </div>
  `).join('');
  drawBarChart($('#qualityPcCanvas'), m.pitch_class_labels || ['C','C#','D','Eb','E','F','F#','G','Ab','A','Bb','B'], m.pitch_class_hist || Array(12).fill(0));
}

function renderVersions(versions) {
  const el = $('#versionList');
  if (!versions || !versions.length) {
    el.innerHTML = `<div class="empty-mini">Save your composition to track version history.</div>`;
    return;
  }
  el.innerHTML = versions.map((v) => `
    <div class="ver-item">
      <div><strong>v${v.version_num} · ${escapeHtml(v.label)}</strong><div class="muted small mono">${v.tempo} BPM · ${v.key_sig} ${v.scale}</div></div>
      <button class="btn btn-xs btn-secondary" data-ver="${v.id}">Restore</button>
    </div>
  `).join('');
  el.querySelectorAll('button[data-ver]').forEach((b) => {
    b.onclick = async () => {
      if (!state.compId) return;
      const rec = await api(`/api/compositions/${state.compId}/versions/${b.dataset.ver}/restore`, { method: 'POST' });
      loadCompIntoUi(rec.data, rec.id, false);
      renderVersions(rec.versions || []);
      toast('Restored snapshot', 'ok');
    };
  });
}

// ---------- Generate / Continue / Regenerate / Transform / Save ----------
async function generateNew() {
  const btn = $('#btnGenerate');
  btn.disabled = true; btn.textContent = 'Composing…';
  try {
    const enabled_roles = $$('#genRolesGrid .stem-chip.on').map((c) => c.dataset.role);
    if (!enabled_roles.length) throw new Error('Enable at least one stem.');
    // If title wasn't customized from the previous song, generate a fresh evocative name
    let chosenTitle = $('#studioTitle').value.trim();
    if (!chosenTitle || (state.comp && chosenTitle === state.comp.title && !state.dirty)) {
      const adj = ['Velvet', 'Midnight', 'Neon', 'Amber', 'Glass', 'Lunar', 'Golden', 'Echo', 'Drift', 'Prism'];
      const noun = ['Horizon', 'Pulse', 'Tape', 'Cascade', 'Mirage', 'Nocturne', 'Skyline', 'Bloom', 'Circuit', 'Tide'];
      chosenTitle = `${adj[Math.floor(Math.random() * adj.length)]} ${noun[Math.floor(Math.random() * noun.length)]}`;
    }
    const payload = {
      title: chosenTitle,
      genre: $('#genGenre').value,
      mood: $('#genMood').value,
      key: $('#genKey').value,
      scale: $('#genScale').value,
      bpm: Number($('#genBpm').value),
      structure_name: $('#genStructure').value,
      complexity: Number($('#genComplexity').value),
      creativity: Number($('#genCreativity').value),
      variation: Number($('#genVariation').value),
      consistency: Number($('#genConsistency').value),
      enabled_roles,
      model_id: $('#genModel').value ? Number($('#genModel').value) : null,
      seed: $('#genSeed').value ? Number($('#genSeed').value) : null,
      save_to_library: true,
    };
    const res = await api('/api/generate', { method: 'POST', body: JSON.stringify(payload) });
    pushUndo();
    loadCompIntoUi(res.composition, res.record?.id || null, false);
    roll.centerViewOnActiveNotes();
    if (res.record) {
      const full = await api(`/api/compositions/${res.record.id}`);
      renderVersions(full.versions || []);
    }
    toast(`Composed “${res.composition.title}” (Score ${res.composition.metrics?.overall_score || 0})`, 'ok');
  } catch (e) {
    toast(e.message, 'err');
  } finally {
    btn.disabled = false; btn.textContent = 'Generate Composition';
  }
}

async function continueSong() {
  const btn = $('#btnContinue');
  btn.disabled = true; btn.textContent = 'Extending…';
  try {
    const src = $('#contSource').value;
    const payload = {
      extend_bars: Number($('#contBars').value),
      model_id: $('#contModel').value ? Number($('#contModel').value) : null,
      creativity: Number($('#contCreat').value),
      consistency: Number($('#contCons').value),
      save_to_library: true,
    };
    if (src === 'active') payload.comp_data = state.comp;
    else if (src.startsWith('file:')) payload.file_id = Number(src.slice(5));
    const res = await api('/api/continue', { method: 'POST', body: JSON.stringify(payload) });
    pushUndo();
    loadCompIntoUi(res.composition, res.record?.id || null, false);
    toast(`Extended by ${payload.extend_bars} bars`, 'ok');
  } catch (e) {
    toast(e.message, 'err');
  } finally {
    btn.disabled = false; btn.textContent = 'Extend with AI';
  }
}

async function regenerate(trackId = null, sectionId = null) {
  if (!state.comp) return;
  try {
    const res = await api('/api/studio/regenerate', {
      method: 'POST',
      body: JSON.stringify({
        comp_data: state.comp,
        target_track_id: trackId,
        target_section_id: sectionId,
        model_id: state.activeModelId,
      }),
    });
    pushUndo();
    loadCompIntoUi(res.composition, state.compId, true);
    toast(sectionId && trackId ? 'Regenerated section track' : sectionId ? 'Regenerated section' : 'Regenerated track', 'ok');
  } catch (e) {
    toast(e.message, 'err');
  }
}

async function transformComp(action, extra = {}) {
  if (!state.comp) return;
  try {
    const res = await api('/api/studio/transform', {
      method: 'POST',
      body: JSON.stringify({ comp_data: state.comp, action, ...extra }),
    });
    pushUndo();
    loadCompIntoUi(res.composition, state.compId, true);
    toast(`Applied ${action}`, 'ok');
  } catch (e) {
    toast(e.message, 'err');
  }
}

async function saveStudioComposition() {
  if (!state.comp) return;
  state.comp.title = $('#studioTitle').value.trim() || 'Untitled Composition';
  try {
    let rec;
    if (state.compId) {
      rec = await api(`/api/compositions/${state.compId}`, {
        method: 'PUT',
        body: JSON.stringify({ title: state.comp.title, data: state.comp, save_version: true, version_label: 'Studio edit' }),
      });
    } else {
      rec = await api('/api/compositions', {
        method: 'POST',
        body: JSON.stringify({ title: state.comp.title, data: state.comp }),
      });
    }
    state.compId = rec.id;
    markDirty(false);
    renderVersions(rec.versions || []);
    toast(`Saved v${rec.version} to database`, 'ok');
  } catch (e) {
    toast(e.message, 'err');
  }
}

async function exportLive(fmt, trackId = null) {
  if (!state.comp) return;
  toast(fmt === 'wav' ? 'Rendering 44.1 kHz stereo WAV…' : 'Exporting MIDI…');
  try {
    const res = await api(`/api/studio/export/${fmt}`, {
      method: 'POST',
      body: JSON.stringify({ comp_data: state.comp, track_id: trackId }),
    });
    const blob = await res.blob();
    const safe = (state.comp.title || 'composition').replace(/[^\w\-]+/g, '_');
    downloadBlob(blob, `${safe}${trackId ? '-' + trackId : ''}.${fmt}`);
  } catch (e) {
    toast(e.message, 'err');
  }
}

// ---------- Datasets View ----------
async function loadDatasetsView() {
  try {
    const [dsRes, fileRes] = await Promise.all([
      api('/api/datasets'),
      api(`/api/dataset-files${state.activeDatasetFilter ? `?dataset_id=${state.activeDatasetFilter}` : ''}`),
    ]);
    state.datasets = dsRes.datasets || [];
    state.datasetFiles = fileRes.files || [];

    // Pills
    const pills = $('#datasetFilterPills');
    pills.innerHTML = `<button class="pill ${!state.activeDatasetFilter ? 'active' : ''}" data-ds="">All Files</button>` +
      state.datasets.map((d) => `<button class="pill ${state.activeDatasetFilter === d.id ? 'active' : ''}" data-ds="${d.id}">${escapeHtml(d.name)} (${d.file_count})</button>`).join('');
    pills.querySelectorAll('.pill').forEach((p) => {
      p.onclick = () => {
        state.activeDatasetFilter = p.dataset.ds ? Number(p.dataset.ds) : null;
        loadDatasetsView();
      };
    });

    // Populate training dataset scope dropdown
    $('#trDataset').innerHTML = `<option value="">All imported MIDI files</option>` +
      state.datasets.map((d) => `<option value="${d.id}">${escapeHtml(d.name)} (${d.file_count} files)</option>`).join('');

    $('#dsFileCountLabel').textContent = `${state.datasetFiles.length} files`;
    const tbody = $('#datasetTableBody');
    $('#datasetEmpty').hidden = state.datasetFiles.length > 0;
    tbody.innerHTML = state.datasetFiles.map((f) => {
      const dsOpts = `<option value="">Unassigned</option>` + state.datasets.map((d) =>
        `<option value="${d.id}" ${f.dataset_id === d.id ? 'selected' : ''}>${escapeHtml(d.name)}</option>`).join('');
      const roles = f.roles || [];
      const shownRoles = roles.slice(0, 3).map((r) => `<span class="tag">${r}</span>`).join('') + (roles.length > 3 ? `<span class="tag">+${roles.length - 3}</span>` : '');
      return `
        <tr data-fid="${f.id}">
          <td><strong>${escapeHtml(f.filename)}</strong><div class="muted small mono">${(f.size_bytes / 1024).toFixed(1)} KB · ${f.track_count} trk</div></td>
          <td class="mono nowrap">${f.key_sig} ${f.scale}</td>
          <td class="mono nowrap">${Math.round(f.bpm)}</td>
          <td class="mono nowrap">${f.note_count}</td>
          <td class="mono nowrap">${f.duration_sec.toFixed(0)}s</td>
          <td><div class="role-chips">${shownRoles}</div></td>
          <td class="nowrap"><select class="compact-select" data-act="assign">${dsOpts}</select></td>
          <td class="nowrap">
            <div class="row-actions">
              <button class="btn btn-xs btn-secondary" data-act="inspect">Inspect</button>
              <button class="btn btn-xs btn-primary" data-act="studio">Open</button>
              <button class="btn btn-xs btn-danger" data-act="del" title="Remove">✕</button>
            </div>
          </td>
        </tr>`;
    }).join('');

    tbody.querySelectorAll('tr').forEach((tr) => {
      const fid = Number(tr.dataset.fid);
      tr.querySelector('[data-act="assign"]').onchange = async (e) => {
        await api(`/api/dataset-files/${fid}`, { method: 'PATCH', body: JSON.stringify({ dataset_id: e.target.value ? Number(e.target.value) : null }) });
        loadDatasetsView();
      };
      tr.querySelector('[data-act="inspect"]').onclick = async () => {
        const res = await api(`/api/dataset-files/${fid}`);
        $('#dsInspectorCard').hidden = false;
        $('#dsInspName').textContent = res.file.filename;
        $('#dsInspSvg').innerHTML = res.svg;
        const chords = res.file.stats?.chords_preview || [];
        $('#dsInspChords').textContent = chords.length ? `Chords: ${chords.slice(0, 8).join(' → ')}` : '';
        $('#dsInspOpenStudio').onclick = () => {
          loadCompIntoUi(res.composition, null, true);
          goto('studio');
        };
      };
      tr.querySelector('[data-act="studio"]').onclick = async () => {
        const res = await api(`/api/studio/open-midi/${fid}`, { method: 'POST' });
        loadCompIntoUi(res.composition, null, true);
        goto('studio');
        toast('Opened MIDI in Studio Piano Roll', 'ok');
      };
      tr.querySelector('[data-act="del"]').onclick = async () => {
        await api(`/api/dataset-files/${fid}`, { method: 'DELETE' });
        toast('Removed MIDI file', 'ok');
        loadDatasetsView();
        refreshContinueSources();
      };
    });

    // Summary stats & charts
    const s = fileRes.summary || {};
    $('#dsStatsGrid').innerHTML = `
      <div class="stat-tile"><span>Total Notes</span><b>${(s.total_notes || 0).toLocaleString()}</b></div>
      <div class="stat-tile"><span>Avg BPM</span><b>${s.avg_bpm || 0}</b></div>
      <div class="stat-tile"><span>Duration</span><b>${Math.round(s.total_duration_sec || 0)}s</b></div>
      <div class="stat-tile"><span>Files</span><b>${s.file_count || 0}</b></div>
    `;
    drawBarChart($('#dsPcCanvas'), s.pitch_class_labels || ['C','C#','D','Eb','E','F','F#','G','Ab','A','Bb','B'], s.pitch_class_hist || Array(12).fill(0));
    const bk = s.bpm_buckets || {};
    drawBarChart($('#dsBpmCanvas'), Object.keys(bk).map((k) => k.split(' ')[0]), Object.values(bk), '#f59e0b', '#fb7185');
    refreshContinueSources();
  } catch (e) {
    toast(e.message, 'err');
  }
}

async function uploadFiles(fileList) {
  if (!fileList?.length) return;
  const fd = new FormData();
  for (const f of fileList) fd.append('files', f);
  if (state.activeDatasetFilter) fd.append('dataset_id', String(state.activeDatasetFilter));
  try {
    const res = await api('/api/dataset-files/upload', { method: 'POST', body: fd });
    if (res.added?.length) toast(`Imported ${res.added.length} MIDI file(s)`, 'ok');
    if (res.rejected?.length) toast(`Rejected: ${res.rejected[0].filename} (${res.rejected[0].reason})`, 'err');
    loadDatasetsView();
  } catch (e) {
    toast(e.message, 'err');
  }
}

// ---------- Training View ----------
async function loadTrainingView() {
  try {
    await refreshModelsDropdowns();
    const dsRes = await api('/api/datasets');
    $('#trDataset').innerHTML = `<option value="">All imported MIDI files</option>` +
      (dsRes.datasets || []).map((d) => `<option value="${d.id}">${escapeHtml(d.name)} (${d.file_count} files)</option>`).join('');
    renderModelsGrid();
    pollTrainingStatus();
  } catch (e) {
    toast(e.message, 'err');
  }
}

function renderModelsGrid() {
  const g = $('#modelsGrid');
  if (!state.models.length) {
    g.innerHTML = `<div class="empty-state"><h3>No trained checkpoints yet</h3><p>Import MIDI files (or load the Starter Pack) and train a Harmonia Transformer or Groove LSTM above.</p></div>`;
    return;
  }
  g.innerHTML = state.models.map((m) => `
    <div class="comp-card">
      <div class="comp-card-top">
        <div>
          <div class="comp-title">${escapeHtml(m.name)}</div>
          <div class="muted small mono">${m.arch} · ${m.size_preset} · ${(m.param_count / 1000).toFixed(0)}k params</div>
        </div>
        <span class="tag purple">${m.epochs_completed} ep</span>
      </div>
      <div class="comp-meta">
        ${m.best_val_loss != null ? `<span class="tag green">Val ${m.best_val_loss.toFixed(3)}</span>` : ''}
        ${m.perplexity != null ? `<span class="tag cyan">PPL ${m.perplexity.toFixed(1)}</span>` : ''}
        ${m.metrics?.overall_score ? `<span class="tag amber">Q ${m.metrics.overall_score}</span>` : ''}
        <span class="tag">${(m.dataset_files || []).length} files</span>
      </div>
      <div class="comp-actions">
        <button class="btn btn-xs btn-primary" data-use="${m.id}">Use in Studio</button>
        <a class="btn btn-xs btn-secondary" href="${apiUrl(`/api/models/${m.id}/download`)}">Download .pt</a>
        <button class="btn btn-xs btn-danger" data-delm="${m.id}">Delete</button>
      </div>
    </div>
  `).join('');
  g.querySelectorAll('[data-use]').forEach((b) => {
    b.onclick = () => {
      const m = state.models.find((x) => x.id === Number(b.dataset.use));
      state.activeModelId = m.id;
      state.activeModelName = m.name;
      $('#genModel').value = String(m.id);
      $('#contModel').value = String(m.id);
      $('#sidebarActiveModel').textContent = m.name;
      toast(`Active engine: ${m.name}`, 'ok');
      goto('studio');
    };
  });
  g.querySelectorAll('[data-delm]').forEach((b) => {
    b.onclick = async () => {
      await api(`/api/models/${b.dataset.delm}`, { method: 'DELETE' });
      if (state.activeModelId === Number(b.dataset.delm)) {
        state.activeModelId = null; state.activeModelName = 'Theory+AI Hybrid';
      }
      toast('Model deleted', 'ok');
      loadTrainingView();
    };
  });
}

async function pollTrainingStatus() {
  try {
    const st = await api('/api/training/status');
    const badge = $('#trainStatusBadge');
    badge.textContent = st.status.toUpperCase();
    badge.className = `status-pill ${st.status}`;
    $('#trainingActiveDot').hidden = !st.active;
    $('#btnStartTrain').disabled = st.active;
    $('#btnCancelTrain').hidden = !st.active;
    $('#trErrorBox').hidden = !st.error;
    if (st.error) $('#trErrorBox').textContent = st.error;

    $('#trProgressBar').style.width = `${Math.round((st.progress || 0) * 100)}%`;
    $('#trStatEp').textContent = `${st.current_epoch} / ${st.total_epochs || 0}`;

    const hist = st.history || [];
    if (hist.length) {
      const last = hist[hist.length - 1];
      $('#trStatTrain').textContent = last.train_loss.toFixed(3);
      $('#trStatVal').textContent = last.val_loss.toFixed(3);
      $('#trStatPpl').textContent = last.perplexity.toFixed(1);
      $('#trStatAcc').textContent = `${Math.round(last.val_acc * 100)}%`;
      $('#trEtaLabel').textContent = st.active ? `ETA ${last.eta_sec.toFixed(0)}s` : `${last.elapsed_sec.toFixed(1)}s total`;
    }
    drawLineChart($('#lossChartCanvas'), [
      { label: 'Train Loss', data: hist.map((h) => h.train_loss), color: '#a78bfa', fill: 'rgba(139,92,246,0.18)' },
      { label: 'Val Loss', data: hist.map((h) => h.val_loss), color: '#38bdf8' },
    ], 'Loss');
    drawLineChart($('#accChartCanvas'), [
      { label: 'Train Acc', data: hist.map((h) => h.train_acc * 100), color: '#34d399' },
      { label: 'Val Acc', data: hist.map((h) => h.val_acc * 100), color: '#f59e0b' },
    ], 'Accuracy %');

    clearTimeout(state.trainPollTimer);
    if (st.active) {
      state.trainPollTimer = setTimeout(pollTrainingStatus, 900);
    } else if (st.status === 'completed' && st.saved_model) {
      await refreshModelsDropdowns();
      renderModelsGrid();
    }
  } catch {}
}

// ---------- Library View ----------
async function loadLibraryView() {
  const qs = new URLSearchParams({
    search: $('#libSearch').value,
    genre: $('#libGenre').value,
    mood: $('#libMood').value,
    key_sig: $('#libKey').value,
    sort: $('#libSort').value,
    favorites: String(state.libFavOnly),
  });
  const res = await api(`/api/compositions?${qs}`);
  const list = res.compositions || [];
  $('#libraryEmpty').hidden = list.length > 0;
  const grid = $('#libraryGrid');
  grid.innerHTML = list.map((c) => compCardHtml(c)).join('');
  bindCompCards(grid, list);
}

// ---------- Transport & Clock ----------
function updateClock(beat) {
  const bpb = (state.comp?.time_signature && state.comp.time_signature[0]) || 4;
  $('#clockBar').textContent = fmtClock(beat, bpb);
  $('#clockTime').textContent = fmtTime(beat * (60 / (audio.bpm || 110)));
  roll.setPlayhead(beat);
}

function setPlayUi(playing) {
  $('#btnPlayPause').classList.toggle('playing', playing);
  $('#playIcon').innerHTML = playing
    ? '<rect x="6" y="5" width="4" height="14" rx="1"/><rect x="14" y="5" width="4" height="14" rx="1"/>'
    : '<path d="M8 5v14l11-7z"/>';
}

function escapeHtml(s) {
  return String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}
const escapeAttr = (s) => escapeHtml(s);

// ---------- Wire Events ----------
function bindUi() {
  $$('.nav-item').forEach((b) => b.onclick = () => goto(b.dataset.view));
  $$('[data-goto]').forEach((b) => b.onclick = () => goto(b.dataset.goto));
  $('#modalClose').onclick = closeModal;
  const retryBtn = $('#btnRetryBackend');
  if (retryBtn) retryBtn.onclick = checkBackendAndRetry;
  $('#modalBackdrop').onclick = (e) => { if (e.target === $('#modalBackdrop')) closeModal(); };

  $('#heroOpenStudio').onclick = () => goto('studio');
  $('#heroOpenTrain').onclick = () => goto('training');
  $('#heroLoadDemo').onclick = async () => {
    const res = await api('/api/dataset-files/load-demo', { method: 'POST' });
    toast(`Loaded ${res.added.length} Starter Pack MIDI files`, 'ok');
    loadDashboard();
    refreshContinueSources();
  };

  // Studio transport
  audio.onBeat = (b) => updateClock(b);
  audio.onStop = () => setPlayUi(false);

  $('#btnPlayPause').onclick = () => {
    if (audio.playing) { audio.pause(); setPlayUi(false); }
    else { audio.play(); setPlayUi(true); }
  };
  $('#btnStop').onclick = () => { audio.stop(); setPlayUi(false); };
  $('#btnRewind').onclick = () => { audio.seek(0); updateClock(0); };
  $('#btnLoop').classList.toggle('active', audio.loopEnabled);
  $('#btnLoop').onclick = () => {
    audio.loopEnabled = !audio.loopEnabled;
    roll.loopEnabled = audio.loopEnabled;
    $('#btnLoop').classList.toggle('active', audio.loopEnabled);
    roll.draw();
  };
  const setBpm = (val) => {
    const b = Math.max(50, Math.min(200, Number(val) || 110));
    $('#studioBpm').value = b;
    if (state.comp) state.comp.bpm = b;
    audio.setBpm(b);
  };
  $('#studioBpm').onchange = (e) => { setBpm(e.target.value); markDirty(); };
  $('#bpmDown').onclick = () => { setBpm(Number($('#studioBpm').value) - 2); markDirty(); };
  $('#bpmUp').onclick = () => { setBpm(Number($('#studioBpm').value) + 2); markDirty(); };
  $('#transposeDown').onclick = () => transformComp('transpose', { semitones: -1 });
  $('#transposeUp').onclick = () => transformComp('transpose', { semitones: 1 });
  $('#masterVolume').oninput = (e) => audio.setMasterVolume(parseFloat(e.target.value));
  $('#btnUndo').onclick = undo;
  $('#btnRedo').onclick = redo;
  $('#btnSaveComp').onclick = saveStudioComposition;
  $('#studioTitle').onchange = () => { if (state.comp) state.comp.title = $('#studioTitle').value; markDirty(); };

  // Export dropdown
  $('#btnExportMenu').onclick = (e) => { e.stopPropagation(); $('#exportDropdown').hidden = !$('#exportDropdown').hidden; };
  document.addEventListener('click', () => { $('#exportDropdown').hidden = true; });
  $('#expFullMidi').onclick = () => exportLive('midi');
  $('#expFullWav').onclick = () => exportLive('wav');
  $('#expTrackMidi').onclick = () => exportLive('midi', state.activeTrackId);
  $('#expTrackWav').onclick = () => exportLive('wav', state.activeTrackId);

  // Arrangement & Piano roll controls
  $('#btnRegenSection').onclick = () => regenerate(null, state.selectedSectionId);
  $('#btnRegenTrack').onclick = () => regenerate(state.activeTrackId, state.selectedSectionId);
  $('#btnQuickExtend').onclick = () => {
    $('#contSource').value = 'active';
    $('#contBars').value = 8;
    continueSong();
  };
  $('#btnAddTrack').onclick = () => {
    if (!state.comp) return;
    pushUndo();
    const n = state.comp.tracks.length + 1;
    const t = {
      id: `trk_custom_${Date.now()}`, name: `Synth ${n}`, role: 'melody',
      program: 80, patch: 'lead', is_drum: false, color: '#22d3ee',
      volume: 0.8, pan: 0, muted: false, solo: false, notes: [],
    };
    state.comp.tracks.push(t);
    state.activeTrackId = t.id;
    renderTrackRack();
    roll.setState(state.comp, t.id, state.selectedSectionId);
    markDirty();
  };

  $$('.editor-toolbar [data-tool]').forEach((b) => {
    b.onclick = () => {
      $$('.editor-toolbar [data-tool]').forEach((x) => x.classList.remove('active'));
      b.classList.add('active');
      roll.tool = b.dataset.tool;
    };
  });
  $('#snapSelect').onchange = (e) => { roll.snap = Number(e.target.value); };
  $('#toggleGhosts').onclick = (e) => { roll.showGhosts = !roll.showGhosts; e.target.classList.toggle('active', roll.showGhosts); roll.draw(); };
  $('#toggleScale').onclick = (e) => { roll.showScale = !roll.showScale; e.target.classList.toggle('active', roll.showScale); roll.draw(); };
  $('#btnQuantize').onclick = () => transformComp('quantize', { grid: roll.snap || 0.25 });
  $('#btnHumanize').onclick = () => transformComp('humanize');
  $('#zoomIn').onclick = () => { roll.pxPerBeat = Math.min(120, roll.pxPerBeat * 1.25); roll.resizeAndDraw(); };
  $('#zoomOut').onclick = () => { roll.pxPerBeat = Math.max(14, roll.pxPerBeat / 1.25); roll.resizeAndDraw(); };
  $('#zoomFit').onclick = () => roll.fitZoom();

  // Right drawer tabs & sliders
  $$('.dtab').forEach((b) => {
    b.onclick = () => {
      $$('.dtab').forEach((x) => x.classList.remove('active'));
      $$('.tab-pane').forEach((p) => p.classList.remove('active'));
      b.classList.add('active');
      $(`#tab-${b.dataset.tab}`).classList.add('active');
      if (b.dataset.tab === 'quality') renderQualityTab();
    };
  });
  const bindVal = (id, labelId, fmt = (v) => v) => {
    const el = $(id);
    el.oninput = () => { $(labelId).textContent = fmt(el.value); };
  };
  bindVal('#genBpm', '#genBpmVal');
  bindVal('#genComplexity', '#genComplexityVal', (v) => Number(v).toFixed(2));
  bindVal('#genCreativity', '#genCreativityVal', (v) => Number(v).toFixed(2));
  bindVal('#genVariation', '#genVariationVal', (v) => Number(v).toFixed(2));
  bindVal('#genConsistency', '#genConsistencyVal', (v) => Number(v).toFixed(2));
  bindVal('#contBars', '#contBarsVal');
  bindVal('#contCreat', '#contCreatVal', (v) => Number(v).toFixed(2));
  bindVal('#contCons', '#contConsVal', (v) => Number(v).toFixed(2));
  bindVal('#trEpochs', '#trEpochsVal');
  bindVal('#trSeq', '#trSeqVal');
  bindVal('#trVal', '#trValVal', (v) => `${Math.round(v * 100)}%`);

  $('#genGenre').onchange = () => {
    const g = catalog.genres[$('#genGenre').value];
    if (g) {
      $('#genBpm').value = g.default_bpm; $('#genBpmVal').textContent = g.default_bpm;
      $('#genScale').value = g.default_scale;
    }
  };
  $('#genModel').onchange = (e) => {
    const id = e.target.value ? Number(e.target.value) : null;
    state.activeModelId = id;
    state.activeModelName = id ? (state.models.find((m) => m.id === id)?.name || 'Model') : 'Theory+AI Hybrid';
    $('#sidebarActiveModel').textContent = state.activeModelName;
  };
  $('#btnGenerate').onclick = generateNew;
  $('#btnContinue').onclick = continueSong;

  // Datasets
  const dz = $('#uploadDropzone');
  dz.onclick = () => $('#midiFileInput').click();
  $('#midiFileInput').onchange = (e) => uploadFiles(e.target.files);
  dz.ondragover = (e) => { e.preventDefault(); dz.classList.add('drag'); };
  dz.ondragleave = () => dz.classList.remove('drag');
  dz.ondrop = (e) => { e.preventDefault(); dz.classList.remove('drag'); uploadFiles(e.dataTransfer.files); };
  $('#btnLoadDemoDs').onclick = async () => {
    const res = await api('/api/dataset-files/load-demo', { method: 'POST' });
    toast(`Loaded ${res.added.length} Starter Pack MIDI files`, 'ok');
    loadDatasetsView();
  };
  $('#btnNewDataset').onclick = () => {
    openModal('New MIDI Collection', `
      <div class="field"><label>Collection Name</label><input type="text" id="dsNewName" placeholder="e.g. Lo-Fi Chords" /></div>
      <div class="field"><label>Genre</label><input type="text" id="dsNewGenre" value="Mixed" /></div>
      <div class="field"><label>Description</label><textarea id="dsNewDesc" rows="2"></textarea></div>
    `, [
      { label: 'Cancel', cls: 'btn-ghost' },
      { label: 'Create', cls: 'btn-primary', onClick: async () => {
        try {
          await api('/api/datasets', { method: 'POST', body: JSON.stringify({
            name: $('#dsNewName').value, genre: $('#dsNewGenre').value, description: $('#dsNewDesc').value
          })});
          toast('Collection created', 'ok');
          loadDatasetsView();
        } catch (e) { toast(e.message, 'err'); }
      }},
    ]);
  };

  // Training
  $('#btnStartTrain').onclick = async () => {
    try {
      const payload = {
        model_name: $('#trName').value.trim(),
        dataset_id: $('#trDataset').value ? Number($('#trDataset').value) : null,
        arch: $('#trArch').value,
        size_preset: $('#trSize').value,
        epochs: Number($('#trEpochs').value),
        seq_len: Number($('#trSeq').value),
        batch_size: Number($('#trBatch').value),
        lr: Number($('#trLr').value),
        val_split: Number($('#trVal').value),
        checkpoint_every: Number($('#trCkptEvery').value),
        augment_transpose: $('#trAugment').checked,
        notes: $('#trNotes').value,
      };
      await api('/api/training/start', { method: 'POST', body: JSON.stringify(payload) });
      toast('Training started on CPU', 'ok');
      pollTrainingStatus();
    } catch (e) {
      toast(e.message, 'err');
    }
  };
  $('#btnCancelTrain').onclick = async () => {
    await api('/api/training/cancel', { method: 'POST' });
    toast('Stopping training after current epoch…');
  };

  // Library filters
  ['#libSearch', '#libGenre', '#libMood', '#libKey', '#libSort'].forEach((id) => {
    $(id).addEventListener(id === '#libSearch' ? 'input' : 'change', loadLibraryView);
  });
  $('#libFavToggle').onclick = () => {
    state.libFavOnly = !state.libFavOnly;
    $('#libFavToggle').classList.toggle('btn-primary', state.libFavOnly);
    loadLibraryView();
  };

  // Keyboard shortcuts
  window.addEventListener('keydown', (e) => {
    if (e.target.matches('input, textarea, select')) return;
    if (e.code === 'Space' && state.view === 'studio') {
      e.preventDefault(); $('#btnPlayPause').click();
    } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
      e.preventDefault(); e.shiftKey ? redo() : undo();
    } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 's' && state.view === 'studio') {
      e.preventDefault(); saveStudioComposition();
    } else if (e.key === 'Delete' || e.key === 'Backspace') {
      if (state.view === 'studio' && roll.selectedNoteId) {
        const trk = roll.getActiveTrack();
        if (trk) {
          pushUndo();
          trk.notes = trk.notes.filter((n) => n.id !== roll.selectedNoteId);
          roll.selectedNoteId = null;
          markDirty(); roll.draw(); refreshMetricsDebounced();
        }
      }
    } else if (e.key.toLowerCase() === 'l' && state.view === 'studio') {
      $('#btnLoop').click();
    }
  });
  window.addEventListener('resize', () => { if (state.view === 'studio') roll.resizeAndDraw(); });
}

// Ambient hero scope & studio stereo meter animation loop
function startVisualLoop() {
  let phase = 0;
  const meterCv = $('#meterCanvas');
  const mctx = meterCv.getContext('2d');
  const loop = () => {
    phase += 0.032;
    if (state.view === 'dashboard') {
      drawHeroScope($('#heroScopeCanvas'), phase);
    }
    if (state.view === 'studio') {
      const lvl = audio.getMeterLevel();
      mctx.clearRect(0, 0, meterCv.width, meterCv.height);
      const bars = 2;
      for (let i = 0; i < bars; i++) {
        const h = Math.max(2, Math.min(26, (lvl * (i === 0 ? 1 : 0.92)) * 28));
        const g = mctx.createLinearGradient(0, 28, 0, 0);
        g.addColorStop(0, '#34d399'); g.addColorStop(0.68, '#f59e0b'); g.addColorStop(1, '#ef4444');
        mctx.fillStyle = g;
        mctx.fillRect(9 + i * 16, 28 - h, 10, h);
      }
    }
    drawHeroScope($('#heroScopeCanvas'), 0.4);
  requestAnimationFrame(loop);
  };
  drawHeroScope($('#heroScopeCanvas'), 0.4);
  requestAnimationFrame(loop);
}

// ---------- Boot ----------
async function boot() {
  try {
    catalog = await api('/api/catalog');
    populateCatalog();
    bindUi();
    await refreshModelsDropdowns();
    await refreshContinueSources();
    await loadDashboard();
    startVisualLoop();

    // Seed Studio with the most recent composition OR generate a live welcome sketch (unsaved)
    const list = await api('/api/compositions?limit=1');
    if (list.compositions?.length) {
      const first = await api(`/api/compositions/${list.compositions[0].id}`);
      loadCompIntoUi(first.data, first.id, false);
      renderVersions(first.versions || []);
    } else {
      const res = await api('/api/generate', {
        method: 'POST',
        body: JSON.stringify({
          title: 'Neon Opening Sketch', genre: 'Synthwave', mood: 'Dreamy',
          key: 'A', scale: 'minor', bpm: 106, structure_name: 'Compact Story (16 bars)',
          save_to_library: false,
        }),
      });
      loadCompIntoUi(res.composition, null, false);
    }
  } catch (e) {
    const rb = $('#btnRetryBackend');
    if (rb) rb.onclick = checkBackendAndRetry;
    showBackendBanner('offline', 'Backend is temporarily unavailable. Free-tier hosts may need a moment to wake up.', true);
    toast(`Initialization failed: ${e.message}`, 'err');
  }
}

boot();
