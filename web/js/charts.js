/** High-DPI Canvas charts with strict logical size locking (prevents DPR feedback-loop growth). */

function setupCanvas(canvas, fixedW, fixedH) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  // Capture immutable logical height once so repeated redraws never multiply height by DPR!
  if (!canvas.dataset.logicalH) {
    canvas.dataset.logicalH = String(fixedH || canvas.getAttribute('height') || 140);
  }
  const ch = Number(canvas.dataset.logicalH);
  // Always let CSS width: 100% govern layout; measure inner available box without padding
  if (!fixedW) {
    canvas.style.width = '100%';
    canvas.style.height = `${ch}px`;
    canvas.style.display = 'block';
  }
  let avail = fixedW || Math.round(canvas.getBoundingClientRect().width);
  if (!avail && canvas.parentElement) {
    const cs = getComputedStyle(canvas.parentElement);
    const pad = (parseFloat(cs.paddingLeft) || 0) + (parseFloat(cs.paddingRight) || 0);
    avail = Math.round(canvas.parentElement.clientWidth - pad);
  }
  const cw = Math.max(120, avail || Number(canvas.getAttribute('width')) || 280);
  const targetW = Math.round(cw * dpr);
  const targetH = Math.round(ch * dpr);
  if (canvas.width !== targetW) canvas.width = targetW;
  if (canvas.height !== targetH) canvas.height = targetH;
  if (fixedW) {
    canvas.style.width = `${cw}px`;
    canvas.style.height = `${ch}px`;
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w: cw, h: ch };
}

export function drawWaveform(canvas, peaks, color = '#a78bfa') {
  if (!canvas) return;
  const { ctx, w, h } = setupCanvas(canvas, null, 48);
  ctx.clearRect(0, 0, w, h);
  const arr = (peaks && peaks.length) ? peaks : Array(48).fill(0.12);
  const n = arr.length;
  const step = w / n;
  const bw = Math.max(1.5, step * 0.62);
  const mid = h / 2;

  const grad = ctx.createLinearGradient(0, 0, w, 0);
  grad.addColorStop(0, '#8b5cf6');
  grad.addColorStop(0.55, color);
  grad.addColorStop(1, '#38bdf8');
  ctx.fillStyle = grad;

  for (let i = 0; i < n; i++) {
    const amp = Math.max(0.06, Math.min(1, arr[i]));
    const bh = amp * (h - 10);
    ctx.globalAlpha = 0.35 + amp * 0.65;
    ctx.beginPath();
    ctx.roundRect(i * step + (step - bw) / 2, mid - bh / 2, bw, bh, 2);
    ctx.fill();
  }
  ctx.globalAlpha = 1;
}

export function drawBarChart(canvas, labels, values, colorA = '#8b5cf6', colorB = '#38bdf8') {
  if (!canvas) return;
  const { ctx, w, h } = setupCanvas(canvas, null, Number(canvas.getAttribute('height')) || 140);
  ctx.clearRect(0, 0, w, h);
  const padL = 8, padR = 8, padT = 12, padB = 22;
  const pw = w - padL - padR;
  const ph = h - padT - padB;
  const maxVal = Math.max(1, ...values);
  const step = pw / Math.max(1, labels.length);
  const bw = Math.max(6, Math.min(28, step * 0.62));

  const grad = ctx.createLinearGradient(0, padT, 0, padT + ph);
  grad.addColorStop(0, colorB);
  grad.addColorStop(1, colorA);

  ctx.strokeStyle = 'rgba(255,255,255,0.06)';
  ctx.lineWidth = 1;
  for (let g = 0; g <= 2; g++) {
    const y = padT + (ph * g) / 2;
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
  }

  values.forEach((val, i) => {
    const bh = (val / maxVal) * ph;
    const x = padL + i * step + (step - bw) / 2;
    const y = padT + ph - bh;
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.roundRect(x, y, bw, Math.max(2, bh), [3, 3, 0, 0]);
    ctx.fill();

    ctx.fillStyle = '#7e87a1';
    ctx.font = '9.5px "JetBrains Mono", monospace';
    ctx.textAlign = 'center';
    ctx.fillText(labels[i], x + bw / 2, h - 6);
  });
}

export function drawLineChart(canvas, seriesList, yLabel = 'Loss') {
  if (!canvas) return;
  const { ctx, w, h } = setupCanvas(canvas, null, Number(canvas.getAttribute('height')) || 220);
  ctx.clearRect(0, 0, w, h);
  const padL = 48, padR = 16, padT = 22, padB = 26;
  const pw = w - padL - padR;
  const ph = h - padT - padB;

  const allPts = seriesList.flatMap((s) => s.data || []);
  if (!allPts.length) {
    ctx.fillStyle = '#5f6880';
    ctx.font = '12px Inter, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(`Start training to plot ${yLabel.toLowerCase()} curves…`, w / 2, h / 2);
    return;
  }

  let minY = Math.min(...allPts);
  let maxY = Math.max(...allPts);
  if (Math.abs(maxY - minY) < 0.05) { minY -= 0.1; maxY += 0.1; }
  const margin = (maxY - minY) * 0.12;
  minY = Math.max(0, minY - margin);
  maxY += margin;
  const maxLen = Math.max(2, ...seriesList.map((s) => (s.data || []).length));

  ctx.font = '10px "JetBrains Mono", monospace';
  ctx.textAlign = 'right';
  for (let i = 0; i <= 4; i++) {
    const frac = i / 4;
    const y = padT + ph * (1 - frac);
    const val = minY + (maxY - minY) * frac;
    ctx.strokeStyle = 'rgba(255,255,255,0.06)';
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
    ctx.fillStyle = '#687189';
    ctx.fillText(val.toFixed(val < 1 ? 3 : 2), padL - 7, y + 3.5);
  }

  seriesList.forEach((s) => {
    const data = s.data || [];
    if (!data.length) return;
    ctx.strokeStyle = s.color;
    ctx.lineWidth = 2.2;
    ctx.lineJoin = 'round';
    ctx.beginPath();
    data.forEach((val, idx) => {
      const x = padL + (data.length === 1 ? pw / 2 : (idx / (maxLen - 1)) * pw);
      const y = padT + ph - ((val - minY) / (maxY - minY)) * ph;
      if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();

    if (s.fill) {
      const grad = ctx.createLinearGradient(0, padT, 0, padT + ph);
      grad.addColorStop(0, s.fill);
      grad.addColorStop(1, 'transparent');
      ctx.fillStyle = grad;
      const lastX = padL + (data.length === 1 ? pw / 2 : ((data.length - 1) / (maxLen - 1)) * pw);
      ctx.lineTo(lastX, padT + ph);
      ctx.lineTo(padL, padT + ph);
      ctx.closePath();
      ctx.fill();
    }

    const lastIdx = data.length - 1;
    const lx = padL + (data.length === 1 ? pw / 2 : (lastIdx / (maxLen - 1)) * pw);
    const ly = padT + ph - ((data[lastIdx] - minY) / (maxY - minY)) * ph;
    ctx.fillStyle = s.color;
    ctx.beginPath(); ctx.arc(lx, ly, 3.6, 0, Math.PI * 2); ctx.fill();
  });

  let lx = padL;
  ctx.font = '10.5px Inter, sans-serif';
  ctx.textAlign = 'left';
  seriesList.forEach((s) => {
    ctx.fillStyle = s.color;
    ctx.fillRect(lx, 6, 10, 3);
    ctx.fillStyle = '#aeb6ca';
    ctx.fillText(s.label, lx + 14, 11);
    lx += ctx.measureText(s.label).width + 32;
  });

  ctx.fillStyle = '#687189';
  ctx.textAlign = 'center';
  ctx.font = '10px "JetBrains Mono", monospace';
  ctx.fillText(`Epoch 1 → ${maxLen}`, padL + pw / 2, h - 7);
}

export function drawScoreRing(canvas, score) {
  if (!canvas) return;
  const { ctx, w, h } = setupCanvas(canvas, 116, 116);
  ctx.clearRect(0, 0, w, h);
  const cx = w / 2, cy = h / 2, r = 46;
  const val = Math.max(0, Math.min(100, Number(score || 0)));

  ctx.strokeStyle = '#242938';
  ctx.lineWidth = 9;
  ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI * 2); ctx.stroke();

  const grad = ctx.createLinearGradient(0, 0, w, h);
  grad.addColorStop(0, '#8b5cf6');
  grad.addColorStop(1, val >= 75 ? '#34d399' : '#38bdf8');
  ctx.strokeStyle = grad;
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.arc(cx, cy, r, -Math.PI / 2, -Math.PI / 2 + (val / 100) * Math.PI * 2);
  ctx.stroke();

  ctx.fillStyle = '#fff';
  ctx.font = '700 28px "Space Grotesk", sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(val > 0 ? String(val) : '—', cx, cy - 2);
  ctx.fillStyle = '#687189';
  ctx.font = '500 9.5px "JetBrains Mono", monospace';
  ctx.fillText('/ 100', cx, cy + 18);
}

export function drawHeroScope(canvas, phase) {
  if (!canvas) return;
  const { ctx, w, h } = setupCanvas(canvas, null, 150);
  ctx.clearRect(0, 0, w, h);

  ctx.strokeStyle = 'rgba(255,255,255,0.04)';
  for (let i = 1; i < 4; i++) {
    ctx.beginPath(); ctx.moveTo(0, (h * i) / 4); ctx.lineTo(w, (h * i) / 4); ctx.stroke();
  }

  const layers = [
    { color: 'rgba(139,92,246,0.9)', amp: 38, freq: 0.018, speed: 1.0, lw: 2.2 },
    { color: 'rgba(56,189,248,0.65)', amp: 26, freq: 0.028, speed: 1.4, lw: 1.6 },
    { color: 'rgba(232,121,249,0.4)', amp: 18, freq: 0.042, speed: 0.7, lw: 1.2 },
  ];
  layers.forEach((l) => {
    ctx.strokeStyle = l.color;
    ctx.lineWidth = l.lw;
    ctx.beginPath();
    for (let x = 0; x <= w; x += 3) {
      const env = Math.sin((x / w) * Math.PI);
      const y = h / 2 + Math.sin(x * l.freq + phase * l.speed) * l.amp * env * (0.7 + 0.3 * Math.sin(phase * 0.6 + x * 0.008));
      if (x === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();
  });
}
