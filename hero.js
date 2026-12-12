// Home page header: one field of particles that keeps changing shape, one shape per line of work.
//   0. a flow field (learning dynamic systems from data)
//   1. spike trains under a shared intensity (point processes)
//   2. a brain in side view, electrodes at 10-20 positions, their EEG traces (neural signals)
//   3. an axial MRI slice as voxels, with fMRI activations (brain imaging)
//   4. many inputs projected onto a few directions (the Stein encoder, gold), then a network
//   5. a smooth surface that creases and then crumples (semiparametric theory)
//   then the sheet is released back into the flow, and the loop starts again.
// Canvas 2D, no libraries. It pauses when the header is off screen, has a pause button,
// draws one still frame when the reader prefers reduced motion, and lowers its
// resolution when frames come too slowly.
// The research overview page uses the same script with only the sheet (<header class="hero sheet">):
// a smooth surface creases, crumples and relaxes again, on a loop.
(() => {
  'use strict';

  const hero = document.querySelector('.hero.pf, .hero.sheet');
  const only = !!hero && hero.classList.contains('sheet');   // the overview page: the sheet alone

  // The small name in the navigation bar appears only once the big name has scrolled away.
  const nav = document.querySelector('nav.top');
  const h1 = document.querySelector('.hero.pf h1');
  if (nav && h1 && 'IntersectionObserver' in window) {
    new IntersectionObserver(([e]) => nav.classList.toggle('name-off', e.isIntersecting),
      { rootMargin: '-56px 0px 0px 0px' }).observe(h1);
  }

  const cv = hero && hero.querySelector('canvas');
  const ctx = cv && cv.getContext && cv.getContext('2d');
  if (!ctx) return;
  const ui = hero.querySelector('.pf-ui');
  const items = ui ? [...ui.querySelectorAll('[data-stage]')] : [];
  const nameEl = ui && ui.querySelector('.pf-name');
  const pauseBtn = ui && ui.querySelector('.pf-pause');
  const reduce = matchMedia('(prefers-reduced-motion: reduce)');
  if (ui) ui.hidden = false;

  // ------------------------------------------------------------------ timeline
  const FLOW = 0, PP = 1, EEG = 2, FMRI = 3, NN = 4, SHEET = 5;
  const NAMES = items.map(b => b.getAttribute('aria-label'));
  const HOLD = [7, 6.5, 7.5, 6.5, 6.5, 9.5];   // seconds on each shape
  const S = HOLD.length;
  const MORPH = 2.6;                           // seconds for each change of shape
  const CYCLE = HOLD.reduce((a, b) => a + b, 0) + S * MORPH;
  const SPREAD = 0.4;                          // particles start their move over the first 40% of a morph
  // drawing style of each shape: trail length (in 1/30 s), dot size, trail and dot opacity
  const TRAIL = [15, 2, 8, 0, 9, 3], DOT = [1.15, 1.3, 1.2, 2.4, 1.25, 1.75];
  const TRAILA = [0.5, 0.3, 0.42, 0.2, 0.42, 0.4], DOTA = [0.75, 0.95, 0.8, 0.8, 0.85, 0.95];
  const start = s => { let t = 0; for (let i = 0; i < s; i++) t += HOLD[i] + MORPH; return t; };
  // the sheet alone: smooth, creases, holds, crumples, holds, relaxes back to smooth
  const OCYC = 16;
  function sheetLoop(t) {
    if (t < 1.5) return [0, 0];
    if (t < 3.5) return [ease((t - 1.5) / 2), 0];
    if (t < 6) return [1, 0];
    if (t < 9.2) return [1, ease((t - 6) / 3.2)];
    if (t < 12) return [1, 1];
    if (t < 15) { const r = 1 - ease((t - 12) / 3); return [r, r]; }
    return [0, 0];
  }
  // [from, to, k, h]: k = progress of the morph (0 while holding), h = progress of the hold
  function phase(t) {
    if (only) return [5, 5, 0, (((t % OCYC) + OCYC) % OCYC) / OCYC];
    t = ((t % CYCLE) + CYCLE) % CYCLE;
    for (let s = 0; s < S; s++) {
      if (t < HOLD[s]) return [s, s, 0, t / HOLD[s]];
      t -= HOLD[s];
      if (t < MORPH) return [s, (s + 1) % S, t / MORPH, 1];
      t -= MORPH;
    }
    return [0, 0, 0, 0];
  }
  const clamp = (x, a = 0, b = 1) => x < a ? a : x > b ? b : x;
  const ease = x => x * x * x * (x * (6 * x - 15) + 10);
  const smooth = (a, b, x) => { const t = clamp((x - a) / (b - a)); return t * t * (3 - 2 * t); };
  const frac = x => x - Math.floor(x);
  const TAU = 6.283185307179586;

  // ------------------------------------------------------------------ state
  let W = 0, H = 0, dpr = 1, N = 0, small = false, C = 8, gch = 4;
  let G = {};                                  // geometry of the figure area
  let gold, delay;
  let fx, fy, life, age;                       // flow
  let pU, pY, pDy;                             // point processes
  let eMode, eChan, eF, eX, eY, eB, eP;        // brain and traces
  let mX, mY, mB, mBlob;                       // fMRI
  let nAx, nAy, nBx, nBy, nS, nW, nRing;       // network
  let su, sv, st, b0, b1, b2;                  // sheet
  let px, py, pb, ox, oy, sxs, sys;            // shown position and brightness; snapshot for jumps
  let ax, ay, ab, bx, by, bb;                  // scratch: the two shapes being mixed
  const LMAX = 16;
  let L = LMAX, hist, hHead = 0, hClock = 0;
  let tl = 0, clock = 0, last = 0, raf = 0, running = false, paused = false, onScreen = true;
  let jump = null, prevKey = '', quality = 0, shownStage = -1;
  let sheetOn = false, calm = 0, curSf = 1, curSc = 1;
  const mix = new Float32Array(S);
  let rng;
  const lcg = s => () => (s = s * 16807 % 2147483647) / 2147483647;
  const gauss = () => Math.sqrt(-2 * Math.log(rng() + 1e-9)) * Math.cos(TAU * rng());

  // ------------------------------------------------------------------ 0. flow field
  // velocity = curl of a stream function: a slow drift, a few travelling waves, a few vortices.
  let U, modes, vort;
  function makeField() {
    U = 0.05;
    modes = [];
    for (let k = 0; k < 5; k++) {
      const kap = 2.4 + rng() * 3.6, th = rng() * TAU;
      modes.push({ p: kap * Math.cos(th), q: kap * Math.sin(th), a: 0.034 / kap, w: 0.06 + rng() * 0.2, f: rng() * TAU });
    }
    vort = [];
    for (let j = 0; j < 4; j++) {
      const s = 0.09 + rng() * 0.11;
      vort.push({ x: (G.l + (0.15 + 0.7 * rng()) * G.w) / H, y: (G.t + (0.2 + 0.6 * rng()) * G.h) / H,
        s2: s * s, g: (rng() < 0.5 ? -1 : 1) * 0.21 * s, ph: rng() * TAU });
    }
  }
  const vel = [0, 0];
  function field(X, Y, t) {
    let u = U, v = 0;
    for (const m of modes) {
      const c = Math.cos(m.p * X + m.q * Y + m.w * t + m.f) * m.a;
      u += c * m.q; v -= c * m.p;
    }
    for (const o of vort) {
      const cx = o.x + 0.05 * Math.sin(0.11 * t + o.ph), cy = o.y + 0.04 * Math.cos(0.09 * t + o.ph);
      const dx = X - cx, dy = Y - cy, e = o.g * Math.exp(-(dx * dx + dy * dy) / (2 * o.s2)) / o.s2;
      u -= e * dy; v += e * dx;
    }
    vel[0] = u; vel[1] = v;
    return vel;
  }
  function spawn(i, anywhere) {
    const r = rng();
    fx[i] = anywhere || r < 0.2 ? rng() * W : G.l - 0.25 * G.w + rng() * (W - G.l + 0.25 * G.w);
    fy[i] = rng() * H;
    life[i] = 3 + rng() * 5; age[i] = 0;
  }
  function advect(dt, respawn) {
    const t = clock;
    for (let i = 0; i < N; i++) {
      const X = fx[i] / H, Y = fy[i] / H;
      let [u, v] = field(X, Y, t);
      [u, v] = field(X + 0.5 * dt * u, Y + 0.5 * dt * v, t);
      fx[i] += dt * u * H; fy[i] += dt * v * H;
      age[i] += dt;
      if (respawn && (age[i] > life[i] || fx[i] < -20 || fx[i] > W + 20 || fy[i] < -20 || fy[i] > H + 20)) spawn(i, false);
    }
  }
  function flowAt(i, out) {
    const env = Math.min(smooth(0, 0.7, age[i]), smooth(life[i], life[i] - 0.9, age[i]));
    const [u, v] = field(fx[i] / H, fy[i] / H, clock);
    out[0] = fx[i]; out[1] = fy[i];
    out[2] = env * (0.35 + 0.65 * clamp(Math.hypot(u, v) / 0.12)) * (gold[i] ? 0.75 : 1);
  }

  // ------------------------------------------------------------------ 1. point processes
  // Rows of spikes (each spike a short tick of three particles) whose rates follow one shared,
  // lagged intensity, drawn in gold above them. Everything scrolls left as time passes.
  let PPx0, PPspan, PProws, PPcurve;
  function makePP(blue, golds) {
    const R = small ? 7 : 12, M = 1024;
    const g = new Float32Array(M);
    const comps = [[2, 1], [3, 0.7], [5, 0.45], [8, 0.25]].map(([f, a]) => ({ f, a: a * (0.8 + 0.4 * rng()), p: rng() * TAU }));
    let lo = 1e9, hi = -1e9;
    for (let m = 0; m < M; m++) {
      let s = 0; for (const c of comps) s += c.a * Math.sin(TAU * c.f * m / M + c.p);
      g[m] = s; lo = Math.min(lo, s); hi = Math.max(hi, s);
    }
    for (let m = 0; m < M; m++) g[m] = 2 * (g[m] - lo) / (hi - lo) - 1;
    PPcurve = g;
    // sample spike times for each row by inverting its cumulative intensity
    const rows = [];
    for (let r = 0; r < R; r++) {
      const lag = Math.floor(rng() * 40), kap = 0.8 + 2.4 * rng(), own = [1 + Math.floor(rng() * 6), rng() * TAU];
      const cdf = new Float32Array(M + 1);
      for (let m = 0; m < M; m++) {
        const lam = Math.exp(kap * g[(m - lag + M) % M] + 0.7 * Math.sin(TAU * own[0] * m / M + own[1]));
        cdf[m + 1] = cdf[m] + lam;
      }
      rows.push(cdf);
    }
    PProws = R;
    const nSpk = Math.max(1, Math.floor(blue.length / 3));
    blue.forEach((i, k) => {
      const spk = Math.min(nSpk - 1, Math.floor(k / 3)), r = spk % R, cdf = rows[r];
      if (k % 3 === 0 || k >= nSpk * 3) {
        const target = rng() * cdf[M];
        let a = 0, b = M;
        while (b - a > 1) { const c = (a + b) >> 1; if (cdf[c] < target) a = c; else b = c; }
        pU[i] = (a + rng()) / M;
      } else pU[i] = pU[blue[k - (k % 3)]];
      pY[i] = r; pDy[i] = (k % 3) - 1;
    });
    golds.forEach((i, j) => { pU[i] = (j + 0.5) / golds.length; pY[i] = -1; pDy[i] = 0; });
  }
  function ppAt(i, out) {
    const u = frac(pU[i] - 0.045 * clock);
    out[0] = PPx0 + u * PPspan;
    const fade = smooth(0, 0.06, u) * smooth(1, 0.95, u);
    if (pY[i] < 0) {
      const m = Math.floor(pU[i] * 1024) % 1024;
      out[1] = G.t + G.h * (0.05 + 0.17 * (1 - (PPcurve[m] + 1) / 2));
      out[2] = fade;
    } else {
      const top = G.t + G.h * 0.32, gap = (G.h * 0.66) / PProws;
      out[1] = top + (pY[i] + 0.5) * gap + pDy[i] * (small ? 2.1 : 2.5);
      out[2] = 0.85 * fade;
    }
  }

  // ------------------------------------------------------------------ 2. brain and EEG traces
  // A left lateral view of a real brain (docs/hero-data.js, from FreeSurfer's fsaverage surface
  // and the MNI template): its outline, sulci, cerebellum and brainstem as points. Electrodes sit
  // at their 10-20 positions; the traces, one per electrode, are stacked to the right in the
  // order of a longitudinal montage. The gold electrode (O1) and its trace carry the alpha rhythm.
  const HD = window.HERO_DATA || {};
  const B64 = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
  const b64 = c => B64.indexOf(c);
  const BR = (() => {   // polylines of the drawing, in units of its width
    const d = HD.brain, lines = [];
    let x0 = 9, x1 = -9, y0 = 9, y1 = -9;
    for (const s of (d ? d.lines : [])) {
      const n = (s.length - 1) / 4, P = new Float32Array(2 * n);
      for (let k = 0; k < n; k++) {
        const q = s.substr(1 + 4 * k, 4);
        P[2 * k] = (b64(q[0]) * 64 + b64(q[1])) / 4095; P[2 * k + 1] = (b64(q[2]) * 64 + b64(q[3])) / 4095;
        x0 = Math.min(x0, P[2 * k]); x1 = Math.max(x1, P[2 * k]); y0 = Math.min(y0, P[2 * k + 1]); y1 = Math.max(y1, P[2 * k + 1]);
      }
      let len = 0;
      for (let k = 1; k < n; k++) len += Math.hypot(P[2 * k] - P[2 * k - 2], P[2 * k + 1] - P[2 * k - 1]);
      lines.push({ k: +s[0], P, n, len });
    }
    return { lines, x0, x1, y0, y1, elec: d ? d.elec : {} };
  })();
  const LW = [1.3, 1, 0.55], LB = [1, 0.7, 0.45], LA = [0.26, 0.15, 0.1];   // per class: share, brightness, line alpha
  let brainPaths = [];
  // how strongly each electrode shows the alpha rhythm (posterior most) and slow activity (frontal most)
  const ELEC = { Fp1: [0.1, 1], F3: [0.2, 0.8], C3: [0.4, 0.5], P3: [0.8, 0.35], O1: [1, 0.3], F7: [0.15, 0.9], T7: [0.4, 0.5], P7: [0.75, 0.35] };
  const MONTAGE = [['Fp1', 'F3', 'C3', 'P3', 'O1', 'F7', 'T7', 'P7'], ['F3', 'C3', 'P3', 'O1', 'F7', 'T7']];
  let EL = [], waves, EX0, EX1, ER;
  function makeWaves() {
    waves = [];
    const names = MONTAGE[small ? 1 : 0];
    for (let c = 0; c < C; c++) {
      const [al, sl] = ELEC[names[c]] || [0.3, 0.5];
      const comp = [[1.2, 2.4, 0.42 * (0.6 + 0.5 * sl)], [3, 5, 0.26 * (0.6 + 0.5 * sl)], [6, 9, 0.16], [10, 14, 0.1 * sl], [30, 42, 0.045]]
        .map(([f0, f1, a]) => ({ f: (f0 + rng() * (f1 - f0)) * TAU, a: a * (0.75 + 0.5 * rng()), p: rng() * TAU, w: (0.1 + rng() * 0.3) * (rng() < 0.5 ? -1 : 1) }));
      waves.push({ b: 0.6 + 0.4 * rng(), comp, al: 0.42 * al, af: (17 + rng() * 4) * TAU, ap: rng() * TAU, ef: (1.4 + rng() * 1.2) * TAU, ep: rng() * TAU });
    }
  }
  function wave(c, s) {
    const wv = waves[c];
    let y = 0;
    for (const k of wv.comp) y += k.a * Math.sin(k.f * s + k.p + k.w * clock);
    if (wv.al) {   // alpha: a 10 Hz-like rhythm that waxes and wanes
      const e = Math.max(0, Math.sin(wv.ef * s + wv.ep - 0.5 * clock));
      y += wv.al * e * e * Math.sin(wv.af * s + wv.ap - 2 * clock);
    }
    return y;
  }
  function makeBrain(blue, golds) {
    const asp = (BR.y1 - BR.y0) / Math.max(1e-6, BR.x1 - BR.x0);
    const bw = small ? Math.min(0.4 * G.w, 0.86 * G.h / asp) : Math.min(0.5 * G.w, 0.66 * G.h / asp);
    const sc = bw / Math.max(1e-6, BR.x1 - BR.x0);
    const left = small ? G.l + 2 : G.l + 0.05 * G.w, top = G.cy - 0.5 * bw * asp + (small ? 0 : 0.02 * G.h);
    const toPx = (x, y) => [left + (x - BR.x0) * sc, top + (y - BR.y0) * sc];
    // the drawing itself, stroked faintly under the particles
    brainPaths = [new Path2D(), new Path2D(), new Path2D()];
    for (const L of BR.lines) {
      const p = brainPaths[L.k];
      for (let k = 0; k < L.n; k++) { const q = toPx(L.P[2 * k], L.P[2 * k + 1]); if (k) p.lineTo(q[0], q[1]); else p.moveTo(q[0], q[1]); }
    }
    ER = small ? 3 : 4.5;
    EX0 = left + bw + (small ? 14 : 0.05 * G.w); EX1 = W + 10;
    const names = MONTAGE[small ? 1 : 0];
    EL = names.map((nm, c) => {
      const e = BR.elec[nm] || [0.5, 0.4], p = toPx(e[0], e[1]);
      return { x: p[0], y: p[1], lane: G.t + (c + 0.5) * G.h / C };
    });
    // about half of the blue particles draw the brain, a few ring the electrodes, the rest carry the traces
    const KE = small ? 6 : 9;
    const nE = KE * (C - 1), nB = BR.lines.length ? Math.round(blue.length * 0.5) : 0;
    let used = 0;
    const tot = BR.lines.reduce((a, L) => a + L.len * LW[L.k], 0);
    let li = 0, acc = 0, seg = 1, segAcc = 0;
    blue.forEach((i, k) => {
      if (k < nB) {   // evenly along the lines, weighted by class
        const d = (k + 0.2 + 0.6 * rng()) / nB * tot;
        while (li < BR.lines.length - 1 && acc + BR.lines[li].len * LW[BR.lines[li].k] < d) { acc += BR.lines[li].len * LW[BR.lines[li].k]; li++; seg = 1; segAcc = 0; }
        const L = BR.lines[li], want = (d - acc) / LW[L.k], P = L.P;
        let sl = 0;
        while (seg < L.n - 1 && segAcc + (sl = Math.hypot(P[2 * seg] - P[2 * seg - 2], P[2 * seg + 1] - P[2 * seg - 1])) < want) { segAcc += sl; seg++; }
        sl = Math.hypot(P[2 * seg] - P[2 * seg - 2], P[2 * seg + 1] - P[2 * seg - 1]);
        const t = clamp((want - segAcc) / Math.max(1e-9, sl));
        const p = toPx(P[2 * seg - 2] + (P[2 * seg] - P[2 * seg - 2]) * t, P[2 * seg - 1] + (P[2 * seg + 1] - P[2 * seg - 1]) * t);
        eMode[i] = 1; eX[i] = p[0]; eY[i] = p[1]; eB[i] = LB[L.k]; eP[i] = rng() * TAU;
      } else if (k < nB + nE) {
        let c = Math.floor((k - nB) / KE); if (c >= gch) c++;
        eMode[i] = 2; eChan[i] = c; eF[i] = ((k - nB) % KE) / KE;
      } else {
        let c = used++ % (C - 1); if (c >= gch) c++;
        eMode[i] = 0; eChan[i] = c; eF[i] = rng();
      }
    });
    golds.forEach((i, j) => {
      if (j < KE) { eMode[i] = 2; eChan[i] = gch; eF[i] = j / KE; return; }
      eMode[i] = 0; eChan[i] = gch; eF[i] = (j - KE + rng()) / (golds.length - KE);
    });
  }
  function eegAt(i, out) {
    const m = eMode[i];
    if (m === 1) {
      out[0] = eX[i]; out[1] = eY[i];
      out[2] = eB[i] * (0.82 + 0.18 * Math.sin(1.3 * clock + eP[i]));
      return;
    }
    const c = eChan[i], E = EL[c];
    if (m === 2) {   // electrode: a small ring that brightens with its signal
      const a = TAU * eF[i] + 0.4 * clock;
      out[0] = E.x + ER * Math.cos(a); out[1] = E.y + ER * Math.sin(a);
      out[2] = 0.6 + 0.4 * Math.min(1, Math.abs(wave(c, 0)));
      return;
    }
    const f = frac(eF[i] + clock * 0.045);
    const x = EX0 + f * (EX1 - EX0);
    out[0] = x;
    out[1] = E.lane + wave(c, (x - EX0) / 1000) * G.amp;
    out[2] = (c === gch ? 1 : waves[c].b) * smooth(0, 0.05, f) * smooth(1, 0.95, f);
  }

  // ------------------------------------------------------------------ 3. fMRI slice
  // The axial slice z = +12 mm of the MNI template (front at the top, left on the left) as a
  // lattice of voxels whose brightness is the T1 intensity, so grey matter, white matter and
  // the ventricles read as on a scan. Gold voxels are an illustrative activation map (visual
  // cortex, then the left superior temporal and inferior frontal gyri) that rises and falls.
  const FM = (() => {
    const d = HD.fmri;
    if (!d) return null;
    const n = d.gw * d.gh, img = new Float32Array(n), act = new Float32Array(n), grp = new Int8Array(n);
    for (let k = 0; k < n; k++) img[k] = b64(d.img[k]) / 63;
    for (let k = 0; k < d.act.length; k += 5) {
      const q = d.act;
      const idx = b64(q[k]) * 4096 + b64(q[k + 1]) * 64 + b64(q[k + 2]);
      act[idx] = b64(q[k + 3]) / 63; grp[idx] = +q[k + 4];
    }
    let area = 0;
    for (let k = 0; k < n; k++) if (img[k] > 0.08) area++;
    return { w: d.gw, h: d.gh, img, act, grp, area };
  })();
  let fmriImg = null, fmriRect = null;
  function bil(A, x, y) {   // bilinear sample of a grid, in cells
    const w = FM.w, h = FM.h;
    if (x < 0 || y < 0 || x > w - 1 || y > h - 1) return 0;
    const i = Math.min(w - 2, Math.floor(x)), j = Math.min(h - 2, Math.floor(y)), u = x - i, v = y - j;
    return (A[j * w + i] * (1 - u) + A[j * w + i + 1] * u) * (1 - v) + (A[(j + 1) * w + i] * (1 - u) + A[(j + 1) * w + i + 1] * u) * v;
  }
  function makeFMRI(blue, golds) {
    if (!FM) { blue.concat(golds).forEach(i => { mX[i] = G.cx; mY[i] = G.cy; mB[i] = 0; mBlob[i] = -1; }); return; }
    const hp = (small ? 0.96 : 0.86) * G.h, cell = hp / FM.h;     // pixels per grid cell
    const cx = small ? G.l + 0.5 * G.w : G.l + 0.5 * G.w, x0 = cx - 0.5 * FM.w * cell, y0 = G.cy - 0.5 * hp;
    // lattice step (in cells) so that the brain holds about as many voxels as there are blue particles
    let st = Math.sqrt(FM.area / blue.length), pts = [];
    for (let it = 0; it < 14; it++) {
      pts = [];
      for (let y = 0; y <= FM.h - 1; y += st) for (let x = 0; x <= FM.w - 1; x += st) {
        const v = bil(FM.img, x, y);
        if (v > 0.08) pts.push([x, y, v, bil(FM.act, x, y), FM.grp[Math.round(y) * FM.w + Math.round(x)]]);
      }
      if (pts.length > blue.length) st *= 1.01; else if (pts.length < blue.length * 0.97) st *= 0.995; else break;
    }
    DOT[FMRI] = clamp(st * cell * 0.52, 1.6, 5);
    // the slice itself as a faint, smooth image under the voxels
    fmriImg = document.createElement('canvas');
    fmriImg.width = FM.w; fmriImg.height = FM.h;
    const g2 = fmriImg.getContext('2d'), id = g2.createImageData(FM.w, FM.h);
    for (let k = 0; k < FM.w * FM.h; k++) {
      const t = clamp((FM.img[k] - 0.2) / 0.74);
      id.data[4 * k] = 201; id.data[4 * k + 1] = 218; id.data[4 * k + 2] = 238; id.data[4 * k + 3] = Math.round(255 * Math.pow(t, 1.8));
    }
    g2.putImageData(id, 0, 0);
    fmriRect = [x0 - 0.5 * cell, y0 - 0.5 * cell, FM.w * cell, FM.h * cell];
    const active = pts.filter(p => p[3] > 0.18);
    blue.forEach((i, k) => {
      const p = pts[k % pts.length];
      mX[i] = x0 + p[0] * cell; mY[i] = y0 + p[1] * cell; mBlob[i] = -1;
      const t = clamp((p[2] - 0.2) / 0.74);
      mB[i] = k < pts.length ? Math.pow(t, 2) * (1 - 0.85 * clamp(p[3] * 1.6)) : 0;
    });
    golds.forEach((i, j) => {
      const p = active.length ? active[j % active.length] : pts[0];
      mX[i] = x0 + p[0] * cell; mY[i] = y0 + p[1] * cell;
      mBlob[i] = p[4]; mB[i] = j < active.length ? Math.pow(p[3], 0.6) : 0;
    });
  }
  // a block design seen through a slow haemodynamic response: visual cortex first, then language areas
  function bold(g) {
    const s = frac((clock - 0.9 * g) / 7);
    return s < 0.5 ? ease(clamp(s / 0.28)) : 1 - ease(clamp((s - 0.5) / 0.32));
  }
  function fmriAt(i, out) {
    out[0] = mX[i]; out[1] = mY[i];
    if (mBlob[i] < 0) out[2] = mB[i] * (0.9 + 0.1 * Math.sin(0.7 * clock + mX[i] * 0.03 + mY[i] * 0.021));
    else out[2] = mB[i] * (0.3 + 0.7 * bold(2 - mBlob[i]));
  }

  // ------------------------------------------------------------------ 4. neural network
  // Many inputs are projected onto a few directions (the Stein encoder, in gold: its nodes and
  // the edges into them), then a small network runs on the projections. Nodes are small rings;
  // particles run along the edges from layer to layer.
  function makeNN(blue, golds) {
    const sizes = small ? [7, 2, 5, 4, 2] : [10, 3, 7, 6, 2], Lyr = sizes.length, maxn = Math.max(...sizes.slice(1));
    const r = small ? 5 : 7, rIn = small ? 2.6 : 3.4;
    const gapY = Math.min(G.h * 0.8 / (maxn - 1), small ? 36 : 72);
    const gapIn = Math.min(G.h * 0.88 / (sizes[0] - 1), small ? 22 : 50);
    const nodes = sizes.map((n, l) => Array.from({ length: n }, (_, j) => [
      G.l + G.w * (0.1 + 0.84 * l / (Lyr - 1)), G.cy + (j - (n - 1) / 2) * (l ? gapY : gapIn), l, j, l ? r : rIn]));
    const first = [], rest = [];
    for (let l = 0; l < Lyr - 1; l++) for (const A of nodes[l]) for (const B of nodes[l + 1]) {
      const dx = B[0] - A[0], dy = B[1] - A[1], len = Math.hypot(dx, dy), ux = dx / len, uy = dy / len;
      (l === 0 ? first : rest).push({ ax: A[0] + ux * A[4], ay: A[1] + uy * A[4], bx: B[0] - ux * B[4], by: B[1] - uy * B[4], w: 0.3 + 0.7 * rng() ** 1.5 });
    }
    const ring = (i, nd, k, K) => { nRing[i] = 1; nAx[i] = nd[0]; nAy[i] = nd[1]; nS[i] = k / K; nW[i] = nd[4]; nBx[i] = nd[2]; nBy[i] = nd[3]; };
    // blue: rings for the inputs and the later layers, then the later edges
    const plain = nodes[0].concat(...nodes.slice(2)), K = small ? 10 : 14, KIn = small ? 5 : 7;
    let k = 0;
    const slots = [];
    plain.forEach(nd => { const n = nd[2] ? K : KIn; for (let q = 0; q < n; q++) slots.push([nd, q, n]); });
    blue.forEach(i => {
      if (k < slots.length) { const [nd, q, n] = slots[k]; ring(i, nd, q, n); }
      else {
        const e = rest[(k - slots.length) % rest.length];
        nRing[i] = 0; nAx[i] = e.ax; nAy[i] = e.ay; nBx[i] = e.bx; nBy[i] = e.by; nW[i] = e.w; nS[i] = rng();
      }
      k++;
    });
    // gold: rings for the encoder's nodes, then the edges into them
    const enc = nodes[1];
    golds.forEach((i, j) => {
      if (j < enc.length * K) { ring(i, enc[Math.floor(j / K)], j % K, K); return; }
      const e = first[(j - enc.length * K) % first.length];
      nRing[i] = 0; nAx[i] = e.ax; nAy[i] = e.ay; nBx[i] = e.bx; nBy[i] = e.by; nW[i] = 0.6 + 0.4 * e.w; nS[i] = rng();
    });
  }
  function nnAt(i, out) {
    if (nRing[i]) {
      const a = TAU * nS[i] + 0.25 * clock;
      out[0] = nAx[i] + nW[i] * Math.cos(a); out[1] = nAy[i] + nW[i] * Math.sin(a);
      out[2] = 0.55 + 0.45 * Math.max(0, Math.sin(2.2 * clock - 1.3 * nBx[i] - 0.4 * nBy[i]));
      return;
    }
    const f = frac(nS[i] + 0.16 * clock);
    out[0] = nAx[i] + (nBx[i] - nAx[i]) * f; out[1] = nAy[i] + (nBy[i] - nAy[i]) * f;
    out[2] = nW[i] * Math.pow(Math.sin(Math.PI * f), 0.6);
  }

  // ------------------------------------------------------------------ 5. the sheet
  // A sheet over [-2, 2] x [-1.6, 1.6], triangulated with jitter. During its hold it goes from a
  // smooth bend, to a single crease along the middle (gold), to a crumpled sheet.
  const SX = 2.0, SY = 1.6, NX = 8, NY = 6, CYL = 0.3, FOLD = 0.62;
  let MV, MT, ME, Zs, Zf, Zn, Mz, Mx3, My3, Mz3, Msx, Msy, Mdp, Tsh, Nx, Ny, Nz, cyw = 1, syw = 0;
  function makeSheet() {
    const dx = 2 * SX / NX, dy = 2 * SY / NY;
    MV = [];
    for (let k = 0; k <= NY; k++) for (let i = 0; i <= NX; i++) {
      const jx = (i === 0 || i === NX || i === NX / 2) ? 0 : (rng() - 0.5) * 0.52 * dx;
      const jy = (k === 0 || k === NY) ? 0 : (rng() - 0.5) * 0.48 * dy;
      MV.push([-SX + i * dx + jx, -SY + k * dy + jy]);
    }
    MT = [];
    const id = (i, k) => k * (NX + 1) + i;
    for (let k = 0; k < NY; k++) for (let i = 0; i < NX; i++) {
      const a = id(i, k), b = id(i + 1, k), c = id(i + 1, k + 1), d = id(i, k + 1);
      if (rng() < 0.5) MT.push([a, b, c], [a, c, d]); else MT.push([a, b, d], [b, c, d]);
    }
    const n = MV.length, F = () => new Float32Array(n), T = () => new Float32Array(MT.length);
    Zs = F(); Zf = F(); Zn = F(); Mz = F(); Mx3 = F(); My3 = F(); Mz3 = F(); Msx = F(); Msy = F(); Mdp = F();
    Tsh = T(); Nx = T(); Ny = T(); Nz = T();
    for (let v = 0; v < n; v++) {
      const x = MV[v][0];
      Zs[v] = CYL * x * x; Zf[v] = FOLD * Math.abs(x);
      const edge = x === -SX || x === SX || MV[v][1] === -SY || MV[v][1] === SY;
      Zn[v] = (edge ? 0.6 : 1) * 0.42 * (rng() + rng() + rng() - 1.5);
    }
    // interior edges, for drawing the creases (the main fold is drawn by the gold particles)
    const em = new Map();
    MT.forEach((tri, t) => [[0, 1], [1, 2], [2, 0]].forEach(([p, q]) => {
      const a = Math.min(tri[p], tri[q]), b = Math.max(tri[p], tri[q]), key = a * 4096 + b;
      if (em.has(key)) em.get(key).push(t); else em.set(key, [a, b, t]);
    }));
    ME = [...em.values()].filter(e => e.length === 4 && !(MV[e[0]][0] === 0 && MV[e[1]][0] === 0));
  }
  function locate(u, v, j) {
    for (let t = 0; t < MT.length; t++) {
      const [a, b, c] = MT[t], A = MV[a], B = MV[b], Cc = MV[c];
      const d = (B[1] - Cc[1]) * (A[0] - Cc[0]) + (Cc[0] - B[0]) * (A[1] - Cc[1]);
      const l0 = ((B[1] - Cc[1]) * (u - Cc[0]) + (Cc[0] - B[0]) * (v - Cc[1])) / d;
      const l1 = ((Cc[1] - A[1]) * (u - Cc[0]) + (A[0] - Cc[0]) * (v - Cc[1])) / d;
      const l2 = 1 - l0 - l1;
      if (l0 > -1e-6 && l1 > -1e-6 && l2 > -1e-6) { st[j] = t; b0[j] = l0; b1[j] = l1; b2[j] = l2; return; }
    }
    st[j] = 0; b0[j] = 1; b1[j] = 0; b2[j] = 0;
  }
  const LX = -0.5, LY = -0.35, LZ = 0.79;   // light from the upper left, a little in front
  function sheetFrame(sf, sc) {
    curSf = sf; curSc = sc;
    const n = MV.length;
    let mean = 0;
    for (let v = 0; v < n; v++) { Mz[v] = (1 - sf) * Zs[v] + sf * Zf[v] + sc * Zn[v]; mean += Mz[v]; }
    mean /= n;
    const yaw = only ? -0.62 + 0.2 * Math.sin(TAU * clock / 70) : -0.62 + 0.05 * clock;
    cyw = Math.cos(yaw); syw = Math.sin(yaw);
    const el = 0.98, ce = Math.cos(el), se = Math.sin(el), D = 7.5;
    for (let v = 0; v < n; v++) {
      const x = MV[v][0], y = MV[v][1], z = Mz[v] - mean;
      const xr = x * cyw - y * syw, yr = x * syw + y * cyw;
      Mx3[v] = xr; My3[v] = yr; Mz3[v] = z;
      const up = z * ce + yr * se, depth = z * se - yr * ce, p = D / (D - depth);
      Msx[v] = G.cx + G.S * xr * p; Msy[v] = G.cy - G.S * up * p; Mdp[v] = depth;
    }
    for (let t = 0; t < MT.length; t++) {
      const [a, b, c] = MT[t];
      const ux = Mx3[b] - Mx3[a], uy = My3[b] - My3[a], uz = Mz3[b] - Mz3[a];
      const wx = Mx3[c] - Mx3[a], wy = My3[c] - My3[a], wz = Mz3[c] - Mz3[a];
      let nx = uy * wz - uz * wy, ny = uz * wx - ux * wz, nz = ux * wy - uy * wx;
      if (nz < 0) { nx = -nx; ny = -ny; nz = -nz; }
      const nl = Math.hypot(nx, ny, nz) || 1;
      Nx[t] = nx / nl; Ny[t] = ny / nl; Nz[t] = nz / nl;
      Tsh[t] = 0.1 + 0.9 * Math.pow(clamp(Nx[t] * LX + Ny[t] * LY + Nz[t] * LZ), 2.6);
    }
  }
  function sheetAt(i, out) {
    const t = st[i], [a, b, c] = MT[t];
    out[0] = b0[i] * Msx[a] + b1[i] * Msx[b] + b2[i] * Msx[c];
    out[1] = b0[i] * Msy[a] + b1[i] * Msy[b] + b2[i] * Msy[c];
    if (gold[i]) { out[2] = 0.3 + 0.7 * curSf; return; }
    // smooth shading on the smooth surface, facet shading once it is creased
    const nx0 = -2 * CYL * su[i] * (1 - curSf), nl = Math.hypot(nx0, 1);
    const sm = 0.1 + 0.9 * Math.pow(clamp((nx0 * cyw * LX + nx0 * syw * LY + LZ) / nl), 2.6);
    const flat = Math.max(curSf, curSc);
    const dep = b0[i] * Mdp[a] + b1[i] * Mdp[b] + b2[i] * Mdp[c];
    out[2] = (sm + (Tsh[t] - sm) * flat) * (0.72 + 0.28 * clamp(0.5 + dep / 3));
  }

  // ------------------------------------------------------------------ set up
  function geometry() {
    const tx = Math.max(0.05 * W, 16, (W - 1180) / 2);
    if (only) {   // right of the text column (760 px wide), above the pause button
      if (small) { G.l = 14; G.r = W - 14; G.t = 12; G.b = H - 30; }
      else { G.l = Math.min(tx + 790, W - 330); G.r = W - Math.max(30, tx * 0.55); G.t = H * 0.06; G.b = H - 54; }
    } else if (small) { G.l = 14; G.r = W - 14; G.t = 18; G.b = H - 44; }
    else { G.l = Math.max(tx + 600, W * 0.45); G.r = W - Math.max(20, tx * 0.55); G.t = H * 0.1; G.b = H - 86; }
    G.w = G.r - G.l; G.h = G.b - G.t;
    G.cx = G.l + G.w / 2; G.cy = G.t + G.h / 2 + (small ? 0 : -6);
    G.S = small ? Math.min(G.w / 5.6, G.h / 3.7) : Math.min(G.w / 5.3, G.h / 3.3);
    G.amp = G.h / C * 0.62;
    PPx0 = small ? -6 : G.l - 0.1 * G.w; PPspan = W + 8 - PPx0;
  }
  function init() {
    const r = cv.getBoundingClientRect();
    W = Math.round(r.width); H = Math.round(r.height);
    if (!W || !H) return false;
    small = W < 700 || H < 400;
    dpr = Math.max(1, Math.min(window.devicePixelRatio || 1, small ? 1.75 : 2, quality > 1 ? 1 : quality ? 1.4 : 2));
    cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
    rng = lcg(20261212);
    C = small ? 6 : 8; gch = Math.floor(C / 2);
    geometry();
    makeWaves();
    makeField();
    makeSheet();
    N = only ? Math.round(clamp(G.w * G.h / 170, 500, 2000))
      : Math.round(clamp(W * H / (small ? 105 : 430), 520, small ? 1300 : 2400));
    const F = () => new Float32Array(N);
    fx = F(); fy = F(); life = F(); age = F(); delay = F();
    pU = F(); pY = F(); pDy = F();
    eMode = new Uint8Array(N); eChan = new Uint8Array(N); eF = F(); eX = F(); eY = F(); eB = F(); eP = F();
    mX = F(); mY = F(); mB = F(); mBlob = new Int8Array(N);
    nAx = F(); nAy = F(); nBx = F(); nBy = F(); nS = F(); nW = F(); nRing = new Uint8Array(N);
    su = F(); sv = F(); b0 = F(); b1 = F(); b2 = F(); st = new Uint16Array(N);
    px = F(); py = F(); pb = F(); ox = F(); oy = F(); sxs = F(); sys = F();
    ax = F(); ay = F(); ab = F(); bx = F(); by = F(); bb = F();
    gold = new Uint8Array(N);
    hist = new Float32Array(N * LMAX * 2);
    const blue = [], golds = [];
    for (let i = 0; i < N; i++) {
      gold[i] = i % C === gch ? 1 : 0;
      (gold[i] ? golds : blue).push(i);
      spawn(i, true); age[i] = rng() * life[i];
    }
    if (!only) {
      makePP(blue, golds);
      makeBrain(blue, golds);
      makeFMRI(blue, golds);
      makeNN(blue, golds);
    }
    // the sheet: gold particles along the middle crease (x = 0), the rest on a lattice
    golds.forEach((i, j) => { su[i] = 0; sv[i] = -SY + 2 * SY * (j + 0.5) / golds.length; });
    const nv = Math.max(4, Math.floor(Math.sqrt(blue.length * SY / SX))), nu = Math.floor(blue.length / nv);
    blue.forEach((i, j) => {
      if (j < nu * nv) { su[i] = -SX + 2 * SX * ((j % nu) + 0.5) / nu; sv[i] = -SY + 2 * SY * (Math.floor(j / nu) + 0.5) / nv; }
      else { su[i] = (rng() * 2 - 1) * SX; sv[i] = (rng() * 2 - 1) * SY; }
    });
    for (let i = 0; i < N; i++) locate(su[i], sv[i], i);
    for (let i = 0; i < N; i++) delay[i] = SPREAD * (0.55 * rng() + 0.45 * (Math.abs(su[i]) / SX));
    hHead = 0; hClock = 0; prevKey = ''; jump = null; shownStage = -1;
    compute(0);
    for (let i = 0; i < N; i++) resetHist(i);
    return true;
  }
  function resetHist(i) {
    const o = i * LMAX * 2;
    for (let k = 0; k < LMAX; k++) { hist[o + 2 * k] = px[i]; hist[o + 2 * k + 1] = py[i]; }
  }

  // ------------------------------------------------------------------ one step
  const AT = [flowAt, ppAt, eegAt, fmriAt, nnAt, sheetAt];
  const tmp = [0, 0, 0];
  function stateInto(s, X, Y, B) {
    const f = AT[s];
    for (let i = 0; i < N; i++) { f(i, tmp); X[i] = tmp[0]; Y[i] = tmp[1]; B[i] = tmp[2]; }
  }
  function compute(dt) {
    let [from, to, k, h] = phase(tl);
    let snap = false;
    if (jump) { k = clamp((clock - jump.t0) / MORPH); to = jump.to; snap = true; }
    const key = snap ? 'j' + to : from + '>' + to;
    // entering the flow: the particles leave from where they are
    if (key !== prevKey && to === FLOW && (snap || from !== FLOW)) {
      for (let i = 0; i < N; i++) { fx[i] = px[i]; fy[i] = py[i]; life[i] = MORPH + 1 + rng() * 5; age[i] = 0.7; }
    }
    prevKey = key;
    if (from === FLOW || to === FLOW) advect(dt, to === FLOW || (from === FLOW && k === 0 && !snap));
    // the sheet: smooth while arriving; during its hold it creases (gold line), then crumples
    let sf = 1, sc = 1;
    if (to === SHEET && (k > 0 || snap)) { sf = 0; sc = 0; }
    else if (only) [sf, sc] = sheetLoop(h * OCYC);
    else if (from === SHEET && to === SHEET) {
      const t = h * HOLD[SHEET];
      sf = ease(clamp((t - 1.6) / 2)); sc = ease(clamp((t - 3.8) / 3.2));
    }
    sheetOn = from === SHEET || to === SHEET || (snap && jump.from === SHEET);
    if (sheetOn) sheetFrame(sf, sc);
    if (snap) {
      for (let i = 0; i < N; i++) { ax[i] = sxs[i]; ay[i] = sys[i]; ab[i] = jump.b[i]; }
    } else stateInto(from, ax, ay, ab);
    const mixing = to !== from || snap;
    if (mixing) stateInto(to, bx, by, bb);
    for (let i = 0; i < N; i++) {
      ox[i] = px[i]; oy[i] = py[i];
      if (!mixing) { px[i] = ax[i]; py[i] = ay[i]; pb[i] = ab[i]; continue; }
      const e = ease(clamp((k - delay[i]) / (1 - SPREAD)));
      px[i] = ax[i] + (bx[i] - ax[i]) * e; py[i] = ay[i] + (by[i] - ay[i]) * e; pb[i] = ab[i] + (bb[i] - ab[i]) * e;
    }
    // while particles fly between shapes, keep only a short motion trail (the release into the flow keeps its arcs)
    calm = (mixing && to !== FLOW) ? Math.sin(Math.PI * clamp(k)) : 0;
    mix.fill(0);
    const kk = ease(k);
    mix[snap ? jump.from : from] += 1 - kk; mix[to] += kk;
    if (snap && k >= 1) { tl = start(to); jump = null; prevKey = to + '>' + to; }
    // legend
    const stage = snap ? to : (k < 0.5 ? from : to);
    if (stage !== shownStage) {
      shownStage = stage;
      items.forEach((b, j) => { b.classList.toggle('on', j === stage); b.style.setProperty('--p', 0); });
      if (nameEl && NAMES[stage]) nameEl.textContent = NAMES[stage];
    }
    if (items[stage]) items[stage].style.setProperty('--p', snap ? 0 : (from === to ? h : (k < 0.5 ? 1 : 0)).toFixed(3));
  }
  function pushHist() {
    hHead = (hHead + LMAX - 1) % LMAX;
    for (let i = 0; i < N; i++) { const o = (i * LMAX + hHead) * 2; hist[o] = px[i]; hist[o + 1] = py[i]; }
  }

  // ------------------------------------------------------------------ drawing
  const BLUE = '201,218,238', GOLD = '253,181,21', LEVELS = 6;
  const blend = A => { let s = 0; for (let j = 0; j < S; j++) s += mix[j] * A[j]; return s; };
  function draw() {
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    ctx.globalCompositeOperation = 'lighter';
    const trailN = Math.round(Math.min(L, blend(TRAIL)) * (1 - 0.88 * calm));
    const third = Math.max(1, Math.ceil(trailN / 3));
    const dot = blend(DOT) * (small ? 1.05 : 1), trailA = blend(TRAILA), dotA = blend(DOTA);
    const paths = [];
    for (let g = 0; g < 2; g++) for (let l = 0; l < LEVELS; l++) paths.push([new Path2D(), new Path2D(), new Path2D(), new Path2D()]);
    for (let i = 0; i < N; i++) {
      const b = pb[i];
      if (b < 0.03) continue;
      const P = paths[gold[i] * LEVELS + Math.min(LEVELS - 1, Math.floor(b * LEVELS))];
      const x = px[i], y = py[i];
      P[3].rect(x - dot / 2, y - dot / 2, dot, dot);
      if (trailN < 1) continue;
      const o = i * LMAX * 2;
      let lx = x, ly = y;
      for (let a = 0; a < 3; a++) {
        const p = P[a];
        p.moveTo(lx, ly);
        const k0 = a * third, k1 = Math.min(trailN, k0 + third);
        for (let k = k0; k < k1; k++) {
          const q = o + ((hHead + k) % LMAX) * 2;
          lx = hist[q]; ly = hist[q + 1];
          p.lineTo(lx, ly);
        }
        if (k1 >= trailN) break;
      }
    }
    ctx.lineWidth = small ? 1.1 : 1;
    ctx.lineCap = 'butt';
    const AGE = [1, 0.55, 0.22];
    for (let g = 0; g < 2; g++) for (let l = 0; l < LEVELS; l++) {
      const P = paths[g * LEVELS + l], lev = (l + 0.6) / LEVELS, col = g ? GOLD : BLUE;
      if (trailN > 0) for (let a = 0; a < 3; a++) {
        ctx.strokeStyle = 'rgba(' + col + ',' + (lev * trailA * AGE[a] * (g ? 1.1 : 1)).toFixed(3) + ')';
        ctx.stroke(P[a]);
      }
      ctx.fillStyle = 'rgba(' + col + ',' + (lev * dotA).toFixed(3) + ')';
      ctx.fill(P[3]);
    }
    // the fMRI slice under its voxels
    const fa = mix[FMRI] * mix[FMRI];
    if (fa > 0.02 && fmriImg) {
      ctx.globalAlpha = 0.36 * fa;
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(fmriImg, fmriRect[0], fmriRect[1], fmriRect[2], fmriRect[3]);
      ctx.globalAlpha = 1;
    }
    // the brain drawing, stroked faintly once the particles have mostly arrived
    const ba = mix[EEG] * mix[EEG];
    if (ba > 0.02 && brainPaths.length) {
      ctx.lineWidth = small ? 0.8 : 1;
      LA.forEach((a, k) => { ctx.strokeStyle = 'rgba(' + BLUE + ',' + (a * ba).toFixed(3) + ')'; ctx.stroke(brainPaths[k]); });
    }
    // creases of the sheet: brighter where the fold between two facets is sharper
    const ca = mix[SHEET] * curSc;
    if (ca > 0.02 && sheetOn) {
      const P = [new Path2D(), new Path2D(), new Path2D()];
      for (const [u, v, t1, t2] of ME) {
        const ang = Math.acos(clamp(Nx[t1] * Nx[t2] + Ny[t1] * Ny[t2] + Nz[t1] * Nz[t2], -1, 1));
        if (ang < 0.16) continue;
        const lvl = ang > 0.5 ? 2 : ang > 0.3 ? 1 : 0;
        P[lvl].moveTo(Msx[u], Msy[u]); P[lvl].lineTo(Msx[v], Msy[v]);
      }
      ctx.lineWidth = 1;
      [0.05, 0.1, 0.18].forEach((a, j) => { ctx.strokeStyle = 'rgba(' + BLUE + ',' + (a * ca).toFixed(3) + ')'; ctx.stroke(P[j]); });
    }
    ctx.globalCompositeOperation = 'source-over';
  }

  // ------------------------------------------------------------------ loop
  function step(dt) {
    clock += dt;
    if (!jump) tl += dt;
    compute(dt);
    // a jump of more than a few pixels in one frame (respawn, wrap-around) starts a fresh trail
    for (let i = 0; i < N; i++) {
      const dx = px[i] - ox[i], dy = py[i] - oy[i];
      if (dx * dx + dy * dy > 3600) resetHist(i);
    }
    hClock += dt;
    if (hClock >= 1 / 30) { pushHist(); hClock = hClock % (1 / 30); }
  }
  // If frames come too slowly (under about 38 per second), lower the canvas resolution, then shorten the trails.
  let ema = 16, seen = 0;
  function degrade() {
    quality++; seen = 0; ema = 16;
    L = quality > 1 ? 8 : 12;
    dpr = Math.max(1, Math.min(dpr, quality > 1 ? 1 : 1.4));
    cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
  }
  function frame(now) {
    raf = 0;
    if (!running) return;
    const raw = last ? now - last : 0;
    const dt = raw ? Math.min(0.05, raw / 1000) : 1 / 60;
    last = now;
    step(dt);
    draw();
    if (raw > 0 && raw < 250) {
      ema = 0.93 * ema + 0.07 * raw; seen++;
      if (seen > 45 && ema > 26 && quality < 2) degrade();
    }
    raf = requestAnimationFrame(frame);
  }
  function play() {
    const want = !paused && onScreen && !document.hidden;
    if (want && !running) { running = true; last = 0; raf = requestAnimationFrame(frame); }
    else if (!want && running) { running = false; if (raf) cancelAnimationFrame(raf); raf = 0; }
  }

  // one still frame: streamlines of the flow field, faint at the tail, brighter at the head
  // (the overview page: the creased sheet with its gold fold)
  function still() {
    if (only) {
      tl = 4.5; compute(0);
      for (let i = 0; i < N; i++) resetHist(i);
      draw();
      return;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    ctx.lineWidth = 1; ctx.lineCap = 'butt';
    const seg = 16, n = Math.min(N, 900);
    const P = [new Path2D(), new Path2D(), new Path2D()];
    for (let i = 0; i < n; i++) {
      let x = fx[i], y = fy[i];
      for (let a = 0; a < 3; a++) {
        P[a].moveTo(x, y);
        for (let s = 0; s < seg; s++) {
          const [u, v] = field(x / H, y / H, 0);
          x += u * H / 30; y += v * H / 30;
          P[a].lineTo(x, y);
        }
      }
    }
    ['0.08', '0.18', '0.32'].forEach((a, j) => { ctx.strokeStyle = 'rgba(' + BLUE + ',' + a + ')'; ctx.stroke(P[j]); });
    items.forEach((b, j) => { b.classList.toggle('on', j === 0); b.style.setProperty('--p', 0); });
    if (nameEl && NAMES[0]) nameEl.textContent = NAMES[0];
    shownStage = 0;
  }

  function setPaused(p) {
    paused = p;
    if (pauseBtn) {
      pauseBtn.setAttribute('aria-pressed', String(p));
      pauseBtn.setAttribute('aria-label', p ? 'Play the background animation' : 'Pause the background animation');
      pauseBtn.classList.toggle('is-paused', p);
    }
    play();
  }
  if (pauseBtn) pauseBtn.addEventListener('click', () => setPaused(!paused));
  items.forEach((b, s) => b.addEventListener('click', () => {
    if (!N || (s === shownStage && !jump && running)) return;
    const cur = shownStage < 0 ? 0 : shownStage;
    jump = { t0: clock, to: s, from: cur, b: Float32Array.from(pb) };
    sxs.set(px); sys.set(py);
    if (paused) setPaused(false);
  }));

  function boot() {
    if (!init()) return false;
    if (reduce.matches) { setPaused(true); still(); } else play();
    return true;
  }
  let booted = false, resizeT = 0;
  new ResizeObserver(() => {
    clearTimeout(resizeT);
    resizeT = setTimeout(() => {
      if (!booted) { booted = boot(); return; }
      const r = cv.getBoundingClientRect();
      if (Math.round(r.width) === W && Math.round(r.height) === H) return;
      if (!init()) return;
      if (paused && reduce.matches) still(); else if (!running) draw();
    }, W ? 150 : 0);
  }).observe(cv);
  if ('IntersectionObserver' in window) {
    new IntersectionObserver(([e]) => { onScreen = e.isIntersecting; play(); }).observe(hero);
  }
  document.addEventListener('visibilitychange', play);
  if (reduce.addEventListener) reduce.addEventListener('change', () => {
    if (reduce.matches) { setPaused(true); if (N) still(); } else setPaused(false);
  });
  booted = boot();
})();
