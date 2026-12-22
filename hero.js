// Home page header: one field of particles that keeps changing shape, one shape per line of work,
// drawn like gold leaf and silver point on indigo.
//   0. pyramidal neurons that grow out of their cell bodies, then fire (neural data; the arbors are
//      generated here with simple branching rules, not traced from real reconstructions)
//   1. a smooth surface that takes one crease and then crumples (semiparametric theory); the first crease,
//      where the derivative fails, is the only gold, every other fold is told by light and shade
//   2. a mouse with a Neuropixels probe, and the spike trains its sites record, under a shared intensity (point processes)
//   3. a brain in side view, electrodes at 10-20 positions, their EEG traces (neural signals)
//   4. a picture is seen: light enters the eyes, runs along the visual pathway to the visual cortex,
//      and a decoding network recovers the same picture from the fMRI response (brain imaging, image decoding)
//   5. an attribution graph: a vision model reads the picture as patches, and transcoder features
//      with meanings (eyes, nose, whiskers, ...) light up and lead to the output "cat" (interpretability)
//   6. a flow field (learning dynamic systems from data)
//   then the flow gathers into neurons again, and the loop starts over.
// Every frame gets a soft glow (a blurred copy added on top). Canvas 2D, no libraries.
// It pauses when the header is off screen, has a pause button, draws one still frame
// (the grown neurons) when the reader prefers reduced motion, and lowers its resolution
// and drops the glow when frames come too slowly.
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
  const NEU = 0, SHEET = 1, PP = 2, EEG = 3, FMRI = 4, NN = 5, FLOW = 6;
  const NAMES = items.map(b => b.getAttribute('aria-label'));
  const HOLD = [9.5, 9.5, 6.5, 7.5, 9, 7.5, 6.5];   // seconds on each shape
  const S = HOLD.length;
  const MORPH = 2.6;                           // seconds for each change of shape
  const CYCLE = HOLD.reduce((a, b) => a + b, 0) + S * MORPH;
  const SPREAD = 0.4;                          // particles start their move over the first 40% of a morph
  // drawing style of each shape: trail length (in 1/30 s), dot size, trail and dot opacity
  const TRAIL = [9, 3, 2, 8, 0, 9, 15], DOT = [1.25, 1.75, 1.3, 1.2, 2.4, 1.25, 1.15];
  const TRAILA = [0.55, 0.4, 0.3, 0.42, 0.2, 0.42, 0.5], DOTA = [0.9, 0.95, 0.95, 0.8, 0.8, 0.85, 0.75];
  const GLOW = [1, 0.42, 0.6, 0.7, 0.08, 0.75, 0.45];   // strength of the glow on each shape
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
    if (only) return [SHEET, SHEET, 0, (((t % OCYC) + OCYC) % OCYC) / OCYC];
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


  // ------------------------------------------------------------------ 0. neurons
  // Pyramidal neurons drawn in light, after Ramon y Cajal's ink drawings and gold-leaf neuron
  // paintings: a triangular cell body, an apical dendrite that rises to a tuft and sends out
  // oblique branches, basal dendrites, and a thin axon with collaterals. Branch widths follow
  // Rall's 3/2 rule. The arbors grow out of the cell bodies when the scene begins; then signals
  // (particles with trails) run along the dendrites into the cell body, and packets fire down
  // the axon. The gold neuron in front carries the gold particles.
  const SEGF = 9;   // per segment: x0, y0, x1, y1, width, distance from the soma at both ends, parent, kind (0 dendrite, 1 axon)
  let NR = [], nMode, nRef, nU, nV, spines = null;
  const WLEV = [0.45, 0.75, 1.1, 1.6, 2.3, 3.2];
  function growBranch(seg, x, y, ang, len, w, d, parent, depth, o) {
    const steps = Math.max(2, Math.round(len / o.step));
    let a = ang, curv = (rng() - 0.5) * o.curl, p = parent;
    const side0 = rng() < 0.5 ? -1 : 1;
    for (let k = 0; k < steps; k++) {
      a += curv + (rng() - 0.5) * o.wiggle; curv *= 0.85;
      const sl = len / steps, nx = x + Math.cos(a) * sl, ny = y + Math.sin(a) * sl;
      seg.push(x, y, nx, ny, w * (1 - 0.22 * k / steps), d, d + sl, p, o.kind);
      if (!o.kind && spines && w < 2.4 * spines.u) {   // spines: short thorns along the thinner dendrites
        for (let q = 0; q < 2; q++) if (rng() < 0.55) {
          const t = rng(), sa = a + (rng() < 0.5 ? -1 : 1) * (1.0 + 0.9 * rng()), sl2 = (1.6 + 2.2 * rng()) * spines.u;
          const bx = x + (nx - x) * t, by = y + (ny - y) * t;
          spines.list.push(bx, by, bx + Math.cos(sa) * sl2, by + Math.sin(sa) * sl2, d + sl * t);
        }
      }
      p = seg.length / SEGF - 1; x = nx; y = ny; d += sl;
      if (o.side && k > 0 && k < steps - 1 && rng() < o.side) {   // obliques along a trunk, alternating sides
        const sd = (k % 2 ? 1 : -1) * side0;
        growBranch(seg, x, y, a + sd * (0.75 + 0.5 * rng()), len * o.sideLen * (0.7 + 0.6 * rng()), w * 0.5, d, p, 0, o.sideOpt);
      }
    }
    if (depth >= o.depth || w < 0.32) return p;
    const spread = o.spread * (0.65 + 0.7 * rng()), bias = (rng() - 0.5) * 0.35, wc = w * 0.63;
    growBranch(seg, x, y, a - spread / 2 + bias, len * o.decay * (0.75 + 0.5 * rng()), wc, d, p, depth + 1, o);
    growBranch(seg, x, y, a + spread / 2 + bias, len * o.decay * (0.75 + 0.5 * rng()), wc, d, p, depth + 1, o);
    return p;
  }
  function makeNeuron(sx, sy, S, opts) {
    const u = Math.max(0.55, S / 520), seg = [], r = (opts.stellate ? 4.2 : 5.5) * u;
    spines = opts.layer ? { u, list: [] } : null;
    const st = Math.max(3, 7 * u);
    const tuft = { kind: 0, step: st, curl: 0.25, wiggle: 0.22, depth: 4, spread: 0.8, decay: 0.72 };
    const oblique = { kind: 0, step: st, curl: 0.3, wiggle: 0.28, depth: 2, spread: 0.85, decay: 0.7 };
    const trunk = { kind: 0, step: st * 1.6, curl: 0.04, wiggle: 0.07, depth: 0, side: 0.32, sideLen: 0.32, sideOpt: oblique };
    const basal = { kind: 0, step: st, curl: 0.45, wiggle: 0.3, depth: 3, spread: 0.9, decay: 0.74 };
    const axonO = { kind: 1, step: st * 1.8, curl: 0.03, wiggle: 0.05, depth: 0, side: 0.16, sideLen: 0.35,
      sideOpt: { kind: 1, step: st, curl: 0.2, wiggle: 0.12, depth: 1, spread: 0.6, decay: 0.7 } };
    const lean = (rng() - 0.5) * (opts.gold ? 0.12 : 0.34);
    if (opts.stellate) {   // a stellate cell: dendrites in every direction, no apical trunk
      const nd = 7 + Math.floor(rng() * 3), a0 = rng() * TAU;
      for (let j = 0; j < nd; j++) {
        const a = a0 + TAU * j / nd + (rng() - 0.5) * 0.4;
        growBranch(seg, sx + Math.cos(a) * r, sy + Math.sin(a) * r, a, (0.16 + 0.08 * rng()) * S, 1.5 * u, 0, -1, 0, basal);
      }
    } else {
      // apical trunk, then its tuft
      const top = growBranch(seg, sx, sy - 1.3 * r, -Math.PI / 2 + lean, 0.6 * S, 2.6 * u, 0, -1, 0, trunk);
      const tx = seg[top * SEGF + 2], ty = seg[top * SEGF + 3];
      for (let j = 0; j < 3; j++)
        growBranch(seg, tx, ty, -Math.PI / 2 + lean + (j - 1) * 0.55 + (rng() - 0.5) * 0.3, 0.12 * S, 1.5 * u, seg[top * SEGF + 6], top, 0, tuft);
      // basal dendrites around the lower half of the cell body
      const nb = 5 + Math.floor(rng() * 3);
      for (let j = 0; j < nb; j++) {
        const a = Math.PI * (-0.08 + 1.16 * (j + 0.5) / nb) + (rng() - 0.5) * 0.3;
        growBranch(seg, sx + Math.cos(a) * r, sy + 0.5 * r + Math.sin(a) * r * 0.6, a, (0.13 + 0.07 * rng()) * S, 1.6 * u, 0, -1, 0, basal);
      }
    }
    // the axon, thin and straight, with a few collaterals
    if (!opts.stellate) growBranch(seg, sx, sy + 0.9 * r, Math.PI / 2 + lean * 0.5, (opts.axonLen || 0.7) * S, 0.85 * u, 0, -1, 0, axonO);
    const n = seg.length / SEGF, A = Float32Array.from(seg);
    let dmax = 0;
    const kids = new Uint8Array(n);
    for (let s = 0; s < n; s++) { dmax = Math.max(dmax, A[s * SEGF + 6]); if (A[s * SEGF + 7] >= 0) kids[A[s * SEGF + 7]] = 1; }
    // paths that signals follow: from dendrite tips into the cell body, and out along the axon
    const leaves = [], axLeaves = [];
    for (let s = 0; s < n; s++) if (!kids[s]) (A[s * SEGF + 8] ? axLeaves : leaves).push(s);
    const pathOf = s => {   // from the far end of segment s back to the cell body
      const pts = [A[s * SEGF + 2], A[s * SEGF + 3]];
      while (s >= 0) { pts.push(A[s * SEGF], A[s * SEGF + 1]); s = A[s * SEGF + 7]; }
      pts.push(sx, sy);
      const m = pts.length / 2, P = new Float32Array(3 * m);
      let L = 0;
      for (let k = 0; k < m; k++) {
        if (k) L += Math.hypot(pts[2 * k] - pts[2 * k - 2], pts[2 * k + 1] - pts[2 * k - 1]);
        P[3 * k] = pts[2 * k]; P[3 * k + 1] = pts[2 * k + 1]; P[3 * k + 2] = L;
      }
      return { P, m, L };
    };
    // the axon's longest branch carries the firing; the dendritic paths favour long ones
    leaves.sort((a, b) => A[b * SEGF + 6] - A[a * SEGF + 6]);
    const paths = [];
    for (let k = 0; k < Math.min(leaves.length, 40); k++) {
      const s = leaves[Math.floor(Math.pow(rng(), 1.6) * leaves.length)];
      paths.push(pathOf(s));
    }
    let axon = null;
    if (axLeaves.length) {
      let best = axLeaves[0];
      for (const s of axLeaves) if (A[s * SEGF + 6] > A[best * SEGF + 6]) best = s;
      // reverse a path from the axon tip: from the cell body outwards
      const p = pathOf(best), P = p.P, m = p.m, Q = new Float32Array(3 * m);
      for (let k = 0; k < m; k++) { const j = m - 1 - k; Q[3 * k] = P[3 * j]; Q[3 * k + 1] = P[3 * j + 1]; Q[3 * k + 2] = p.L - P[3 * j + 2]; }
      axon = { P: Q, m, L: p.L };
    }
    let tot = 0;
    for (let s = 0; s < n; s++) tot += (A[s * SEGF + 6] - A[s * SEGF + 5]) * (0.35 + A[s * SEGF + 4] / u);
    const sp = spines ? Float32Array.from(spines.list) : new Float32Array(0);
    spines = null;
    return Object.assign({ x: sx, y: sy, r, u, A, n, dmax, sp, paths, axon, tot, cache: null, period: 2.2 + 1.6 * rng(), fp: rng() }, opts);
  }
  function makeNeurons(blue, golds) {
    NR = [];
    const g = G, H0 = small ? g.h * 1.05 : g.h;
    // [x, y of the cell body (fractions of the figure), size (fraction of its height), layer: 0 faint, 1 particles, 2 gold]
    const plan = small
      ? [[0.08, 0.95, 0.75, 0], [0.3, 1.05, 0.7, 0], [0.72, 1.0, 0.72, 0], [0.95, 0.9, 0.7, 0],
         [0.2, 0.82, 0.78, 1], [0.84, 0.8, 0.8, 1], [0.52, 0.72, 0.95, 2]]
      : [[-0.06, 0.9, 0.62, 0], [0.16, 1.02, 0.66, 0], [0.4, 0.98, 0.6, 0], [0.63, 1.04, 0.64, 0], [0.86, 0.96, 0.62, 0], [1.06, 1.0, 0.66, 0],
         [0.1, 0.4, 0.5, 0, 1], [0.7, 0.3, 0.45, 0, 1], [0.95, 0.55, 0.5, 0, 1],
         [0.02, 0.74, 0.78, 1], [0.27, 0.84, 0.74, 1], [0.78, 0.8, 0.8, 1], [1.0, 0.7, 0.76, 1],
         [0.53, 0.7, 0.98, 2]];
    for (const [fx0, fy0, fs, layer, stel] of plan) {
      const N1 = makeNeuron(g.l + fx0 * g.w, g.t + fy0 * g.h, fs * H0,
        { layer, gold: layer === 2, stellate: !!stel, alpha: layer === 0 ? 0.13 + 0.05 * rng() : layer === 1 ? 0.42 + 0.1 * rng() : 0.9,
          axonLen: layer === 2 ? 0.85 : 0.6 });
      NR.push(N1);
    }
    // particles: most of them stipple the arbors (more on thick branches), the rest are signals
    const lit = NR.filter(q => q.layer === 1), hero2 = NR.find(q => q.layer === 2);
    const place = (list, q, fracSig) => {
      const nSig = Math.round(list.length * fracSig), nAx = q.axon ? Math.min(21, Math.round(nSig * (q.gold ? 0.35 : 0.25))) : 0;
      list.forEach((i, k) => {
        nRef[i] = NR.indexOf(q);
        if (k < nAx) {   // a packet that fires down the axon: particles close together
          nMode[i] = 2; nU[i] = (k % 7) * 0.012; nV[i] = Math.floor(k / 7) * 0.38;
        } else if (k < nSig) {
          nMode[i] = 1; nU[i] = rng(); nV[i] = Math.floor(rng() * q.paths.length);
        } else {   // a dot on a segment, chosen by length and width
          const t = rng() * q.tot;
          let acc = 0, s = 0;
          for (; s < q.n - 1; s++) { acc += (q.A[s * SEGF + 6] - q.A[s * SEGF + 5]) * (0.35 + q.A[s * SEGF + 4] / q.u); if (acc >= t) break; }
          nMode[i] = 0; nU[i] = s; nV[i] = rng();
        }
      });
    };
    if (hero2) place(golds, hero2, 0.3);
    const per = Math.ceil(blue.length / Math.max(1, lit.length));
    lit.forEach((q, j) => place(blue.slice(j * per, (j + 1) * per), q, 0.22));
  }
  let neuT0 = 0;
  const neuTime = () => clock - neuT0;
  function along(p, s, out) {   // a point at arc length s along a path
    const P = p.P;
    let a = 0, b = p.m - 1;
    while (b - a > 1) { const c = (a + b) >> 1; if (P[3 * c + 2] < s) a = c; else b = c; }
    const l = P[3 * b + 2] - P[3 * a + 2], t = l > 0 ? (s - P[3 * a + 2]) / l : 0;
    out[0] = P[3 * a] + (P[3 * b] - P[3 * a]) * t; out[1] = P[3 * a + 1] + (P[3 * b + 1] - P[3 * a + 1]) * t;
  }
  const growth = (q, tau) => (tau < 0 ? 0 : ease(clamp(tau / (q.gold ? 3.6 : 3.0)))) * (q.dmax + 1);
  function neuAt(i, out) {
    const q = NR[nRef[i]], tau = neuTime(), m = nMode[i];
    if (!q) { out[0] = G.cx; out[1] = G.cy; out[2] = 0; return; }
    if (m === 0) {
      const s = nU[i], A = q.A, o = s * SEGF, t = nV[i];
      out[0] = A[o] + (A[o + 2] - A[o]) * t; out[1] = A[o + 1] + (A[o + 3] - A[o + 1]) * t;
      const d = A[o + 5] + (A[o + 6] - A[o + 5]) * t;
      out[2] = q.alpha * smooth(d - 14, d, growth(q, tau)) * (0.75 + 0.25 * Math.sin(1.1 * clock + 7 * t + s));
      return;
    }
    const on = smooth(2.2, 3.6, tau);
    if (m === 1) {   // a signal running into the cell body
      const p = q.paths[nV[i]], f = frac(nU[i] + clock * (q.gold ? 55 : 42) / p.L);
      along(p, f * p.L, out);
      out[2] = on * Math.min(1, q.alpha * 1.6) * Math.pow(Math.sin(Math.PI * f), 0.7);
      return;
    }
    // a packet fired down the axon, once per period
    const p = q.axon, f = frac((clock + q.fp * q.period) / q.period) * 2.2 - nU[i] * 6 - nV[i];
    if (!p || f < 0 || f > 1) { along(p || q.paths[0], 0, out); out[2] = 0; return; }
    along(p, ease(f) * p.L, out);
    out[2] = on * Math.min(1, q.alpha * 1.8) * (1 - 0.7 * f) * (1 - nU[i] * 8);
  }
  // the arbors as tapered strokes, bucketed by width; cached once fully grown
  function neuronPaths(q, front) {
    if (q.cache && front > q.dmax) return q.cache;
    const P = WLEV.map(() => new Path2D()), A = q.A;
    for (let s = 0; s < q.n; s++) {
      const o = s * SEGF, d0 = A[o + 5], d1 = A[o + 6];
      if (d0 >= front) continue;
      const t = d1 <= front ? 1 : (front - d0) / (d1 - d0), w = A[o + 4];
      let lv = 0; while (lv < WLEV.length - 1 && w > (WLEV[lv] + WLEV[lv + 1]) / 2) lv++;
      P[lv].moveTo(A[o], A[o + 1]); P[lv].lineTo(A[o] + (A[o + 2] - A[o]) * t, A[o + 1] + (A[o + 3] - A[o + 1]) * t);
    }
    const sp = q.sp;
    for (let k = 0; k < sp.length; k += 5) if (sp[k + 4] < front) { P[0].moveTo(sp[k], sp[k + 1]); P[0].lineTo(sp[k + 2], sp[k + 3]); }
    if (front > q.dmax) q.cache = P;
    return P;
  }
  function somaPath(q, k) {
    const r = q.r * k, p = new Path2D();
    p.moveTo(q.x, q.y - 1.5 * r);
    p.quadraticCurveTo(q.x + 0.35 * r, q.y - 0.2 * r, q.x + 1.05 * r, q.y + 0.85 * r);
    p.quadraticCurveTo(q.x, q.y + 1.15 * r, q.x - 1.05 * r, q.y + 0.85 * r);
    p.quadraticCurveTo(q.x - 0.35 * r, q.y - 0.2 * r, q.x, q.y - 1.5 * r);
    return p;
  }
  function strokeArbor(c, q, P, a) {
    const col = q.gold ? GOLD : BLUE, al = q.alpha * a * (q.gold ? 0.55 : 0.5);
    for (let lv = 0; lv < WLEV.length; lv++) {
      c.lineWidth = Math.max(0.5, WLEV[lv] * (small ? 0.85 : 1));
      c.strokeStyle = 'rgba(' + col + ',' + (al * (0.55 + 0.45 * lv / (WLEV.length - 1))).toFixed(3) + ')';
      c.stroke(P[lv]);
    }
  }
  // once every arbor has grown, they are drawn once into a bitmap and reused
  let arborCv = null;
  function drawNeurons(a) {
    const tau = neuTime();
    ctx.lineCap = 'round'; ctx.lineJoin = 'round';
    const grown = NR.every(q => growth(q, tau) > q.dmax);
    if (grown) {
      if (!arborCv || arborCv.width !== cv.width || arborCv.height !== cv.height) {
        arborCv = arborCv || document.createElement('canvas');
        arborCv.width = cv.width; arborCv.height = cv.height;
        const c = arborCv.getContext('2d');
        c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, W, H);
        c.globalCompositeOperation = 'lighter'; c.lineCap = 'round'; c.lineJoin = 'round';
        for (const q of NR) strokeArbor(c, q, neuronPaths(q, q.dmax + 1), 1);
      }
      ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.globalAlpha = a;
      ctx.drawImage(arborCv, 0, 0);
      ctx.globalAlpha = 1; ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
    for (const q of NR) {
      const front = growth(q, tau), P = neuronPaths(q, front);
      const col = q.gold ? GOLD : BLUE;
      if (!grown) strokeArbor(ctx, q, P, a);
      // light passing over gold leaf: a bright band drifts across the gold neuron
      if (q.gold && a > 0.05) {
        const sw = frac(clock / 9) * 2.4 - 0.7, x0 = G.l + sw * G.w, y0 = G.t;
        const gr = ctx.createLinearGradient(x0 - 0.18 * G.w, y0 - 0.1 * G.h, x0 + 0.18 * G.w, y0 + 0.5 * G.h);
        gr.addColorStop(0, 'rgba(255,236,180,0)'); gr.addColorStop(0.5, 'rgba(255,236,180,' + (0.55 * a).toFixed(3) + ')'); gr.addColorStop(1, 'rgba(255,236,180,0)');
        ctx.strokeStyle = gr;
        for (let lv = 1; lv < WLEV.length; lv++) { ctx.lineWidth = WLEV[lv] * 0.6; ctx.stroke(P[lv]); }
      }
      // the cell body, brightening as it fires
      if (front > 0) {
        const f = frac((clock + q.fp * q.period) / q.period), fire = Math.exp(-f * 9) * smooth(2.2, 3.6, tau);
        const k = Math.min(1, front / 10);
        ctx.fillStyle = 'rgba(' + col + ',' + (Math.min(1, q.alpha * (q.gold ? 0.85 : 0.7) + 0.5 * fire) * a).toFixed(3) + ')';
        ctx.fill(somaPath(q, k));
        if (q.layer && fire > 0.02) {
          const gr = ctx.createRadialGradient(q.x, q.y, 0, q.x, q.y, q.r * 7);
          gr.addColorStop(0, 'rgba(' + col + ',' + (0.35 * fire * a * q.alpha).toFixed(3) + ')'); gr.addColorStop(1, 'rgba(' + col + ',0)');
          ctx.fillStyle = gr; ctx.fillRect(q.x - q.r * 7, q.y - q.r * 7, q.r * 14, q.r * 14);
        }
      }
    }
    ctx.lineCap = 'butt';
  }

  // ------------------------------------------------------------------ 6. flow field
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

  // ------------------------------------------------------------------ 2. point processes
  // Where the spikes come from: a mouse with a Neuropixels probe in its brain, drawn in silverpoint,
  // the probe in gold. The probe's recording sites are shown enlarged to the right of the mouse, and
  // from each site a row of spikes (each spike a short tick of three particles) streams out to the
  // right. The rates of all rows follow one shared, lagged intensity, drawn in gold above them.
  let PPx0, PPspan, PProws, PPcurve, MOU = null;
  const rowHit = new Float32Array(16).fill(-9);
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
    const u = frac(pU[i] + 0.045 * clock);
    out[0] = PPx0 + u * PPspan;
    if (u < 0.004 && pY[i] >= 0 && pDy[i] === 0) rowHit[pY[i]] = clock;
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

  // The mouse, in units of its body length (rump to nose), facing right, y down, drawn once
  // into a bitmap: a luminous outline, stippled light along its back, a sagittal brain with the
  // probe through it. The probe's sites are shown enlarged at xs, in the staggered checkerboard
  // of a Neuropixels shank, inside a soft cone of light from the shank in the brain.
  const PROBE_X = 0.775, SITE_T = 0.17, SITE_B = 0.255;
  let mouseCv = null;
  function bez(pts) {   // start point, then cubic Béziers in threes: a flattened polyline
    const out = [pts[0], pts[1]];
    for (let k = 2; k < pts.length; k += 6) {
      const x0 = out[out.length - 2], y0 = out[out.length - 1];
      for (let j = 1; j <= 16; j++) {
        const t = j / 16, u = 1 - t, a = u * u * u, b = 3 * u * u * t, c = 3 * u * t * t, d = t * t * t;
        out.push(a * x0 + b * pts[k] + c * pts[k + 2] + d * pts[k + 4], a * y0 + b * pts[k + 1] + c * pts[k + 3] + d * pts[k + 5]);
      }
    }
    return out;
  }
  const M_BODY = bez([1.0, 0.3, 0.975, 0.265, 0.93, 0.215, 0.87, 0.18, 0.83, 0.155, 0.77, 0.135, 0.72, 0.135,
    0.66, 0.135, 0.62, 0.14, 0.57, 0.135, 0.47, 0.12, 0.36, 0.06, 0.24, 0.085, 0.1, 0.11, 0.01, 0.21, 0.015, 0.32,
    0.02, 0.4, 0.08, 0.45, 0.17, 0.46, 0.32, 0.475, 0.5, 0.46, 0.62, 0.43, 0.7, 0.41, 0.77, 0.385, 0.83, 0.365,
    0.9, 0.345, 0.96, 0.33, 0.985, 0.318, 0.995, 0.312, 1.0, 0.306, 1.0, 0.3]);
  const M_EAR = bez([0.632, 0.145, 0.56, 0.1, 0.57, -0.015, 0.64, -0.025, 0.71, -0.035, 0.74, 0.06, 0.705, 0.132]);
  const M_EARIN = bez([0.652, 0.126, 0.605, 0.09, 0.61, 0.008, 0.648, 0.003, 0.69, -0.003, 0.708, 0.06, 0.69, 0.112]);
  const M_LIMB = [   // closed outlines: the near fore limb, the far fore limb, the hind foot
    bez([0.758, 0.392, 0.768, 0.425, 0.774, 0.45, 0.782, 0.466, 0.795, 0.474, 0.815, 0.476, 0.83, 0.472,
      0.833, 0.466, 0.822, 0.461, 0.806, 0.459, 0.798, 0.44, 0.797, 0.41, 0.802, 0.378]),
    bez([0.7, 0.41, 0.708, 0.435, 0.712, 0.455, 0.716, 0.468, 0.726, 0.474, 0.745, 0.475, 0.755, 0.471,
      0.756, 0.465, 0.745, 0.462, 0.735, 0.46, 0.732, 0.44, 0.734, 0.425, 0.738, 0.405]),
    bez([0.3, 0.462, 0.33, 0.471, 0.4, 0.478, 0.462, 0.479, 0.474, 0.478, 0.476, 0.471, 0.462, 0.468,
      0.42, 0.466, 0.37, 0.463, 0.33, 0.455])];
  const M_FINE = [
    bez([0.15, 0.225, 0.3, 0.185, 0.39, 0.33, 0.345, 0.43]),                                // haunch
    bez([0.957, 0.322, 0.945, 0.333, 0.93, 0.337, 0.915, 0.334]),                           // mouth
  ];
  const M_TAIL = bez([0.03, 0.37, -0.08, 0.43, -0.18, 0.36, -0.27, 0.33, -0.37, 0.3, -0.44, 0.38, -0.5, 0.43, -0.54, 0.46, -0.6, 0.45, -0.64, 0.42]);
  const M_WHISK = [[1.17, 0.24], [1.2, 0.295], [1.18, 0.35], [1.13, 0.395], [1.12, 0.2]].map(([ex, ey]) => bez([0.955, 0.298, 1.03, 0.29, 1.09, (0.298 + ey) / 2 - 0.02, ex, ey]));
  const M_BRAIN = bez([0.625, 0.18, 0.66, 0.155, 0.77, 0.15, 0.83, 0.19, 0.855, 0.195, 0.875, 0.215, 0.862, 0.236,
    0.85, 0.25, 0.8, 0.262, 0.73, 0.272, 0.68, 0.272, 0.64, 0.265, 0.615, 0.258, 0.598, 0.235, 0.6, 0.2, 0.625, 0.18]);
  const M_CTX = bez([0.64, 0.19, 0.69, 0.172, 0.77, 0.17, 0.82, 0.205]);                    // cortex, layer line
  const M_HIP = bez([0.665, 0.235, 0.69, 0.205, 0.74, 0.2, 0.765, 0.228]);                 // hippocampus
  const M_CB = [0, 1, 2, 3].map(j => bez([0.6 + 0.004 * j, 0.205 + 0.013 * j, 0.615, 0.2 + 0.013 * j, 0.63, 0.207 + 0.013 * j, 0.636, 0.22 + 0.013 * j]));   // cerebellar folia
  function mouseGeometry() {
    const R = small ? 7 : 12;
    const top = G.t + G.h * 0.32, bot = top + G.h * 0.66;
    const L = small ? Math.min(0.3 * G.w, 0.5 * G.h) : Math.min(0.34 * G.w, 0.5 * G.h);
    const mx = G.l + 0.64 * L - (small ? 0.02 * G.w : 0.12 * G.w), my = (top + bot) / 2 - 0.16 * L;
    const xs = mx + L * (small ? 1.34 : 1.38), gap = (bot - top) / R, sw = small ? 3.2 : 4.2;
    const sites = [];
    for (let r = 0; r < R; r++) sites.push(top + (r + 0.5) * gap);
    MOU = { L, mx, my, xs, sw, gap, top, bot, sites };
    mouseCv = null;
  }
  function paintMouse() {   // the static drawing, into its bitmap
    const m = MOU, { L, mx, my, xs, sw, gap, top, bot } = m, k = small ? 0.85 : 1;
    mouseCv = mouseCv || document.createElement('canvas');
    mouseCv.width = cv.width; mouseCv.height = cv.height;
    const c = mouseCv.getContext('2d');
    c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, W, H);
    c.lineCap = 'round'; c.lineJoin = 'round';
    const X = x => mx + L * x, Y = y => my + L * y;
    const poly = (P, close) => { const p = new Path2D(); p.moveTo(X(P[0]), Y(P[1])); for (let j = 2; j < P.length; j += 2) p.lineTo(X(P[j]), Y(P[j + 1])); if (close) p.closePath(); return p; };
    const rgba = (col, al) => 'rgba(' + col + ',' + al.toFixed(3) + ')';
    const body = poly(M_BODY, true), ear = poly(M_EAR, false), earC = poly(M_EAR, true);
    const yT = Y(0.06), yB = Y(0.48);
    // a faint body of light, brighter along the back
    let g = c.createLinearGradient(0, yT, 0, yB);
    g.addColorStop(0, rgba(BLUE, 0.13)); g.addColorStop(0.55, rgba(BLUE, 0.04)); g.addColorStop(1, rgba(BLUE, 0.015));
    c.fillStyle = g; c.fill(body); c.fill(earC);
    // stippled light along the contour, denser on the back (lit from above)
    const edge = [M_BODY, M_EAR];
    const dist = (x, y) => {
      let best = 1e9;
      for (const P of edge) for (let j = 0; j < P.length; j += 2) { const dx = P[j] - x, dy = P[j + 1] - y, d = dx * dx + dy * dy; if (d < best) best = d; }
      return Math.sqrt(best);
    };
    const rr = lcg(7);
    c.fillStyle = rgba(BLUE, 0.75);
    const n = Math.round(9000 * (small ? 0.7 : 1));
    for (let s = 0; s < n; s++) {
      const x = -0.02 + 1.04 * rr(), y = -0.05 + 0.55 * rr();
      const px = X(x), py = Y(y);
      if (!c.isPointInPath(body, px * dpr, py * dpr) && !c.isPointInPath(earC, px * dpr, py * dpr)) continue;
      const d = dist(x, y), lit = clamp(1 - (y - 0.06) / 0.42);
      const p = 0.015 + Math.exp(-d / 0.022) * (0.18 + 0.82 * lit * lit);
      if (rr() > p) continue;
      const sz = (0.45 + 0.6 * rr()) * k;
      c.globalAlpha = 0.35 + 0.65 * Math.exp(-d / 0.03);
      c.fillRect(px - sz / 2, py - sz / 2, sz, sz);
    }
    c.globalAlpha = 1;
    // fur: short strokes along the back, leaning backwards
    c.lineWidth = 0.7 * k; c.strokeStyle = rgba(BLUE, 0.22);
    const fur = new Path2D();
    for (let j = 40; j < M_BODY.length / 2 - 60; j += 3) {
      const x = M_BODY[2 * j], y = M_BODY[2 * j + 1];
      if (y > 0.3 || x < 0.04) continue;
      const tx = M_BODY[2 * j + 2] - x, ty = M_BODY[2 * j + 3] - y, tl = Math.hypot(tx, ty) || 1;
      const l = 0.018 + 0.012 * rr();
      fur.moveTo(X(x) - 1.5 * ty / tl, Y(y) + 1.5 * tx / tl);
      fur.lineTo(X(x + (tx / tl) * l * 0.9 - (ty / tl) * l * 0.5), Y(y + (ty / tl) * l * 0.9 + (tx / tl) * l * 0.5));
    }
    c.stroke(fur);
    // the brain inside, faint, with cortex, hippocampus and cerebellar folia
    const brain = poly(M_BRAIN, true);
    g = c.createRadialGradient(X(PROBE_X), Y(0.215), 0, X(PROBE_X), Y(0.215), 0.14 * L);
    g.addColorStop(0, rgba(GOLD, 0.16)); g.addColorStop(1, rgba(GOLD, 0));
    c.fillStyle = g; c.fill(brain);
    c.lineWidth = 0.8 * k; c.strokeStyle = rgba(BLUE, 0.2); c.stroke(brain);
    c.lineWidth = 0.6 * k; c.strokeStyle = rgba(BLUE, 0.13);
    for (const P of [M_CTX, M_HIP, ...M_CB]) c.stroke(poly(P));
    // tail, tapering, with faint rings
    for (let j = 2; j < M_TAIL.length; j += 2) {
      const f = j / M_TAIL.length;
      c.lineWidth = (2.4 - 1.9 * f) * k; c.strokeStyle = rgba(BLUE, 0.5 - 0.25 * f);
      c.beginPath(); c.moveTo(X(M_TAIL[j - 2]), Y(M_TAIL[j - 1])); c.lineTo(X(M_TAIL[j]), Y(M_TAIL[j + 1])); c.stroke();
    }
    // the outline: thin on the lit back, heavier underneath
    c.lineWidth = 1.2 * k; c.strokeStyle = rgba(BLUE, 0.7); c.stroke(body); c.stroke(ear);
    c.lineWidth = 2 * k; c.strokeStyle = rgba(BLUE, 0.35); c.stroke(poly(M_BODY.slice(150, 390)));
    c.lineWidth = 0.8 * k; c.strokeStyle = rgba(BLUE, 0.4); c.stroke(poly(M_EARIN));
    g = c.createRadialGradient(X(0.655), Y(0.06), 0, X(0.655), Y(0.06), 0.07 * L);
    g.addColorStop(0, rgba('255,214,170', 0.16)); g.addColorStop(1, rgba('255,214,170', 0));
    c.fillStyle = g; c.fill(poly(M_EARIN, true));
    for (const P of M_LIMB) { const p = poly(P, true); c.fillStyle = rgba(BLUE, 0.06); c.fill(p); c.lineWidth = 1 * k; c.strokeStyle = rgba(BLUE, 0.55); c.stroke(p); }
    c.lineWidth = 0.9 * k; c.strokeStyle = rgba(BLUE, 0.4);
    for (const P of M_FINE) c.stroke(poly(P));
    c.lineWidth = 0.6 * k; c.strokeStyle = rgba(BLUE, 0.35);
    for (const P of M_WHISK) c.stroke(poly(P));
    // eye with a highlight, and the nose
    const er = Math.max(1.6, 0.017 * L);
    c.fillStyle = rgba('8,20,46', 0.9); c.beginPath(); c.arc(X(0.875), Y(0.245), er, 0, TAU); c.fill();
    c.lineWidth = 0.9 * k; c.strokeStyle = rgba(BLUE, 0.75); c.stroke();
    c.fillStyle = rgba('255,255,255', 0.9); c.beginPath(); c.arc(X(0.875) + 0.35 * er, Y(0.245) - 0.35 * er, Math.max(0.6, 0.3 * er), 0, TAU); c.fill();
    c.fillStyle = rgba('255,214,170', 0.85); c.beginPath(); c.arc(X(0.996), Y(0.303), Math.max(1, 0.009 * L), 0, TAU); c.fill();
    // the probe: flex cable to a headstage, the base, and the shank down through the brain
    const px0 = X(PROBE_X), tip = Y(0.268), base = Y(-0.17), bw = 0.024 * L;
    c.lineWidth = 1.1 * k; c.strokeStyle = rgba(GOLD, 0.4);
    c.beginPath(); c.moveTo(px0, Y(-0.3)); c.bezierCurveTo(px0, Y(-0.4), X(PROBE_X - 0.12), Y(-0.36), X(PROBE_X - 0.16), Y(-0.47)); c.stroke();
    c.beginPath(); c.moveTo(px0 + 2.5, Y(-0.3)); c.bezierCurveTo(px0 + 2.5, Y(-0.41), X(PROBE_X - 0.11), Y(-0.37), X(PROBE_X - 0.15), Y(-0.48)); c.stroke();
    c.fillStyle = rgba(GOLD, 0.16); c.fillRect(px0 - bw, Y(-0.3), 2 * bw, base - Y(-0.3));
    c.lineWidth = 1 * k; c.strokeStyle = rgba(GOLD, 0.7); c.strokeRect(px0 - bw, Y(-0.3), 2 * bw, base - Y(-0.3));
    c.lineWidth = 0.6 * k; c.strokeStyle = rgba(GOLD, 0.35);
    for (let j = 1; j < 4; j++) { const y = Y(-0.3) + (base - Y(-0.3)) * j / 4; c.beginPath(); c.moveTo(px0 - bw * 0.6, y); c.lineTo(px0 + bw * 0.6, y); c.stroke(); }
    c.fillStyle = rgba(GOLD, 0.85);
    c.beginPath(); c.moveTo(px0 - 1.1, base); c.lineTo(px0 + 1.1, base); c.lineTo(px0 + 0.8, tip - 3); c.lineTo(px0, tip); c.lineTo(px0 - 0.8, tip - 3); c.closePath(); c.fill();
    // the cone of light to the enlarged shank
    const st = Y(SITE_T), sb = Y(SITE_B), x1 = xs - sw - 2, t1 = top - 0.45 * gap, b1 = bot + 0.2 * gap;
    g = c.createLinearGradient(px0, 0, x1, 0);
    g.addColorStop(0, rgba(GOLD, 0.09)); g.addColorStop(0.3, rgba(BLUE, 0.03)); g.addColorStop(1, rgba(BLUE, 0.022));
    c.fillStyle = g; c.beginPath(); c.moveTo(px0 + 2, st); c.lineTo(x1, t1); c.lineTo(x1, b1); c.lineTo(px0 + 2, sb); c.closePath(); c.fill();
    c.lineWidth = 0.7 * k; c.strokeStyle = rgba(BLUE, 0.13);
    c.beginPath(); c.moveTo(px0 + 2, st); c.lineTo(x1, t1); c.moveTo(px0 + 2, sb); c.lineTo(x1, b1); c.stroke();
    c.lineWidth = 0.8 * k; c.strokeStyle = rgba(GOLD, 0.5); c.strokeRect(px0 - 3, st, 6, sb - st);
    // the enlarged shank: a tapered strip with a staggered checkerboard of sites
    const sh = new Path2D();
    sh.moveTo(xs - sw, t1); sh.lineTo(xs - sw, bot - 0.1 * gap); sh.lineTo(xs, bot + 0.7 * gap); sh.lineTo(xs + sw, bot - 0.1 * gap); sh.lineTo(xs + sw, t1);
    g = c.createLinearGradient(xs - sw, 0, xs + sw, 0);
    g.addColorStop(0, rgba(GOLD, 0.05)); g.addColorStop(0.5, rgba(GOLD, 0.14)); g.addColorStop(1, rgba(GOLD, 0.05));
    c.fillStyle = g; c.fill(sh);
    c.lineWidth = 1 * k; c.strokeStyle = rgba(GOLD, 0.6); c.stroke(sh);
    const pitch = small ? 4.2 : 5, ss = small ? 1.3 : 1.6;
    c.fillStyle = rgba(GOLD, 0.28);
    for (let y = t1 + pitch, j = 0; y < bot - 0.15 * gap; y += pitch, j++) {
      const x = xs + (j % 2 ? 0.42 : -0.42) * sw;
      c.fillRect(x - ss / 2, y - ss / 2, ss, ss);
    }
  }
  function drawMouse(a) {
    const m = MOU;
    if (!mouseCv || mouseCv.width !== cv.width || mouseCv.height !== cv.height) paintMouse();
    ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.globalAlpha = a;
    ctx.drawImage(mouseCv, 0, 0);
    ctx.globalAlpha = 1; ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    // a site lights up as a spike leaves it
    const s = small ? 2.4 : 3;
    m.sites.forEach((y, r) => {
      const f = Math.exp(-(clock - rowHit[r]) * 10);
      if (f > 0.04) {
        const gr = ctx.createRadialGradient(m.xs, y, 0, m.xs, y, 4 * s);
        gr.addColorStop(0, 'rgba(255,228,150,' + (0.5 * f * a).toFixed(3) + ')'); gr.addColorStop(1, 'rgba(255,228,150,0)');
        ctx.fillStyle = gr; ctx.fillRect(m.xs - 4 * s, y - 4 * s, 8 * s, 8 * s);
      }
      ctx.fillStyle = 'rgba(' + (f > 0.05 ? '255,232,160' : GOLD) + ',' + ((0.55 + 0.45 * f) * a).toFixed(3) + ')';
      ctx.fillRect(m.xs - s / 2, y - s / 2, s, s);
    });
  }

  // ------------------------------------------------------------------ 3. brain and EEG traces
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

  // ------------------------------------------------------------------ 4. fMRI slice and image decoding
  // The axial slice z = +12 mm of the MNI template (front at the top, left on the left) as a
  // lattice of voxels whose brightness is the T1 intensity, so grey matter, white matter and
  // the ventricles read as on a scan. The visual cortex at the back lights up in gold; gold
  // particles stream from it to a frame on the right, where a picture (Chelsea the cat, CC0,
  // docs/hero-image.js) is decoded: its pixels start as noise and settle into the image.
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
  const PIC = (() => {
    const d = window.HERO_IMAGE;
    if (!d) return null;
    const v = new Float32Array(d.w * d.h);
    for (let k = 0; k < v.length; k++) v[k] = b64(d.img[k]) / 63;
    return { w: d.w, h: d.h, v };
  })();
  let fmriImg = null, fmriRect = null, picRect = null, picSharp = null, picSoft = null, picNoise = null, picNoiseT = -1;
  let fmT0 = 0, fSx, fSy, fTx, fTy, fCx, fCy, fR, DNET = null;
  const SPD = 0.3;   // the streams cover their route at this fraction per second
  const fmTime = () => clock - fmT0;
  function bil(A, x, y, w = FM.w, h = FM.h) {   // bilinear sample of a grid, in cells
    if (x < 0 || y < 0 || x > w - 1 || y > h - 1) return 0;
    const i = Math.min(w - 2, Math.floor(x)), j = Math.min(h - 2, Math.floor(y)), u = x - i, v = y - j;
    return (A[j * w + i] * (1 - u) + A[j * w + i + 1] * u) * (1 - v) + (A[(j + 1) * w + i] * (1 - u) + A[(j + 1) * w + i + 1] * u) * v;
  }
  function tinted(w, h, val) {   // a canvas of the given size, light blue with opacity from val(k)
    const c = document.createElement('canvas'); c.width = w; c.height = h;
    const g2 = c.getContext('2d'), id = g2.createImageData(w, h);
    for (let k = 0; k < w * h; k++) { id.data[4 * k] = 201; id.data[4 * k + 1] = 218; id.data[4 * k + 2] = 238; id.data[4 * k + 3] = Math.round(255 * clamp(val(k))); }
    g2.putImageData(id, 0, 0);
    return c;
  }
  let stimRect = null, eyes = null, vpath = null;
  function makeFMRI(blue, golds) {
    if (!FM || !PIC) { blue.concat(golds).forEach(i => { mX[i] = G.cx; mY[i] = G.cy; mB[i] = 0; mBlob[i] = -1; }); return; }
    // the picture that is seen, above; the eyes and the axial slice below it; the decoded picture on the right
    const asp = PIC.h / PIC.w;
    // on a phone the band is short: the seen picture goes to the upper left, the slice beside it
    const sw = (small ? 0.24 : 0.3) * G.w, sh = sw * asp;
    const scx = G.l + (small ? 0.46 : 0.27) * G.w;
    stimRect = small ? [G.l, G.t + 12, sw, sh] : [scx - sw / 2, G.t + 0.03 * G.h, sw, sh];
    const hp = small ? 0.8 * G.h : Math.min(0.5 * G.h, (G.b - (stimRect[1] + sh) - 0.08 * G.h) * 0.98), cell = hp / FM.h;
    const y0 = G.b - hp - 0.02 * G.h, x0 = scx - 0.5 * FM.w * cell, wS = FM.w * cell;
    // the recovered picture: the same size as the seen one, level with it, on the right
    const dw = sw, dh = sh, pcx = small ? G.r - dw / 2 : G.l + 0.77 * G.w;
    picRect = [pcx - dw / 2, stimRect[1], dw, dh];
    // under it the decoding network, from a few inputs (the response of the visual cortex) widening
    // layer by layer up to the pixels; a set of routes through it carries the streams
    const cnt = small ? [3, 4, 6, 7] : [3, 5, 7, 9], nL = cnt.length;
    const yTop = picRect[1] + dh + (small ? 0.1 : 0.1) * G.h, yBot = G.t + (small ? 0.9 : 0.84) * G.h;
    const layers = cnt.map((n, L) => {
      const y = yBot + (yTop - yBot) * L / (nL - 1), span = dw * (0.3 + 0.62 * L / (nL - 1));
      return Array.from({ length: n }, (_, k) => [pcx + (k / (n - 1) - 0.5) * span, y]);
    });
    const routes = [], red = layers.slice(1).map(() => new Set());
    for (let q = 0; q < (small ? 28 : 40); q++) {
      let k = Math.floor(rng() * cnt[0]), pos = k / (cnt[0] - 1);
      const ks = [k];
      for (let L = 1; L < nL; L++) {
        const k2 = Math.round(clamp(pos + (rng() - 0.5) * 0.7) * (cnt[L] - 1));
        red[L - 1].add(k * 64 + k2); k = k2; pos = k / (cnt[L] - 1); ks.push(k);
      }
      const pts = ks.map((k, L) => layers[L][k]), seg = [];
      for (let m = 1; m < nL; m++) seg.push(Math.hypot(pts[m][0] - pts[m - 1][0], pts[m][1] - pts[m - 1][1]));
      routes.push({ pts, seg, len: seg.reduce((x, y) => x + y, 0) });
    }
    DNET = { layers, routes, r: small ? 2.6 : 4, red: red.map(S => [...S].map(c => [c >> 6, c & 63])), fr: new Array(nL).fill(0), tOut: 6 };
    // the eyes in front of the brain, and the visual pathway drawn over the slice
    const er = Math.max(7, 0.065 * wS), ye = y0 - 0.2 * er, ex = 0.17 * wS;
    eyes = [[scx - ex, ye, er], [scx + ex, ye, er]];
    const P = (u, v) => [x0 + u * wS, y0 + v * hp];
    const chi = P(0.5, 0.2), lgn = [P(0.36, 0.5), P(0.64, 0.5)], v1 = [P(0.44, 0.94), P(0.56, 0.94)];
    vpath = [];
    for (let e = 0; e < 2; e++) for (let side = 0; side < 2; side++) {
      const E = eyes[e], back = [E[0], E[1] + E[2]];
      vpath.push({ pts: [back, [back[0] + (chi[0] - back[0]) * 0.55, back[1] + (chi[1] - back[1]) * 0.45], chi,
        [chi[0] + (lgn[side][0] - chi[0]) * 0.5, chi[1] + (lgn[side][1] - chi[1]) * 0.3], lgn[side],
        [lgn[side][0] + (side ? 0.07 : -0.07) * wS, lgn[side][1] + 0.24 * hp], v1[side]], crossed: e !== side });
    }
    // one lattice step everywhere, so that voxels and pixels are the same size
    const nb = blue.length;
    const lattice = (R, d) => {
      const out = [], nx = Math.max(2, Math.round(R[2] / d)), ny = Math.max(2, Math.round(R[3] / d));
      for (let j = 0; j < ny; j++) for (let q = 0; q < nx; q++) {
        const u = (q + 0.5) / nx, v = (j + 0.5) / ny;
        out.push([R[0] + u * R[2], R[1] + v * R[3], bil(PIC.v, u * (PIC.w - 1), v * (PIC.h - 1), PIC.w, PIC.h)]);
      }
      return out;
    };
    let st = Math.sqrt((FM.area + (sw * sh + dw * dh) / (cell * cell)) / nb), pts = [], pix = [], stim = [];
    for (let it = 0; it < 20; it++) {
      pts = [];
      for (let y = 0; y <= FM.h - 1; y += st) for (let x = 0; x <= FM.w - 1; x += st) {
        const v = bil(FM.img, x, y);
        if (v > 0.08) pts.push([x, y, v, bil(FM.act, x, y), FM.grp[Math.round(y) * FM.w + Math.round(x)]]);
      }
      pix = lattice(picRect, st * cell); stim = lattice(stimRect, st * cell);
      const tot = pts.length + pix.length + stim.length;
      if (tot > nb) st *= 1.01; else if (tot < nb * 0.97) st *= 0.995; else break;
    }
    DOT[FMRI] = clamp(st * cell * 0.5, 1.4, 4.4);
    fmriImg = tinted(FM.w, FM.h, k => Math.pow(clamp((FM.img[k] - 0.2) / 0.74), 1.8));
    fmriRect = [x0 - 0.5 * cell, y0 - 0.5 * cell, FM.w * cell, FM.h * cell];
    picSharp = tinted(PIC.w, PIC.h, k => Math.pow(PIC.v[k], 1.6));
    const pw2 = Math.max(4, Math.round(PIC.w / 12)), ph2 = Math.max(3, Math.round(PIC.h / 12));
    picSoft = document.createElement('canvas'); picSoft.width = pw2; picSoft.height = ph2;
    const g3 = picSoft.getContext('2d'); g3.imageSmoothingEnabled = true; g3.drawImage(picSharp, 0, 0, pw2, ph2);
    picNoise = document.createElement('canvas'); picNoise.width = Math.round(PIC.w / 3); picNoise.height = Math.round(PIC.h / 3); picNoiseT = -1;
    // gold: the visual cortex (the activation group lying furthest back), then streams from it
    const gy = [0, 0, 0], gn = [0, 0, 0];
    for (const p of pts) if (p[3] > 0.18 && p[4] >= 0 && p[4] < 3) { gy[p[4]] += p[1]; gn[p[4]]++; }
    const vis = [0, 1, 2].reduce((b, g) => (gn[g] && gy[g] / gn[g] > (gn[b] ? gy[b] / gn[b] : -1) ? g : b), 0);
    const v1v = pts.filter(p => p[4] === vis && p[3] > 0.18);
    blue.forEach((i, k) => {
      const n1 = pts.length, n2 = n1 + pix.length, n3 = n2 + stim.length;
      if (k < n1) {
        const p = pts[k], t = clamp((p[2] - 0.2) / 0.74);
        mX[i] = x0 + p[0] * cell; mY[i] = y0 + p[1] * cell; mBlob[i] = -1;
        mB[i] = Math.pow(t, 2) * (1 - 0.85 * (p[4] === vis ? clamp(p[3] * 1.6) : 0));
      } else if (k < n2) { const p = pix[k - n1]; mX[i] = p[0]; mY[i] = p[1]; mBlob[i] = -2; mB[i] = Math.pow(p[2], 1.6); }
      else if (k < n3) { const p = stim[k - n2]; mX[i] = p[0]; mY[i] = p[1]; mBlob[i] = -4; mB[i] = Math.pow(p[2], 1.6); }
      else { mX[i] = picRect[0] + rng() * dw; mY[i] = picRect[1] + rng() * dh; mBlob[i] = -2; mB[i] = 0; }
    });
    const nAct = Math.min(v1v.length, Math.round(golds.length * 0.4)), frSum = new Array(nL).fill(0);
    let nStr = 0;
    golds.forEach((i, j) => {
      const p = v1v.length ? v1v[j % v1v.length] : pts[0];
      const sx = x0 + p[0] * cell, sy = y0 + p[1] * cell;
      if (j < nAct) { mX[i] = sx; mY[i] = sy; mBlob[i] = 0; mB[i] = Math.pow(p[3], 0.6); return; }
      // a stream particle: from a voxel of the visual cortex along an arc into the network, through
      // it along one of the routes, and out of its last layer to a pixel of the recovered picture
      const R = routes[j % routes.length], a0 = R.pts[0], e = R.pts[nL - 1];
      const tx = clamp(e[0] + (rng() - 0.5) * 0.3 * dw, picRect[0] + 0.04 * dw, picRect[0] + 0.96 * dw), ty = picRect[1] + (0.05 + 0.9 * rng()) * dh;
      fSx[i] = sx; fSy[i] = sy; fTx[i] = tx; fTy[i] = ty; fR[i] = j % routes.length;
      fCx[i] = sx + 0.5 * (a0[0] - sx); fCy[i] = Math.max(sy, a0[1]) + (0.03 + 0.05 * rng()) * G.h;
      mX[i] = sx; mY[i] = sy; mBlob[i] = -3; mB[i] = rng();
      // where along its whole route this particle reaches each layer
      const L0 = 1.15 * Math.hypot(a0[0] - sx, a0[1] - sy), tot = L0 + R.len + Math.hypot(tx - e[0], ty - e[1]);
      let c = L0;
      for (let L = 0; L < nL; L++) { frSum[L] += c / tot; if (L < nL - 1) c += R.seg[L]; }
      nStr++;
    });
    if (nStr) DNET.fr = frSum.map(v => v / nStr);
    DNET.tOut = 3.6 + DNET.fr[nL - 1] / SPD;   // when the front of the streams leaves the network
  }
  // the time course after arriving: the eyes take in the picture, the signal runs to the visual
  // cortex, which responds; the streams carry the response out, and the picture is recovered from it
  const picSeen = t => smooth(1.6, 2.6, t);
  const pathOn = t => smooth(2.2, 2.8, t) * (1 - 0.6 * smooth(5.5, 7, t));
  const v1On = t => ease(clamp((t - 3.2) / 1.2));
  // the streams leave the cortex at 3.6 s as a front that moves at SPD; behind it they stay lit
  const front = t => (t - 3.6) * SPD, streamFade = t => 1 - smooth(9.6, 10.6, t);
  const decoded = t => ease(clamp((t - DNET.tOut + 0.4) / 2.6));
  function fmriAt(i, out) {
    const t = fmTime(), b = mBlob[i];
    if (b === -3) {   // stream: an arc into the network, along a route through it, then up to a pixel
      const R = DNET.routes[fR[i]], P = R.pts, n = P.length, r = DNET.r;
      const jx = (frac(Math.sin(i * 91.7) * 43758.5) - 0.5) * 1.8 * r, jy = (frac(Math.sin(i * 47.3) * 24634.6) - 0.5) * 1.8 * r;
      const sx = fSx[i], sy = fSy[i], ax0 = P[0][0] + jx, ay0 = P[0][1] + jy, ex = P[n - 1][0] + jx, ey = P[n - 1][1] + jy;
      const L0 = 1.15 * Math.hypot(ax0 - sx, ay0 - sy), L3 = Math.hypot(fTx[i] - ex, fTy[i] - ey);
      const f = frac(mB[i] + SPD * clock);
      let d = f * (L0 + R.len + L3);
      if (d < L0) {
        const u = d / L0, w = 1 - u;
        out[0] = w * w * sx + 2 * w * u * fCx[i] + u * u * ax0;
        out[1] = w * w * sy + 2 * w * u * fCy[i] + u * u * ay0;
      } else if ((d -= L0) < R.len) {
        let k = 0;
        while (k < n - 2 && d > R.seg[k]) { d -= R.seg[k]; k++; }
        const u = R.seg[k] ? Math.min(1, d / R.seg[k]) : 0;
        out[0] = P[k][0] + (P[k + 1][0] - P[k][0]) * u + jx; out[1] = P[k][1] + (P[k + 1][1] - P[k][1]) * u + jy;
      } else {
        const u = L3 ? (d - R.len) / L3 : 1;
        out[0] = ex + (fTx[i] - ex) * u; out[1] = ey + (fTy[i] - ey) * u;
      }
      out[2] = 0.9 * clamp((front(t) - f) / 0.05) * streamFade(t) * Math.min(1, f / 0.05, (1 - f) / 0.06);
      return;
    }
    out[0] = mX[i]; out[1] = mY[i];
    if (b === -1) out[2] = mB[i] * (0.9 + 0.1 * Math.sin(0.7 * clock + mX[i] * 0.03 + mY[i] * 0.021));
    else if (b === -4) out[2] = mB[i];
    else if (b === -2) {   // a pixel of the decoded picture: noise that settles into the image
      const p = decoded(t), h = frac(Math.sin(i * 12.9898 + Math.floor(clock * 7) * 78.233) * 43758.5453);
      out[2] = (1 - p) * 0.5 * h * h + p * mB[i];
    } else out[2] = mB[i] * (0.25 + 0.75 * v1On(t));
  }
  function frameMarks(x, y, w, h, al, gold) {
    ctx.lineWidth = 1; ctx.strokeStyle = 'rgba(' + BLUE + ',' + (0.18 * al).toFixed(3) + ')';
    ctx.strokeRect(x - 6, y - 6, w + 12, h + 12);
    if (!gold) return;
    const c = Math.min(18, 0.12 * w);
    ctx.lineWidth = 1.4; ctx.strokeStyle = 'rgba(' + GOLD + ',' + (gold * al).toFixed(3) + ')';
    ctx.beginPath();
    for (const [cx, cy, sx, sy] of [[x - 6, y - 6, 1, 1], [x + w + 6, y - 6, -1, 1], [x - 6, y + h + 6, 1, -1], [x + w + 6, y + h + 6, -1, -1]]) {
      ctx.moveTo(cx + sx * c, cy); ctx.lineTo(cx, cy); ctx.lineTo(cx, cy + sy * c);
    }
    ctx.stroke();
  }
  function pathPoint(pts, f, out) {   // a point at fraction f along a polyline
    let L = 0; const seg = [];
    for (let k = 1; k < pts.length; k++) { const l = Math.hypot(pts[k][0] - pts[k - 1][0], pts[k][1] - pts[k - 1][1]); seg.push(l); L += l; }
    let s = f * L, k = 0;
    while (k < seg.length - 1 && s > seg[k]) { s -= seg[k]; k++; }
    const u = seg[k] ? s / seg[k] : 0;
    out[0] = pts[k][0] + (pts[k + 1][0] - pts[k][0]) * u; out[1] = pts[k][1] + (pts[k + 1][1] - pts[k][1]) * u;
  }
  function drawDecoder(t, a) {
    // the decoding network: all its connections faint; the ones the streams use turn gold as the
    // front passes, and each layer lights when the front reaches it
    const D = DNET, Ls = D.layers, r = D.r, g = front(t), fd = 0.3 + 0.7 * streamFade(t), nL = Ls.length;
    const lay = L => clamp((g - D.fr[L]) / 0.06) * fd;
    const seg = (p, q) => {   // a connection from rim to rim
      const dx = q[0] - p[0], dy = q[1] - p[1], l = Math.hypot(dx, dy) || 1, ux = dx / l * (r + 1), uy = dy / l * (r + 1);
      ctx.moveTo(p[0] + ux, p[1] + uy); ctx.lineTo(q[0] - ux, q[1] - uy);
    };
    // a fan of light from the last layer into the recovered picture
    const top = Ls[nL - 1], [x, y, w, h] = picRect, lo = lay(nL - 1);
    const gr = ctx.createLinearGradient(0, top[0][1], 0, y + h);
    gr.addColorStop(0, 'rgba(' + BLUE + ',' + ((0.03 + 0.05 * lo) * a).toFixed(3) + ')'); gr.addColorStop(1, 'rgba(' + BLUE + ',' + ((0.05 + 0.08 * lo) * a).toFixed(3) + ')');
    ctx.fillStyle = gr; ctx.beginPath();
    ctx.moveTo(top[0][0] - r, top[0][1]); ctx.lineTo(top[top.length - 1][0] + r, top[0][1]);
    ctx.lineTo(x + w - 4, y + h + 5); ctx.lineTo(x + 4, y + h + 5); ctx.closePath(); ctx.fill();
    ctx.lineWidth = 0.6; ctx.strokeStyle = 'rgba(' + BLUE + ',' + (0.13 * a).toFixed(3) + ')';
    ctx.beginPath();
    for (let L = 0; L < nL - 1; L++) for (const p of Ls[L]) for (const q of Ls[L + 1]) seg(p, q);
    ctx.stroke();
    ctx.lineWidth = 1;
    for (let L = 0; L < nL - 1; L++) {
      const on = clamp((g - D.fr[L]) / Math.max(0.02, D.fr[L + 1] - D.fr[L])) * fd;
      if (on < 0.01) continue;
      ctx.strokeStyle = 'rgba(' + GOLD + ',' + (0.32 * on * a).toFixed(3) + ')';
      ctx.beginPath(); for (const [k1, k2] of D.red[L]) seg(Ls[L][k1], Ls[L + 1][k2]); ctx.stroke();
    }
    Ls.forEach((row, L) => {
      const v = lay(L);
      row.forEach((n, k) => {
        const fl = 0.55 + 0.45 * Math.sin(2.1 * clock + 1.7 * k + 2.3 * L);
        if (v > 0.01) glowDot(n[0], n[1], 4 * r, v * fl, a);
        ctx.beginPath(); ctx.arc(n[0], n[1], r, 0, TAU);
        ctx.fillStyle = 'rgba(' + GOLD + ',' + (0.75 * v * fl * a).toFixed(3) + ')'; ctx.fill();
        ctx.lineWidth = 1; ctx.strokeStyle = 'rgba(' + BLUE + ',' + ((0.45 + 0.2 * v) * a).toFixed(3) + ')'; ctx.stroke();
      });
    });
    // captions: what is seen, the decoder, and what is recovered
    const [sx, sy, sw] = stimRect, cy = sy - (small ? 10 : 14), b0 = Ls[0];
    caption('seen', sx + sw / 2, cy, 0.45 * a);
    caption(small ? 'decoded' : 'decoded from fMRI', x + w / 2, cy, 0.45 * a);
    if (!small) caption('decoder', b0[b0.length - 1][0] + r + 46, b0[0][1], 0.42 * a);
  }
  function drawDecode(a) {
    const t = fmTime(), p = decoded(t), sn = picSeen(t), [x, y, w, h] = picRect, [sx, sy, sw, sh] = stimRect;
    // the picture that is seen
    ctx.imageSmoothingEnabled = true;
    ctx.globalAlpha = a * 0.6; ctx.drawImage(picSharp, sx, sy, sw, sh); ctx.globalAlpha = 1;
    frameMarks(sx, sy, sw, sh, a, 0);
    // light from the picture into each eye
    for (const [ex, ey, er] of eyes) {
      const g = ctx.createLinearGradient(0, sy + sh, 0, ey - er);
      g.addColorStop(0, 'rgba(' + BLUE + ',' + (0.1 * sn * a).toFixed(3) + ')'); g.addColorStop(1, 'rgba(' + BLUE + ',' + (0.02 * sn * a).toFixed(3) + ')');
      ctx.fillStyle = g; ctx.beginPath();
      if (ey - er > sy + sh + 20) { ctx.moveTo(sx + 4, sy + sh + 5); ctx.lineTo(sx + sw - 4, sy + sh + 5); }
      else { ctx.moveTo(sx + sw + 5, sy + 4); ctx.lineTo(sx + sw + 5, sy + sh - 4); }   // the picture beside the eyes, on a phone
      ctx.lineTo(ex, ey - er * 0.8); ctx.closePath(); ctx.fill();
    }
    // the eyes: eyeball, cornea, iris and pupil facing the picture, and a glint
    ctx.lineWidth = 1;
    for (const [ex, ey, er] of eyes) {
      ctx.fillStyle = 'rgba(' + BLUE + ',' + (0.07 * a).toFixed(3) + ')';
      ctx.beginPath(); ctx.arc(ex, ey, er, 0, TAU); ctx.fill();
      ctx.strokeStyle = 'rgba(' + BLUE + ',' + (0.6 * a).toFixed(3) + ')'; ctx.stroke();
      ctx.beginPath(); ctx.arc(ex, ey - 0.35 * er, 0.75 * er, Math.PI * 1.15, Math.PI * 1.85); ctx.stroke();
      ctx.fillStyle = 'rgba(' + BLUE + ',' + (0.55 * a).toFixed(3) + ')';
      ctx.beginPath(); ctx.ellipse(ex, ey - 0.72 * er, 0.42 * er, 0.16 * er, 0, 0, TAU); ctx.fill();
      ctx.fillStyle = 'rgba(8,20,46,' + (0.9 * a).toFixed(3) + ')';
      ctx.beginPath(); ctx.ellipse(ex, ey - 0.74 * er, 0.18 * er, 0.09 * er, 0, 0, TAU); ctx.fill();
      ctx.fillStyle = 'rgba(255,236,190,' + ((0.4 + 0.5 * sn) * a).toFixed(3) + ')';
      ctx.beginPath(); ctx.arc(ex + 0.25 * er, ey - 0.8 * er, Math.max(0.8, 0.07 * er), 0, TAU); ctx.fill();
    }
    // the visual pathway: optic nerves, chiasm, tracts, radiations; pulses run along it
    const po = pathOn(t);
    ctx.lineWidth = 1; ctx.strokeStyle = 'rgba(' + GOLD + ',' + ((0.14 + 0.2 * po) * a).toFixed(3) + ')';
    ctx.beginPath();
    for (const r of vpath) { ctx.moveTo(r.pts[0][0], r.pts[0][1]); for (let k = 1; k < r.pts.length; k++) ctx.lineTo(r.pts[k][0], r.pts[k][1]); }
    ctx.stroke();
    if (po > 0.02) {
      const q = [0, 0];
      vpath.forEach((r, n) => { for (let m = 0; m < 3; m++) {
        const f = frac(0.55 * clock + m / 3 + n * 0.13);
        pathPoint(r.pts, f, q);
        const gr = ctx.createRadialGradient(q[0], q[1], 0, q[0], q[1], 7);
        gr.addColorStop(0, 'rgba(255,228,150,' + (0.7 * po * a).toFixed(3) + ')'); gr.addColorStop(1, 'rgba(255,228,150,0)');
        ctx.fillStyle = gr; ctx.fillRect(q[0] - 7, q[1] - 7, 14, 14);
      } });
    }
    drawDecoder(t, a);
    // the decoded picture: noise that settles into the same image
    if (picNoiseT !== Math.floor(clock * 7)) {
      picNoiseT = Math.floor(clock * 7);
      const g2 = picNoise.getContext('2d'), id = g2.createImageData(picNoise.width, picNoise.height);
      for (let k = 0; k < picNoise.width * picNoise.height; k++) { id.data[4 * k] = 201; id.data[4 * k + 1] = 218; id.data[4 * k + 2] = 238; id.data[4 * k + 3] = Math.floor(255 * Math.random() ** 2); }
      g2.putImageData(id, 0, 0);
    }
    ctx.imageSmoothingEnabled = false;
    ctx.globalAlpha = a * 0.3 * (1 - p); ctx.drawImage(picNoise, x, y, w, h);
    ctx.imageSmoothingEnabled = true;
    ctx.globalAlpha = a * 0.5 * Math.sin(Math.PI * Math.min(1, p * 1.4)); ctx.drawImage(picSoft, x, y, w, h);
    ctx.globalAlpha = a * 0.6 * Math.pow(p, 1.6); ctx.drawImage(picSharp, x, y, w, h);
    ctx.globalAlpha = 1;
    frameMarks(x, y, w, h, a, 0.35 + 0.45 * p);
  }

  // ------------------------------------------------------------------ 5. neural network: features with meanings
  // An attribution graph in the manner of transcoder-based circuit tracing: a vision model reads a
  // picture (the cat decoded in the scene before) as patches; a transcoder, a sparse autoencoder that
  // stands in for one of its layers, explains it through features, of which only a few are active.
  // Each active feature is named for what it responds to (eyes, nose, whiskers, ...); its patches
  // light up and feed it, and the features feed a "cat face" feature, which drives the output "cat".
  // The labels and patches are illustrative, chosen by hand, not read out of a trained model.
  let NNL = null, nFt, nnT0 = 0;
  const nnTime = () => clock - nnT0;
  const SEM = [   // name, row in the first feature column, order of lighting, patch test on (u, v) in the picture
    ['tabby stripes', 2, 1, (u, v) => u > 0.42 && u < 0.72 && v < 0.3],
    ['eyes', 5, 0, (u, v) => ((u - 0.3) / 0.12) ** 2 + ((v - 0.36) / 0.13) ** 2 < 1 || ((u - 0.76) / 0.11) ** 2 + ((v - 0.45) / 0.12) ** 2 < 1],
    ['fur', 8, 4, (u, v) => (u < 0.18 && v > 0.3 && v < 0.7) || (u > 0.86 && v > 0.45 && v < 0.75)],
    ['nose', 11, 2, (u, v) => ((u - 0.58) / 0.1) ** 2 + ((v - 0.82) / 0.1) ** 2 < 1],
    ['whiskers', 13, 3, (u, v) => ((u < 0.42 && v > 0.74) || (u > 0.72 && v > 0.8)) && ((u - 0.58) / 0.1) ** 2 + ((v - 0.82) / 0.1) ** 2 >= 1],
  ];
  function makeNN(blue, golds) {
    if (!PIC) return;
    const asp = PIC.h / PIC.w, n1 = small ? 10 : 16, n2 = small ? 5 : 7;
    const iw = (small ? 0.36 : 0.36) * G.w, ih = iw * asp, cols = 10, rows = 8;
    const img = [G.l + (small ? 0.01 : 0.02) * G.w, G.cy - ih / 2, iw, ih];
    const x1 = G.l + (small ? 0.52 : 0.54) * G.w, x2 = G.l + (small ? 0.78 : 0.78) * G.w, x3 = G.l + (small ? 0.94 : 0.95) * G.w;
    const span = (small ? 0.84 : 0.8) * G.h, r1 = small ? 3.2 : 4.2, r2 = small ? 4.5 : 6;
    const c1 = Array.from({ length: n1 }, (_, j) => [x1, G.cy + (j - (n1 - 1) / 2) * span / (n1 - 1), r1]);
    const c2 = Array.from({ length: n2 }, (_, j) => [x2, G.cy + (j - (n2 - 1) / 2) * span * 0.62 / (n2 - 1), r2]);
    const face = Math.floor(n2 / 2), outP = [x3, G.cy];
    const patches = [];
    for (let j = 0; j < rows; j++) for (let q = 0; q < cols; q++) {
      const u = (q + 0.5) / cols, v = (j + 0.5) / rows;
      patches.push({ u, v, x: img[0] + u * iw, y: img[1] + v * ih });
    }
    const sem = SEM.map(([name, row, order, test]) => {
      const node = c1[Math.min(n1 - 1, Math.round(row * (n1 - 1) / 15))];
      return { name, node, order, ps: patches.filter(p => test(p.u, p.v)).slice(0, 9) };
    });
    NNL = { img, cols, rows, c1, c2, face, outP, sem, r1, r2, w: iw, h: ih,
      noise: c1.map(() => [rng(), 0.6 + 1.2 * rng()]).concat(c2.map(() => [rng(), 0.6 + 1.2 * rng()])) };
    const along = (i, ax, ay, bx, by, w, j) => { nRing[i] = 0; nAx[i] = ax; nAy[i] = ay; nBx[i] = bx; nBy[i] = by; nW[i] = w; nS[i] = rng(); nFt[i] = j; };
    const ring = (i, nd, k, K) => { nRing[i] = 1; nAx[i] = nd[0]; nAy[i] = nd[1]; nS[i] = k / K; nW[i] = nd[2]; nBx[i] = 0; nBy[i] = 0; nFt[i] = 255; };
    // blue: the picture as a lattice of pixels, rings for the features, then faint traffic on other edges
    const K = small ? 8 : 10, nodes = c1.concat(c2), slots = [];
    for (const nd of nodes) for (let q = 0; q < K; q++) slots.push([nd, q, K]);
    const nPix = Math.round(blue.length * 0.5), d = Math.sqrt(iw * ih / nPix), nx = Math.max(2, Math.round(iw / d)), ny = Math.max(2, Math.round(ih / d));
    blue.forEach((i, k) => {
      if (k < nx * ny) {
        const q = k % nx, j = Math.floor(k / nx), u = (q + 0.5) / nx, v = (j + 0.5) / ny;
        nRing[i] = 2; nAx[i] = img[0] + u * iw; nAy[i] = img[1] + v * ih; nW[i] = Math.pow(bil(PIC.v, u * (PIC.w - 1), v * (PIC.h - 1), PIC.w, PIC.h), 1.6); nFt[i] = 255;
      } else if (k - nx * ny < slots.length) { const [nd, q, n] = slots[k - nx * ny]; ring(i, nd, q, n); }
      else {
        if (rng() < 0.6) { const p = patches[Math.floor(rng() * patches.length)], b = c1[Math.floor(rng() * n1)]; along(i, img[0] + iw + 4, p.y, b[0] - b[2], b[1], 0.22, 255); }
        else { const a = c1[Math.floor(rng() * n1)], b = c2[Math.floor(rng() * n2)]; along(i, a[0] + a[2], a[1], b[0] - b[2], b[1], 0.22, 255); }
      }
    });
    // gold: patches into their feature, features into "cat face", and "cat face" into the output
    const edges = [];
    sem.forEach((s, j) => {
      for (const p of s.ps) edges.push([p.x, p.y, s.node[0] - s.node[2], s.node[1], j]);
      edges.push([s.node[0] + s.node[2], s.node[1], c2[face][0] - c2[face][2], c2[face][1], j], [s.node[0] + s.node[2], s.node[1], c2[face][0] - c2[face][2], c2[face][1], j]);
    });
    for (let m = 0; m < 6; m++) edges.push([c2[face][0] + c2[face][2], c2[face][1], outP[0] - 22, outP[1], 5]);
    golds.forEach((i, j) => { const e = edges[j % edges.length]; along(i, e[0], e[1], e[2], e[3], 1, e[4]); });
  }
  // when each feature lights, counted from the arrival of the particles
  const semOn = j => ease(clamp((nnTime() - 2.7 - 0.65 * (j < 5 ? NNL.sem[j].order : 5.4)) / 0.6));
  const faceOn = () => ease(clamp((nnTime() - 6.2) / 0.6)), outOn = () => ease(clamp((nnTime() - 7) / 0.6));
  function nnAt(i, out) {
    const r = nRing[i];
    if (r === 2) { out[0] = nAx[i]; out[1] = nAy[i]; out[2] = nW[i]; return; }
    if (r === 1) {
      const a = TAU * nS[i] + 0.25 * clock;
      out[0] = nAx[i] + nW[i] * Math.cos(a); out[1] = nAy[i] + nW[i] * Math.sin(a);
      out[2] = 0.5;
      return;
    }
    const j = nFt[i], f = frac(nS[i] + (j === 255 ? 0.18 : 0.36) * clock);
    out[0] = nAx[i] + (nBx[i] - nAx[i]) * f; out[1] = nAy[i] + (nBy[i] - nAy[i]) * f;
    const on = j === 255 ? 1 : j === 5 ? outOn() : semOn(j);
    out[2] = nW[i] * on * Math.pow(Math.sin(Math.PI * f), 0.6);
  }
  function label(text, x, y, al, size, align, gold) {
    ctx.font = (gold ? '600 ' : '500 ') + size + 'px "Source Sans 3", "Source Sans Pro", sans-serif';
    ctx.textAlign = align; ctx.textBaseline = 'middle';
    ctx.fillStyle = 'rgba(' + (gold ? '255,226,150' : BLUE) + ',' + al.toFixed(3) + ')';
    ctx.fillText(text, x, y);
  }
  function caption(text, x, y, al) {
    ctx.font = '600 ' + (small ? 8.5 : 10) + 'px "Source Sans 3", "Source Sans Pro", sans-serif';
    ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    if ('letterSpacing' in ctx) ctx.letterSpacing = '1.5px';
    ctx.fillStyle = 'rgba(' + BLUE + ',' + al.toFixed(3) + ')';
    ctx.fillText(text.toUpperCase(), x, y);
    if ('letterSpacing' in ctx) ctx.letterSpacing = '0px';
  }
  function glowDot(x, y, r, v, a) {
    const gr = ctx.createRadialGradient(x, y, 0, x, y, r);
    gr.addColorStop(0, 'rgba(255,228,150,' + (0.5 * v * a).toFixed(3) + ')'); gr.addColorStop(1, 'rgba(255,228,150,0)');
    ctx.fillStyle = gr; ctx.fillRect(x - r, y - r, 2 * r, 2 * r);
  }
  function drawNN(a) {
    const L = NNL, [ix, iy, iw, ih] = L.img, fs = small ? 9.5 : 12;
    // the picture and its patch grid
    if (picSharp) { ctx.imageSmoothingEnabled = true; ctx.globalAlpha = 0.4 * a; ctx.drawImage(picSharp, ix, iy, iw, ih); ctx.globalAlpha = 1; }
    ctx.lineWidth = 0.6; ctx.strokeStyle = 'rgba(' + BLUE + ',' + (0.16 * a).toFixed(3) + ')';
    ctx.beginPath();
    for (let q = 0; q <= L.cols; q++) { const x = ix + q * iw / L.cols; ctx.moveTo(x, iy); ctx.lineTo(x, iy + ih); }
    for (let j = 0; j <= L.rows; j++) { const y = iy + j * ih / L.rows; ctx.moveTo(ix, y); ctx.lineTo(ix + iw, y); }
    ctx.stroke();
    // captions over the columns
    const cy = Math.max(G.t - 4, L.c1[0][1] - (small ? 22 : 34));
    caption('image patches', ix + iw / 2, Math.min(cy, iy - 18), 0.45 * a);
    caption('transcoder features', L.c1[0][0], cy, 0.45 * a);
    caption('output', L.outP[0], L.outP[1] - (small ? 26 : 34), 0.45 * a);
    // the features: faint rings that flicker; the named ones light, with their patches and edges
    const pw = iw / L.cols, ph = ih / L.rows, all = L.c1.concat(L.c2);
    all.forEach((n, k) => {
      const [ph0, sp] = L.noise[k], fl = 0.12 * Math.max(0, Math.sin(TAU * (sp * clock + ph0)));
      ctx.beginPath(); ctx.arc(n[0], n[1], n[2], 0, TAU);
      ctx.fillStyle = 'rgba(' + BLUE + ',' + (fl * a).toFixed(3) + ')'; ctx.fill();
    });
    L.sem.forEach((s, j) => {
      const v = semOn(j), [nx, ny, nr] = s.node;
      // the newest feature holds the eye; earlier ones dim as the next one lights
      const nxt = L.sem.findIndex(q => q.order === s.order + 1), fo = 1 - 0.65 * (nxt >= 0 ? semOn(nxt) : faceOn());
      if (v > 0.01) {
        for (const p of s.ps) {
          ctx.fillStyle = 'rgba(' + GOLD + ',' + (0.14 * v * fo * a).toFixed(3) + ')'; ctx.fillRect(p.x - pw / 2 + 0.5, p.y - ph / 2 + 0.5, pw - 1, ph - 1);
          ctx.lineWidth = 1; ctx.strokeStyle = 'rgba(' + GOLD + ',' + (0.6 * v * fo * a).toFixed(3) + ')'; ctx.strokeRect(p.x - pw / 2 + 0.5, p.y - ph / 2 + 0.5, pw - 1, ph - 1);
        }
        ctx.lineWidth = 0.7; ctx.strokeStyle = 'rgba(' + GOLD + ',' + (0.22 * v * fo * a).toFixed(3) + ')';
        ctx.beginPath(); for (const p of s.ps) { ctx.moveTo(p.x, p.y); ctx.lineTo(nx - nr, ny); } ctx.stroke();
        const f = L.c2[L.face];
        ctx.lineWidth = 1; ctx.strokeStyle = 'rgba(' + GOLD + ',' + (0.4 * v * a).toFixed(3) + ')';
        ctx.beginPath(); ctx.moveTo(nx + nr, ny); ctx.bezierCurveTo(nx + 0.4 * (f[0] - nx), ny, f[0] - 0.4 * (f[0] - nx), f[1], f[0] - f[2], f[1]); ctx.stroke();
        glowDot(nx, ny, 5 * nr, v, a);
      }
      ctx.beginPath(); ctx.arc(nx, ny, nr, 0, TAU);
      ctx.fillStyle = 'rgba(' + GOLD + ',' + (0.9 * v * a).toFixed(3) + ')'; ctx.fill();
      label(s.name, nx + nr + (small ? 6 : 9), ny, (0.3 + 0.65 * v) * a, fs, 'left', v > 0.5);
    });
    // "cat face", then the output
    const f = L.c2[L.face], fv = faceOn(), ov = outOn();
    if (fv > 0.01) glowDot(f[0], f[1], 6 * f[2], fv, a);
    ctx.beginPath(); ctx.arc(f[0], f[1], f[2], 0, TAU);
    ctx.fillStyle = 'rgba(' + GOLD + ',' + (0.9 * fv * a).toFixed(3) + ')'; ctx.fill();
    label('cat face', f[0], f[1] + f[2] + (small ? 10 : 14), (0.3 + 0.65 * fv) * a, fs, 'center', fv > 0.5);
    ctx.lineWidth = 1.2; ctx.strokeStyle = 'rgba(' + GOLD + ',' + (0.5 * ov * a).toFixed(3) + ')';
    ctx.beginPath(); ctx.moveTo(f[0] + f[2], f[1]); ctx.lineTo(L.outP[0] - (small ? 17 : 24), L.outP[1]); ctx.stroke();
    const [ox, oy] = L.outP, bw = small ? 34 : 46, bh = small ? 18 : 24;
    ctx.lineWidth = 1; ctx.strokeStyle = 'rgba(' + (ov > 0.5 ? GOLD : BLUE) + ',' + ((0.3 + 0.6 * ov) * a).toFixed(3) + ')';
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(ox - bw / 2, oy - bh / 2, bw, bh, bh / 2); else ctx.rect(ox - bw / 2, oy - bh / 2, bw, bh);
    ctx.stroke();
    if (ov > 0.01) glowDot(ox, oy, bw, 0.5 * ov, a);
    label('cat', ox, oy + 0.5, (0.15 + 0.85 * ov) * a, small ? 11 : 14, 'center', ov > 0.5);
    ctx.textAlign = 'start';
  }

  // ------------------------------------------------------------------ 1. the sheet
  // A sheet over [-2, 2] x [-1.6, 1.6], triangulated with jitter. During its hold it goes from a
  // smooth bend, to a single crease along the middle (gold), to a crumpled sheet. The paper itself is
  // drawn as light: each facet is filled by how it faces the lamp, ridges catch a thin bright edge,
  // valleys stay dim. Gold belongs to the first crease alone, and tapers out at both ends.
  const SX = 2.0, SY = 1.6, NX = 8, NY = 6, CYL = 0.3, FOLD = 0.62;
  let MV, MT, ME, Zs, Zf, Zn, Mz, Mx3, My3, Mz3, Msx, Msy, Mdp, Tsh, Nx, Ny, Nz, cyw = 1, syw = 0, Mmean = 0, MC, MB;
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
    // the corner of the second facet that is not on the edge: above or below the first facet, valley or ridge
    ME.forEach(e => e.push(MT[e[3]].find(v => v !== e[0] && v !== e[1])));
    MC = []; MB = [];                                       // the main crease, and the rim of the sheet
    for (let k = 0; k <= NY; k++) MC.push(id(NX / 2, k));
    for (let i = 0; i < NX; i++) MB.push(id(i, 0));
    for (let k = 0; k < NY; k++) MB.push(id(NX, k));
    for (let i = NX; i > 0; i--) MB.push(id(i, NY));
    for (let k = NY; k > 0; k--) MB.push(id(0, k));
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
  const TILT = 0.98, CE = Math.cos(TILT), SE = Math.sin(TILT), DV = 7.5;   // the eye's elevation and distance
  function project(x, y, z) {   // a point of the sheet to the screen
    const xr = x * cyw - y * syw, yr = x * syw + y * cyw, zz = z - Mmean;
    const p = DV / (DV - (zz * SE - yr * CE));
    return [G.cx + G.S * xr * p, G.cy - G.S * (zz * CE + yr * SE) * p];
  }
  function sheetFrame(sf, sc) {
    curSf = sf; curSc = sc;
    const n = MV.length;
    let mean = 0;
    for (let v = 0; v < n; v++) { Mz[v] = (1 - sf) * Zs[v] + sf * Zf[v] + sc * Zn[v]; mean += Mz[v]; }
    mean /= n; Mmean = mean;
    const yaw = -0.62 + 0.2 * Math.sin(TAU * clock / 70);
    cyw = Math.cos(yaw); syw = Math.sin(yaw);
    for (let v = 0; v < n; v++) {
      const x = MV[v][0], y = MV[v][1], z = Mz[v] - mean;
      const xr = x * cyw - y * syw, yr = x * syw + y * cyw;
      Mx3[v] = xr; My3[v] = yr; Mz3[v] = z;
      const up = z * CE + yr * SE, depth = z * SE - yr * CE, p = DV / (DV - depth);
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
    if (gold[i]) { out[2] = 0.42 * curSf * smooth(0, 0.3, 1 - Math.abs(sv[i]) / SY); return; }
    // smooth shading on the smooth surface, facet shading once it is creased
    const nx0 = -2 * CYL * su[i] * (1 - curSf), nl = Math.hypot(nx0, 1);
    const sm = 0.1 + 0.9 * Math.pow(clamp((nx0 * cyw * LX + nx0 * syw * LY + LZ) / nl), 2.6);
    const flat = Math.max(curSf, curSc);
    const dep = b0[i] * Mdp[a] + b1[i] * Mdp[b] + b2[i] * Mdp[c];
    out[2] = (sm + (Tsh[t] - sm) * flat) * (0.72 + 0.28 * clamp(0.5 + dep / 3));
  }

  // the paper: fills, rim, folds, and the one gold crease (everything adds light, nothing covers)
  function drawPaper(a) {
    const w = Math.max(curSf, curSc), u = 1 - w;
    const fill = v => 'rgba(' + BLUE + ',' + v.toFixed(4) + ')';
    if (u > 0.01) {   // the smooth surface: straight strips along the crease direction, shaded one by one
      const K = 56, top = [], bot = [];
      for (let k = 0; k <= K; k++) {
        const x = -SX + 2 * SX * k / K, z = (1 - curSf) * CYL * x * x + curSf * FOLD * Math.abs(x);
        top.push(project(x, -SY, z)); bot.push(project(x, SY, z));
      }
      for (let k = 0; k < K; k++) {
        const x = -SX + 2 * SX * (k + 0.5) / K, nx = -2 * CYL * x, nl = Math.hypot(nx, 1);
        const sh = Math.pow(clamp((nx * cyw * LX + nx * syw * LY + LZ) / nl), 2.6);
        ctx.fillStyle = fill(a * u * (0.01 + 0.165 * sh));
        ctx.beginPath(); ctx.moveTo(...top[k]); ctx.lineTo(...top[k + 1]); ctx.lineTo(...bot[k + 1]); ctx.lineTo(...bot[k]); ctx.fill();
      }
      ctx.beginPath(); top.forEach(p => ctx.lineTo(...p)); bot.reverse().forEach(p => ctx.lineTo(...p)); ctx.closePath();
      ctx.lineWidth = 1; ctx.strokeStyle = fill(0.3 * a * u); ctx.stroke();
    }
    if (w > 0.01) {
      for (let t = 0; t < MT.length; t++) {
        const [p, q, r] = MT[t];
        ctx.fillStyle = fill(a * w * (0.01 + 0.185 * (Tsh[t] - 0.1)));
        ctx.beginPath(); ctx.moveTo(Msx[p], Msy[p]); ctx.lineTo(Msx[q], Msy[q]); ctx.lineTo(Msx[r], Msy[r]); ctx.fill();
      }
      ctx.beginPath(); MB.forEach(v => ctx.lineTo(Msx[v], Msy[v])); ctx.closePath();
      ctx.lineWidth = 1; ctx.strokeStyle = fill(0.3 * a * w); ctx.stroke();
    }
    if (curSc > 0.02) {   // the other folds: a ridge catches light in proportion to its angle, a valley barely
      const P = [0, 1, 2, 3, 4].map(() => new Path2D());
      for (const [p, q, t1, t2, o] of ME) {
        const ang = Math.acos(clamp(Nx[t1] * Nx[t2] + Ny[t1] * Ny[t2] + Nz[t1] * Nz[t2], -1, 1));
        if (ang < 0.08) continue;
        const above = Nx[t1] * (Mx3[o] - Mx3[p]) + Ny[t1] * (My3[o] - My3[p]) + Nz[t1] * (Mz3[o] - Mz3[p]) > 0;
        const l = above ? 0 : 1 + Math.min(3, Math.floor(ang / 0.3));
        P[l].moveTo(Msx[p], Msy[p]); P[l].lineTo(Msx[q], Msy[q]);
      }
      ctx.lineCap = 'round'; ctx.lineWidth = small ? 0.8 : 1;
      [0.07, 0.12, 0.24, 0.38, 0.52].forEach((v, l) => { ctx.strokeStyle = fill(v * curSc * a); ctx.stroke(P[l]); });
      ctx.lineCap = 'butt';
    }
    // the crease: opens from the middle outward, a brush line, widest at the middle and gone at the ends
    if (curSf > 0.01) {
      const pts = [], M = 72, ends = MC.length - 1;
      for (let k = 0; k <= M; k++) {
        const s = clamp(0.5 + (k / M - 0.5) * curSf, 0, 1) * ends, j = Math.min(ends - 1, Math.floor(s)), f = s - j, p = MC[j], q = MC[j + 1];
        pts.push([Msx[p] + f * (Msx[q] - Msx[p]), Msy[p] + f * (Msy[q] - Msy[p])]);
      }
      const L0 = [], R0 = [], top = small ? 1.5 : 2.3;
      pts.forEach(([x, y], k) => {
        const A = pts[Math.max(0, k - 1)], B = pts[Math.min(M, k + 1)], dx = B[0] - A[0], dy = B[1] - A[1], n = Math.hypot(dx, dy) || 1;
        const h = 0.5 * top * Math.pow(Math.sin(Math.PI * k / M), 0.7);
        L0.push([x - dy / n * h, y + dx / n * h]); R0.push([x + dy / n * h, y - dx / n * h]);
      });
      const e = pts[M], g = ctx.createLinearGradient(pts[0][0], pts[0][1], e[0], e[1]), al = a * smooth(0, 0.3, curSf);
      [[0, 0], [0.22, 0.75], [0.5, 1], [0.78, 0.75], [1, 0]].forEach(([s, v]) => g.addColorStop(s, 'rgba(' + GOLD + ',' + (v * al).toFixed(3) + ')'));
      ctx.globalCompositeOperation = 'source-over'; ctx.fillStyle = g;   // laid on top, so the gold keeps its own colour
      ctx.beginPath(); L0.forEach(p => ctx.lineTo(...p)); R0.reverse().forEach(p => ctx.lineTo(...p)); ctx.fill();
      ctx.globalCompositeOperation = 'lighter';
    }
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
    mouseGeometry();
    PPx0 = MOU.xs + (small ? 9 : 13); PPspan = W + 8 - PPx0;
  }
  function init() {
    const r = cv.getBoundingClientRect();
    W = Math.round(r.width); H = Math.round(r.height);
    if (!W || !H) return false;
    small = W < 700 || H < 400;
    dpr = Math.max(1, Math.min(window.devicePixelRatio || 1, small ? 1.75 : 2, quality > 1 ? 1 : quality ? 1.4 : 2));
    cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
    sizeGlow();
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
    fSx = F(); fSy = F(); fTx = F(); fTy = F(); fCx = F(); fCy = F(); fR = new Uint8Array(N);
    nAx = F(); nAy = F(); nBx = F(); nBy = F(); nS = F(); nW = F(); nRing = new Uint8Array(N); nFt = new Uint8Array(N);
    su = F(); sv = F(); b0 = F(); b1 = F(); b2 = F(); st = new Uint16Array(N);
    nMode = new Uint8Array(N); nRef = new Uint8Array(N); nU = F(); nV = F();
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
      arborCv = null; makeNeurons(blue, golds);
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
  const AT = [neuAt, sheetAt, ppAt, eegAt, fmriAt, nnAt, flowAt];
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
    if (key !== prevKey && to === NEU && (snap || from !== NEU)) neuT0 = clock;
    if (key !== prevKey && to === FMRI && (snap || from !== FMRI)) fmT0 = clock;
    if (key !== prevKey && to === NN && (snap || from !== NN)) nnT0 = clock;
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
  // the glow: the frame shrunk to a quarter and to a twelfth of its size, then added back on top
  let g1 = null, g2 = null, g1x = null, g2x = null;
  function sizeGlow() {
    if (!g1) {
      g1 = document.createElement('canvas'); g2 = document.createElement('canvas');
      g1x = g1.getContext('2d'); g2x = g2.getContext('2d');
    }
    g1.width = Math.max(1, Math.round(cv.width / 4)); g1.height = Math.max(1, Math.round(cv.height / 4));
    g2.width = Math.max(1, Math.round(cv.width / 12)); g2.height = Math.max(1, Math.round(cv.height / 12));
  }
  function glow(k) {
    if (!g1x || k < 0.01) return;
    g1x.globalCompositeOperation = 'copy'; g1x.imageSmoothingQuality = 'high'; g1x.drawImage(cv, 0, 0, g1.width, g1.height);
    g2x.globalCompositeOperation = 'copy'; g2x.imageSmoothingQuality = 'high'; g2x.drawImage(g1, 0, 0, g2.width, g2.height);
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.globalCompositeOperation = 'lighter';
    ctx.imageSmoothingEnabled = true;
    ctx.globalAlpha = 0.7 * k; ctx.drawImage(g2, 0, 0, cv.width, cv.height);
    ctx.globalAlpha = 0.45 * k; ctx.drawImage(g1, 0, 0, cv.width, cv.height);
    ctx.globalAlpha = 1;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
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
      ctx.globalAlpha = 0.24 * fa;
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(fmriImg, fmriRect[0], fmriRect[1], fmriRect[2], fmriRect[3]);
      ctx.globalAlpha = 1;
      if (picRect) drawDecode(fa);
    }
    // the neurons' arbors and cell bodies
    const na = mix[NEU] * mix[NEU];
    if (na > 0.02 && NR.length) drawNeurons(na);
    // the brain drawing, stroked faintly once the particles have mostly arrived
    const nna = mix[NN] * mix[NN];
    if (nna > 0.02 && NNL) drawNN(nna);
    const pa = mix[PP] * mix[PP];
    if (pa > 0.02 && MOU) drawMouse(pa);
    const ba = mix[EEG] * mix[EEG];
    if (ba > 0.02 && brainPaths.length) {
      ctx.lineWidth = small ? 0.8 : 1;
      LA.forEach((a, k) => { ctx.strokeStyle = 'rgba(' + BLUE + ',' + (a * ba).toFixed(3) + ')'; ctx.stroke(brainPaths[k]); });
    }
    const sa = mix[SHEET] * mix[SHEET];
    if (sa > 0.02 && sheetOn) drawPaper(sa);
    ctx.globalCompositeOperation = 'source-over';
    if (quality < 2) { glow(blend(GLOW) * (small ? 0.8 : 1)); ctx.globalCompositeOperation = 'source-over'; }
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
    sizeGlow();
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

  // one still frame: the grown neurons, their arbors and dots (the overview page: the creased sheet with its gold fold)
  function still() {
    tl = only ? 4.5 : 6; neuT0 = clock - 20;
    compute(0);
    for (let i = 0; i < N; i++) resetHist(i);
    draw();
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
