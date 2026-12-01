/* Drawing and annotation tools for the mesoanalysis viewer (docs/index.html):
   pen, fronts and boundaries, H / L, area outlines and text boxes.

   - Drawings belong to a sector and are kept in this browser (localStorage "meso-draw-v1").
   - Positions are fractions of the map frame (the axes box), so a drawing sits on the same spot on every
     map and hour of that sector. Sizes are in the picture's own pixels, so downloads match the screen.
   - The page calls MesoDraw.init(...) once, MesoDraw.setView(...) whenever a map is shown, and
     MesoDraw.paint(...) to add the drawings to a downloaded PNG or GIF frame. */
(function () {
"use strict";

const STORE = "meso-draw-v1", PREFS = "meso-draw-prefs";
const SANS = "Helvetica, Arial, sans-serif", MONO = 'Menlo, Consolas, "Courier New", monospace';
// line and symbol colors on the map (fronts use the standard colors)
const COL = {cold: "#0b3fe0", warm: "#e01010", occluded: "#8e1bc4", dryline: "#b8650a", trough: "#b45309",
             outflow: "#0e8fc9", H: "#0b3fe0", L: "#e01010"};
const FRONTS = [["cold", "Cold front"], ["warm", "Warm front"], ["stationary", "Stationary front"],
                ["occluded", "Occluded front"], ["dryline", "Dryline"], ["trough", "Trough"], ["outflow", "Outflow boundary"]];
const GLYPH = {   // small icons for the tool strip (brighter colors so they show on a dark page too)
  cold: '<path d="M1 4h38" stroke="#3b82f6" stroke-width="2.4"/><path d="M7 4h8l-4 8Z M23 4h8l-4 8Z" fill="#3b82f6"/>',
  warm: '<path d="M1 4h38" stroke="#ef4444" stroke-width="2.4"/><path d="M7 4a4 4 0 0 0 8 0Z M23 4a4 4 0 0 0 8 0Z" fill="#ef4444"/>',
  stationary: '<path d="M1 7h19" stroke="#3b82f6" stroke-width="2.4"/><path d="M20 7h19" stroke="#ef4444" stroke-width="2.4"/>' +
              '<path d="M6 7h8l-4 6Z" fill="#3b82f6"/><path d="M24 7a4 4 0 0 1 8 0Z" fill="#ef4444"/>',
  occluded: '<path d="M1 4h38" stroke="#a855f7" stroke-width="2.4"/><path d="M6 4h8l-4 8Z" fill="#a855f7"/>' +
            '<path d="M23 4a4 4 0 0 0 8 0Z" fill="#a855f7"/>',
  dryline: '<path d="M1 4h38" stroke="#d97706" stroke-width="2.4"/>' +
           '<path d="M7 4a4 4 0 0 0 8 0 M23 4a4 4 0 0 0 8 0" fill="none" stroke="#d97706" stroke-width="2"/>',
  trough: '<path d="M1 7h38" stroke="#c2620a" stroke-width="2.6" stroke-dasharray="7 4"/>',
  outflow: '<path d="M1 7h38" stroke="#38bdf8" stroke-width="2.4" stroke-dasharray="8 3 2 3"/>',
};
const glyph = k => `<svg width="40" height="14" viewBox="0 0 40 14" aria-hidden="true">${GLYPH[k]}</svg>`;
const ic = (d, extra) => `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" ` +
                         `stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" ${extra || ""}>${d}</svg>`;
const ICON = {
  select: ic('<path d="M5 3l14 8-6 2-3 6Z"/>'),
  pen: ic('<path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4Z"/>'),
  text: ic('<path d="M4 7V5h16v2"/><path d="M12 5v14"/><path d="M9 19h6"/>'),
  area: ic('<path d="M4 8l7-4 9 5-2 10-11 1Z"/>', 'stroke-dasharray="3 2"'),
  flip: ic('<path d="M7 4v16"/><path d="M3 8l4-4 4 4"/><path d="M17 20V4"/><path d="M13 16l4 4 4-4"/>'),
  undo: ic('<path d="M9 14L4 9l5-5"/><path d="M4 9h11a5 5 0 0 1 0 10h-3"/>'),
  redo: ic('<path d="M15 14l5-5-5-5"/><path d="M20 9H9a5 5 0 0 0 0 10h3"/>'),
  eraser: ic('<path d="M8 20h12"/><path d="M3.5 14.5l9-9a2 2 0 0 1 2.8 0l3.2 3.2a2 2 0 0 1 0 2.8L11 19H8Z"/>'),
  trash: ic('<path d="M4 7h16"/><path d="M10 11v6M14 11v6"/><path d="M6 7l1 13h10l1-13"/><path d="M9 7V4h6v3"/>'),
  chev: '<svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" aria-hidden="true"><path d="M6 9l6 6 6-6"/></svg>',
};
const FONT_SIZES = [10, 12, 14, 16, 18, 20, 24, 28, 32, 40, 48];

// ---------------- state ----------------
const loadJSON = k => { try { return JSON.parse(localStorage.getItem(k)); } catch (_) { return null; } };
function loadStore() {
  const s = loadJSON(STORE);
  if (!s || !s.areas || typeof s.areas !== "object") return {v: 1, areas: {}};
  for (const k of Object.keys(s.areas)) {      // drop anything damaged, and empty text boxes
    s.areas[k] = Array.isArray(s.areas[k]) ? s.areas[k].filter(it => it && typeof it === "object" &&
      (it.type === "text" ? String(it.text || "").trim() && Array.isArray(it.p) : Array.isArray(it.pts) || Array.isArray(it.p))) : [];
  }
  return s;
}
let store = loadStore();
const prefs = Object.assign({tool: "pen", front: "cold", color: "#e11d48", width: 4, flip: false}, loadJSON(PREFS) || {});
prefs.text = Object.assign({fs: 16, color: "#0f172a", fill: "#ffffff", stroke: "#1e3a8a", border: true, opacity: 90,
                            bold: false, mono: true}, prefs.text || {});
let E = null;            // elements
let view = null;         // {area, box: [l, t, w, h] (fractions of the picture), nw, nh (picture size)}
let on = false, sel = -1, cur = null, curPx = null, drag = null, erasing = null;
let editing = -1, editBefore = null, editFresh = false;
const hist = {};         // area -> {u: [...], r: [...]} (JSON snapshots)
let lastMut = {key: null, t: 0};

const save = () => {
  for (const k of Object.keys(store.areas)) if (!store.areas[k] || !store.areas[k].length) delete store.areas[k];
  try { localStorage.setItem(STORE, JSON.stringify(store)); } catch (_) {}
};
const savePrefs = () => { try { localStorage.setItem(PREFS, JSON.stringify(prefs)); } catch (_) {} };
const items = () => view ? (store.areas[view.area] || (store.areas[view.area] = [])) : [];
const H = () => hist[view.area] || (hist[view.area] = {u: [], r: []});
function pushUndo(snap) { const h = H(); h.u.push(snap); if (h.u.length > 100) h.u.shift(); h.r.length = 0; }
function snapshot(key) {           // before a change; repeated changes with the same key within 1.5 s count as one
  const now = Date.now();
  if (key && key === lastMut.key && now - lastMut.t < 1500) { lastMut.t = now; return; }
  lastMut = {key: key || null, t: now};
  pushUndo(JSON.stringify(items()));
}
function changed() { save(); render(); }
function undo() {
  if (!view) return;
  endEdit();
  const h = H(); if (!h.u.length) return;
  h.r.push(JSON.stringify(items())); store.areas[view.area] = JSON.parse(h.u.pop());
  sel = -1; lastMut.key = null; changed();
}
function redo() {
  if (!view) return;
  endEdit();
  const h = H(); if (!h.r.length) return;
  h.u.push(JSON.stringify(items())); store.areas[view.area] = JSON.parse(h.r.pop());
  sel = -1; lastMut.key = null; changed();
}

// ---------------- geometry ----------------
const r5 = v => Math.round(v * 1e5) / 1e5, r1 = v => Math.round(v * 10) / 10;
function geom() {
  const W = E.img.clientWidth, Hh = E.img.clientHeight, [l, t, w, h] = view.box;
  return {ox: l * W, oy: t * Hh, bw: w * W, bh: h * Hh, k: W / view.nw};
}
const px = (g, p) => [g.ox + p[0] * g.bw, g.oy + p[1] * g.bh];
const uv = (g, x, y) => [r5((x - g.ox) / g.bw), r5((y - g.oy) / g.bh)];
function local(e) { const r = E.cv.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; }

function chaikin(P, closed, n) {
  for (let it = 0; it < (n || 2) && P.length > 2; it++) {
    const Q = closed ? [] : [P[0]], m = closed ? P.length : P.length - 1;
    for (let i = 0; i < m; i++) {
      const a = P[i], b = P[(i + 1) % P.length];
      Q.push([0.75 * a[0] + 0.25 * b[0], 0.75 * a[1] + 0.25 * b[1]], [0.25 * a[0] + 0.75 * b[0], 0.25 * a[1] + 0.75 * b[1]]);
    }
    if (!closed) Q.push(P[P.length - 1]);
    P = Q;
  }
  return P;
}
function rdp(P, eps) {             // indices of the points to keep (Ramer-Douglas-Peucker)
  if (P.length < 3) return P.map((_, i) => i);
  const keep = new Uint8Array(P.length); keep[0] = keep[P.length - 1] = 1;
  const stack = [[0, P.length - 1]];
  while (stack.length) {
    const [a, b] = stack.pop(); let best = -1, bd = eps;
    for (let i = a + 1; i < b; i++) { const d = segDist(P[i][0], P[i][1], P[a], P[b]); if (d > bd) { bd = d; best = i; } }
    if (best > 0) { keep[best] = 1; stack.push([a, best], [best, b]); }
  }
  return P.map((_, i) => i).filter(i => keep[i]);
}
function segDist(x, y, a, b) {
  const dx = b[0] - a[0], dy = b[1] - a[1], L2 = dx * dx + dy * dy;
  const t = L2 ? Math.max(0, Math.min(1, ((x - a[0]) * dx + (y - a[1]) * dy) / L2)) : 0;
  return Math.hypot(x - (a[0] + t * dx), y - (a[1] + t * dy));
}
function polyDist(P, x, y, closed) {
  if (P.length === 1) return Math.hypot(x - P[0][0], y - P[0][1]);
  let d = Infinity;
  for (let i = 1; i < P.length; i++) d = Math.min(d, segDist(x, y, P[i - 1], P[i]));
  if (closed && P.length > 2) d = Math.min(d, segDist(x, y, P[P.length - 1], P[0]));
  return d;
}
function measure(P) {
  const c = [0];
  for (let i = 1; i < P.length; i++) c.push(c[i - 1] + Math.hypot(P[i][0] - P[i - 1][0], P[i][1] - P[i - 1][1]));
  return c;
}
function at(P, c, s) {             // point at distance s along the polyline
  s = Math.max(0, Math.min(c[c.length - 1], s));
  let lo = 0, hi = c.length - 1;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (c[m] <= s) lo = m; else hi = m; }
  const f = (s - c[lo]) / ((c[hi] - c[lo]) || 1e-9);
  return [P[lo][0] + f * (P[hi][0] - P[lo][0]), P[lo][1] + f * (P[hi][1] - P[lo][1])];
}
function trace(ctx, P, closed) {
  ctx.beginPath(); ctx.moveTo(P[0][0], P[0][1]);
  for (let i = 1; i < P.length; i++) ctx.lineTo(P[i][0], P[i][1]);
  if (closed) ctx.closePath();
}
function roundRect(ctx, x, y, w, h, r) {
  r = Math.min(r, w / 2, h / 2);
  ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
}
function rgba(hex, a) {
  const m = /^#?([0-9a-f]{6})$/i.exec(hex || ""); const n = m ? parseInt(m[1], 16) : 0xffffff;
  return `rgba(${n >> 16},${(n >> 8) & 255},${n & 255},${a})`;
}
const symSize = (it, g) => (4 + 2.4 * it.w) * g.k;     // front symbol size from the line width

// ---------------- painting (screen and downloads) ----------------
function paintItem(ctx, it, g) {
  ctx.save();
  try {
    if (it.type === "pen" || it.type === "area") paintLine(ctx, it, g, it.type === "area");
    else if (it.type === "front") paintFront(ctx, it, g);
    else if (it.type === "hl") paintHL(ctx, it, g);
    else if (it.type === "text") paintText(ctx, it, g);
  } catch (_) { /* a damaged item never stops the rest */ }
  ctx.restore();
}
function paintLine(ctx, it, g, closed) {
  const P = chaikin(it.pts.map(p => px(g, p)), closed), lw = Math.max(1, it.w * g.k);
  ctx.strokeStyle = it.color; ctx.fillStyle = it.color; ctx.lineWidth = lw; ctx.lineCap = ctx.lineJoin = "round";
  if (P.length === 1) { ctx.beginPath(); ctx.arc(P[0][0], P[0][1], lw * 0.75, 0, 2 * Math.PI); ctx.fill(); return; }
  if (closed) { ctx.lineCap = "butt"; ctx.setLineDash([lw * 3.2, lw * 2.2]); }
  trace(ctx, P, closed); ctx.stroke();
}
function paintFront(ctx, it, g) {
  const P = chaikin(it.pts.map(p => px(g, p)), false);
  if (P.length < 2) return;
  const c = measure(P), L = c[c.length - 1], kind = it.kind, side = it.flip ? -1 : 1;
  const lw = Math.max(1, it.w * g.k), size = symSize(it, g), sp = size * 3.3;
  ctx.lineWidth = lw; ctx.lineCap = ctx.lineJoin = "round";
  const line = (color, dash, off) => {
    ctx.strokeStyle = color; ctx.setLineDash(dash || []); ctx.lineDashOffset = off || 0;
    trace(ctx, P); ctx.stroke(); ctx.setLineDash([]);
  };
  if (kind === "trough") { ctx.lineCap = "butt"; line(COL.trough, [lw * 4.5, lw * 3]); return; }
  if (kind === "outflow") { ctx.lineCap = "butt"; line(COL.outflow, [lw * 5, lw * 2.5, lw * 1.2, lw * 2.5]); return; }
  if (kind === "stationary") { line(COL.cold); ctx.lineCap = "butt"; line(COL.warm, [sp, sp], -sp); }
  else line(COL[kind] || COL.cold);
  const marks = [];
  for (let s = sp * 0.5; s <= L - size * 0.8; s += sp) marks.push(s);
  if (!marks.length && L > size * 1.6) marks.push(L / 2);
  const tri = (s, sd, col) => {
    const a = at(P, c, s - size * 0.8), b = at(P, c, s + size * 0.8);
    let dx = b[0] - a[0], dy = b[1] - a[1]; const d = Math.hypot(dx, dy) || 1; dx /= d; dy /= d;
    const mx = (a[0] + b[0]) / 2, my = (a[1] + b[1]) / 2, h = size * 1.2 * sd;
    ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.lineTo(mx - dy * h, my + dx * h); ctx.closePath();
    ctx.fillStyle = col; ctx.fill();
  };
  const semi = (s, sd, col, fill) => {
    const a = at(P, c, s - size * 0.8), b = at(P, c, s + size * 0.8), o = at(P, c, s);
    const ang = Math.atan2(b[1] - a[1], b[0] - a[0]);
    ctx.beginPath(); ctx.arc(o[0], o[1], size * 0.85, ang, ang + Math.PI, sd < 0);
    if (fill) { ctx.closePath(); ctx.fillStyle = col; ctx.fill(); }
    else { ctx.strokeStyle = col; ctx.lineWidth = Math.max(1.2, lw * 0.8); ctx.stroke(); }
  };
  marks.forEach((s, i) => {      // symbols on the right of the drawing direction (flip: the left)
    if (kind === "cold") tri(s, side, COL.cold);
    else if (kind === "warm") semi(s, side, COL.warm, true);
    else if (kind === "stationary") { if (i % 2) semi(s, -side, COL.warm, true); else tri(s, side, COL.cold); }
    else if (kind === "occluded") { if (i % 2) semi(s, side, COL.occluded, true); else tri(s, side, COL.occluded); }
    else if (kind === "dryline") semi(s, side, COL.dryline, false);
  });
}
function paintHL(ctx, it, g) {
  const [x, y] = px(g, it.p), fs = it.size * g.k;
  ctx.font = `800 ${fs}px Arial, Helvetica, sans-serif`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
  ctx.lineJoin = "round"; ctx.lineWidth = Math.max(2, fs * 0.1); ctx.strokeStyle = "rgba(255,255,255,.95)";
  ctx.strokeText(it.kind, x, y);
  ctx.fillStyle = COL[it.kind] || "#000"; ctx.fillText(it.kind, x, y);
}
const textFont = (it, fs) => `${it.bold ? 700 : 400} ${fs}px ${it.mono ? MONO : SANS}`;
function wrap(ctx, text, maxw) {
  const out = [];
  for (const para of String(text).split("\n")) {
    let line = "";
    for (let word of para.split(" ")) {
      const next = line ? line + " " + word : word;
      if (ctx.measureText(next).width <= maxw) { line = next; continue; }
      if (line) out.push(line);
      while (word.length > 1 && ctx.measureText(word).width > maxw) {     // break a word that is wider than the box
        let n = word.length - 1;
        while (n > 1 && ctx.measureText(word.slice(0, n)).width > maxw) n--;
        out.push(word.slice(0, n)); word = word.slice(n);
      }
      line = word;
    }
    out.push(line);
  }
  return out;
}
function textLayout(ctx, it, g) {
  const fs = it.fs * g.k, pad = fs * 0.55, lh = fs * 1.3, w = it.bw * g.k;
  ctx.save(); ctx.font = textFont(it, fs);
  const lines = wrap(ctx, it.text || "", Math.max(4, w - 2 * pad));
  ctx.restore();
  const [x, y] = px(g, it.p);
  return {x, y, w, h: Math.max(it.bh * g.k, lines.length * lh + 2 * pad), fs, pad, lh, lines};
}
function paintText(ctx, it, g) {
  const b = textLayout(ctx, it, g);
  roundRect(ctx, b.x, b.y, b.w, b.h, 3 * g.k);
  ctx.globalAlpha = Math.max(0, Math.min(1, it.opacity / 100)); ctx.fillStyle = it.fill; ctx.fill(); ctx.globalAlpha = 1;
  if (it.border) { ctx.lineWidth = Math.max(1, 1.5 * g.k); ctx.strokeStyle = it.stroke; ctx.stroke(); }
  ctx.font = textFont(it, b.fs); ctx.fillStyle = it.color; ctx.textAlign = "left"; ctx.textBaseline = "middle";
  b.lines.forEach((ln, i) => ctx.fillText(ln, b.x + b.pad, b.y + b.pad + (i + 0.5) * b.lh));
}

// for downloads: the drawings of `area` on a canvas holding the whole picture at W x H (nw = the picture's own width)
function paint(ctx, area, box, W, Hh, nw) {
  const list = store.areas[area];
  if (!list || !list.length || !box) return;
  const g = {ox: box[0] * W, oy: box[1] * Hh, bw: box[2] * W, bh: box[3] * Hh, k: W / (nw || W)};
  for (const it of list) paintItem(ctx, it, g);
}

// ---------------- hit testing ----------------
function hitItem(it, x, y, g, tol) {
  if (it.type === "text") {
    const b = textLayout(E.ctx, it, g);
    return x >= b.x - tol && x <= b.x + b.w + tol && y >= b.y - tol && y <= b.y + b.h + tol;
  }
  if (it.type === "hl") { const [cx, cy] = px(g, it.p); return Math.hypot(x - cx, y - cy) <= it.size * g.k * 0.55 + tol; }
  const extra = it.type === "front" && it.kind !== "trough" && it.kind !== "outflow" ? symSize(it, g) * 1.1 : 0;
  return polyDist(it.pts.map(p => px(g, p)), x, y, it.type === "area") <= it.w * g.k / 2 + extra + tol;
}
function topHit(x, y, g, only) {
  const L = items();
  for (let i = L.length - 1; i >= 0; i--) if ((!only || only(L[i])) && hitItem(L[i], x, y, g, 6)) return i;
  return -1;
}
function bbox(it, g) {
  if (it.type === "text") { const b = textLayout(E.ctx, it, g); return {x: b.x, y: b.y, w: b.w, h: b.h}; }
  if (it.type === "hl") { const [cx, cy] = px(g, it.p), r = it.size * g.k * 0.55; return {x: cx - r, y: cy - r, w: 2 * r, h: 2 * r}; }
  const P = it.pts.map(p => px(g, p)), pad = it.w * g.k / 2 + (it.type === "front" ? symSize(it, g) * 1.1 : 0);
  const xs = P.map(p => p[0]), ys = P.map(p => p[1]);
  const x0 = Math.min(...xs) - pad, y0 = Math.min(...ys) - pad;
  return {x: x0, y: y0, w: Math.max(...xs) + pad - x0, h: Math.max(...ys) + pad - y0};
}

// ---------------- render ----------------
function render() {
  if (!E) return;
  updateBar();
  const n = view ? (store.areas[view.area] || []).length : 0;
  E.count.textContent = n; E.count.hidden = !n;
  if (!view || E.map.hidden) { hideSelUI(); return; }
  const W = E.img.clientWidth, Hh = E.img.clientHeight, dpr = window.devicePixelRatio || 1;
  if (!W || !Hh) return;
  const cw = Math.round(W * dpr), ch = Math.round(Hh * dpr);
  if (E.cv.width !== cw || E.cv.height !== ch) { E.cv.width = cw; E.cv.height = ch; }
  const ctx = E.ctx;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, W, Hh);
  const g = geom();
  items().forEach((it, i) => { if (i !== editing) paintItem(ctx, it, g); });
  if (cur) paintItem(ctx, cur, g);
  placeSelUI(g);
}
function hideSelUI() { E.sel.hidden = E.tbar.hidden = E.mbar.hidden = true; E.hs.forEach(h => h.hidden = true); }
function placeSelUI(g) {
  const it = on && !cur ? items()[sel] : null;
  if (!it) { hideSelUI(); return; }
  const b = bbox(it, g), W = E.img.clientWidth, isText = it.type === "text";
  Object.assign(E.sel.style, {left: b.x + "px", top: b.y + "px", width: b.w + "px", height: b.h + "px"});
  E.sel.hidden = editing >= 0;
  E.hs.forEach(h => {
    h.hidden = !isText;
    h.style.left = b.x + (h.dataset.c.includes("e") ? b.w : 0) + "px";
    h.style.top = b.y + (h.dataset.c.includes("s") ? b.h : 0) + "px";
  });
  E.tbar.hidden = !isText; E.mbar.hidden = isText;
  const bar = isText ? E.tbar : E.mbar;
  if (isText) syncTextBar(it, g);
  else E.mflip.hidden = it.type !== "front";
  const bw = bar.offsetWidth, bh = bar.offsetHeight;
  let top = b.y - bh - 12;
  if (top < 2) top = b.y + b.h + 12;
  bar.style.left = Math.max(2, Math.min(W - bw - 2, b.x)) + "px";
  bar.style.top = top + "px";
}

// ---------------- text editing ----------------
function startEdit(i, fresh) {
  const it = items()[i];
  if (!it || it.type !== "text") return;
  editing = i; sel = i; editFresh = !!fresh;
  editBefore = fresh ? null : JSON.stringify(items());
  E.ta.value = it.text; E.ta.hidden = false;
  styleEditor(); render();
  E.ta.focus(); E.ta.setSelectionRange(E.ta.value.length, E.ta.value.length);
}
function styleEditor() {
  const it = items()[editing];
  if (!it) return;
  const g = geom(), b = textLayout(E.ctx, it, g);
  Object.assign(E.ta.style, {
    left: b.x + "px", top: b.y + "px", width: b.w + "px", minHeight: b.h + "px", height: "0px",
    padding: b.pad + "px", font: textFont(it, b.fs), lineHeight: b.lh + "px", color: it.color,
    background: rgba(it.fill, it.opacity / 100), borderRadius: 3 * g.k + "px",
    border: it.border ? `${Math.max(1, 1.5 * g.k)}px solid ${it.stroke}` : "0", textAlign: "left"});
  E.ta.style.height = Math.max(b.h, E.ta.scrollHeight) + "px";
}
function endEdit() {
  if (editing < 0) return;
  const i = editing, it = items()[i];
  editing = -1; E.ta.hidden = true;
  if (it && !it.text.trim()) {                     // an empty box is removed
    items().splice(i, 1); sel = -1;
    if (editFresh) H().u.pop();                    // ...along with its "add" undo step
  } else if (editBefore && editBefore !== JSON.stringify(items())) pushUndo(editBefore);
  editBefore = null; editFresh = false;
  changed();
}

// ---------------- pointer ----------------
function down(e) {
  if (!on || !view || e.button !== 0) return;
  e.preventDefault();
  closeMenu();
  if (editing >= 0) { endEdit(); if (prefs.tool === "text") return; }   // a click outside the box just finishes it
  const [x, y] = local(e), g = geom(), t = prefs.tool;
  E.cv.setPointerCapture && E.cv.setPointerCapture(e.pointerId);
  if (t === "eraser") { erasing = {snap: false}; eraseAt(x, y, g); return; }
  if (t === "select" || t === "text") {
    const i = topHit(x, y, g, t === "text" ? (it => it.type === "text") : null);
    if (i >= 0) {
      sel = i;
      drag = {mode: "move", x, y, orig: JSON.parse(JSON.stringify(items()[i])), before: JSON.stringify(items()), moved: false};
      render(); return;
    }
    if (t === "select") { sel = -1; render(); return; }
    snapshot();
    const s = prefs.text;
    items().push({type: "text", p: uv(g, x, y), bw: 300, bh: 0, text: "", fs: s.fs, color: s.color, fill: s.fill,
                  stroke: s.stroke, border: s.border, opacity: s.opacity, bold: s.bold, mono: s.mono});
    save();
    startEdit(items().length - 1, true);
    return;
  }
  if (t === "H" || t === "L") {
    snapshot(); items().push({type: "hl", kind: t, p: uv(g, x, y), size: 26 + 4 * prefs.width}); sel = -1; changed(); return;
  }
  sel = -1;
  cur = t === "front" ? {type: "front", kind: prefs.front, w: prefs.width, flip: !!prefs.flip, pts: [uv(g, x, y)]}
                      : {type: t, color: prefs.color, w: prefs.width, pts: [uv(g, x, y)]};
  curPx = [[x, y]];
  render();
}
function move(e) {
  if (!view || !E) return;
  if (!cur && !drag && !erasing) {
    if (on && e.target === E.cv && (prefs.tool === "select" || prefs.tool === "text")) {
      const [x, y] = local(e), g = geom();
      E.cv.classList.toggle("over", topHit(x, y, g, prefs.tool === "text" ? (it => it.type === "text") : null) >= 0);
    }
    return;
  }
  const [x, y] = local(e), g = geom();
  if (cur) {
    const last = curPx[curPx.length - 1];
    if (Math.hypot(x - last[0], y - last[1]) >= 2.5) { curPx.push([x, y]); cur.pts.push(uv(g, x, y)); render(); }
    return;
  }
  if (erasing) { eraseAt(x, y, g); return; }
  const it = items()[sel];
  if (!it) return;
  if (!drag.moved && Math.abs(x - drag.x) + Math.abs(y - drag.y) < 3) return;
  drag.moved = true;
  if (drag.mode === "move") {
    const du = (x - drag.x) / g.bw, dv = (y - drag.y) / g.bh, o = drag.orig;
    if (o.pts) it.pts = o.pts.map(p => [r5(p[0] + du), r5(p[1] + dv)]);
    if (o.p) it.p = [r5(o.p[0] + du), r5(o.p[1] + dv)];
  } else {                                           // resize a text box from a corner
    const R = drag.rect, c = drag.corner;
    let x0 = R.x, y0 = R.y, x1 = R.x + R.w, y1 = R.y + R.h;
    if (c.includes("w")) x0 = Math.min(x, x1 - 40); else x1 = Math.max(x, x0 + 40);
    if (c.includes("n")) y0 = Math.min(y, y1 - 20); else y1 = Math.max(y, y0 + 20);
    it.p = uv(g, x0, y0); it.bw = r1((x1 - x0) / g.k); it.bh = r1((y1 - y0) / g.k);
  }
  render();
  if (editing >= 0) styleEditor();
}
function up() {
  if (!E) return;
  if (cur) {
    const it = cur, P = curPx; cur = null; curPx = null;
    const keep = rdp(P, 0.9);
    it.pts = keep.map(i => it.pts[i]);
    const len = measure(keep.map(i => P[i])).pop();
    const ok = it.type === "pen" ? true : it.type === "area" ? it.pts.length >= 3 && len > 20 : it.pts.length >= 2 && len > 10;
    if (ok) { snapshot(); items().push(it); save(); }
    render(); return;
  }
  if (drag) { if (drag.moved) { pushUndo(drag.before); lastMut.key = null; save(); } drag = null; render(); return; }
  erasing = null;
}
function eraseAt(x, y, g) {
  const i = topHit(x, y, g);
  if (i < 0) return;
  if (!erasing.snap) { snapshot(); erasing.snap = true; }
  items().splice(i, 1); sel = -1; changed();
}
function dbl(e) {
  if (!on || !view) return;
  const [x, y] = local(e), i = topHit(x, y, geom(), it => it.type === "text");
  if (i >= 0) startEdit(i, false);
}
function deleteSel() {
  if (sel < 0 || !items()[sel]) return;
  snapshot(); items().splice(sel, 1); sel = -1; changed();
}

// ---------------- tool strip ----------------
function setOn(v) {
  on = !!v;
  E.bar.hidden = !on;
  E.btn.setAttribute("aria-pressed", on ? "true" : "false");
  E.cv.classList.toggle("live", on);
  if (!on) { endEdit(); sel = -1; closeMenu(); }
  render();
  if (E.onToggle) E.onToggle(on);
}
function setTool(t) {
  prefs.tool = t; savePrefs();
  if (editing >= 0) endEdit();
  if (t !== "select" && t !== "text") sel = -1;
  closeMenu();
  render();
}
function updateBar() {
  if (!E || !E.bar.firstChild) return;
  const t = prefs.tool, it = on ? items()[sel] : null;
  E.bar.querySelectorAll("[data-tool]").forEach(b => b.classList.toggle("on", b.dataset.tool === t));
  E.fbtn.innerHTML = glyph(prefs.front);
  E.fbtn.title = `${FRONTS.find(f => f[0] === prefs.front)[1]} (keys 1–7; the arrow picks another)`;
  E.fbtn.setAttribute("aria-label", FRONTS.find(f => f[0] === prefs.front)[1]);
  E.menu.querySelectorAll("button").forEach(b => b.classList.toggle("cur", b.dataset.front === prefs.front));
  const colored = it ? (it.type === "pen" || it.type === "area") : (t === "pen" || t === "area");
  E.colorLbl.classList.toggle("off", !colored);
  E.color.disabled = !colored;
  E.color.value = it && it.color ? it.color : prefs.color;
  const w = it && it.w ? it.w : prefs.width;
  E.width.value = w; E.wval.textContent = w + " px";
  E.flip.setAttribute("aria-pressed", (it && it.type === "front" ? !!it.flip : !!prefs.flip) ? "true" : "false");
  const h = view ? hist[view.area] : null;
  E.undo.disabled = !h || !h.u.length; E.redo.disabled = !h || !h.r.length;
  E.cv.classList.toggle("select", t === "select");
}
function flipClick() {
  const it = items()[sel];
  if (on && it && it.type === "front") { snapshot(); it.flip = !it.flip; changed(); return; }
  prefs.flip = !prefs.flip; savePrefs(); render();
}
function openMenu() { E.menu.hidden = false; E.chev.setAttribute("aria-expanded", "true"); }
function closeMenu() { if (!E) return; E.menu.hidden = true; E.chev.setAttribute("aria-expanded", "false"); }

function el(tag, attrs, html) {
  const n = document.createElement(tag);
  for (const k in attrs || {}) n.setAttribute(k, attrs[k]);
  if (html != null) n.innerHTML = html;
  return n;
}
function buildBar() {
  const bar = E.bar;
  bar.className = "drawbar"; bar.setAttribute("role", "toolbar"); bar.setAttribute("aria-label", "Drawing tools");
  const tool = (t, label, html, cls) => {
    const b = el("button", {type: "button", "data-tool": t, title: label, "aria-label": label}, html);
    if (cls) b.className = cls;
    b.onclick = () => setTool(t);
    return b;
  };
  bar.append(tool("select", "Select, move or edit (V)", ICON.select), tool("pen", "Pen (P)", ICON.pen));
  const fw = el("span", {class: "fwrap"});
  E.fbtn = el("button", {type: "button", "data-tool": "front"});
  E.fbtn.onclick = () => setTool("front");
  E.chev = el("button", {type: "button", class: "chev", title: "Choose a front or boundary",
                         "aria-label": "Choose a front or boundary", "aria-haspopup": "menu", "aria-expanded": "false"}, ICON.chev);
  E.chev.onclick = e => { e.stopPropagation(); E.menu.hidden ? openMenu() : closeMenu(); };
  E.menu = el("div", {class: "drawmenu", role: "menu", "aria-label": "Fronts and boundaries"});
  E.menu.hidden = true;
  FRONTS.forEach(([k, name], i) => {
    const b = el("button", {type: "button", role: "menuitem", "data-front": k}, `${glyph(k)}${name}<kbd>${i + 1}</kbd>`);
    b.onclick = () => { prefs.front = k; setTool("front"); };
    E.menu.append(b);
  });
  E.menu.append(el("div", {class: "note"}, "Symbols go on the right of the direction you draw. Press <kbd>F</kbd> or Flip to switch sides."));
  fw.append(E.fbtn, E.chev, E.menu);
  bar.append(fw, tool("H", "High (H)", "H", "hl"), tool("L", "Low (L)", "L", "hl"),
             tool("text", "Text box (T): click the map to add one, double-click a box to edit it", ICON.text),
             tool("area", "Outline an area (A)", ICON.area), el("span", {class: "sep"}));
  E.bar.querySelector('[data-tool="H"]').style.color = "#3b82f6";
  E.bar.querySelector('[data-tool="L"]').style.color = "#ef4444";
  E.colorLbl = el("label", {class: "ctl", title: "Color of the pen and area outlines (fronts use the standard colors)"}, "Color ");
  E.color = el("input", {type: "color", "aria-label": "Line color"});
  E.colorLbl.append(E.color);
  E.color.oninput = () => {
    prefs.color = E.color.value; savePrefs();
    const it = items()[sel];
    if (on && it && (it.type === "pen" || it.type === "area")) { snapshot("color" + sel); it.color = E.color.value; changed(); }
  };
  const wl = el("label", {class: "ctl", title: "Line width (also the size of fronts' symbols and H / L)"}, "Width ");
  E.width = el("input", {type: "range", min: "1", max: "12", step: "1", "aria-label": "Line width"});
  E.wval = el("span", {class: "wval"});
  wl.append(E.width, E.wval);
  E.width.oninput = () => {
    const v = +E.width.value; prefs.width = v; savePrefs(); E.wval.textContent = v + " px";
    const it = items()[sel];
    if (on && it && it.type !== "text") {
      snapshot("width" + sel);
      if (it.type === "hl") it.size = 26 + 4 * v; else it.w = v;
      changed();
    }
  };
  E.flip = el("button", {type: "button", title: "Flip front symbols to the other side (F)", "aria-pressed": "false"}, ICON.flip + "Flip");
  E.flip.onclick = flipClick;
  E.undo = el("button", {type: "button", title: "Undo (Ctrl+Z)", "aria-label": "Undo"}, ICON.undo);
  E.redo = el("button", {type: "button", title: "Redo (Ctrl+Shift+Z)", "aria-label": "Redo"}, ICON.redo);
  E.undo.onclick = undo; E.redo.onclick = redo;
  const clear = el("button", {type: "button", class: "danger", title: "Clear all drawings on this sector",
                               "aria-label": "Clear all drawings on this sector"}, ICON.trash);
  clear.onclick = () => {
    const n = items().length;
    if (!n || !confirm(`Remove all ${n} drawing${n > 1 ? "s" : ""} on this sector?`)) return;
    endEdit(); snapshot(); store.areas[view.area] = []; sel = -1; changed();
  };
  const done = el("button", {type: "button", class: "done", title: "Stop drawing (D); the drawings stay on the map"}, "Done");
  done.onclick = () => setOn(false);
  bar.append(E.colorLbl, wl, E.flip, el("span", {class: "grow"}), E.undo, E.redo,
             tool("eraser", "Eraser (E): click or drag over a drawing to remove it", ICON.eraser), clear,
             el("span", {class: "sep"}), done);
}
function buildSelUI() {
  E.sel = el("div", {class: "ann-sel"});
  E.hs = ["nw", "ne", "sw", "se"].map(c => {
    const h = el("div", {class: "ann-h " + c, "data-c": c, title: "Drag to resize"});
    h.addEventListener("pointerdown", e => {
      if (!on || sel < 0) return;
      e.preventDefault(); e.stopPropagation();
      const [x, y] = local(e), g = geom();
      drag = {mode: "resize", corner: c, x, y, rect: textLayout(E.ctx, items()[sel], g), before: JSON.stringify(items()), moved: false};
    });
    return h;
  });
  // text box settings, shown on the selected box
  const t = E.tbar = el("div", {class: "ann-bar", role: "toolbar", "aria-label": "Text box settings"});
  E.fs = el("select", {"aria-label": "Font size", title: "Font size"});
  E.tcolor = el("input", {type: "color", "aria-label": "Text color"});
  E.tfill = el("input", {type: "color", "aria-label": "Box fill color"});
  E.tborder = el("button", {type: "button", title: "Outline on or off", "aria-pressed": "true"}, "Border");
  E.tstroke = el("input", {type: "color", "aria-label": "Outline color", title: "Outline color"});
  E.top = el("input", {type: "range", min: "0", max: "100", step: "5", "aria-label": "Box opacity"});
  E.topv = el("span", {}, "");
  E.tbold = el("button", {type: "button", title: "Bold", "aria-label": "Bold", "aria-pressed": "false"}, "<b>B</b>");
  E.tmono = el("button", {type: "button", title: "Typewriter font, like SPC discussions", "aria-pressed": "false"}, "Mono");
  E.tmono.style.fontFamily = MONO;
  const tdel = el("button", {type: "button", class: "del", title: "Delete this text box", "aria-label": "Delete this text box"}, ICON.trash);
  const lab = (txt, inp, title) => { const l = el("label", {title}, txt); l.append(inp); return l; };
  const opl = el("label", {title: "Box opacity (the text stays solid)"}, "Opacity ");
  opl.append(E.top, E.topv);
  t.append(E.fs, el("span", {class: "s"}), lab("A ", E.tcolor, "Text color"), lab("Fill ", E.tfill, "Box fill color"),
           E.tborder, E.tstroke, el("span", {class: "s"}), opl, el("span", {class: "s"}), E.tbold, E.tmono, tdel);
  const setT = (k, v) => {
    const it = items()[sel];
    if (!it || it.type !== "text") return;
    if (editing < 0) snapshot("t" + k + sel);
    it[k] = v; prefs.text[k] = v; savePrefs(); save(); render();
    if (editing >= 0) styleEditor();
  };
  E.fs.onchange = () => setT("fs", +E.fs.value);
  E.tcolor.oninput = () => setT("color", E.tcolor.value);
  E.tfill.oninput = () => setT("fill", E.tfill.value);
  E.tstroke.oninput = () => setT("stroke", E.tstroke.value);
  E.tborder.onclick = () => setT("border", !items()[sel].border);
  E.top.oninput = () => setT("opacity", +E.top.value);
  E.tbold.onclick = () => setT("bold", !items()[sel].bold);
  E.tmono.onclick = () => setT("mono", !items()[sel].mono);
  tdel.onclick = () => { if (editing >= 0) { editing = -1; E.ta.hidden = true; editFresh = false; editBefore = null; } deleteSel(); };
  // keep the text editor open while using the bar
  t.addEventListener("pointerdown", e => { if (e.target.tagName !== "SELECT" && e.target.type !== "range" && e.target.type !== "color") e.preventDefault(); });
  // other selected items: flip (fronts) and delete
  const m = E.mbar = el("div", {class: "ann-bar", role: "toolbar", "aria-label": "Selected drawing"});
  E.mflip = el("button", {type: "button", title: "Flip the symbols to the other side (F)"}, ICON.flip + "Flip");
  E.mflip.onclick = flipClick;
  const mdel = el("button", {type: "button", class: "del", title: "Delete (Del)"}, ICON.trash + "Delete");
  mdel.onclick = deleteSel;
  m.append(E.mflip, mdel);
  E.ta = el("textarea", {class: "ann-edit", "aria-label": "Text box text", spellcheck: "true"});
  E.ta.hidden = true;
  E.ta.addEventListener("input", () => { const it = items()[editing]; if (it) { it.text = E.ta.value; save(); styleEditor(); render(); } });
  E.ta.addEventListener("blur", () => setTimeout(() => { if (document.activeElement !== E.ta && !E.tbar.contains(document.activeElement)) endEdit(); }, 0));
  E.ta.addEventListener("keydown", e => { if (e.key === "Escape" || (e.key === "Enter" && (e.ctrlKey || e.metaKey))) { e.preventDefault(); E.ta.blur(); endEdit(); } });
  E.map.append(E.sel, ...E.hs, E.tbar, E.mbar, E.ta);
  hideSelUI();
}
function syncTextBar(it) {
  const fsv = Math.round(it.fs);
  const opts = FONT_SIZES.includes(fsv) ? FONT_SIZES : [...FONT_SIZES, fsv].sort((a, b) => a - b);
  if (E.fs.dataset.sig !== opts.join()) {
    E.fs.innerHTML = opts.map(v => `<option value="${v}">${v} px</option>`).join("");
    E.fs.dataset.sig = opts.join();
  }
  E.fs.value = String(fsv);
  E.tcolor.value = it.color; E.tfill.value = it.fill; E.tstroke.value = it.stroke;
  E.tborder.setAttribute("aria-pressed", it.border ? "true" : "false");
  E.tstroke.disabled = !it.border;
  E.top.value = it.opacity; E.topv.textContent = it.opacity + "%";
  E.tbold.setAttribute("aria-pressed", it.bold ? "true" : "false");
  E.tmono.setAttribute("aria-pressed", it.mono ? "true" : "false");
}

// ---------------- keyboard ----------------
function key(e) {
  if (!E) return;
  const t = e.target;
  if (document.querySelector("dialog[open]")) return;
  if (t && t.closest && t.closest("textarea, select, input:not([type=range]):not([type=color]):not([type=checkbox]), [contenteditable=true]")) return;
  const k = e.key, lk = (k || "").toLowerCase(), mod = e.ctrlKey || e.metaKey;
  if (mod) {
    if (!on || !view || e.altKey) return;
    if (lk === "z") { if (e.shiftKey) redo(); else undo(); e.preventDefault(); }
    else if (lk === "y") { redo(); e.preventDefault(); }
    return;
  }
  if (e.altKey) return;
  if (lk === "d") { setOn(!on); e.preventDefault(); return; }
  if (!on) return;
  const tools = {v: "select", p: "pen", t: "text", a: "area", e: "eraser", h: "H", l: "L"};
  if (tools[lk]) { setTool(tools[lk]); e.preventDefault(); }
  else if (k >= "1" && k <= "7" && k.length === 1) { prefs.front = FRONTS[+k - 1][0]; setTool("front"); e.preventDefault(); }
  else if (lk === "f") { flipClick(); e.preventDefault(); }
  else if (k === "Escape") {
    if (!E.menu.hidden) closeMenu(); else if (sel >= 0) { sel = -1; render(); } else setTool("select");
  } else if ((k === "Delete" || k === "Backspace") && sel >= 0) { deleteSel(); e.preventDefault(); }
}

// ---------------- public ----------------
function init(o) {
  E = {map: o.map, img: o.img, bar: o.bar, btn: o.button, count: o.count, onToggle: o.onToggle};
  E.cv = el("canvas", {class: "ann", "aria-label": "Drawings on the map"});
  E.ctx = E.cv.getContext("2d");
  E.img.insertAdjacentElement("afterend", E.cv);
  const ov = E.map.querySelector("img.ovl");
  if (ov) ov.insertAdjacentElement("afterend", E.cv);     // above the CWA lines
  buildBar(); buildSelUI();
  E.btn.setAttribute("aria-pressed", "false");
  E.btn.addEventListener("click", () => setOn(!on));
  E.cv.addEventListener("pointerdown", down);
  E.cv.addEventListener("dblclick", dbl);
  window.addEventListener("pointermove", move);
  window.addEventListener("pointerup", up);
  window.addEventListener("pointercancel", up);
  document.addEventListener("keydown", key);
  document.addEventListener("pointerdown", e => { if (!E.menu.hidden && !e.target.closest(".fwrap")) closeMenu(); });
  if (window.ResizeObserver) new ResizeObserver(() => { render(); if (editing >= 0) styleEditor(); }).observe(E.img);
  window.addEventListener("storage", e => { if (e.key === STORE) { store = loadStore(); sel = -1; render(); } });
  render();
}
function setView(v) {
  if (!E) return;
  if (!v || !view || v.area !== view.area) { endEdit(); sel = -1; cur = null; drag = null; erasing = null; }
  view = v && v.box && v.nw ? v : null;
  E.cv.hidden = !view;
  render();
}
window.MesoDraw = {init, setView, paint, count: area => (store.areas[area] || []).length};
})();
