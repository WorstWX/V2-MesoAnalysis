/* Option B: draws a map record made by export_hourly.py on a canvas (see DESIGN_OPTION_B.md).
 *
 *   const rec = MesoReplay.parse(await MesoReplay.gunzip(bytes));
 *   await MesoReplay.loadFonts("fonts/");
 *   MesoReplay.draw(rec, canvas, {layers: {base: img, cwa: img}, cwa: true});
 *
 * Everything is in the record: the page size, the map frame, the projection-meter limits of the frame, the
 * grids (as polynomials grid index <-> meters), the field arrays and the drawing calls with matplotlib's own
 * resolved colors / line widths / dashes / z-order. Ported from matplotlib: wind barbs (quiver.Barbs) and contour
 * label placement (contour.ContourLabeler). No dependencies.
 */
(function (root) {
"use strict";
const FORMAT = 1;
const MAGIC = 0x0031424D;              // "MB1\0"
const FONT = "MplSans";                // DejaVu Sans, matplotlib's default font (docs/b/fonts)

async function gunzip(buf) {
  const s = new Blob([buf]).stream().pipeThrough(new DecompressionStream("gzip"));
  return await new Response(s).arrayBuffer();
}

function parse(buf) {
  const dv = new DataView(buf);
  if (dv.getUint32(0, true) !== MAGIC) throw new Error("not a map record");
  const n = dv.getUint32(4, true);
  const rec = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 8, n)));
  if (rec.v !== FORMAT) throw new Error(`map record format ${rec.v}, this page reads ${FORMAT}`);
  Object.defineProperty(rec, "_buf", {value: buf});
  Object.defineProperty(rec, "_base", {value: 8 + n});
  Object.defineProperty(rec, "_cache", {value: new Map()});
  return rec;
}

function arr(rec, id) {
  const key = "a" + id;
  let a = rec._cache.get(key);
  if (a) return a;
  const m = rec.arrays[id];
  const n = m.shape.reduce((x, y) => x * y, 1);
  if (m.enc === "q16") {
    const b = new Uint8Array(rec._buf, rec._base + m.off, 2 * n);
    a = new Float32Array(n);
    let prev = 0;
    const lo = m.lo, sc = m.scale;
    for (let k = 0; k < n; k++) {
      prev = (prev + (b[k] | (b[n + k] << 8))) & 0xFFFF;
      a[k] = prev === 65535 ? NaN : lo + prev * sc;
    }
  } else if (m.enc === "f32") {
    a = new Float32Array(rec._buf.slice(rec._base + m.off, rec._base + m.off + 4 * n));
  } else throw new Error("unknown array encoding " + m.enc);
  rec._cache.set(key, a);
  return a;
}

// ---------- geometry ----------
function poly(c, deg, a, b) {
  let s = 0, k = 0, ap = 1;
  for (let p = 0; p <= deg; p++) {
    let t = ap;
    for (let q = 0; q <= deg - p; q++) { s += c[k++] * t; t *= b; }
    ap *= a;
  }
  return s;
}
function geom(rec) {
  const [fx, fy, fw, fh] = rec.frame, [x0, x1] = rec.xlim, [y0, y1] = rec.ylim;
  const kx = fw / (x1 - x0), ky = fh / (y1 - y0);
  return {fx, fy, fw, fh, W: rec.W, H: rec.H, PT: rec.dpi / 72,
          px: x => fx + (x - x0) * kx, py: y => fy + (y1 - y) * ky,
          mx: p => x0 + (p - fx) / kx, my: p => y1 - (p - fy) / ky};
}
// grid (row, col) -> map meters
function gridXY(g, r, c) {
  const [ny, nx] = g.shape;
  const a = 2 * c / (nx - 1) - 1, b = 2 * r / (ny - 1) - 1;
  return [g.x0 + g.sx * poly(g.fx, g.deg, a, b), g.y0 + g.sy * poly(g.fy, g.deg, a, b)];
}
// (row, col) of every frame pixel center: exact on an 8-pixel lattice, bilinear in between
function pixelGrid(rec, G, gi) {
  const key = "pg" + gi;
  let pg = rec._cache.get(key);
  if (pg) return pg;
  const g = rec.grids[gi], [ny, nx] = g.shape, fw = G.fw, fh = G.fh, S = 8;
  const KX = Math.ceil((fw - 1) / S) + 1, KY = Math.ceil((fh - 1) / S) + 1;
  const LR = new Float64Array(KX * KY), LC = new Float64Array(KX * KY);
  for (let j = 0; j < KY; j++) for (let i = 0; i < KX; i++) {
    const Xn = (G.mx(G.fx + i * S + 0.5) - g.x0) / g.sx, Yn = (G.my(G.fy + j * S + 0.5) - g.y0) / g.sy;
    LC[j * KX + i] = (poly(g.ia, g.ideg, Xn, Yn) + 1) / 2 * (nx - 1);
    LR[j * KX + i] = (poly(g.ib, g.ideg, Xn, Yn) + 1) / 2 * (ny - 1);
  }
  const R = new Float32Array(fw * fh), C = new Float32Array(fw * fh);
  for (let y = 0; y < fh; y++) {
    const j = Math.min(Math.floor(y / S), KY - 2), ty = (y - j * S) / S;
    for (let x = 0; x < fw; x++) {
      const i = Math.min(Math.floor(x / S), KX - 2), tx = (x - i * S) / S, k = j * KX + i;
      const w00 = (1 - tx) * (1 - ty), w10 = tx * (1 - ty), w01 = (1 - tx) * ty, w11 = tx * ty;
      R[y * fw + x] = LR[k] * w00 + LR[k + 1] * w10 + LR[k + KX] * w01 + LR[k + KX + 1] * w11;
      C[y * fw + x] = LC[k] * w00 + LC[k + 1] * w10 + LC[k + KX] * w01 + LC[k + KX + 1] * w11;
    }
  }
  pg = {R, C};
  rec._cache.set(key, pg);
  return pg;
}
// field value at every frame pixel (bilinear; NaN if any of the 4 grid corners is missing)
function sampleField(rec, G, gi, aid) {
  const key = "sf" + gi + ":" + aid;
  let out = rec._cache.get(key);
  if (out) return out;
  const z = arr(rec, aid), [ny, nx] = rec.grids[gi].shape, {R, C} = pixelGrid(rec, G, gi);
  out = new Float32Array(R.length);
  for (let k = 0; k < R.length; k++) {
    const r = R[k], c = C[k];
    if (!(r >= 0 && r <= ny - 1 && c >= 0 && c <= nx - 1)) { out[k] = NaN; continue; }
    const r0 = Math.min(r | 0, ny - 2), c0 = Math.min(c | 0, nx - 2), fr = r - r0, fc = c - c0, i = r0 * nx + c0;
    out[k] = (z[i] * (1 - fc) + z[i + 1] * fc) * (1 - fr) + (z[i + nx] * (1 - fc) + z[i + nx + 1] * fc) * fr;
  }
  rec._cache.set(key, out);
  return out;
}

// ---------- filled contours and hatching (pixel by pixel, like matplotlib's un-antialiased contourf) ----------
const HATCH_DENSITY = 6;               // matplotlib GraphicsContextBase.get_hatch_path(density=6)
function hatchSpec(p, dpi) {
  if (!p) return null;
  const cnt = ch => p.split(ch).length - 1;
  const ne = (cnt("/") + cnt("x") + cnt("X")) * HATCH_DENSITY, nw = (cnt("\\") + cnt("x") + cnt("X")) * HATCH_DENSITY;
  return {ne: ne ? 2 * dpi / ne : 0, nw: nw ? 2 * dpi / nw : 0};
}
function lineCov(d, sp, hw) {            // coverage of a pixel center at signed offset d from a family of lines
  let m = d % sp; if (m < 0) m += sp;
  const dist = Math.min(m, sp - m) / Math.SQRT2;
  return Math.max(0, Math.min(1, hw + 0.5 - dist));
}
// Is the point (fr, fc) of a grid cell (fractions of a cell from corner z00) inside the region z > L, with the region
// bounded the way contourpy draws it: straight lines between the crossings on the cell's edges, saddles decided
// by the mean of the 4 corners.
function above(L, z00, z01, z10, z11, fr, fc) {
  const b0 = z00 > L, b1 = z01 > L, b2 = z10 > L, b3 = z11 > L, n = b0 + b1 + b2 + b3;
  if (n === 0) return false;
  if (n === 4) return true;
  const xb = (L - z00) / (z01 - z00), xt = (L - z10) / (z11 - z10);      // crossings on bottom (r) / top (r+1)
  const yl = (L - z00) / (z10 - z00), yr = (L - z01) / (z11 - z01);      // crossings on left (c) / right (c+1)
  // corner k (0: z00, 1: z01, 2: z10, 3: z11) cut off by the segment between its two edges: is the point on its side?
  const cut = k => {
    let x1, y1, x2, y2, kx, ky;
    if (k === 0) { x1 = xb; y1 = 0; x2 = 0; y2 = yl; kx = 0; ky = 0; }
    else if (k === 1) { x1 = xb; y1 = 0; x2 = 1; y2 = yr; kx = 1; ky = 0; }
    else if (k === 2) { x1 = xt; y1 = 1; x2 = 0; y2 = yl; kx = 0; ky = 1; }
    else { x1 = xt; y1 = 1; x2 = 1; y2 = yr; kx = 1; ky = 1; }
    const sk = (x2 - x1) * (ky - y1) - (y2 - y1) * (kx - x1), sp = (x2 - x1) * (fr - y1) - (y2 - y1) * (fc - x1);
    return sk * sp > 0;
  };
  const B = [b0, b1, b2, b3];
  if (n === 1 || n === 3) {
    const k = B.indexOf(n === 1);
    return cut(k) ? n === 1 : n !== 1;
  }
  if (b0 === b3) {                                   // saddle: z00 and z11 on one side, z01 and z10 on the other
    const mid = (z00 + z01 + z10 + z11) / 4 > L;
    for (const k of (mid === b0 ? [1, 2] : [0, 3])) if (cut(k)) return B[k];
    return mid;
  }
  // two neighbouring corners above: one straight line across the cell
  let x1, y1, x2, y2;
  if (b0 === b1) { x1 = 0; y1 = yl; x2 = 1; y2 = yr; } else { x1 = xb; y1 = 0; x2 = xt; y2 = 1; }
  const s0 = (x2 - x1) * (0 - y1) - (y2 - y1) * (0 - x1), sp = (x2 - x1) * (fr - y1) - (y2 - y1) * (fc - x1);
  return s0 * sp > 0 ? b0 : !b0;
}
function drawFilled(ctx, rec, G, op) {
  const vals = sampleField(rec, G, op.grid, op.a), L = op.levels, n = L.length;
  const z = arr(rec, op.a), [ny, nx] = rec.grids[op.grid].shape, {R, C} = pixelGrid(rec, G, op.grid);
  const lowExt = op.extend === "min" || op.extend === "both", hiExt = op.extend === "max" || op.extend === "both";
  const off = lowExt ? 1 : 0;
  const thr = L.map((v, i) => (i === 0 && op.incl0) ? v - 1 : v);     // matplotlib: lowest band includes zmin
  const hs = op.hatch ? op.hatch.pats.map(p => hatchSpec(p, rec.dpi)) : null;
  const hc = op.hatch ? op.hatch.color : null, hw = op.hatch ? op.hatch.lw * G.PT / 2 : 0;
  const img = new ImageData(G.fw, G.fh), d = img.data;
  const count = v => { let lo = 0, hi = n; while (lo < hi) { const m = (lo + hi) >> 1; if (thr[m] < v) lo = m + 1; else hi = m; } return lo; };
  for (let y = 0; y < G.fh; y++) for (let x = 0; x < G.fw; x++) {
    const k = y * G.fw + x, r = R[k], c = C[k];
    if (!(r >= 0 && r <= ny - 1 && c >= 0 && c <= nx - 1)) continue;
    const r0 = Math.min(r | 0, ny - 2), c0 = Math.min(c | 0, nx - 2), fr = r - r0, fc = c - c0, q = r0 * nx + c0;
    const z00 = z[q], z01 = z[q + 1], z10 = z[q + nx], z11 = z[q + nx + 1];
    const nan = (z00 !== z00) + (z01 !== z01) + (z10 !== z10) + (z11 !== z11);
    let cnt;
    if (nan === 0) {
      // number of levels the point is above: first guess from the bilinear value, then exact cell geometry
      cnt = count(vals[k]);
      while (cnt < n && above(thr[cnt], z00, z01, z10, z11, fr, fc)) cnt++;
      while (cnt > 0 && !above(thr[cnt - 1], z00, z01, z10, z11, fr, fc)) cnt--;
    } else if (nan === 1) {
      // contourpy's corner masking: the triangle of the 3 valid corners is still filled; inside a triangle its
      // straight boundaries are exactly a plane through the corners
      let v;
      if (z11 !== z11) { if (fc + fr > 1) continue; v = z00 + (z01 - z00) * fc + (z10 - z00) * fr; }
      else if (z00 !== z00) { if (fc + fr < 1) continue; v = z11 + (z11 - z10) * (fc - 1) + (z11 - z01) * (fr - 1); }
      else if (z01 !== z01) { if (fr < fc) continue; v = z00 + (z10 - z00) * fr + (z11 - z10) * fc; }
      else { if (fr > fc) continue; v = z00 + (z01 - z00) * fc + (z11 - z01) * fr; }
      cnt = count(v);
    } else continue;
    let i;
    if (cnt === 0) i = lowExt ? -1 : null;
    else if (cnt === n) i = hiExt ? n - 1 : null;
    else i = cnt - 1;
    if (i === null) continue;
    const b = i + off, f = op.face[b];
    let cr = f[0], cg = f[1], cb = f[2], ca = f[3];
    const h = hs && hs[b];
    if (h) {
      const X = G.fx + x + 0.5, Y = G.fy + y + 0.5;
      let cov = 0;
      if (h.ne) cov = lineCov(X + Y - HATCH_PHASE, h.ne, hw);
      if (h.nw) cov = Math.max(cov, lineCov(X - Y - HATCH_PHASE, h.nw, hw));
      const ha = hc[3] * cov;
      if (ha > 0) {
        const oa = ha + ca * (1 - ha);
        cr = (hc[0] * ha + cr * ca * (1 - ha)) / oa; cg = (hc[1] * ha + cg * ca * (1 - ha)) / oa;
        cb = (hc[2] * ha + cb * ca * (1 - ha)) / oa; ca = oa;
      }
    }
    if (ca <= 0) continue;
    const p = 4 * k;
    d[p] = cr; d[p + 1] = cg; d[p + 2] = cb; d[p + 3] = Math.round(ca * 255);
  }
  const oc = document.createElement("canvas");
  oc.width = G.fw; oc.height = G.fh;
  oc.getContext("2d").putImageData(img, 0, 0);
  ctx.drawImage(oc, G.fx, G.fy);
}
let HATCH_PHASE = 0;

// ---------- contour lines (marching squares, one vertex per crossed grid edge) ----------
// Same vertices, direction, start points and order as contourpy's mpl2014 lines (what matplotlib draws, and what
// its label placement and dash patterns depend on): each line runs with higher values on its left; lines that
// start at the grid edge or a data gap come first (by the row-major index of their first cell), then closed loops,
// each starting where it leaves the first cell (row-major) it passes through.
function isolines(z, ny, nx, lev) {
  const NH = ny * (nx - 1), NE = NH + (ny - 1) * nx;
  const next = new Int32Array(NE).fill(-1), hasIn = new Uint8Array(NE), segCell = new Int32Array(NE);
  const cellSegs = [];
  let cell = 0;
  const add = (a, b) => { next[a] = b; hasIn[b] = 1; segCell[a] = cell; cellSegs.push(a, b); };
  for (let r = 0; r < ny - 1; r++) {
    for (let c = 0; c < nx - 1; c++) {
      const i = r * nx + c, z00 = z[i], z01 = z[i + 1], z10 = z[i + nx], z11 = z[i + nx + 1];
      if (z00 !== z00 || z01 !== z01 || z10 !== z10 || z11 !== z11) continue;
      const idx = (z00 > lev) | ((z01 > lev) << 1) | ((z11 > lev) << 2) | ((z10 > lev) << 3);
      if (idx === 0 || idx === 15) continue;
      cell = r * (nx - 1) + c;
      // edges of the cell: Bo (row r), To (row r+1), Le (col c), Ri (col c+1)
      const Bo = r * (nx - 1) + c, To = Bo + (nx - 1), Le = NH + r * nx + c, Ri = Le + 1;
      const mid = (z00 + z01 + z10 + z11) / 4 > lev;
      switch (idx) {
        case 1: add(Bo, Le); break;     case 14: add(Le, Bo); break;
        case 2: add(Ri, Bo); break;     case 13: add(Bo, Ri); break;
        case 4: add(To, Ri); break;     case 11: add(Ri, To); break;
        case 8: add(Le, To); break;     case 7: add(To, Le); break;
        case 3: add(Ri, Le); break;     case 12: add(Le, Ri); break;
        case 6: add(To, Bo); break;     case 9: add(Bo, To); break;
        case 5: if (mid) { add(Bo, Ri); add(To, Le); } else { add(Bo, Le); add(To, Ri); } break;
        case 10: if (mid) { add(Le, Bo); add(Ri, To); } else { add(Ri, Bo); add(Le, To); } break;
      }
    }
  }
  const pt = e => {
    if (e < NH) {
      const r = (e / (nx - 1)) | 0, c = e - r * (nx - 1), i = r * nx + c;
      return [r, c + (lev - z[i]) / (z[i + 1] - z[i])];
    }
    const e2 = e - NH, r = (e2 / nx) | 0, c = e2 - r * nx, i = r * nx + c;
    return [r + (lev - z[i]) / (z[i + nx] - z[i]), c];
  };
  const seen = new Uint8Array(NE), out = [];
  const starts = [];
  for (let e = 0; e < NE; e++) if (next[e] !== -1 && !hasIn[e]) starts.push(e);
  starts.sort((a, b) => segCell[a] - segCell[b] || a - b);
  for (const s of starts) {
    const pts = [];
    for (let cur = s; cur !== -1 && !seen[cur]; cur = next[cur]) { seen[cur] = 1; pts.push(pt(cur)); }
    if (pts.length > 1) out.push({pts, closed: false});
  }
  for (let k = 0; k < cellSegs.length; k += 2) {
    const b = cellSegs[k + 1];
    if (seen[b]) continue;
    const pts = [];
    let cur = b;
    do { seen[cur] = 1; pts.push(pt(cur)); cur = next[cur]; } while (cur !== -1 && cur !== b && !seen[cur]);
    const closed = cur === b;
    if (closed) pts.push(pts[0]);
    if (pts.length > 1) out.push({pts, closed});
  }
  return out;
}

// ---------- contour labels: port of matplotlib ContourLabeler (print_label, locate_label, split path) ----------
function interp1(x, xp, fp) {            // np.interp (xp non-decreasing), clamped
  const n = xp.length;
  if (x <= xp[0]) return fp[0];
  if (x >= xp[n - 1]) return fp[n - 1];
  let lo = 0, hi = n - 1;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (xp[m] <= x) lo = m; else hi = m; }
  const dx = xp[hi] - xp[lo];
  return dx > 0 ? fp[lo] + (fp[hi] - fp[lo]) * (x - xp[lo]) / dx : fp[hi];
}
function printLabel(P, lw) {
  const n = P.length;
  if (n > 10 * lw) return true;
  if (!n) return false;
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (const [x, y] of P) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
  return x1 - x0 > 1.2 * lw || y1 - y0 > 1.2 * lw;
}
function locateLabel(P, lw, placed) {
  const n = P.length;
  const nBlocks = lw > 1 ? Math.ceil(n / lw) : 1;
  const bs = nBlocks === 1 ? n : Math.floor(lw);
  const at = (bi, j) => P[(bi * bs + j) % n];
  const dist = [];
  for (let bi = 0; bi < nBlocks; bi++) {
    const [xf, yf] = at(bi, 0), [xl, yl] = at(bi, bs - 1);
    const l = Math.hypot(xl - xf, yl - yf);
    let s = 0;
    for (let j = 0; j < bs; j++) {
      const [x, y] = at(bi, j);
      s += Math.abs((yf - y) * (xl - xf) - (xf - x) * (yl - yf)) / l;
    }
    dist.push(s);
  }
  const hb = bs >> 1;
  const order = dist.map((d, i) => i).sort((a, b) => {
    const da = dist[a], db = dist[b];
    if (da !== da) return db !== db ? a - b : 1;
    if (db !== db) return -1;
    return da - db || a - b;
  });
  const th = (1.2 * lw) ** 2;
  let idx = order[0], x, y;
  for (const cand of [...order, order[0]]) {
    idx = cand;
    [x, y] = at(cand, hb);
    if (!placed.some(([px, py]) => (x - px) ** 2 + (y - py) ** 2 < th)) break;
  }
  return [x, y, (idx * bs + hb) % n];
}
function splitPath(P, closed, idx, lw, spacing, rsu) {
  let cc = P;
  if (closed) { cc = P.slice(idx, P.length - 1).concat(P.slice(0, idx + 1)); idx = 0; }
  const xs = cc.map(p => p[0]), ys = cc.map(p => p[1]);
  const cpl = [0];
  for (let i = 1; i < cc.length; i++) cpl.push(cpl[i - 1] + Math.hypot(xs[i] - xs[i - 1], ys[i] - ys[i - 1]));
  const c0 = cpl[idx];
  for (let i = 0; i < cpl.length; i++) cpl[i] -= c0;
  const tgt = [-lw / 2, lw / 2];
  if (closed) tgt[0] += cpl[cpl.length - 1] - cpl[0];
  const sx0 = interp1(tgt[0], cpl, xs), sx1 = interp1(tgt[1], cpl, xs);
  const sy0 = interp1(tgt[0], cpl, ys), sy1 = interp1(tgt[1], cpl, ys);
  let angle = Math.atan2(-(sy1 - sy0), sx1 - sx0) * 180 / Math.PI;     // matplotlib screen space is y-up
  if (rsu) angle = ((((angle + 90) % 180) + 180) % 180) - 90;
  tgt[0] -= spacing; tgt[1] += spacing;
  const ii = cpl.map((_, i) => i);
  const ix = t => (t < cpl[0] || t > cpl[cpl.length - 1]) ? -1 : interp1(t, cpl, ii);
  const i0 = Math.floor(ix(tgt[0])), i1 = Math.ceil(ix(tgt[1]));
  const p0 = [interp1(tgt[0], cpl, xs), interp1(tgt[0], cpl, ys)];
  const p1 = [interp1(tgt[1], cpl, xs), interp1(tgt[1], cpl, ys)];
  const parts = [];
  if (closed) {
    if (i0 !== -1 && i1 !== -1) parts.push([p1, ...cc.slice(i1, i0 + 1), p0]);
  } else {
    if (i0 !== -1) parts.push([...cc.slice(0, i0 + 1), p0]);
    if (i1 !== -1) parts.push([p1, ...cc.slice(i1)]);
  }
  return [angle, parts];
}
function prepContour(rec, G, op) {
  const g = rec.grids[op.grid], [ny, nx] = g.shape, z = arr(rec, op.a);
  let zmin = Infinity, zmax = -Infinity;
  for (let k = 0; k < z.length; k++) { const v = z[k]; if (v < zmin) zmin = v; if (v > zmax) zmax = v; }
  // lines in map meters
  const comps = op.levels.map(lev => (lev < zmin || lev >= zmax) ? [] :
    isolines(z, ny, nx, lev).map(l => ({xy: l.pts.map(([r, c]) => gridXY(g, r, c)), closed: l.closed})));
  const labelSets = [];
  for (const lab of op.labels || []) {
    // labels are placed in the screen space matplotlib had when clabel() ran (y flipped to point down here)
    let to, from;
    if (lab.M) {
      const [a, b, c, d, e, f] = lab.M, det = a * d - b * c;
      to = ([x, y]) => [a * x + c * y + e, -(b * x + d * y + f)];
      from = ([u, w]) => { const X = u - e, Y = -w - f; return [(d * X - c * Y) / det, (-b * X + a * Y) / det]; };
    } else {
      to = ([x, y]) => [G.px(x), G.py(y)];
      from = ([u, w]) => [G.mx(u), G.my(w)];
    }
    const placed = [], out = [];
    lab.idx.forEach((li, k) => {
      const lw = lab.w[k], next = [];
      for (const cp of comps[li]) {
        const P = cp.xy.map(to);
        if (!printLabel(P, lw)) { next.push(cp); continue; }
        const [x, y, idx] = locateLabel(P, lw, placed);
        const [rot, parts] = splitPath(P, cp.closed, idx, lw, lab.spacing, lab.rsu);
        placed.push([x, y]);
        const [X, Y] = from([x, y]);
        out.push({x: G.px(X), y: G.py(Y), rot, text: lab.text[k], color: lab.color[k], w: lw,
                  gx: lab.gx ? lab.gx[k] : null});
        if (lab.inline) for (const p of parts) next.push({xy: p.map(from), closed: false});
        else next.push(cp);
      }
      comps[li] = next;
    });
    labelSets.push({lab, labels: out});
  }
  // to canvas pixels for drawing
  const pcomps = comps.map(cs => cs.map(cp => ({pts: cp.xy.map(([x, y]) => [G.px(x), G.py(y)]), closed: cp.closed})));
  return {comps: pcomps, labelSets};
}
const css = c => `rgba(${c[0]},${c[1]},${c[2]},${c[3]})`;
// Agg clips every unfilled path to the picture (+1 px) before dashing, so a dash pattern restarts where a line
// enters the picture. Same here (Liang-Barsky per segment).
function clipPolyline(P, x0, y0, x1, y1) {
  const out = [];
  let cur = null;
  for (let i = 0; i < P.length - 1; i++) {
    const [ax, ay] = P[i], [bx, by] = P[i + 1], dx = bx - ax, dy = by - ay;
    let t0 = 0, t1 = 1, ok = true;
    const pp = [-dx, dx, -dy, dy], qq = [ax - x0, x1 - ax, ay - y0, y1 - ay];
    for (let k = 0; k < 4 && ok; k++) {
      if (pp[k] === 0) { if (qq[k] < 0) ok = false; continue; }
      const t = qq[k] / pp[k];
      if (pp[k] < 0) { if (t > t1) ok = false; else if (t > t0) t0 = t; }
      else { if (t < t0) ok = false; else if (t < t1) t1 = t; }
    }
    if (!ok) { cur = null; continue; }
    if (!cur || t0 > 0) { cur = [[ax + t0 * dx, ay + t0 * dy]]; out.push(cur); }
    cur.push([ax + t1 * dx, ay + t1 * dy]);
    if (t1 < 1) cur = null;
  }
  return out;
}
function drawLines(ctx, G, op, comps) {
  ctx.lineCap = "butt"; ctx.lineJoin = "round";
  op.levels.forEach((_, i) => {
    if (!comps[i].length) return;
    ctx.strokeStyle = css(op.colors[i]);
    ctx.lineWidth = op.lw[i] * G.PT;
    const ds = op.dash[i];
    ctx.setLineDash(ds ? ds[1].map(v => v * G.PT) : []);
    ctx.lineDashOffset = ds ? ds[0] * G.PT : 0;
    for (const cp of comps[i]) {
      const pieces = clipPolyline(cp.pts, -1, -1, G.W + 1, G.H + 1);
      const whole = pieces.length === 1 && pieces[0].length === cp.pts.length;
      for (const P of pieces) {
        ctx.beginPath();
        ctx.moveTo(P[0][0], P[0][1]);
        for (let k = 1; k < P.length; k++) ctx.lineTo(P[k][0], P[k][1]);
        if (cp.closed && whole) ctx.closePath();
        ctx.stroke();
      }
    }
  });
  ctx.setLineDash([]);
}
function drawLabels(ctx, G, set) {
  const {lab, labels} = set;
  ctx.font = `${lab.size * G.PT}px ${FONT}`;
  ctx.textBaseline = "alphabetic"; ctx.textAlign = "left";
  const [lh, ld] = lab.lp;
  for (const L of labels) {
    ctx.save();
    ctx.translate(L.x, L.y);
    ctx.rotate(-L.rot * Math.PI / 180);
    ctx.fillStyle = css(L.color);
    ctx.translate(-L.w / 2, lh / 2 - ld);
    glyphText(ctx, L.text, L.gx);
    ctx.restore();
  }
}

// ---------- wind barbs: port of matplotlib.quiver.Barbs ----------
function roundHalfEven(x) {
  const r = Math.round(x);
  return (Math.abs(x % 1) === 0.5 && r % 2 !== 0) ? r - 1 : r;
}
const CIRC = Array.from({length: 21}, (_, i) => {
  const t = 2 * Math.PI / 20 * i + Math.PI / 2;
  return [Math.cos(t), Math.sin(t)];
});
function barbVerts(op, u, v) {
  const L = op.length, sz = op.sizes, inc = op.inc;
  const spacing = L * sz.spacing, fh = L * sz.height, fw = L * sz.width, er = L * sz.emptybarb;
  let mag = Math.hypot(u, v);
  if (op.rounding) mag = inc.half * roundHalfEven(mag / inc.half);
  const nflags = Math.floor(mag / inc.flag); mag -= nflags * inc.flag;
  const nbarbs = Math.floor(mag / inc.full); mag -= nbarbs * inc.full;
  const half = mag >= inc.half;
  if (!(half || nflags > 0 || nbarbs > 0)) {
    const c = CIRC.map(([x, y]) => [x * er, y * er]);
    return op.fill_empty ? c : c.concat(c.slice().reverse());
  }
  const endy = op.pivot === "middle" ? -L / 2 : (op.pivot === "tip" ? 0 : +op.pivot);
  const bh = op.flip ? -fh : fh;
  const V = [[0, endy]];
  let offset = L;
  for (let i = 0; i < nflags; i++) {
    if (offset !== L) offset += spacing / 2;
    V.push([0, endy + offset], [bh, endy - fw / 2 + offset], [0, endy - fw + offset]);
    offset -= fw + spacing;
  }
  for (let i = 0; i < nbarbs; i++) {
    V.push([0, endy + offset], [bh, endy + offset + fw / 2], [0, endy + offset]);
    offset -= spacing;
  }
  if (half) {
    if (offset === L) { V.push([0, endy + offset]); offset -= 1.5 * spacing; }
    V.push([0, endy + offset], [bh / 2, endy + offset + fw / 4], [0, endy + offset]);
  }
  const th = Math.atan2(v, u) + Math.PI / 2, ct = Math.cos(th), st = Math.sin(th);
  return V.map(([x, y]) => [x * ct - y * st, x * st + y * ct]);
}
function drawBarbs(ctx, rec, G, op) {
  const xy = arr(rec, op.xy), uv = arr(rec, op.uv);
  const s = Math.sqrt(op.length * op.length / 4) * G.PT;      // Barbs: sizes = length**2 / 4 (points)
  ctx.fillStyle = css(op.fc); ctx.strokeStyle = css(op.ec);
  ctx.lineWidth = op.lw * G.PT; ctx.lineJoin = "round"; ctx.lineCap = "butt";
  for (let i = 0; i < op.n; i++) {
    const X = G.px(xy[2 * i]), Y = G.py(xy[2 * i + 1]);
    const V = barbVerts(op, uv[2 * i], uv[2 * i + 1]);
    ctx.beginPath();
    ctx.moveTo(X + s * V[0][0], Y - s * V[0][1]);
    for (let k = 1; k < V.length; k++) ctx.lineTo(X + s * V[k][0], Y - s * V[k][1]);
    ctx.closePath();
    if (op.fc[3] > 0) ctx.fill();
    if (op.lw > 0 && op.ec[3] > 0) ctx.stroke();
  }
}

// ---------- text, lines, rectangles (positions measured by matplotlib) ----------
// Draw at the origin; each character at matplotlib's own glyph position when the record has them (its hinted
// advances and kerning differ from the browser's by ~1%, which adds up along a title).
function glyphText(ctx, s, gx) {
  const ch = [...s];
  if (gx && gx.length === ch.length) for (let i = 0; i < ch.length; i++) ctx.fillText(ch[i], gx[i], 0);
  else ctx.fillText(s, 0, 0);
}
function drawText(ctx, G, p) {
  if (p.box) {
    const b = p.box, rad = b.round ? Math.min(b.w, b.h) * 0.15 : 0;
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(b.x, b.y, b.w, b.h, rad); else ctx.rect(b.x, b.y, b.w, b.h);
    if (b.fc[3] > 0) { ctx.fillStyle = css(b.fc); ctx.fill(); }
    if (b.lw > 0 && b.ec[3] > 0) { ctx.strokeStyle = css(b.ec); ctx.lineWidth = b.lw * G.PT; ctx.stroke(); }
  }
  ctx.font = `${p.bold ? "bold " : ""}${p.size * G.PT}px ${FONT}`;
  ctx.fillStyle = css(p.color);
  ctx.textBaseline = "alphabetic"; ctx.textAlign = "left";
  for (const [s, x, y, gx] of p.lines) {
    ctx.save(); ctx.translate(x, y);
    if (p.rot) ctx.rotate(-p.rot * Math.PI / 180);
    glyphText(ctx, s, gx);
    ctx.restore();
  }
}
function drawPolyline(ctx, G, p) {
  ctx.strokeStyle = css(p.color);
  ctx.lineWidth = p.lw * G.PT; ctx.lineCap = "butt"; ctx.lineJoin = "miter"; ctx.setLineDash([]);
  ctx.beginPath();
  ctx.moveTo(p.pts[0], p.pts[1]);
  for (let k = 2; k < p.pts.length; k += 2) ctx.lineTo(p.pts[k], p.pts[k + 1]);
  if (p.closed) ctx.closePath();
  ctx.stroke();
}
function drawChrome(ctx, G, p) {
  if (p.t === "rect") {
    ctx.fillStyle = css(p.fill);
    const x0 = Math.round(p.x), y0 = Math.round(p.y);
    ctx.fillRect(x0, y0, Math.round(p.x + p.w) - x0, Math.round(p.y + p.h) - y0);
  } else if (p.t === "line") drawPolyline(ctx, G, p);
  else if (p.t === "text") drawText(ctx, G, p);
}

// ---------- the whole map ----------
// opts.layers: {base: HTMLImageElement|null, cwa: HTMLImageElement|null}; opts.cwa: draw the CWA outlines
function draw(rec, canvas, opts = {}) {
  const t0 = performance.now();
  canvas.width = rec.W; canvas.height = rec.H;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, rec.W, rec.H);
  const G = geom(rec), items = [], layers = opts.layers || {};
  const img = im => c => c.drawImage(im, G.fx, G.fy, G.fw, G.fh);
  if (layers.base) items.push({z: rec.layers.base_z, seq: -2, clip: true, f: img(layers.base)});
  if (opts.cwa && layers.cwa) items.push({z: rec.layers.cwa_z, seq: -1, clip: true, f: img(layers.cwa)});
  for (const op of rec.ops) {
    if (op.t === "cf") items.push({z: op.z, seq: op.seq, clip: true, f: c => drawFilled(c, rec, G, op)});
    else if (op.t === "c") {
      const pc = prepContour(rec, G, op);
      items.push({z: op.z, seq: op.seq, clip: true, f: c => drawLines(c, G, op, pc.comps)});
      for (const s of pc.labelSets) items.push({z: s.lab.z, seq: s.lab.seq, clip: true, f: c => drawLabels(c, G, s)});
    } else if (op.t === "barbs") items.push({z: op.z, seq: op.seq, clip: true, f: c => drawBarbs(c, rec, G, op)});
    else if (op.t === "text") items.push({z: op.z, seq: op.seq, clip: op.clip, f: c => drawText(c, G, op.prim)});
    else if (op.t === "path") items.push({z: op.z, seq: op.seq, clip: !!op.clip, f: c => drawPolyline(c, G, op)});
  }
  items.sort((a, b) => a.z - b.z || a.seq - b.seq);
  for (const it of items) {
    ctx.save();
    if (it.clip) { ctx.beginPath(); ctx.rect(G.fx, G.fy, G.fw, G.fh); ctx.clip(); }
    it.f(ctx);
    ctx.restore();
  }
  for (const p of rec.chrome || []) { ctx.save(); drawChrome(ctx, G, p); ctx.restore(); }
  return performance.now() - t0;
}

let fontsPromise = null;
function loadFonts(base) {
  if (!fontsPromise) {
    const faces = [new FontFace(FONT, `url(${base}DejaVuSans-mpl.ttf)`, {weight: "normal"}),
                   new FontFace(FONT, `url(${base}DejaVuSans-Bold-mpl.ttf)`, {weight: "bold"})];
    fontsPromise = Promise.all(faces.map(f => f.load().then(ff => document.fonts.add(ff))));
  }
  return fontsPromise;
}

root.MesoReplay = {FORMAT, gunzip, parse, draw, loadFonts, arr,
                   setHatchPhase: p => { HATCH_PHASE = p; }, _internals: {isolines, locateLabel, splitPath, barbVerts}};
})(typeof window !== "undefined" ? window : globalThis);
