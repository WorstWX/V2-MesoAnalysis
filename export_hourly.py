"""Option B exporter: record how each map is drawn, so the browser can draw it (see DESIGN_OPTION_B.md).

For every (hour, area, map) this runs meso_core._draw_map_png exactly as option A does, but the drawing calls
(contourf, contour, clabel, barbs, add_feature, ...) are replaced by recorders and savefig renders nothing.
Kept per map: the field arrays (quantized + compressed), contour levels / colors / line styles / labels, barb
positions and vectors, and the finished page layout (map frame, title, color bars) as measured by matplotlib.
docs/b/replay.js draws it on a canvas. Option A (render_hourly.py, render.yml) is not changed by any of this.

Storage (same layout idea as option A, under the prefix b/ of the same bucket; A never reads or deletes b/):

    b/manifest.json                             hours, menus, areas                          (no-cache)
    b/maps/<YYYYMMDDHH>/<ver>/index.json        per area: byte offset / length of each map record
    b/maps/<YYYYMMDDHH>/<ver>/<area>.bin        gzip'd map records of one area, back to back
    b/layers/<area>-<kind>-<w>x<h>-<hash>.png   base map / CWA outlines, drawn once per area and frame size

Usage:
    python export_hourly.py                                    # spike: 8 test offices x 6 maps, latest hour, to S3
    python export_hourly.py --out ./b_data                     # to a local folder instead of S3
    python export_hourly.py --areas SLC --params "Surface-Based CAPE & CIN|500mb Wind Speed (kt)"
    python export_hourly.py --sample ./sample --reference      # also keep a local copy + option A's pictures
"""
import argparse
import gzip
import hashlib
import io
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
import warnings
from datetime import datetime, timezone

os.environ.setdefault('MPLBACKEND', 'Agg')
import numpy as np                                   # noqa: E402
import matplotlib                                    # noqa: E402
from matplotlib import colors as mcolors             # noqa: E402
from matplotlib.figure import Figure as _MplFigure   # noqa: E402
from matplotlib.font_manager import FontProperties   # noqa: E402
from matplotlib.text import Text                     # noqa: E402

import render_hourly as A                            # option A's helpers (unchanged): stores, plan, areas, CWA

# ------------------------------------------------------------------------------------------
# SETTINGS
# ------------------------------------------------------------------------------------------
FORMAT = 1                 # map record format (docs/b/replay.js checks it)
PREFIX = 'b'               # bucket prefix for everything option B writes
SPIKE_AREAS = ['SLC', 'GJT', 'PIH', 'BOI', 'LKN', 'VEF', 'FGZ', 'RIW']
SPIKE_PARAMS = ['Significant Tornado Parameter (Effective Layer)', 'Supercell Composite (Right-Moving)',
                'Effective Bulk Shear (kt)', 'Surface-Based CAPE & CIN', '500mb Wind Speed (kt)',
                'Surface Temp, Dewpoint, and PMSL']
KEEP_HOURS = 4             # Latest + 3 past
GZIP_LEVEL = 6
FIT_TOL = 5e-5             # grid -> map polynomial: max error as a fraction of the grid's size (~0.04 px)
FIT_TOL_CELLS = 0.01       # map -> grid polynomial: max error in grid cells
MAGIC = b'MB1\0'
QUANT_PER_SPACING = 2048    # field values kept to 1/2048 of the smallest gap between the contour levels drawn from them


def log(msg):
    print(f"[export {datetime.now(timezone.utc):%H:%M:%S}] {msg}", flush=True)


# ------------------------------------------------------------------------------------------
# SMALL HELPERS
# ------------------------------------------------------------------------------------------
def _rgba(c, alpha=None):
    r, g, b, a = mcolors.to_rgba(c, alpha)
    return [int(round(r * 255)), int(round(g * 255)), int(round(b * 255)), round(float(a), 4)]


def _rgba_rows(arr):
    arr = np.asarray(arr, dtype=float)
    if arr.size == 0:
        return [[0, 0, 0, 0.0]]
    arr = np.atleast_2d(arr)
    return [[int(round(r * 255)), int(round(g * 255)), int(round(b * 255)), round(float(a), 4)]
            for r, g, b, a in arr]


def _tile(lst, n):
    lst = list(lst)
    if not lst:
        return [None] * n
    return (lst * (n // len(lst) + 1))[:n]


def _dash(ls):
    """matplotlib (offset, on-off sequence in points) -> [offset, [seq]] or None for solid."""
    try:
        off, seq = ls
    except (TypeError, ValueError):
        return None
    if seq is None or len(seq) == 0:
        return None
    return [round(float(off), 4), [round(float(s), 4) for s in seq]]


def _is_bold(w):
    if isinstance(w, (int, float)):
        return w >= 600
    return str(w).lower() in ('bold', 'heavy', 'black', 'semibold', 'demibold', 'demi', 'extra bold', 'ultrabold')


def _r(v, nd=2):
    return round(float(v), nd)


# ------------------------------------------------------------------------------------------
# ARRAYS: fields quantized (finer than any contour needs), delta along rows, byte planes split -- compresses well
# under gzip. Encoded when the record is packed, once every contour level drawn from a field is known.
# ------------------------------------------------------------------------------------------
class _Arrays:
    def __init__(self):
        self.items, self.by_hash, self.levels = [], {}, {}

    def _add(self, key, item):
        if key in self.by_hash:
            return self.by_hash[key]
        i = len(self.items)
        self.items.append(item)
        self.by_hash[key] = i
        return i

    def field(self, a, levels=None):
        a = np.ascontiguousarray(a, dtype=np.float64)
        i = self._add(('q', a.shape, hashlib.sha1(a.tobytes()).hexdigest()), ('field', a))
        if levels is not None:
            self.levels.setdefault(i, []).extend(levels)
        return i

    def f32(self, a):
        a = np.ascontiguousarray(a, dtype='<f4')
        return self._add(('f', a.shape, hashlib.sha1(a.tobytes()).hexdigest()), ('f32', a))

    def encode(self, i):
        kind, a = self.items[i]
        if kind == 'f32':
            return a.tobytes(), {'enc': 'f32', 'shape': list(a.shape)}
        fin = np.isfinite(a)
        codes = np.full(a.shape, 65535, dtype=np.uint16)
        lo, scale = 0.0, 1.0
        if fin.any():
            lo, hi = float(a[fin].min()), float(a[fin].max())
            scale = (hi - lo) / 65534.0 if hi > lo else 1.0
            lv = np.unique([v for v in self.levels.get(i, []) if np.isfinite(v)])
            gaps = np.diff(lv)
            gaps = gaps[gaps > 0]
            if gaps.size:
                scale = max(scale, float(gaps.min()) / QUANT_PER_SPACING)
            codes[fin] = np.clip(np.rint((a[fin] - lo) / scale), 0, 65534).astype(np.uint16)
        d = np.diff(codes.ravel().astype(np.int32), prepend=0).astype(np.uint16)
        b = d.view(np.uint8).reshape(-1, 2)        # little-endian: low byte, high byte
        payload = np.concatenate([b[:, 0], b[:, 1]]).tobytes()
        return payload, {'enc': 'q16', 'shape': list(a.shape), 'lo': lo, 'scale': scale}


# ------------------------------------------------------------------------------------------
# GRID GEOMETRY: grid index (row, col) <-> map projection meters as two polynomials, so the browser needs
# no projection code. The fit is checked on every grid point; its error is logged.
# ------------------------------------------------------------------------------------------
_GRID_FITS = {}


def _terms(deg):
    return [(p, q) for p in range(deg + 1) for q in range(deg + 1 - p)]


def _vander(a, b, deg):
    return np.stack([a ** p * b ** q for p, q in _terms(deg)], axis=-1)


def _fit_poly(sa, sb, targets, va, vb, vtargets, tol, max_deg=9):
    """Smallest degree whose max error over the check points is below tol (per target)."""
    best = None
    for deg in range(1, max_deg + 1):
        V = _vander(sa, sb, deg)
        coefs = [np.linalg.lstsq(V, t, rcond=None)[0] for t in targets]
        VV = _vander(va, vb, deg)
        errs = [float(np.max(np.abs(VV @ c - t))) for c, t in zip(coefs, vtargets)]
        best = (deg, coefs, errs)
        if max(e / tt for e, tt in zip(errs, tol)) < 1.0:
            break
    return best


def grid_fit(X, Y):
    X, Y = np.asarray(X, dtype=np.float64), np.asarray(Y, dtype=np.float64)
    ny, nx = X.shape
    key = (X.shape, *(round(float(v), 1) for v in (X[0, 0], Y[0, 0], X[-1, -1], Y[-1, -1], X[0, -1], Y[-1, 0])))
    if key in _GRID_FITS:
        return _GRID_FITS[key]
    x0, sx = 0.5 * (X.max() + X.min()), max(0.5 * (X.max() - X.min()), 1.0)
    y0, sy = 0.5 * (Y.max() + Y.min()), max(0.5 * (Y.max() - Y.min()), 1.0)
    R, C = np.meshgrid(np.arange(ny), np.arange(nx), indexing='ij')
    A_ = 2.0 * C / max(nx - 1, 1) - 1.0
    B_ = 2.0 * R / max(ny - 1, 1) - 1.0
    Xn, Yn = (X - x0) / sx, (Y - y0) / sy
    fit_step = max(1, int(max(ny, nx) / 90))
    rows = sorted(set(list(range(0, ny, fit_step)) + [ny - 1]))
    cols = sorted(set(list(range(0, nx, fit_step)) + [nx - 1]))
    sub = np.ix_(rows, cols)
    chk = (slice(None, None, 2), slice(None, None, 2)) if ny * nx > 60_000 else (slice(None), slice(None))
    fdeg, (fx, fy), ferr = _fit_poly(A_[sub].ravel(), B_[sub].ravel(), [Xn[sub].ravel(), Yn[sub].ravel()],
                                     A_[chk].ravel(), B_[chk].ravel(), [Xn[chk].ravel(), Yn[chk].ravel()],
                                     tol=[FIT_TOL, FIT_TOL])
    cell_a, cell_b = 2.0 / max(nx - 1, 1), 2.0 / max(ny - 1, 1)
    ideg, (ia, ib), ierr = _fit_poly(Xn[sub].ravel(), Yn[sub].ravel(), [A_[sub].ravel(), B_[sub].ravel()],
                                     Xn[chk].ravel(), Yn[chk].ravel(), [A_[chk].ravel(), B_[chk].ravel()],
                                     tol=[FIT_TOL_CELLS * cell_a, FIT_TOL_CELLS * cell_b])
    g = {'shape': [ny, nx], 'x0': x0, 'sx': sx, 'y0': y0, 'sy': sy,
         'deg': fdeg, 'fx': [float(v) for v in fx], 'fy': [float(v) for v in fy],
         'ideg': ideg, 'ia': [float(v) for v in ia], 'ib': [float(v) for v in ib],
         'err_m': max(ferr[0] * sx, ferr[1] * sy), 'ierr_cells': max(ierr[0] / cell_a, ierr[1] / cell_b)}
    _GRID_FITS[key] = g
    return g


# ------------------------------------------------------------------------------------------
# THE RECORDER
# ------------------------------------------------------------------------------------------
_REC = None     # recorder for the map being drawn in this process (one map at a time per process)
_SCRATCH = None


def _scratch_axes():
    """Plain axes where tiny real contour / barb sets are made, so matplotlib itself resolves colors, line
    styles, hatches and z-order for each recorded call (exactly as option A would get them)."""
    global _SCRATCH
    if _SCRATCH is None:
        _SCRATCH = _MplFigure().add_subplot()
    else:
        _SCRATCH.cla()
    return _SCRATCH

RECORDED = ('contourf', 'contour', 'clabel', 'barbs', 'text', 'add_feature', 'add_geometries')
UNSUPPORTED = ('quiver', 'streamplot', 'plot', 'scatter', 'pcolormesh', 'pcolor', 'imshow', 'fill',
               'fill_between', 'add_patch', 'add_collection', 'legend', 'annotate', 'arrow', 'tricontour',
               'tricontourf', 'hexbin', 'add_image', 'stock_img', 'gridlines')
HATCH_OK = set('/\\')


def _make_stub(name, orig):
    def stub(self, *args, **kw):
        rec = _REC
        if rec is None or self is not rec.map_ax:
            return orig(self, *args, **kw)
        if name in UNSUPPORTED:
            rec.unsupported(name)
            return None
        return getattr(rec, '_on_' + name)(self, orig, *args, **kw)
    stub.__name__ = name
    return stub


class _Ref:
    """Returned by the contour / contourf recorders: enough for clabel(), colorbar() and set_hatchcolor()."""
    def __init__(self, op, real, extra):
        self.op, self.real, self.extra = op, real, extra
        self.levels = real.levels

    def set_hatchcolor(self, c):
        if self.op.get('hatch'):
            self.op['hatch']['color'] = _rgba(c)

    def __getattr__(self, name):
        return getattr(self.real, name)


class RecFigure(_MplFigure):
    """The Figure meso_core gets while recording. Real layout (title, color bars); no rendering."""
    def add_subplot(self, *args, **kw):
        ax = super().add_subplot(*args, **kw)
        if _REC is not None and _REC.map_ax is None:
            _REC.register(self, ax)
        return ax

    def colorbar(self, mappable=None, *args, **kw):
        if isinstance(mappable, _Ref):
            mappable = mappable.real
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')      # the stand-in mappable lives on a scratch figure; harmless
            cb = super().colorbar(mappable, *args, **kw)
        if _REC is not None:
            _REC.colorbars.append(cb)
        return cb

    def savefig(self, fname, *args, **kw):
        if _REC is None:
            return super().savefig(fname, *args, **kw)
        _REC.finalize(self, kw)


class Recorder:
    """with Recorder(meso_core): meso_core._draw_map_png(...)  ->  rec.pack() gives the map record."""

    def __init__(self, core):
        self.core = core
        self.ops, self.arrays, self.grids, self._grid_ids = [], _Arrays(), [], {}
        self.fallback, self.base_items, self.colorbars = [], [], []
        self.map_ax = self.fig = self.layout = None
        self._undo, self._seq = [], 0
        self._sax = _scratch_axes()

    # --- install / remove ---
    def __enter__(self):
        global _REC
        if _REC is not None:
            raise RuntimeError('recorder already active')
        _REC = self
        self._orig_figure = self.core.Figure
        self.core.Figure = RecFigure
        return self

    def __exit__(self, *exc):
        global _REC
        self.core.Figure = self._orig_figure
        for cls, name, had, orig in reversed(self._undo):
            if had:
                setattr(cls, name, orig)
            else:
                delattr(cls, name)
        self._undo = []
        _REC = None
        return False

    def register(self, fig, ax):
        self.fig, self.map_ax = fig, ax
        cls = type(ax)
        for name in RECORDED + UNSUPPORTED:
            if not hasattr(cls, name):
                continue
            had = name in cls.__dict__
            orig = getattr(cls, name)
            setattr(cls, name, _make_stub(name, orig))
            self._undo.append((cls, name, had, orig))

    def _next(self):
        self._seq += 1
        return self._seq

    def unsupported(self, what):
        if what not in self.fallback:
            self.fallback.append(what)

    def _grid(self, X, Y):
        g = grid_fit(X, Y)
        k = id(g)
        if k not in self._grid_ids:
            self._grid_ids[k] = len(self.grids)
            self.grids.append(g)
        return self._grid_ids[k]

    # --- recorded calls ---
    def _contour(self, filled, args, kw):
        if len(args) < 3:
            self.unsupported('contour without x/y')
            return None
        X, Y, Z = args[:3]
        if len(args) > 3:
            kw = dict(kw, levels=args[3])
        Z = np.ma.filled(np.ma.masked_invalid(np.asarray(np.ma.filled(Z, np.nan), dtype=float)), np.nan)
        fin = np.isfinite(Z)
        zmin, zmax = (float(Z[fin].min()), float(Z[fin].max())) if fin.any() else (0.0, 1.0)
        skw = {k: v for k, v in kw.items() if k not in ('transform', 'transform_first')}
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            real = (self._sax.contourf if filled else self._sax.contour)(
                np.array([[0., 1.], [0., 1.]]), np.array([[0., 0.], [1., 1.]]),
                np.array([[zmin, zmax], [zmin, zmax]]), **skw)
        levels = [float(v) for v in real.levels]
        op = {'t': 'cf' if filled else 'c', 'z': float(real.get_zorder()), 'seq': self._next(),
              'grid': self._grid(X, Y), 'a': self.arrays.field(Z, levels), 'levels': levels}
        extra = {}
        if filled:
            ext = getattr(real, 'extend', 'neither')
            nb = len(levels) - 1 + (ext in ('min', 'both')) + (ext in ('max', 'both'))
            op['extend'] = ext
            op['incl0'] = bool(fin.any() and zmin == levels[0])
            op['face'] = _tile(_rgba_rows(real.get_facecolor()), nb)
            hatches = list(getattr(real, 'hatches', None) or [None])
            if any(hatches):
                pats = _tile(hatches, nb)
                for p in pats:
                    if p and set(p) - HATCH_OK:
                        self.unsupported(f'hatch {p!r}')
                try:
                    hc = _rgba(real.get_hatchcolor())
                except Exception:
                    hc = _rgba(matplotlib.rcParams['hatch.color'])
                try:
                    hlw = float(real.get_hatch_linewidth())
                except Exception:
                    hlw = float(matplotlib.rcParams['hatch.linewidth'])
                op['hatch'] = {'pats': pats, 'color': hc, 'lw': hlw}
        else:
            n = len(levels)
            ec = np.atleast_2d(real.get_edgecolor())
            extra['ec'] = [tuple(row) for row in _tile(list(ec), n)]
            op['colors'] = _tile(_rgba_rows(ec), n)
            op['lw'] = _tile([float(w) for w in np.atleast_1d(real.get_linewidths())], n)
            op['dash'] = _tile([_dash(ls) for ls in real.get_linestyles()], n)
        self.ops.append(op)
        return _Ref(op, real, extra)

    def _on_contourf(self, ax, orig, *args, **kw):
        return self._contour(True, args, kw)

    def _on_contour(self, ax, orig, *args, **kw):
        return self._contour(False, args, kw)

    def _on_clabel(self, ax, orig, cs, *args, **kw):
        if not isinstance(cs, _Ref) or cs.op['t'] != 'c':
            self.unsupported('clabel')
            return []
        op, real = cs.op, cs.real
        lv_arg = args[0] if args else kw.get('levels')
        lv = op['levels']
        idx = list(range(len(lv))) if lv_arg is None else [i for i, v in enumerate(lv) if v in list(lv_arg)]
        lab_levels = [lv[i] for i in idx]
        fmt = kw.get('fmt')
        texts = [self._label_text(fmt, lv[i], lab_levels) for i in idx]
        alpha = real.get_alpha()
        colors = kw.get('colors')
        if colors is None:
            cols = [_rgba(cs.extra['ec'][i], alpha) for i in idx]
        else:
            cmap = mcolors.ListedColormap(colors, N=len(idx))
            cols = [_rgba(cmap(k), alpha) for k in range(len(idx))]
        fp = FontProperties(size=kw.get('fontsize'))
        z = kw.get('zorder')
        # matplotlib places labels in the screen space of this moment -- before the map's equal-aspect box is
        # applied at draw time -- and keeps those positions and angles. Record that data -> screen affine.
        x0, y0 = ax.get_xlim()[0], ax.get_ylim()[0]
        q = ax.transData.transform(np.array([[x0, y0], [x0 + 1e5, y0], [x0, y0 + 1e5]]))
        a_, b_ = (q[1] - q[0]) / 1e5
        c_, d_ = (q[2] - q[0]) / 1e5
        M = [float(a_), float(b_), float(c_), float(d_),
             float(q[0, 0] - a_ * x0 - c_ * y0), float(q[0, 1] - b_ * x0 - d_ * y0)]
        op.setdefault('labels', []).append({'M': M,
            'idx': idx, 'text': texts, 'color': cols, 'size': float(fp.get_size_in_points()),
            'inline': bool(kw.get('inline', True)), 'spacing': float(kw.get('inline_spacing', 5)),
            'rsu': bool(kw.get('rightside_up', True)), 'z': float(2 + op['z'] if z is None else z),
            'seq': self._next()})
        return []

    @staticmethod
    def _label_text(fmt, lev, all_levels):
        from matplotlib import ticker
        if isinstance(fmt, str):
            return fmt % lev
        if fmt is None:
            f = ticker.ScalarFormatter(useOffset=False)
            f.create_dummy_axis()
            return f.format_ticks([*all_levels, lev])[-1]
        if isinstance(fmt, dict):
            return fmt.get(lev, '%1.3f')
        if callable(getattr(fmt, 'format_ticks', None)):
            return fmt.format_ticks([*all_levels, lev])[-1]
        return str(fmt(lev))

    def _on_barbs(self, ax, orig, *args, **kw):
        if len(args) < 4:
            self.unsupported('barbs without x/y')
            return None
        x, y, u, v = (np.asarray(np.ma.filled(a, np.nan), dtype=float) for a in args[:4])
        kw = dict(kw)
        t = kw.pop('transform', None)
        for k in ('regrid_shape', 'target_extent'):
            if kw.pop(k, None) is not None:
                self.unsupported('barbs ' + k)
        proj = getattr(ax, 'projection', None)
        if t is not None and hasattr(t, 'transform_points'):          # a cartopy CRS (as GeoAxes.barbs does)
            if x.ndim == 1 and y.ndim == 1 and x.shape != u.shape:
                x, y = np.meshgrid(x, y)
            if t != proj:
                u, v = proj.transform_vectors(t, x, y, u, v)
                pts = proj.transform_points(t, x, y)
                x, y = pts[..., 0], pts[..., 1]
        elif t is not None and t is not ax.transData:
            self.unsupported('barbs transform')
        x, y, u, v = (np.asarray(a, dtype=float).ravel() for a in (x, y, u, v))
        ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(u) & np.isfinite(v)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            real = self._sax.barbs([0.], [0.], [10.], [10.], **kw)
        inc = dict(half=5, full=10, flag=50)
        inc.update(kw.get('barb_increments') or {})
        sizes = dict(spacing=0.125, height=0.4, width=0.25, emptybarb=0.15)
        sizes.update(kw.get('sizes') or {})
        op = {'t': 'barbs', 'z': float(real.get_zorder()), 'seq': self._next(), 'n': int(ok.sum()),
              'xy': self.arrays.f32(np.column_stack([x[ok], y[ok]])),
              'uv': self.arrays.f32(np.column_stack([u[ok], v[ok]])),
              'length': float(kw.get('length', 7)), 'pivot': kw.get('pivot', 'tip'), 'sizes': sizes,
              'fill_empty': bool(kw.get('fill_empty', False)), 'rounding': bool(kw.get('rounding', True)),
              'inc': inc, 'flip': bool(kw.get('flip_barb', False)),
              'fc': _rgba_rows(real.get_facecolor())[0], 'ec': _rgba_rows(real.get_edgecolor())[0],
              'lw': float(np.atleast_1d(real.get_linewidth())[0])}
        self.ops.append(op)
        return None

    def _on_text(self, ax, orig, *args, **kw):
        t = orig(ax, *args, **kw)
        self.ops.append({'t': 'text', 'seq': self._next(), '_artist': t})
        return t

    def _on_add_feature(self, ax, orig, feature, **kw):
        self.base_items.append(('feature', feature, (), kw))
        return None

    def _on_add_geometries(self, ax, orig, geoms, crs, **kw):
        self.base_items.append(('geoms', list(geoms), (crs,), kw))
        return None

    # --- layout, measured by matplotlib (no rendering) ---
    def finalize(self, fig, kw):
        if kw.get('bbox_inches') != 'tight':
            self.unsupported('savefig without bbox_inches=tight')
        pad = float(kw.get('pad_inches', 0.1))
        dpi = float(kw.get('dpi') or fig.dpi)
        if abs(dpi - fig.dpi) > 1e-6:
            fig.set_dpi(dpi)
        fig.draw_without_rendering()
        r = fig._get_renderer()
        tb = fig.get_tightbbox(r).padded(pad)
        W, H = int(tb.width * dpi), int(tb.height * dpi)
        ox, oy = tb.x0 * dpi, tb.y0 * dpi

        def P(xd, yd):
            return xd - ox, H - (yd - oy)

        ax = self.map_ax
        bb = ax.get_window_extent(r)
        l, b = P(bb.x0, bb.y0)
        rr, t = P(bb.x1, bb.y1)
        L, T = round(l), round(t)
        frame = [L, T, round(rr) - L, round(b) - T]
        layout = {'W': W, 'H': H, 'dpi': dpi, 'frame': frame, 'frame_exact': [_r(l), _r(t), _r(rr - l), _r(b - t)],
                  'xlim': [float(v) for v in ax.get_xlim()], 'ylim': [float(v) for v in ax.get_ylim()]}

        # contour label sizes (matplotlib's own text measurements)
        for op in self.ops:
            for lab in op.get('labels', []):
                fp = FontProperties(size=lab['size'])
                lab['w'] = [_r(Text(0, 0, s, figure=fig, fontproperties=fp).get_window_extent(r).width, 3)
                            for s in lab['text']]
                _, lh, ld = r.get_text_width_height_descent('lp', fp, ismath=False)
                lab['lp'] = [_r(lh, 3), _r(ld, 3)]
                lab['gx'] = [_glyph_x(r, fp, s) for s in lab['text']]
        # texts placed on the map with ax.text()
        for op in self.ops:
            if op['t'] == 'text':
                a = op.pop('_artist')
                prim = _text_prim(a, r, P)
                op['z'] = float(a.get_zorder())
                op['clip'] = bool(a.get_clip_on() and (a.get_clip_box() is not None or a.get_clip_path() is not None))
                op['prim'] = prim
        self.ops = [op for op in self.ops if op['t'] != 'text' or op.get('prim')]
        # the map frame outline (and any other visible spine)
        for name, sp in ax.spines.items():
            if not sp.get_visible() or sp.get_linewidth() <= 0:
                continue
            try:
                path = sp.get_path()
                pts = sp.get_transform().transform(path.vertices)
            except Exception:
                continue
            flat = []
            for xd, yd in pts:
                px_, py_ = P(xd, yd)
                flat += [_r(px_), _r(py_)]
            self.ops.append({'t': 'path', 'z': float(sp.get_zorder()), 'seq': 10_000 + len(self.ops),
                             'pts': flat, 'closed': bool(path.codes is not None and path.codes[-1] == 79),
                             'lw': float(sp.get_linewidth()), 'color': _rgba(sp.get_edgecolor()), 'clip': False})
        # everything outside the map: title, color bars
        chrome = []
        for tt in (ax.title, getattr(ax, '_left_title', None), getattr(ax, '_right_title', None)):
            if tt is not None:
                p = _text_prim(tt, r, P)
                if p:
                    chrome.append(p)
        cb_axes = set()
        for cb in self.colorbars:
            cb_axes.add(cb.ax)
            chrome += _colorbar_prims(cb, r, P, self)
        for other in fig.axes:
            if other is not ax and other not in cb_axes:
                self.unsupported('extra axes')
        for tt in fig.texts:
            p = _text_prim(tt, r, P)
            if p:
                chrome.append(p)
        if getattr(ax, 'legend_', None) is not None:
            self.unsupported('legend')
        layout['chrome'] = chrome
        self.layout = layout

    # --- base map layers (drawn once per area and frame size, then reused every hour) ---
    def base_spec(self):
        items, desc = [], []
        for kind, obj, args, kw in self.base_items:
            if kind == 'feature':
                fc = kw.get('facecolor', getattr(obj, 'kwargs', {}).get('facecolor'))
                ec = kw.get('edgecolor', getattr(obj, 'kwargs', {}).get('edgecolor', 'face'))
                try:
                    blank = mcolors.to_rgba(fc)[3] == 0 or mcolors.same_color(fc, 'white')
                except Exception:
                    blank = False
                if blank and (ec in (None, 'face', 'none') or mcolors.same_color(ec, 'white')):
                    continue          # white / empty fill on the white page: draws nothing (e.g. the ocean)
                d = ('feature', type(obj).__name__, getattr(obj, 'name', ''), str(getattr(obj, 'scale', '')))
            else:
                bnds = np.round(np.sum([g.bounds for g in obj], axis=0), 3).tolist() if obj else []
                d = ('geoms', len(obj), bnds)
            items.append((kind, obj, args, kw))
            desc.append(repr((d, sorted((k, repr(v)) for k, v in kw.items()))))
        return items, hashlib.sha1('|'.join(desc).encode()).hexdigest()[:10]

    def layer_keys(self, slug):
        w, h = self.layout['frame'][2], self.layout['frame'][3]
        _, bh = self.base_spec()
        core = self.core
        ch = hashlib.sha1(repr((core.CWA_LINE_COLOR, core.CWA_LINE_WIDTH, core.CWA_ZORDER,
                                len(core.cwa_geometries_for(self._label) or []))).encode()).hexdigest()[:10]
        return {'base': f"{slug}-base-{w}x{h}-{bh}", 'cwa': f"{slug}-cwa-{w}x{h}-{ch}"}

    def render_layers(self, slug, label, existing):
        """PNG bytes of the base / CWA layers this map needs that are not in `existing` yet."""
        self._label = label
        keys = self.layer_keys(slug)
        w, h = self.layout['frame'][2], self.layout['frame'][3]
        out = {}
        if keys['base'] not in existing:
            items, _ = self.base_spec()
            out[keys['base']] = render_base_layer(self.core, label, items, w, h)
        if keys['cwa'] not in existing:
            out[keys['cwa']] = A.shrink_overlay(A.render_overlay(label, w, h))
        return keys, out

    # --- the map record ---
    def pack(self, meta):
        if self.layout is None:
            raise RuntimeError('savefig was never called')
        z_base = max([float(kw.get('zorder', 1)) for _, _, _, kw in self.base_items] or [1.2])
        header = dict(meta, v=FORMAT, **self.layout)
        header['layers'] = dict(meta.get('layers', {}), base_z=z_base, cwa_z=float(self.core.CWA_ZORDER))
        header['grids'] = [{k: v for k, v in g.items() if k not in ('err_m', 'ierr_cells')} for g in self.grids]
        header['ops'] = self.ops
        header['fallback'] = self.fallback or None
        blobs, arrays, off = [], [], 0
        for i in range(len(self.arrays.items)):
            payload, m = self.arrays.encode(i)
            arrays.append(dict(m, off=off, len=len(payload)))
            blobs.append(payload)
            pad = (-len(payload)) % 4
            if pad:
                blobs.append(b'\0' * pad)
            off += len(payload) + pad
        header['arrays'] = arrays
        hj = json.dumps(header, separators=(',', ':'), allow_nan=False).encode()
        hj += b' ' * ((-len(hj)) % 4)
        raw = MAGIC + len(hj).to_bytes(4, 'little') + hj + b''.join(blobs)
        return gzip.compress(raw, GZIP_LEVEL, mtime=0)


def _glyph_x(r, prop, s):
    """Pen x of every character of s (px from the line's origin), exactly where Agg puts the glyphs: matplotlib's
    hinted advances + kerning (they differ from a browser's by ~1%, which adds up along a title)."""
    try:
        from matplotlib.backends.backend_agg import get_hinting_flag
        font = r._prepare_font(prop)
        xs = font.set_text(s, 0.0, flags=get_hinting_flag())
        xs = np.asarray(xs, dtype=float).reshape(-1, 2)[:, 0] / 64.0
        return [round(float(v), 2) for v in xs] if len(xs) == len(s) else None
    except Exception:
        return None


def _text_prim(t, r, P):
    """A Text artist as drawn: each line's text and baseline-left position in PNG pixels."""
    try:
        if not t.get_visible() or not t.get_text():
            return None
        _, info, _ = t._get_layout(r)
        posx, posy = t.get_transform().transform(t.get_unitless_position())
    except Exception:
        return None
    lines = []
    for item in info:
        if len(item) == 3:
            line, wad, (x, y) = item          # matplotlib >= 3.11: (line, (width, ascent, descent), (x, y))
        else:
            line, wad, x, y = item[:4]        # older: (line, (width, height), x, y)
        if not line:
            continue
        px_, py_ = P(x + posx, y + posy)      # pen origin on the baseline
        lines.append([line, _r(px_), _r(py_), _glyph_x(r, t.get_fontproperties(), line)])
    if not lines:
        return None
    prim = {'t': 'text', 'lines': lines, 'size': float(t.get_fontsize()), 'bold': _is_bold(t.get_fontweight()),
            'color': _rgba(t.get_color(), t.get_alpha()), 'rot': float(t.get_rotation())}
    bp = t.get_bbox_patch()
    if bp is not None:
        try:
            t.update_bbox_position_size(r)
            e = bp.get_window_extent(r)
            x0, y1 = P(e.x0, e.y0)
            x1, y0 = P(e.x1, e.y1)
            prim['box'] = {'x': _r(x0), 'y': _r(y0), 'w': _r(x1 - x0), 'h': _r(y1 - y0),
                           'fc': _rgba(bp.get_facecolor()), 'ec': _rgba(bp.get_edgecolor()),
                           'lw': float(bp.get_linewidth()), 'round': 'round' in type(bp.get_boxstyle()).__name__.lower()}
        except Exception:
            pass
    return prim


_TICK_DIR = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}    # TICKLEFT, TICKRIGHT, TICKUP, TICKDOWN (y up)


def _colorbar_prims(cb, r, P, rec):
    out = []
    cax = cb.ax
    if getattr(cb, 'solids_patches', None):
        rec.unsupported('hatched colorbar')
    if cb.solids is not None:
        coords = cb.solids.get_coordinates()
        tr = cb.solids.get_transform()
        fcs = _rgba_rows(cb.solids.get_facecolor())
        ny, nx = coords.shape[0] - 1, coords.shape[1] - 1
        k = 0
        for i in range(ny):
            for j in range(nx):
                quad = tr.transform(np.array([coords[i, j], coords[i, j + 1], coords[i + 1, j + 1], coords[i + 1, j]]))
                pp = [P(xd, yd) for xd, yd in quad]
                xs, ys = [p[0] for p in pp], [p[1] for p in pp]
                out.append({'t': 'rect', 'x': _r(min(xs)), 'y': _r(min(ys)), 'w': _r(max(xs) - min(xs)),
                            'h': _r(max(ys) - min(ys)), 'fill': fcs[min(k, len(fcs) - 1)]})
                k += 1
    for patch in getattr(cb, '_extend_patches', []) or []:
        rec.unsupported('colorbar extend')
    try:
        ol = cb.outline
        pts = ol.get_transform().transform(ol.get_path().vertices)
        flat = []
        for xd, yd in pts:
            a, b = P(xd, yd)
            flat += [_r(a), _r(b)]
        out.append({'t': 'line', 'pts': flat, 'closed': True, 'lw': float(ol.get_linewidth()),
                    'color': _rgba(ol.get_edgecolor())})
    except Exception:
        pass
    for axis in (cax.xaxis, cax.yaxis):
        try:
            ticks = axis._update_ticks()
        except Exception:
            ticks = []
        for tk in ticks:
            for ln in (tk.tick1line, tk.tick2line):
                if not ln.get_visible():
                    continue
                m = ln.get_marker()
                if m not in _TICK_DIR:
                    continue
                xd, yd = ln.get_transform().transform(ln.get_xydata())[0]
                size = ln.get_markersize() * r.points_to_pixels(1.0)
                dx, dy = _TICK_DIR[m]
                a0, b0 = P(xd, yd)
                a1, b1 = P(xd + dx * size, yd + dy * size)
                out.append({'t': 'line', 'pts': [_r(a0), _r(b0), _r(a1), _r(b1)], 'closed': False,
                            'lw': float(ln.get_markeredgewidth()), 'color': _rgba(ln.get_markeredgecolor())})
            for lab in (tk.label1, tk.label2):
                p = _text_prim(lab, r, P)
                if p:
                    out.append(p)
        for tt in (axis.label, axis.get_offset_text()):
            p = _text_prim(tt, r, P)
            if p:
                out.append(p)
    p = _text_prim(cax.title, r, P)
    if p:
        out.append(p)
    return out


def render_base_layer(core, label, items, w, h):
    """Transparent PNG of the base map (counties, states, coast, lakes) at the map frame's size."""
    import cartopy.crs as ccrs
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    dpi = core.RENDER_DPI
    fig = _MplFigure(figsize=(w / dpi, h / dpi), dpi=dpi)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1], projection=core.PROJECTION)
    ax.set_extent(core.WFO_DOMAINS[label], crs=ccrs.PlateCarree())
    fig.patch.set_alpha(0)
    try:
        ax.patch.set_alpha(0)
        ax.spines['geo'].set_visible(False)
    except Exception:
        pass
    for kind, obj, args, kw in items:
        if kind == 'feature':
            ax.add_feature(obj, **kw)
        else:
            ax.add_geometries(obj, *args, **kw)
    canvas.draw()
    bbox = ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=dpi, transparent=True, bbox_inches=bbox, pad_inches=0)
    fig.clear()
    return A.shrink_overlay(buf.getvalue())


# ------------------------------------------------------------------------------------------
# JOBS (run in worker processes)
# ------------------------------------------------------------------------------------------
EXISTING_LAYERS = set()      # layer keys already stored (set in the parent before the workers fork)


def record_one(job):
    """job = (path, slug, label, param) -> dict with the gzip'd record, new layer PNGs, timings."""
    path, slug, label, param = job
    core = A._core()
    t0 = time.perf_counter()
    res = {'slug': slug, 'param': param}
    try:
        rec = Recorder(core)
        with rec:
            core._draw_map_png(path, param, label, show_cwa=False, return_box=True)
        t1 = time.perf_counter()
        keys, pngs = rec.render_layers(slug, label, EXISTING_LAYERS)
        EXISTING_LAYERS.update(pngs)
        t2 = time.perf_counter()
        blob = rec.pack({'param': param, 'area': slug, 'label': label, 'layers': keys})
        t3 = time.perf_counter()
        res.update(blob=blob, layers=pngs, W=rec.layout['W'], H=rec.layout['H'], fallback=rec.fallback,
                   record_s=t1 - t0, layers_s=t2 - t1, pack_s=t3 - t2,
                   grids=[(g['shape'], g['deg'], g['ideg'], g['err_m'], g['ierr_cells']) for g in rec.grids],
                   frame=rec.layout['frame'], frame_exact=rec.layout['frame_exact'])
    except Exception as e:
        res.update(error=f"{type(e).__name__}: {e}"[:300], trace=traceback.format_exc()[-1500:],
                   record_s=time.perf_counter() - t0)
    finally:
        try:
            core._release_freed_memory()
        except Exception:
            pass
    return res


def reference_one(job):
    """Option A's picture of the same map (same code A runs), for comparison and timing."""
    path, slug, label, param = job
    t0 = time.perf_counter()
    slug_, param_, png, box, size, err, secs = A.render_one(job)
    return {'slug': slug, 'param': param, 'png': png, 'box': box, 'size': size, 'error': err,
            'secs': time.perf_counter() - t0}


def run_pool(fn, jobs, workers, label):
    out = []
    t0 = time.perf_counter()
    if workers <= 1 or len(jobs) <= 1:
        out = [fn(j) for j in jobs]
    else:
        ctx = mp.get_context('fork')
        with ctx.Pool(workers, maxtasksperchild=150) as pool:
            for i, r in enumerate(pool.imap_unordered(fn, jobs, chunksize=1), 1):
                out.append(r)
                if i % 50 == 0:
                    log(f"  {label}: {i}/{len(jobs)} ({time.perf_counter() - t0:.0f}s)")
    return out, time.perf_counter() - t0


# ------------------------------------------------------------------------------------------
# STORAGE
# ------------------------------------------------------------------------------------------
class TeeStore:
    """Writes to the main store and to a local copy (the sample committed for offline testing)."""
    def __init__(self, main, copy):
        self.main, self.copy = main, copy

    def get_json(self, key):
        return self.main.get_json(key)

    def get_bytes(self, key):
        if isinstance(self.main, A.S3Store):
            return self.main.s3.get_object(Bucket=self.main.bucket, Key=self.main.prefix + key)['Body'].read()
        with open(self.main._p(key), 'rb') as f:
            return f.read()

    def list(self, prefix):
        return self.main.list(prefix)

    def put(self, key, data, content_type, cache):
        self.main.put(key, data, content_type, cache)
        if self.copy is not None:
            self.copy.put(key, data, content_type, cache)

    def delete(self, keys):
        self.main.delete(keys)


def open_store(args):
    if args.out:
        main = A.LocalStore(os.path.join(args.out, PREFIX))
    else:
        bucket = os.environ.get('S3_BUCKET')
        if not bucket:
            sys.exit('Set S3_BUCKET (or use --out DIR).')
        main = A.S3Store(bucket, PREFIX)
    copy = A.LocalStore(os.path.join(args.sample, 'data', PREFIX)) if args.sample else None
    return TeeStore(main, copy)


# ------------------------------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------------------------------
def _pslug(p):
    return ''.join(ch if ch.isalnum() else '_' for ch in p).strip('_')


def fix_longitudes(core):
    """--fix-lon (this process only; meso_core.py and option A are not changed): give meso_core longitudes in
    -180..180 so its per-area crop (written for -180..180) finds the area. Projected x/y are the same either way."""
    orig = core.get_cached_dataset_and_grid

    def wrapped(file_path):
        ds, lons, lats, x_proj, y_proj = orig(file_path)
        if np.nanmax(lons) > 180.0:
            lons = np.where(lons > 180.0, lons - 360.0, lons)
        return ds, lons, lats, x_proj, y_proj
    core.get_cached_dataset_and_grid = wrapped
    log('--fix-lon: longitudes shifted to -180..180 for this export (and its option A reference pictures)')


def export_hour(store, core, w, areas, tree, workers, args, timing):
    log(f"hour {w['id']} ({w['type']})")
    path = core.fetch_run_file(w['date_str'], w['fname'])
    core.file_hours_before(path, 2)
    _, lons, lats, _, _ = core.get_cached_dataset_and_grid(path)
    log(f"  grid {lons.shape[0]}x{lons.shape[1]}, longitude {np.nanmin(lons):.1f} to {np.nanmax(lons):.1f}, "
        f"latitude {np.nanmin(lats):.1f} to {np.nanmax(lats):.1f}")
    for slug, label, kind, _ in areas[:2]:
        if kind != 'conus':
            log(f"  {slug}: meso_core's crop for this area = {core._domain_slices(lons, lats, label)} (None = whole grid)")
    params = [p for c in tree for p in c['params']]
    jobs = [(path, slug, label, p) for slug, label, _, _ in areas for p in params if (p, label) not in A.SKIP]

    global EXISTING_LAYERS
    EXISTING_LAYERS = set(k[len('layers/'):-4] for k in store.list('layers/') if k.endswith('.png'))
    stored_layers = set(EXISTING_LAYERS)
    # warm-up here (one map per area): loads data + base-map outlines once; workers fork with them cached
    t0 = time.perf_counter()
    first = {}
    results = []
    for slug, label, _, _ in areas:
        j = next((j for j in jobs if j[1] == slug), None)
        if j:
            results.append(record_one(j))
            first[slug] = j
    warm_s = time.perf_counter() - t0
    rest = [j for j in jobs if first.get(j[1]) != j]
    more, pool_s = run_pool(record_one, rest, workers, 'record')
    results += more
    log(f"  recorded {len(results)} maps: warm-up {warm_s:.1f}s ({len(first)} maps), then {len(rest)} maps in "
        f"{pool_s:.1f}s on {workers} workers")

    # upload layers (base map / CWA outlines), one bundle per area, then the index
    new_layers = {}
    for r in results:
        for k, png in (r.get('layers') or {}).items():
            if k not in stored_layers:
                new_layers[k] = png
    for k, png in new_layers.items():
        store.put(f"layers/{k}.png", png, 'image/png', A.CACHE_IMMUTABLE)
    if args.sample and stored_layers:
        # the sample must be complete on its own: copy layers already in the bucket that this hour uses
        used = set()
        for r in results:
            if r.get('blob'):
                hdr = decode_header(r['blob'])
                used |= {hdr['layers']['base'], hdr['layers']['cwa']}
        for k in sorted(used & stored_layers):
            try:
                store.copy.put(f"layers/{k}.png", store.get_bytes(f"layers/{k}.png"), 'image/png', A.CACHE_IMMUTABLE)
            except Exception as e:
                log(f"  could not copy layer {k} into the sample: {e}")
    log(f"  layers: {len(new_layers)} new, {len(stored_layers)} already stored")

    base = f"maps/{w['id']}/{w['version']}/"
    index = {'areas': {}}
    by_area = {}
    for r in results:
        by_area.setdefault(r['slug'], []).append(r)
    total = 0
    for slug, _, _, _ in areas:
        rs = sorted(by_area.get(slug, []), key=lambda r: params.index(r['param']))
        blob, maps, errors, fallback, off = io.BytesIO(), {}, {}, {}, 0
        for r in rs:
            if r.get('error'):
                errors[r['param']] = r['error']
                log(f"  FAILED {r['param']} | {slug}: {r['error']}\n{r.get('trace', '')}")
                continue
            blob.write(r['blob'])
            maps[r['param']] = [off, len(r['blob']), r['W'], r['H']]
            off += len(r['blob'])
            if r['fallback']:
                fallback[r['param']] = ', '.join(r['fallback'])
        if maps:
            store.put(base + f"{slug}.bin", blob.getvalue(), 'application/octet-stream', A.CACHE_IMMUTABLE)
        total += off
        index['areas'][slug] = {'file': f"{slug}.bin", 'maps': maps, 'errors': errors, 'fallback': fallback}
    store.put(base + 'index.json', json.dumps(index, separators=(',', ':')), 'application/json', A.CACHE_IMMUTABLE)
    log(f"  uploaded {total / 1e6:.2f} MB of map records for {len(index['areas'])} areas")

    # timing / size report
    for r in sorted(results, key=lambda r: (r['slug'], params.index(r['param']))):
        if r.get('error'):
            continue
        g = r['grids'][0] if r['grids'] else None
        log(f"  B {r['slug']:<4} {r['param'][:48]:<48} record {r['record_s']:5.2f}s  layers {r['layers_s']:4.2f}s  "
            f"pack {r['pack_s']:4.2f}s  {len(r['blob']) / 1024:6.0f} KB  {r['W']}x{r['H']}"
            + (f"  grid {g[0][0]}x{g[0][1]} deg {g[1]}/{g[2]} err {g[3]:.1f} m / {g[4]:.4f} cells" if g else '')
            + (f"  FALLBACK: {', '.join(r['fallback'])}" if r['fallback'] else ''))
        timing.setdefault('b', []).append({k: r.get(k) for k in ('slug', 'param', 'record_s', 'layers_s', 'pack_s',
                                                                   'W', 'H', 'fallback', 'frame', 'frame_exact')}
                                          | {'hour': w['id'], 'kb': round(len(r['blob']) / 1024, 1),
                                             'grids': r['grids']})
    timing.setdefault('b_wall', []).append({'hour': w['id'], 'warm_s': warm_s, 'pool_s': pool_s,
                                            'maps': len(results), 'workers': workers})

    if args.reference:
        refs, ref_s = run_pool(reference_one, jobs, workers, 'option A pictures')
        log(f"  option A drew the same {len(refs)} maps in {ref_s:.1f}s on {workers} workers")
        bsize = {(r['slug'], r['param']): (r.get('W'), r.get('H')) for r in results}
        for rr in sorted(refs, key=lambda r: (r['slug'], params.index(r['param']))):
            if rr['error']:
                log(f"  A FAILED {rr['param']} | {rr['slug']}: {rr['error']}")
                continue
            d = os.path.join(args.sample, 'ref_a', w['id'], rr['slug'])
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, _pslug(rr['param']) + '.png'), 'wb') as f:
                f.write(rr['png'])
            bw, bh = bsize.get((rr['slug'], rr['param']), (None, None))
            same = (bw, bh) == tuple(rr['size'])
            log(f"  A {rr['slug']:<4} {rr['param'][:48]:<48} draw {rr['secs']:5.2f}s  {len(rr['png']) / 1024:6.0f} KB  "
                f"{rr['size'][0]}x{rr['size'][1]}  {'(same size as B)' if same else f'(B: {bw}x{bh})'}")
            timing.setdefault('a', []).append({'hour': w['id'], 'slug': rr['slug'], 'param': rr['param'],
                                               'secs': rr['secs'], 'kb': round(len(rr['png']) / 1024, 1),
                                               'size': list(rr['size']), 'box': rr['box'], 'b_size': [bw, bh]})
        timing.setdefault('a_wall', []).append({'hour': w['id'], 'secs': ref_s, 'maps': len(refs)})
    return {'id': w['id'], 'valid': w['valid'], 'type': w['type'], 'path': base,
            'rendered': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}


def decode_header(blob):
    raw = gzip.decompress(blob)
    if raw[:4] != MAGIC:
        raise ValueError('not a map record')
    n = int.from_bytes(raw[4:8], 'little')
    return json.loads(raw[8:8 + n])


def write_summary(path, timing):
    lines = ['## Option B spike: timing', '']
    b, a = timing.get('b', []), timing.get('a', [])
    if b:
        rec = [x['record_s'] for x in b]
        lines += [f"B record (data + field math + layout, no drawing): {len(b)} maps, "
                  f"median {np.median(rec):.2f}s, max {max(rec):.2f}s per map; "
                  f"median {np.median([x['kb'] for x in b]):.0f} KB per map, {sum(x['kb'] for x in b) / 1024:.1f} MB in all"]
    for wv in timing.get('b_wall', []):
        lines.append(f"B wall clock {wv['hour']}: warm-up {wv['warm_s']:.1f}s + {wv['pool_s']:.1f}s "
                     f"({wv['maps']} maps, {wv['workers']} workers)")
    if a:
        sec = [x['secs'] for x in a]
        lines.append(f"A draw (same maps, same machine): median {np.median(sec):.2f}s, max {max(sec):.2f}s per map; "
                     f"median {np.median([x['kb'] for x in a]):.0f} KB per picture, "
                     f"{sum(x['kb'] for x in a) / 1024:.1f} MB in all")
    for wv in timing.get('a_wall', []):
        lines.append(f"A wall clock {wv['hour']}: {wv['secs']:.1f}s ({wv['maps']} maps)")
    lines += ['', '| area | map | B record s | B KB | A draw s | A KB |', '|---|---|---|---|---|---|']
    amap = {(x['slug'], x['param']): x for x in a}
    for x in b:
        y = amap.get((x['slug'], x['param']), {})
        lines.append(f"| {x['slug']} | {x['param']} | {x['record_s']:.2f} | {x['kb']:.0f} | "
                     f"{y.get('secs', float('nan')):.2f} | {y.get('kb', float('nan')):.0f} |")
    with open(path, 'a') as f:
        f.write('\n'.join(lines) + '\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--areas', default=','.join(SPIKE_AREAS), help="comma list of area slugs, or ALL")
    ap.add_argument('--params', default='|'.join(SPIKE_PARAMS), help="'|'-separated map names, or ALL")
    ap.add_argument('--hours', type=int, default=1, help='analysis hours to keep (Latest + N-1 past)')
    ap.add_argument('--max-hours', type=int, default=1, help='hours exported per run')
    ap.add_argument('--force', action='store_true', help='export again even if the hour is already online')
    ap.add_argument('--out', help='write to this folder instead of S3')
    ap.add_argument('--sample', help='also write a local copy here (plus timing.json / summary)')
    ap.add_argument('--reference', action='store_true', help="also draw option A's pictures into --sample")
    ap.add_argument('--workers', type=int, default=os.cpu_count() or 2)
    ap.add_argument('--fix-lon', action='store_true', help='test only: longitudes -180..180 for meso_core (see fix_longitudes)')
    args = ap.parse_args()
    if args.reference and not args.sample:
        sys.exit('--reference needs --sample')

    store = open_store(args)
    plan = A.make_plan(store, args.hours, args.force, max_hours=args.max_hours)
    if not plan['todo']:
        log('nothing to export')
        return
    log('loading map code')
    core = A._core()
    from matplotlib.font_manager import findfont, FontProperties
    font = os.path.basename(findfont(FontProperties()))
    log(f"text measured with {font}" + ('' if font.startswith('DejaVuSans') else
                                       ' -- WARNING: the browser draws DejaVu Sans; text positions will be off'))
    if getattr(core, '_CWA_GEOMETRY_CACHE', None) is None:
        sys.exit('CWA shapefile could not be loaded (weather.gov download failed); not exporting.')
    if args.fix_lon:
        fix_longitudes(core)
    only_areas = None if args.areas.upper() == 'ALL' else set(a.strip() for a in args.areas.split(','))
    only_params = None if args.params.upper() == 'ALL' else set(p.strip() for p in args.params.split('|'))
    areas = A.build_areas(core, only_areas)
    tree = A.menu_tree(core, only_params)
    missing = (only_params or set()) - {p for c in tree for p in c['params']}
    if missing:
        log(f"WARNING: unknown map names skipped: {sorted(missing)}")
    log(f"{len(areas)} areas ({', '.join(a[0] for a in areas)}), {sum(len(c['params']) for c in tree)} maps each")

    timing = {}
    old = store.get_json('manifest.json') or {}
    hours = {h['id']: h for h in old.get('hours', []) if h['id'] in {w['id'] for w in plan['wanted']}}
    for w in plan['todo']:
        try:
            hours[w['id']] = export_hour(store, core, w, areas, tree, args.workers, args, timing)
        except Exception:
            log(f"hour {w['id']} failed:\n{traceback.format_exc()}")
    if not hours:
        log('nothing exported')
        sys.exit(1)
    areas_old = {a['slug']: a for a in old.get('areas', [])}
    order = {a[0]: i for i, a in enumerate(A.build_areas(core))}
    for s, l, k, z in areas:
        areas_old[s] = {'slug': s, 'label': l, 'kind': k, 'zoom': z, 'order': order.get(s, 10_000)}
    manifest = {
        'version': 'b1', 'format': FORMAT,
        'updated': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'categories': tree,
        'areas': sorted(areas_old.values(), key=lambda a: a.get('order', 10_000)),
        'skip_notes': {'Hodographs|CONUS': 'Hodographs are only available in Regional and CWA views.'},
        'hours': sorted(hours.values(), key=lambda h: h['id'], reverse=True),
    }
    store.put('manifest.json', json.dumps(manifest, indent=1), 'application/json', A.CACHE_NONE)
    A.prune(store, manifest)
    if args.sample:
        with open(os.path.join(args.sample, 'timing.json'), 'w') as f:
            json.dump(timing, f, indent=1)
        write_summary(os.path.join(args.sample, 'summary.md'), timing)
    if os.environ.get('GITHUB_STEP_SUMMARY'):
        write_summary(os.environ['GITHUB_STEP_SUMMARY'], timing)
    log('done')


if __name__ == '__main__':
    main()
