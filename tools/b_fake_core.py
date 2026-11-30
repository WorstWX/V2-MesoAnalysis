"""Stand-in for meso_core for testing option B's recorder + browser replay without cartopy or real data.

Same interface the recorder relies on (module-level Figure, _draw_map_png, CWA_ZORDER, RENDER_DPI) and the same
kinds of drawing calls as the real map types (copied helpers: _hatched_bands, _band_legend). Fields are synthetic,
the grid is deliberately curvilinear (like HRRR's grid in the map projection), the map axes is a plain Axes.
Used by tools/b_selftest.py only.
"""
import io

import matplotlib
import matplotlib.cm
import matplotlib.colors as mcolors
import numpy as np
from matplotlib.figure import Figure

RENDER_DPI = 150
CWA_ZORDER = 1.3
CONTOUR_LABEL_SIZE = 5.5
ISOBAR_LABEL_SIZE = 6.0
ISOBAR_WIDTH = 1.4
ISOBAR_ZORDER = 5.0


def _hatched_bands(ax, x, y, z, levels, colors, hatch='////', zorder=1.5, tint_alpha=0.0):
    if tint_alpha > 0:
        tints = [tuple(0.5 + 0.5 * c for c in mcolors.to_rgb(col)) for col in colors]
        ax.contourf(x, y, z, levels=levels, colors=tints, alpha=tint_alpha, zorder=zorder - 0.05)
    for lo, hi, col in zip(levels[:-1], levels[1:], colors):
        with matplotlib.rc_context({'hatch.color': col, 'hatch.linewidth': 0.9}):
            cs = ax.contourf(x, y, z, levels=[lo, hi], colors='none', hatches=[hatch], zorder=zorder)
        if hasattr(cs, 'set_hatchcolor'):
            cs.set_hatchcolor(col)


def _band_legend(fig, ax, levels, colors, label):
    cmap = mcolors.ListedColormap(colors)
    norm = mcolors.BoundaryNorm(levels[:len(colors) + 1], cmap.N)
    sm = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=ax, orientation='horizontal', pad=0.04, shrink=0.45, aspect=30,
                      ticks=levels[:len(colors)], spacing='uniform', label=label)
    cb.ax.set_xticklabels([str(v) for v in levels[:len(colors)]])
    return cb


def grid(ny=180, nx=240):
    """Curvilinear grid in 'meters' (rotated, slightly bent) like a Lambert grid seen in another Lambert."""
    r, c = np.meshgrid(np.arange(ny, dtype=float), np.arange(nx, dtype=float), indexing='ij')
    X = 3000.0 * (c + 0.04 * r) + 0.9 * (c - nx / 2) ** 2 + 2000.0
    Y = 3000.0 * (r - 0.03 * c) + 0.6 * (c - nx / 2) ** 2 - 1500.0
    return r, c, X, Y


def fields(r, c):
    f1 = 3.5 * np.exp(-((r - 80) ** 2 + (c - 120) ** 2) / 900.0) + 1.5 * np.exp(-((r - 40) ** 2 + (c - 60) ** 2) / 300.0)
    cin = 180 * np.exp(-((r - 120) ** 2 + (c - 160) ** 2) / 1500.0) + 30 * np.sin(c / 15.0) ** 2
    td = 40 + 0.15 * r + 25 * np.exp(-((r - 60) ** 2 + (c - 150) ** 2) / 2500.0)
    p = 1012 + 8 * np.sin(r / 40.0) * np.cos(c / 55.0)
    u = 30 * np.cos(r / 50.0) + 10
    v = 25 * np.sin(c / 60.0)
    f1[100:115, 20:40] = np.nan        # a hole, like missing data
    return f1, cin, td, p, u, v


def _draw_map_png(file_path, parameter, wfo='Test', show_cwa=True, return_box=False):
    r, c, X, Y = grid()
    f1, cin, td, p, u, v = fields(r, c)
    fig = Figure(figsize=(10.5, 8.2), dpi=RENDER_DPI)
    ax = fig.add_subplot(1, 1, 1)
    ax.set_aspect('equal', adjustable='box')
    xm, ym = X[20:-20, 20:-20], Y[20:-20, 20:-20]
    ax.set_xlim(xm.min() + 40e3, xm.max() - 40e3)
    ax.set_ylim(ym.min() + 40e3, ym.max() - 40e3)
    ax.set_xticks([])
    ax.set_yticks([])
    skip = 12
    if parameter == 'hatch_bands':                     # like 'Surface Temp, Dewpoint, and PMSL'
        lv, cols = [56, 60, 64, 68, 72, 200], ['#04eeec', '#048a04', '#04ce04', '#7cfe04', '#fcd604']
        _hatched_bands(ax, X, Y, td, lv, cols, zorder=1.5)
        _band_legend(fig, ax, lv, cols, 'Dewpoint (°F)')
        cs = ax.contour(X, Y, td, levels=np.arange(-40, 92, 4), colors='#1c92fc', linestyles='dashed',
                        linewidths=0.9, zorder=2.0)
        ax.clabel(cs, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE, colors='#1c92fc')
        cs = ax.contour(X, Y, p, levels=np.arange(900, 1080, 4), colors='black', linewidths=ISOBAR_WIDTH,
                        zorder=ISOBAR_ZORDER)
        ax.clabel(cs, inline=True, fmt='%d', fontsize=ISOBAR_LABEL_SIZE, colors='black')
        ax.barbs(X[::skip, ::skip], Y[::skip, ::skip], u[::skip, ::skip], v[::skip, ::skip], length=5.0,
                 color='#8c4624', linewidth=0.6, zorder=3)
        title = 'Surface Temp (°F), Dewpoint (°F), PMSL (hPa) & Wind'
    elif parameter == 'cin_fill':                       # like the STP map: alpha fill + colorbar, dashed + labels
        cf = ax.contourf(X, Y, cin, levels=[25, 100, 5000], colors=['#04eeec', '#04b2ec'], alpha=0.85, zorder=1.5)
        cb = fig.colorbar(cf, ax=ax, orientation='horizontal', pad=0.04, shrink=0.58, ticks=[25, 100],
                          label='MLCIN (J/kg)')
        cb.ax.set_xticklabels(['25', '100'])
        lv = [0.25, 0.5, 1, 2, 3, 4, 5]
        cs = ax.contour(X, Y, f1, levels=lv, colors=['#fc7e04', '#fc7e04', '#fc7e04', '#fc0204', '#fc0204', '#fc0204', '#cc0204'],
                        linestyles=['dashed', 'dashed', 'solid', 'solid', 'solid', 'solid', 'solid'],
                        linewidths=[1.0, 1.0, 1.4, 1.9, 1.9, 1.9, 1.9], zorder=2)
        ax.clabel(cs, inline=True, fmt='%g', fontsize=CONTOUR_LABEL_SIZE)
        ax.text(X[80, 120], Y[80, 120], "H\n3.5", color='white', fontsize=7.5, fontweight='bold', ha='center',
                va='center', zorder=4)
        ax.barbs(X[::skip, ::skip], Y[::skip, ::skip], u[::skip, ::skip] * 1.5, v[::skip, ::skip] * 2,
                 length=5.0, color='#cc8604', linewidth=0.65, zorder=3)
        title = 'Significant Tornado Parameter (Effective Layer) & MLCIN (J/kg)'
    else:                                               # 'lines': dotted / mixed widths, isotach-like hatch + tint
        _hatched_bands(ax, X, Y, np.hypot(u, v) * 2, [40, 60, 80, 400], ['#1c92fc', '#04b2ec', '#04eeec'],
                       zorder=1.5, tint_alpha=0.35)
        cs = ax.contour(X, Y, np.hypot(u, v) * 2, levels=[40, 60, 80], colors='#144e8c', linewidths=0.6, zorder=1.6)
        lv = list(range(20, 110, 10))
        cs = ax.contour(X, Y, cin / 2, levels=lv, colors=['#04b2ec'] + ['#144e8c'] * 8,
                        linestyles=['dotted'] + ['solid'] * 8, linewidths=[0.8] + [1.8] * 8, zorder=2)
        ax.clabel(cs, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE)
        title = '500mb Heights (dam), Temp (°C), Isotachs (kt, hatched) & Wind (kt)'
    ax.set_title(f"SPC Mesoanalysis: {title}\nDomain: {wfo}  |  Run Time: 2026-11-30 22:00 UTC",
                 fontsize=11.5, fontweight='bold', pad=10)
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', pad_inches=0.18, dpi=RENDER_DPI)
    fig.clear()
    return (buf.getvalue(), None) if return_box else buf.getvalue()
