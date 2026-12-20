"""Final checks of the review fixes: calibrated pieces, then every map for a few areas on an analysis and a forecast hour
through the renderer itself (one-off, not part of the site)."""
import os, sys, time, warnings, traceback
import numpy as np
warnings.filterwarnings('ignore')
sys.path.insert(0, os.getcwd())
import render_hourly as rh
core = rh._core()
import pandas as pd

os.makedirs('out/maps', exist_ok=True)
LOG = open('out/log7.txt', 'w')


def P(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + '\n')
    LOG.flush()


def cmp(name, ref, new, lev):
    ref, new = np.asarray(ref, float).ravel(), np.asarray(new, float).ravel()
    m = np.isfinite(ref) & np.isfinite(new)
    a, b = ref[m], new[m]
    sel = (np.abs(a) >= lev) | (np.abs(b) >= lev)
    r = np.corrcoef(a[sel], b[sel])[0, 1] if sel.sum() > 50 else np.nan
    big = np.abs(a) >= lev
    ratio = np.nanmedian(b[big] / a[big]) if big.sum() > 50 else np.nan
    P(f"  {name:52s} r={r:6.3f} ratio={ratio:6.3f} n>={lev:g} ref={int(big.sum())} new={int((np.abs(b) >= lev).sum())}")


def field(ds, param):
    d, _, _ = core.get_parameter_data(ds, param)
    return np.asarray(d[0] if isinstance(d, tuple) else d, float)


runs = rh.nomads_runs()
date_str, fname, cyc, atype = runs[0]
path = core.fetch_run_file(date_str, fname)
ds, lons, lats, _, _ = core.get_cached_dataset_and_grid(path)
H = pd.to_datetime(date_str + cyc, format='%Y%m%d%H')
P('analysis', fname, H)
g = lambda n: np.asarray(ds[n].values, float)

fpath = None
try:
    run = (H - pd.Timedelta(hours=2)).to_pydatetime()
    t0 = time.perf_counter()
    fpath, flabel = core.hrrr_forecast_file(run, 2)
    P(f"forecast file {time.perf_counter() - t0:.0f}s")
    t0 = time.perf_counter()
    core.build_fc_eff_file(fpath)
    P(f"effective-layer file {time.perf_counter() - t0:.0f}s")
    dsF = core._fc_with_eff(fpath, 'Full CONUS')[0]
    f = lambda n: np.asarray(dsF[n].values, float)
    has = np.isfinite(g('eil_bottom_hght_agl'))
    both = has & np.isfinite(f('eil_bottom_hght_agl'))
    P('\n1. Forecast vs SPC analysis at the same time')
    for c in ('u', 'v'):
        cmp(f'storm motion {c} (all points)', g(f'supercell_right_mover_{c}'), f(f'supercell_right_mover_{c}'), 3)
        cmp(f'storm motion {c} (inflow-layer points)', g(f'supercell_right_mover_{c}')[has], f(f'supercell_right_mover_{c}')[has], 3)
    for n, lev in (('srh_0_500m', 50), ('srh_0_1km', 50), ('srh_0_3km', 50), ('sb_cape', 100), ('ml_cape', 100), ('mu_cape', 100)):
        cmp(n, g(n), f(n), lev)
    cmp('ESRH (both have a layer)', g('srh_eff')[both], f('srh_eff')[both], 50)
    cmp('ESRH (all points, blank = 0)', np.nan_to_num(g('srh_eff')), np.nan_to_num(f('srh_eff')), 50)
    P(f"  EIL coverage SPC {has.mean():.3f} ours {np.isfinite(f('eil_bottom_hght_agl')).mean():.3f}")
except Exception:
    P(traceback.format_exc())

P('\n2. Every map through the renderer (analysis and forecast)')
try:
    try:
        areas = rh.build_areas(core)
    except Exception:
        areas = [('CONUS', 'Full CONUS', 'conus', None)]
    pick = [a for a in areas if a[0] == 'CONUS'] + [a for a in areas if a[2] == 'region'][:1] + \
           [a for a in areas if a[1] in ('OUN', 'BOX', 'SLC')][:2]
    if len(pick) < 3:
        pick = areas[:3]
    tree = rh.menu_tree(core)
    n_params = sum(len(c['params']) for c in tree)
    P(f"  areas {[a[1] for a in pick]}, {n_params} maps each")
    for kind, pth in (('analysis', path), ('forecast', fpath)):
        if not pth:
            continue
        t0 = time.perf_counter()
        results, errors = rh.render_hour(core, pth, pick, tree, 3, lines=False)
        n_ok = sum(len(v) for v in results.values())
        P(f"  {kind}: {n_ok} maps drawn, {sum(len(v) for v in errors.values())} failed, {time.perf_counter() - t0:.0f}s")
        for slug, errs in errors.items():
            for prm, e in errs.items():
                P(f"    FAILED {kind} {slug} {prm}: {str(e)[-300:]}")
        want = ('Effective SRH & Inflow Base', 'Supercell Composite (Right-Moving)', 'Large Hail Parameter',
                'Surface-Based CAPE & CIN', 'Significant Tornado Parameter (Effective Layer)', 'Snow Squall Parameter',
                'Sfc - 3km EHI', 'Sfc-1km SRH & Inflow Base', 'Hodographs', 'Downdraft CAPE & DCIN')
        for slug, maps in results.items():
            for prm, ((png, _lines), _box, _size) in maps.items():
                if prm in want:
                    nm = f"out/maps/{kind}_{slug}_{prm.split(' (')[0].replace(' ', '_').replace('/', '').replace('&', 'and')[:30]}.png"
                    open(nm, 'wb').write(png)
except Exception:
    P(traceback.format_exc())
P('done')
