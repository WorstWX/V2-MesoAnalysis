"""Third round: forecast-hour CAPE/CIN computed like SPC's, effective SRH depth calibration, LHP variants
(one-off, not part of the site)."""
import os, sys, time, warnings, traceback
import numpy as np
warnings.filterwarnings('ignore')
sys.path.insert(0, os.getcwd())
import render_hourly as rh
core = rh._core()
import pandas as pd

os.makedirs('out', exist_ok=True)
LOG = open('out/log5.txt', 'w')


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
    rmse = np.sqrt(np.nanmean((a[sel] - b[sel]) ** 2)) if sel.sum() else np.nan
    P(f"  {name:52s} r={r:6.3f} ratio={ratio:6.3f} rmse={rmse:8.3f} max ref={np.nanmax(np.abs(a)) if a.size else np.nan:8.2f}"
      f" new={np.nanmax(np.abs(b)) if b.size else np.nan:8.2f} n>={lev:g} ref={int(big.sum())} new={int((np.abs(b) >= lev).sum())}")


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
core.precompute_derived(path)


def lhp_variants(dsx, tag):
    pr = lambda n: np.asarray(core._prof(dsx, n), float)
    gx = lambda n: np.asarray(dsx[n].values, float)
    mucape = np.maximum(np.nan_to_num(gx('mu_cape')), 0)
    shr6 = np.hypot(gx('shear_0_6km_u'), gx('shear_0_6km_v'))
    lr75 = gx('lapse_rate_700_500hPa')
    hgz = np.nan_to_num(gx('hgz_depth')) if 'hgz_depth' in dsx.data_vars else pr('hgz_depth')
    ta = (mucape - 2000) / 1000 + (3200 - hgz) / 500 + (lr75 - 6.5) / 2
    tb = np.nan_to_num((pr('shear_el') - 25) / 5 + (pr('grw_alpha_el') + 5) / 20 + (pr('srw_alpha_mid') - 80) / 10)
    gate = (mucape >= 400) & (shr6 >= 14)
    lhp = g('lhp')
    v = {'SHARPpy (terms clipped at 0, +5)': np.maximum(ta, 0) * np.maximum(tb, 0) + 5,
         'unclipped a*b + 5, at least 0': np.maximum(ta * tb + 5, 0),
         '0 unless both terms > 0, else a*b + 5': np.where((ta > 0) & (tb > 0), ta * tb + 5, 0)}
    for k, val in v.items():
        cmp(f'{tag} SPC lhp vs {k}', lhp, np.where(gate, val, 0), 1)
        cmp(f'{tag}   ... share of points >= 4 (ref vs new)', lhp, np.where(gate, val, 0), 4)


P('\n1. LHP variants (analysis)')
try:
    lhp_variants(ds, 'analysis')
except Exception:
    P(traceback.format_exc())

P('\n2. Forecast hour (HRRR run H-2, F02)')
try:
    run = (H - pd.Timedelta(hours=2)).to_pydatetime()
    t0 = time.perf_counter()
    fpath, flabel = core.hrrr_forecast_file(run, 2)
    P(f"  file {time.perf_counter() - t0:.0f}s")
    t0 = time.perf_counter()
    core.build_fc_eff_file(fpath)
    P(f"  effective-layer file (now with SB/ML/MU parcels) {time.perf_counter() - t0:.0f}s")
    t0 = time.perf_counter()
    core.precompute_derived(fpath)
    P(f"  precompute (forecast, whole grid): {time.perf_counter() - t0:.0f}s")
    dsF = core._fc_with_eff(fpath, 'Full CONUS')[0]
    f = lambda n: np.asarray(dsF[n].values, float)
    for n, lev in (('sb_cape', 100), ('ml_cape', 100), ('mu_cape', 100)):
        cmp(f'{n}: ours (forecast) vs SPC', g(n), f(n), lev)
    for n in ('sb_cinh', 'ml_cinh', 'mu_cinh'):
        cmp(f'{n}: ours (forecast) vs SPC', np.abs(np.nan_to_num(g(n))), np.abs(np.nan_to_num(f(n))), 25)
        P(f"    blank share: SPC {np.isnan(g(n)).mean():.3f} ours {np.isnan(f(n)).mean():.3f}")
    a_has, f_has = np.isfinite(g('eil_bottom_hght_agl')), np.isfinite(f('eil_bottom_hght_agl'))
    both = a_has & f_has
    P(f"  EIL coverage: SPC {a_has.mean():.3f}  ours {f_has.mean():.3f}  both {both.mean():.3f}")
    P(f"  where both: top SPC med {np.nanmedian(g('eil_top_hght_agl')[both]):.0f} ours {np.nanmedian(f('eil_top_hght_agl')[both]):.0f} m")
    cmp('ESRH as built (min depth %g m) vs SPC' % core.ESRH_MIN_DEPTH_M, g('srh_eff')[both], f('srh_eff')[both], 50)
    # ESRH depth calibration on the forecast soundings
    idx = np.flatnonzero(both.ravel())
    if idx.size > 150000:
        idx = idx[::idx.size // 150000 + 1]
    zdim = 'isobaric'
    p = dsF[zdim].values.astype(float)
    sub = lambda a: np.asarray(a, float).reshape(-1)[idx]
    g3 = lambda n: dsF[n].transpose(zdim, 'y', 'x').values.astype(float).reshape(len(p), -1)[:, idx]
    ps = sub(f('pres_sfc')) / 100
    td = np.minimum(sub(f('dwpk_2m')), sub(f('tmpk_2m')))
    q2 = core._EPS * core._es_hpa(td) / np.maximum(ps - core._es_hpa(td), 1)
    col = core._Column(p, g3('tmpk'), g3('mixr'), g3('hght'), g3('uwin'), g3('vwin'), ps, sub(f('tmpk_2m')), q2,
                       sub(f('hght_sfc')), sub(f('uwin_10m')), sub(f('vwin_10m')))
    cx, cy = sub(f('supercell_right_mover_u')), sub(f('supercell_right_mover_v'))
    base, top = sub(f('eil_bottom_hght_agl')), sub(f('eil_top_hght_agl'))
    ref = sub(g('srh_eff'))
    for D in (0, 250, 400, 500, 600, 750, 1000, 1500):
        cmp(f'ESRH base..max(top, base+{D}) vs SPC', ref, col.srh(base, np.maximum(top, base + D), cx, cy), 50)
    for D in (500, 1000):
        cmp(f'ESRH base..base+{D} (always) vs SPC', ref, col.srh(base, base + D, cx, cy), 50)
    deep = (top - base) >= 500
    cmp('ESRH base..top where our layer >= 500 m deep', ref[deep], col.srh(base, top, cx, cy)[deep], 50)
    # same with SPC's storm motion, to separate the motion from the layer
    cxs, cys = sub(g('supercell_right_mover_u')), sub(g('supercell_right_mover_v'))
    cmp('ESRH base..max(top, base+500) with SPC motion', ref, col.srh(base, np.maximum(top, base + 500), cxs, cys), 50)
    cmp('storm motion u: ours vs SPC', g('supercell_right_mover_u'), f('supercell_right_mover_u'), 5)
    cmp('storm motion v: ours vs SPC', g('supercell_right_mover_v'), f('supercell_right_mover_v'), 5)
    cmp('effective shear: ours vs SPC (both)', np.hypot(g('effective_shear_u'), g('effective_shear_v'))[both],
        np.hypot(f('effective_shear_u'), f('effective_shear_v'))[both], 10)
    cmp('0-3 km MLCAPE: forecast vs SPC', g('ml_cape_0_3km'), core._cape3(dsF), 25)
    cmp('DCAPE: forecast vs SPC', np.abs(g('dcape')), core._dcape(dsF), 200)
    lhp_variants(dsF, 'forecast')
    P('  analysis (SPC value or fallback) vs forecast (fallback), same valid time')
    for param, lev in (('Supercell Composite (Right-Moving)', 1), ('Significant Tornado Parameter (Effective Layer)', 0.25),
                       ('Significant Tornado Parameter (Fixed Layer)', 0.5), ('Significant Hail Parameter', 0.5),
                       ('Large Hail Parameter', 4), ('Derecho Composite', 1), ('Enhanced Stretching Potential', 0.5),
                       ('Snow Squall Parameter', 0.5), ('Conditional SigTor Prob. (Eqn. 1)', 10),
                       ('SARS Sig. Hail Percentage', 10), ('SARS Hail Size (in)', 1), ('MCS Maintenance', 10),
                       ('Microburst Composite', 1), ('Non-Supercell Tornado Parameter', 0.5), ('Sfc - 1km EHI', 0.25),
                       ('Sfc - 3km EHI', 0.25), ('Violent Tornado Parameter', 0.25), ('Craven Brooks Significant Severe', 5)):
        try:
            cmp(param, field(ds, param), field(dsF, param), lev)
        except Exception:
            P(param, traceback.format_exc())
except Exception:
    P(traceback.format_exc())
P('done')
