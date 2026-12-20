"""Calibration questions for the fixes (one-off, not part of the site): which variant of SCP / EHI matches SPC's own
values in the SFCOA file, what surface temperature SPC's snow squall parameter is cut off at, and why the forecast-hour
effective SRH is weak."""
import os, sys, time, warnings, traceback
import numpy as np
warnings.filterwarnings('ignore')
sys.path.insert(0, os.getcwd())
import render_hourly as rh
core = rh._core()
import pandas as pd

os.makedirs('out', exist_ok=True)
LOG = open('out/log2.txt', 'w')


def P(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + '\n')
    LOG.flush()


def cmp(name, ref, new, lev):
    ref, new = np.asarray(ref, float), np.asarray(new, float)
    m = np.isfinite(ref) & np.isfinite(new)
    a, b = ref[m], new[m]
    sel = (np.abs(a) >= lev) | (np.abs(b) >= lev)
    r = np.corrcoef(a[sel], b[sel])[0, 1] if sel.sum() > 50 else np.nan
    big = np.abs(a) >= lev
    ratio = np.nanmedian(b[big] / a[big]) if big.sum() > 50 else np.nan
    rmse = np.sqrt(np.nanmean((a[sel] - b[sel]) ** 2)) if sel.sum() else np.nan
    P(f"  {name:44s} r={r:6.3f} ratio={ratio:6.3f} rmse={rmse:8.3f} max ref={np.nanmax(np.abs(a)):8.3f} new={np.nanmax(np.abs(b)):8.3f} "
      f"n>={lev:g} ref={int(big.sum())} new={int((np.abs(b) >= lev).sum())}")


runs = rh.nomads_runs()
date_str, fname, cyc, atype = runs[0]
path = core.fetch_run_file(date_str, fname)
ds, lons, lats, _, _ = core.get_cached_dataset_and_grid(path)
H = pd.to_datetime(date_str + cyc, format='%Y%m%d%H')
P('analysis', fname, H)
g = lambda n: np.asarray(ds[n].values, float)

P('\nSCP variants vs file scp')
mucape, mucin = np.maximum(g('mu_cape'), 0), np.abs(np.nan_to_num(g('mu_cinh'), nan=0.0))
esrh = np.nan_to_num(g('srh_eff'), nan=0.0)
ebwd = np.nan_to_num(np.hypot(g('effective_shear_u'), g('effective_shear_v')), nan=0.0)
cin_t = np.where(mucin <= 40, 1.0, 40.0 / np.maximum(mucin, 1e-6))
for cap in (1.0, 1.5):
    sh = np.where(ebwd < 10, 0, np.minimum(ebwd / 20.0, cap))
    base = mucape / 1000 * esrh / 50 * sh
    cmp(f'cap {cap}, no CIN term', g('scp'), base, 1)
    cmp(f'cap {cap}, muCIN term', g('scp'), base * cin_t, 1)
srh_l = np.nan_to_num(g('srh_eff'), nan=0.0)
P('  (scp_left is in the file; left SRH not)')

P('\nEHI variants vs file')
for lay, srh in (('0_1km', g('srh_0_1km')), ('0_3km', g('srh_0_3km'))):
    for cn in ('sb_cape', 'ml_cape', 'mu_cape'):
        cmp(f'ehi_{lay} with {cn}', g(f'ehi_{lay}'), np.maximum(g(cn), 0) * srh / 160000.0, 0.1)
        cmp(f'ehi_{lay} with {cn}, SRH>=0', g(f'ehi_{lay}'), np.maximum(g(cn), 0) * np.maximum(srh, 0) / 160000.0, 0.1)

P('\nSnow squall: where SPC has values')
ss = g('snow_squall')
for th in (0.01, 0.5, 1.0):
    m = ss >= th
    if m.any():
        P(f"  SNSQ>={th}: n={int(m.sum())}  T2m max {g('tmpk_2m')[m].max() - 273.15:.2f}C p99 {np.percentile(g('tmpk_2m')[m], 99) - 273.15:.2f}C"
          f"  Tw2m max {g('tmwk_2m')[m].max() - 273.15:.2f}C p99 {np.percentile(g('tmwk_2m')[m], 99) - 273.15:.2f}C")
warm = (g('tmpk_2m') - 273.15 > 3) & (g('tmpk_2m') - 273.15 < 8)
P(f"  share of points with T2m 3-8C that have SNSQ>0: {np.mean(ss[warm] > 0):.3f}")
for lo, hi in ((-50, 0), (0, 1), (1, 2), (2, 3), (3, 5)):
    m = (g('tmwk_2m') - 273.15 >= lo) & (g('tmwk_2m') - 273.15 < hi)
    P(f"  Tw2m {lo}..{hi}C: share SNSQ>0 {np.mean(ss[m] > 0):.3f} (n={int(m.sum())})")

P('\nForecast effective layer vs SPC analysis (HRRR run H-2, F02)')
try:
    run = (H - pd.Timedelta(hours=2)).to_pydatetime()
    fpath, flabel = core.hrrr_forecast_file(run, 2)
    core.build_fc_eff_file(fpath)
    dsF, _, _, _, _ = core._fc_with_eff(fpath, 'Full CONUS')
    f = lambda n: np.asarray(dsF[n].values, float)
    a_has, f_has = np.isfinite(g('eil_bottom_hght_agl')), np.isfinite(f('eil_bottom_hght_agl'))
    P(f"  EIL coverage: SPC {a_has.mean():.3f}  ours {f_has.mean():.3f}  both {(a_has & f_has).mean():.3f}")
    both = a_has & f_has
    P(f"  where both: base SPC med {np.nanmedian(g('eil_bottom_hght_agl')[both]):.0f} ours {np.nanmedian(f('eil_bottom_hght_agl')[both]):.0f} m;"
      f" top SPC med {np.nanmedian(g('eil_top_hght_agl')[both]):.0f} ours {np.nanmedian(f('eil_top_hght_agl')[both]):.0f} m;"
      f" depth SPC med {np.nanmedian(g('eil_depth')[both]):.0f} ours {np.nanmedian((f('eil_top_hght_agl') - f('eil_bottom_hght_agl'))[both]):.0f} m")
    zero_depth = both & ((f('eil_top_hght_agl') - f('eil_bottom_hght_agl')) <= 1)
    P(f"  where both: our layer has zero depth at {zero_depth.sum() / max(both.sum(), 1):.0%} of points")
    cmp('ESRH ours vs SPC (both have a layer)', g('srh_eff')[both], f('srh_eff')[both], 50)
    cmp('0-1 km SRH: HRRR HLCY vs SPC', g('srh_0_1km'), f('srh_0_1km'), 50)
    cmp('0-3 km SRH: HRRR HLCY vs SPC', g('srh_0_3km'), f('srh_0_3km'), 50)
    cmp('storm motion u: HRRR vs SPC', g('supercell_right_mover_u'), f('supercell_right_mover_u'), 5)
    cmp('MUCAPE: HRRR vs SPC', g('mu_cape'), f('mu_cape'), 100)
    # our SRH code over SPC's own layer, with HRRR winds: is it the layer or the SRH integration?
    idx = np.flatnonzero(both.ravel())
    if idx.size > 200000:
        idx = idx[::idx.size // 200000 + 1]
    sub = lambda a: a.reshape(-1)[idx]
    zdim = 'isobaric'
    p = dsF[zdim].values.astype(float)
    g3 = lambda n: dsF[n].transpose(zdim, 'y', 'x').values.astype(float).reshape(len(p), -1)[:, idx]
    q2 = core._EPS * core._es_hpa(sub(f('dwpk_2m'))) / np.maximum(sub(f('pres_sfc')) / 100 - core._es_hpa(sub(f('dwpk_2m'))), 1)
    col = core._Column(p, g3('tmpk'), g3('mixr'), g3('hght'), g3('uwin'), g3('vwin'), sub(f('pres_sfc')) / 100,
                       sub(f('tmpk_2m')), q2, sub(f('hght_sfc')), sub(f('uwin_10m')), sub(f('vwin_10m')))
    cx, cy = sub(f('supercell_right_mover_u')), sub(f('supercell_right_mover_v'))
    srh_spc_layer = col.srh(sub(g('eil_bottom_hght_agl')), sub(g('eil_top_hght_agl')), cx, cy)
    cmp('our SRH code on SPC layer (HRRR winds) vs SPC ESRH', sub(g('srh_eff')), srh_spc_layer, 50)
    srh01 = col.srh(np.zeros(idx.size), np.full(idx.size, 1000.0), cx, cy)
    cmp('our SRH code 0-1 km vs HRRR HLCY 0-1 km', sub(f('srh_0_1km')), srh01, 50)
except Exception:
    P(traceback.format_exc())
P('done')
