"""Does SHARPpy's Wobus moist adiabat close the forecast-hour CAPE gap to SPC? Same HRRR soundings, both adiabats,
against SPC's first-guess and final files at the same time (one-off, not part of the site)."""
import os, sys, time, warnings, traceback
import numpy as np
warnings.filterwarnings('ignore')
sys.path.insert(0, os.getcwd())
import render_hourly as rh
core = rh._core()
import pandas as pd
import xarray as xr

os.makedirs('out', exist_ok=True)
LOG = open('out/log9.txt', 'w')


def P(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + '\n')
    LOG.flush()


def stats(ref, new, lev):
    ref, new = np.asarray(ref, float).ravel(), np.asarray(new, float).ravel()
    m = np.isfinite(ref) & np.isfinite(new)
    a, b = ref[m], new[m]
    sel = (np.abs(a) >= lev) | (np.abs(b) >= lev)
    r = np.corrcoef(a[sel], b[sel])[0, 1] if sel.sum() > 50 else np.nan
    big = np.abs(a) >= lev
    ratio = np.nanmedian(b[big] / a[big]) if big.sum() > 50 else np.nan
    md = np.nanmedian(b[big] - a[big]) if big.sum() > 50 else np.nan
    return f"r={r:.3f} ratio={ratio:.3f} median diff={md:+.0f}"


runs = rh.nomads_runs()
P('available:', [r[1] for r in runs[:8]])
# newest hour that has both versions, else newest first guess and newest final
spc = {}
for date_str, fname, cyc, atype in runs:
    kind = 'firstguess' if 'firstguess' in fname else 'final'
    H = pd.to_datetime(date_str + cyc, format='%Y%m%d%H')
    if kind not in spc:
        spc[kind] = (H, core.fetch_run_file(date_str, fname), fname)
    if len(spc) == 2:
        break

for kind, (H, path, fname) in spc.items():
    P(f'\n=== SPC {kind}: {fname}')
    try:
        ds = core.get_cached_dataset_and_grid(path)[0]
        g = lambda n: np.asarray(ds[n].values, float)
        run = (H - pd.Timedelta(hours=1)).to_pydatetime()
        fpath, label = core.hrrr_forecast_file(run, 1)
        P('  vs', label)
        dsF = core.get_cached_dataset_and_grid(fpath)[0]
        res = {}
        for mode in ('pseudo', 'wobus'):
            core.MOIST_ADIABAT = mode
            t0 = time.perf_counter()
            with xr.open_dataset(fpath, engine='h5netcdf', cache=False) as dsr:
                eff = dict(zip(core.FC_EFF_NAMES, core._in_strips(core._fc_eff_strip, dsr, 'isobaric')))
            t1 = time.perf_counter()
            eff['cape3'] = core._derived_compute(dsF, 'cape3')['cape3']
            eff['dcape'] = core._derived_compute(dsF, 'dcape')['dcape']
            res[mode] = eff
            P(f"  {mode}: parcels and inflow layer {t1 - t0:.0f}s, 0-3 km CAPE and DCAPE {time.perf_counter() - t1:.0f}s")
        for name, ref, lev in (('SB CAPE', g('sb_cape'), 100), ('ML CAPE', g('ml_cape'), 100), ('MU CAPE', g('mu_cape'), 100),
                               ('SB CAPE (SPC >= 1000)', g('sb_cape'), 1000), ('MU CAPE (SPC >= 1000)', g('mu_cape'), 1000),
                               ('0-3 km CAPE', g('ml_cape_0_3km'), 25), ('DCAPE', np.abs(g('dcape')), 200)):
            key = {'SB CAPE': 'sb_cape', 'ML CAPE': 'ml_cape', 'MU CAPE': 'mu_cape', '0-3 km CAPE': 'cape3', 'DCAPE': 'dcape'}[name.split(' (')[0]]
            P(f"  {name:22s} pseudo: {stats(ref, res['pseudo'][key], lev)}  |  wobus: {stats(ref, res['wobus'][key], lev)}")
        for n in ('sb', 'ml', 'mu'):
            both = (np.nan_to_num(g(f'{n}_cape')) >= 100)
            P(f"  {n.upper()} CIN (SPC CAPE>=100)    pseudo: {stats(np.abs(np.nan_to_num(g(f'{n}_cinh')))[both], np.abs(np.nan_to_num(res['pseudo'][f'{n}_cinh']))[both], 25)}"
              f"  |  wobus: {stats(np.abs(np.nan_to_num(g(f'{n}_cinh')))[both], np.abs(np.nan_to_num(res['wobus'][f'{n}_cinh']))[both], 25)}")
        a_has = np.isfinite(g('eil_bottom_hght_agl'))
        for mode in ('pseudo', 'wobus'):
            P(f"  {mode}: inflow-layer coverage {np.isfinite(res[mode]['eil_bottom_hght_agl']).mean():.3f} (SPC {a_has.mean():.3f}); "
              f"ESRH {stats(np.nan_to_num(g('srh_eff')), np.nan_to_num(res[mode]['srh_eff']), 50)}")
    except Exception:
        P(traceback.format_exc())
core.MOIST_ADIABAT = 'wobus'
P('done')
