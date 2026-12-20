"""What makes forecast-hour CAPE / SRH / DCAPE differ from SPC's analysis: the forecast itself, or the calculation?
Compares SPC's first-guess file at hour H with our calculation on HRRR run H-1 F01 (likely SPC's own first guess) and
run H-2 F02 (what the earlier checks used). One-off, not part of the site."""
import os, sys, time, warnings, traceback
import numpy as np
warnings.filterwarnings('ignore')
sys.path.insert(0, os.getcwd())
import render_hourly as rh
core = rh._core()
import pandas as pd

os.makedirs('out', exist_ok=True)
LOG = open('out/log8.txt', 'w')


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
    bias = np.nanmean(b[sel] - a[sel]) if sel.sum() else np.nan
    return r, ratio, bias


# newest hour that has a first-guess file
runs = rh.nomads_runs()
pick = next((r for r in runs if 'firstguess' in r[1]), runs[0])
date_str, fname, cyc, atype = pick
path = core.fetch_run_file(date_str, fname)
ds = core.get_cached_dataset_and_grid(path)[0]
H = pd.to_datetime(date_str + cyc, format='%Y%m%d%H')
P('SPC file', fname, H)
g = lambda n: np.asarray(ds[n].values, float)

fc = {}
for back, fhr in ((1, 1), (2, 2)):
    try:
        run = (H - pd.Timedelta(hours=back)).to_pydatetime()
        fpath, label = core.hrrr_forecast_file(run, fhr)
        raw = core.get_cached_dataset_and_grid(fpath)[0]
        raw_cape = {n: np.asarray(raw[n].values, float) for n in ('sb_cape', 'ml_cape', 'mu_cape', 'srh_0_1km', 'srh_0_3km',
                                                                  'supercell_right_mover_u')}
        core.build_fc_eff_file(fpath)
        core.precompute_derived(fpath)
        dsF = core._fc_with_eff(fpath, 'Full CONUS')[0]
        fc[label] = (dsF, raw_cape)
        P('forecast', label)
    except Exception:
        P(traceback.format_exc())

rows = [('2-m temperature (K)', lambda d: d['tmpk_2m'].values, 0, 'diff'),
        ('2-m dewpoint (K)', lambda d: d['dwpk_2m'].values, 0, 'diff'),
        ('925 mb temperature (K)', lambda d: d.sel(isobaric=92500 if d['isobaric'].values.max() > 2000 else 925, method='nearest')['tmpk'].values, 0, 'diff'),
        ('850 mb temperature (K)', lambda d: d.sel(isobaric=85000 if d['isobaric'].values.max() > 2000 else 850, method='nearest')['tmpk'].values, 0, 'diff'),
        ('SB CAPE', lambda d: d['sb_cape'].values, 100, 'ratio'),
        ('MU CAPE', lambda d: d['mu_cape'].values, 100, 'ratio'),
        ('ML CAPE', lambda d: d['ml_cape'].values, 100, 'ratio'),
        ('0-1 km SRH', lambda d: d['srh_0_1km'].values, 50, 'ratio'),
        ('0-3 km SRH', lambda d: d['srh_0_3km'].values, 50, 'ratio'),
        ('storm motion u', lambda d: d['supercell_right_mover_u'].values, 3, 'ratio'),
        ('DCAPE', lambda d: np.abs(d['dcape'].values) if 'hrrr_label' not in d.attrs else core._dcape(d), 200, 'ratio'),
        ('0-3 km CAPE', lambda d: d['ml_cape_0_3km'].values if 'ml_cape_0_3km' in d.data_vars else core._cape3(d), 25, 'ratio')]
P('\nOur calculation on each HRRR forecast vs SPC first guess at the same time (r, ratio = median ours/SPC, mean diff)')
for name, fn, lev, kind in rows:
    out = []
    for label, (dsF, _) in fc.items():
        try:
            if kind == 'diff':
                a, b = np.asarray(fn(ds), float), np.asarray(fn(dsF), float)
                m = np.isfinite(a) & np.isfinite(b)
                out.append(f"{label}: r={np.corrcoef(a[m], b[m])[0, 1]:.3f} mean diff {np.mean(b[m] - a[m]):+.2f} rms {np.sqrt(np.mean((b[m] - a[m]) ** 2)):.2f}")
            else:
                r, ratio, bias = stats(fn(ds), fn(dsF), lev)
                out.append(f"{label}: r={r:.3f} ratio={ratio:.3f}")
        except Exception as e:
            out.append(f"{label}: ERR {type(e).__name__}: {e}")
    P(f"  {name:24s} " + '  |  '.join(out))
P('\nHRRR\'s own fields (as HRRR outputs them) vs SPC first guess')
for n, lev in (('sb_cape', 100), ('mu_cape', 100), ('ml_cape', 100), ('srh_0_1km', 50), ('srh_0_3km', 50), ('supercell_right_mover_u', 3)):
    out = []
    for label, (_, raw) in fc.items():
        r, ratio, bias = stats(g(n), raw[n], lev)
        out.append(f"{label}: r={r:.3f} ratio={ratio:.3f}")
    P(f"  {n:24s} " + '  |  '.join(out))
P('done')
