"""Checks of the Dec 19 review fixes on today's data (one-off, not part of the site)."""
import os, sys, time, warnings, traceback
import numpy as np
warnings.filterwarnings('ignore')
sys.path.insert(0, os.getcwd())
import render_hourly as rh
core = rh._core()
import pandas as pd

os.makedirs('out', exist_ok=True)
LOG = open('out/log3.txt', 'w')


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
    P(f"  {name:46s} r={r:6.3f} ratio={ratio:6.3f} rmse={rmse:8.3f} max ref={np.nanmax(np.abs(a)) if a.size else np.nan:8.3f}"
      f" new={np.nanmax(np.abs(b)) if b.size else np.nan:8.3f} n>={lev:g} ref={int(big.sum())} new={int((np.abs(b) >= lev).sum())}")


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

t0 = time.perf_counter()
core.precompute_derived(path)
P(f"precompute (analysis, whole grid): {time.perf_counter() - t0:.0f}s")

P('\nA. Profile quantities vs the same quantity in SPC\'s file')
pr = lambda n: np.asarray(core._prof(ds, n), float)
cmp('freezing level AGL vs fzl_hght_agl', g('fzl_hght_agl'), pr('fzl_agl'), 100)
cmp('hail growth zone depth vs hgz_depth', g('hgz_depth'), pr('hgz_depth'), 100)
cmp('0-1 km lapse rate vs lapse_rate_0_1km', g('lapse_rate_0_1km'), pr('lr01'), 1)
cmp('SB lifted index vs sb_li', g('sb_li'), pr('sb_li'), 1)
cmp('2-m wet bulb vs tmwk_2m', g('tmwk_2m'), pr('tw2'), 1)
cmp('0-6 km mean wind u vs mean_wind_0_6km_u', g('mean_wind_0_6km_u'), pr('u06'), 2)
cmp('0-1 km shear vs file shear_0_1km', np.hypot(g('shear_0_1km_u'), g('shear_0_1km_v')), pr('shr1'), 2)
cmp('MU mixing ratio vs mixr at the MU level (2m)', g('mixr_2m') * 1000, pr('mu_mixr'), 2)

P('\nB. Fallback formulas vs SPC\'s own values (file variable removed)')
pairs = [('Supercell Composite (Right-Moving)', 'scp', 1), ('Significant Tornado Parameter (Fixed Layer)', 'stp_fix', 0.5),
         ('Significant Tornado Parameter (Effective Layer)', 'stp_eff', 0.5), ('Significant Hail Parameter', 'shp', 0.5),
         ('Large Hail Parameter', 'lhp', 4), ('Derecho Composite', 'dcp', 1), ('Sfc - 1km EHI', 'ehi_0_1km', 0.5),
         ('Sfc - 3km EHI', 'ehi_0_3km', 0.5), ('Snow Squall Parameter', 'snow_squall', 0.5)]
for param, var, lev in pairs:
    try:
        dsx = ds.drop_vars([var])
        cmp(f'{param} vs {var}', g(var), field(dsx, param), lev)
        if var == 'shp':
            core.SHIP_FZL_MSL = not core.SHIP_FZL_MSL
            cmp(f'  SHIP with SHIP_FZL_MSL={core.SHIP_FZL_MSL}', g(var), field(dsx, param), lev)
            core.SHIP_FZL_MSL = not core.SHIP_FZL_MSL
            dsy = dsx.drop_vars(['fzl_hght_agl'])
            cmp(f'  SHIP with our freezing level', g(var), field(dsy, param), lev)
    except Exception:
        P(traceback.format_exc())
for grp, var, lev in (('dcape', 'dcape', 200), ('cape3', 'ml_cape_0_3km', 25)):
    t0 = time.perf_counter()
    try:
        new = core._derived_compute(ds, grp)[grp]
        cmp(f'computed {grp} vs {var} ({time.perf_counter() - t0:.0f}s)', np.abs(g(var)), new, lev)
    except Exception:
        P(traceback.format_exc())

P('\nC. Maps with no SPC value: ranges on the analysis hour')
for param in ('Conditional SigTor Prob. (Eqn. 1)', 'Conditional SigTor Prob. (Eqn. 2)', 'Non-Supercell Tornado Parameter',
              'Violent Tornado Parameter', 'SARS Hail Size (in)', 'SARS Sig. Hail Percentage', 'Craven Brooks Significant Severe',
              'Bulk Richardson Number', 'MCS Maintenance', 'Microburst Composite', 'Enhanced Stretching Potential',
              'Significant Tornado Parameter (0-500m SRH)', 'Precipitation Type', 'Precipitable Water (in)',
              '100mb Mean Mixing Ratio'):
    try:
        a = field(ds, param)
        P(f"  {param:46s} min {np.nanmin(a):9.3f} p50 {np.nanmedian(a):9.3f} p99 {np.nanpercentile(a, 99):9.3f} "
          f"max {np.nanmax(a):9.3f} nan {np.isnan(a).mean():.2f}" + (f" codes {dict(zip(*np.unique(a, return_counts=True)))}"
                                                                  if param == 'Precipitation Type' else ''))
    except Exception:
        P(param, traceback.format_exc())

P('\nD. Same points, different views (max |difference| between a view and the CONUS grid)')
for param in ('Precipitable Water (in)', '100mb Mean Mixing Ratio', 'Conditional SigTor Prob. (Eqn. 1)',
              'SARS Sig. Hail Percentage', 'SARS Hail Size (in)', 'MCS Maintenance', 'Precipitation Type',
              'Supercell Composite (Left-Moving)'):
    full = field(ds, param)
    worst = []
    for w in ('BTV', 'CAR', 'PSR', 'TWC', 'MRX', 'FGZ', 'HNX', 'SLC'):
        try:
            dv = core.get_domain_dataset_and_grid(path, w)[0]
            r0, r1, c0, c1 = dv.attrs['_crop']
            sub = field(dv, param)
            dif = np.nanmax(np.abs(sub - full[r0:r1, c0:c1]))
            worst.append(f"{w} {dif:.3g}")
        except Exception as e:
            worst.append(f"{w} ERR {type(e).__name__}: {e}")
    P(f"  {param:40s} " + ', '.join(worst))

P('\nE. Forecast hour (HRRR run H-2, F02) at the same valid time')
try:
    run = (H - pd.Timedelta(hours=2)).to_pydatetime()
    t0 = time.perf_counter()
    fpath, flabel = core.hrrr_forecast_file(run, 2)
    P(f"  file {time.perf_counter() - t0:.0f}s")
    t0 = time.perf_counter()
    core.build_fc_eff_file(fpath)
    P(f"  effective-layer file {time.perf_counter() - t0:.0f}s")
    t0 = time.perf_counter()
    core.precompute_derived(fpath)
    P(f"  precompute (forecast, whole grid): {time.perf_counter() - t0:.0f}s")
    dsF = core._fc_with_eff(fpath, 'Full CONUS')[0]
    f = lambda n: np.asarray(dsF[n].values, float)
    a_has, f_has = np.isfinite(g('eil_bottom_hght_agl')), np.isfinite(f('eil_bottom_hght_agl'))
    both = a_has & f_has
    P(f"  EIL coverage: SPC {a_has.mean():.3f}  ours {f_has.mean():.3f}  both {both.mean():.3f}")
    P(f"  where both: base SPC med {np.nanmedian(g('eil_bottom_hght_agl')[both]):.0f} ours {np.nanmedian(f('eil_bottom_hght_agl')[both]):.0f} m;"
      f" top SPC med {np.nanmedian(g('eil_top_hght_agl')[both]):.0f} ours {np.nanmedian(f('eil_top_hght_agl')[both]):.0f} m")
    zero_depth = both & ((f('eil_top_hght_agl') - f('eil_bottom_hght_agl')) <= 1)
    P(f"  our layer has zero depth at {zero_depth.sum() / max(both.sum(), 1):.0%} of shared points")
    cmp('ESRH ours vs SPC (both have a layer)', g('srh_eff')[both], f('srh_eff')[both], 50)
    cmp('storm motion u: ours vs SPC', g('supercell_right_mover_u'), f('supercell_right_mover_u'), 5)
    cmp('storm motion v: ours vs SPC', g('supercell_right_mover_v'), f('supercell_right_mover_v'), 5)
    cmp('0-1 km SRH ours vs SPC', g('srh_0_1km'), f('srh_0_1km'), 50)
    cmp('0-3 km SRH ours vs SPC', g('srh_0_3km'), f('srh_0_3km'), 50)
    cmp('0-500 m SRH ours vs SPC', g('srh_0_500m'), f('srh_0_500m'), 50)
    cmp('effective shear ours vs SPC (both)', np.hypot(g('effective_shear_u'), g('effective_shear_v'))[both],
        np.hypot(f('effective_shear_u'), f('effective_shear_v'))[both], 10)
    P('  analysis (SPC value or fallback) vs forecast (fallback), same valid time: counts at or above a threshold')
    for param, lev in (('Supercell Composite (Right-Moving)', 1), ('Significant Tornado Parameter (Effective Layer)', 0.5),
                       ('Significant Hail Parameter', 0.5), ('Large Hail Parameter', 4), ('Derecho Composite', 1),
                       ('Enhanced Stretching Potential', 0.5), ('Snow Squall Parameter', 0.5),
                       ('Conditional SigTor Prob. (Eqn. 1)', 10), ('SARS Sig. Hail Percentage', 10),
                       ('MCS Maintenance', 10), ('Microburst Composite', 1), ('Non-Supercell Tornado Parameter', 0.5),
                       ('Sfc - 1km EHI', 0.5), ('Bulk Richardson Number', 10)):
        try:
            a, b = field(ds, param), field(dsF, param)
            cmp(param, a, b, lev)
        except Exception:
            P(param, traceback.format_exc())
    for name, a, b, lev in (('DCAPE', np.abs(g('dcape')), core._dcape(dsF), 200),
                            ('0-3 km MLCAPE', g('ml_cape_0_3km'), core._cape3(dsF), 25)):
        cmp(f'{name}: SPC analysis vs forecast', a, b, lev)
    pt = field(dsF, 'Precipitation Type')
    P(f"  forecast p-type codes {dict(zip(*np.unique(pt, return_counts=True)))}")
except Exception:
    P(traceback.format_exc())
    fpath = None

P('\nF. Sample maps')
os.makedirs('out/maps', exist_ok=True)
samples = ['Supercell Composite (Right-Moving)', 'Significant Tornado Parameter (Effective Layer)', 'SARS Sig. Hail Percentage',
           'SARS Hail Size (in)', 'Precipitation Type', 'Precipitable Water (in)', '100mb Mixed-Layer CAPE & CIN',
           'Mid-Level Lapse Rate (700-500mb)', '850mb Moisture Transport', 'Surface Temp, Dewpoint, and PMSL',
           'Effective SRH & Inflow Base', 'Microburst Composite', 'MCS Maintenance', 'Downdraft CAPE & DCIN',
           'Significant Hail Parameter', 'Large Hail Parameter']
for kind, pth in (('analysis', path), ('forecast', fpath)):
    if not pth:
        continue
    for w in ('Full CONUS', 'CAR', 'JAN'):
        for param in samples:
            t0 = time.perf_counter()
            try:
                png = core._draw_map_png(pth, param, w)
                nm = f"out/maps/{kind}_{w.replace(' ', '')}_{param.split(' (')[0].replace(' ', '_').replace('/', '')[:28]}.png"
                open(nm, 'wb').write(png if isinstance(png, (bytes, bytearray)) else png[0])
                P(f"  {kind} {w} {param}: {time.perf_counter() - t0:.1f}s")
            except Exception:
                P(f"  {kind} {w} {param}: FAILED\n{traceback.format_exc()}")
P('done')
