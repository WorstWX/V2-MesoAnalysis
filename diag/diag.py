"""One-off checks for the Dec 19 code review (not part of the site). Runs on a GitHub runner against the latest
SFCOA analysis and the HRRR forecast valid at the same hour. Writes out/log.txt and a few PNGs."""
import os, sys, time, warnings, traceback
import numpy as np
warnings.filterwarnings('ignore')
sys.path.insert(0, os.getcwd())
import render_hourly as rh
core = rh._core()
import pandas as pd

os.makedirs('out', exist_ok=True)
LOG = open('out/log.txt', 'w')


def P(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + '\n')
    LOG.flush()


def section(t):
    P('\n' + '=' * 110 + '\n' + t + '\n' + '=' * 110)


T0 = time.time()
runs = rh.nomads_runs()
date_str, fname, cyc, atype = runs[0]
path = core.fetch_run_file(date_str, fname)
P('analysis file:', fname, date_str, atype)
ds, lons, lats, xp, yp = core.get_cached_dataset_and_grid(path)
H = pd.Timestamp(date_str + cyc)   # e.g. 2026122002
H = pd.to_datetime(date_str + cyc, format='%Y%m%d%H')
P('valid', H)
zdim = 'isobaric' if 'isobaric' in ds.dims else ('isobaricInhPa' if 'isobaricInhPa' in ds.dims else 'pressure')
have = set(ds.data_vars)


def first(c):
    c = c if isinstance(c, list) else [c]
    return next((x for x in c if x in have), None)


# ------------------------------------------------------------------------------------------------------------
section('A. Variables in the SFCOA file (every 7th point)')
P('dims', dict(ds.sizes), '| levels', ds[zdim].values.tolist())
for v in sorted(ds.data_vars):
    da = ds[v]
    try:
        a = np.asarray(da.values[..., ::7, ::7], dtype=np.float64)
        P(f"{v:30s} {str(da.dims):38s} units={str(da.attrs.get('units', '')):12s} min={np.nanmin(a):.4g} "
          f"med={np.nanmedian(a):.4g} max={np.nanmax(a):.4g} nan%={100 * np.mean(~np.isfinite(a)):.1f}")
    except Exception as e:
        P(v, 'ERR', e)

# ------------------------------------------------------------------------------------------------------------
section('B. Where each map gets its numbers on ANALYSIS hours (file variable, or the code\'s fallback formula)')
for p, cfg in core.PARAMETERS.items():
    pt = cfg.get('plot_type')
    bits = []
    if pt == 'composite_index':
        f = first(cfg['var_index'])
        bits.append(f"index: {f or 'FALLBACK ' + str(cfg.get('fallback_type'))}")
        if 'cin_var' in cfg:
            bits.append(f"cin: {first(cfg['cin_var']) or ('FALLBACK ' + cfg['fallback_cin'] if 'fallback_cin' in cfg else 'none')}")
    elif pt == 'moisture_field':
        bits.append(f"field: {first(cfg['var_field']) or 'FALLBACK ' + cfg.get('fallback_type', '')}")
    elif pt == 'shear':
        bits.append(f"u: {first(cfg['var_u']) or ('LAYER MEAN from levels' if 'srw_layer_m' in cfg else 'MISSING')}")
    elif pt == 'cape_cin':
        bits.append(f"cape: {cfg['var_name_cape'] if cfg['var_name_cape'] in have else 'MISSING'}  "
                    f"cin: {cfg['var_name_cin'] if cfg['var_name_cin'] in have else 'MISSING (zeros)'}")
    elif pt == 'winter_ptype':
        bits.append('ptype: ' + (first(['ptype', 'wx_type', 'precip_type', 'spc_ptype'])
                                 or first(['crain', 'rain_mask', 'cat_rain']) or 'FALLBACK (computed here)'))
    if bits:
        P(f"{p:48s} {' | '.join(bits)}")
P('3CAPE: NSTP/ESP/VTP look for ->', first(['cape_0_3km', 'ml_cape_0_3km', 'sb_cape_0_3km']),
  '| TEHI/TTS/vorticity map look for ->', first(['ml_cape_0_3km', 'cape_0_3km', 'ml3cape', 'mlcape_0_3km']))
P('dcape max:', float(np.nanmax(ds['dcape'].values)) if 'dcape' in have else 'none',
  '| lapse_rate_0_1km:', 'lapse_rate_0_1km' in have, '| srh_eff_left:', 'srh_eff_left' in have,
  '| 0-500m SRH:', first(['srh_0_500m', 'esrh_0_500m']))


# ------------------------------------------------------------------------------------------------------------
def stats(a, b, lev):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    a2, b2 = a[m], b[m]
    sel = (np.abs(a2) >= lev) | (np.abs(b2) >= lev)
    r = np.corrcoef(a2[sel], b2[sel])[0, 1] if sel.sum() > 50 else np.nan
    big = np.abs(a2) >= lev
    ratio = np.nanmedian(b2[big] / a2[big]) if big.sum() > 50 else np.nan
    q = lambda x: round(float(np.nanpercentile(np.abs(x), 99.9)), 3) if x.size else None
    return (f"r={r:.2f}  median ratio(new/ref, where ref>={lev:g})={ratio:.2f}  99.9th pct ref={q(a2)} new={q(b2)}  "
            f"points>={lev:g}: ref={int(big.sum())} new={int((np.abs(b2) >= lev).sum())}")


section('C. Fallback formula vs the file\'s own value, same hour and grid (forecast hours always use the fallback)')
for p, cfg in core.PARAMETERS.items():
    if cfg.get('plot_type') != 'composite_index' or not first(cfg['var_index']) or not cfg.get('fallback_type'):
        continue
    try:
        (a, _), _, _ = core.get_parameter_data(ds, p)
        saved = cfg['var_index']
        cfg['var_index'] = ['__none__']
        try:
            (b, _), _, _ = core.get_parameter_data(ds, p)
        finally:
            cfg['var_index'] = saved
        lev = abs((cfg.get('levels') or cfg.get('cin_levels'))[0])
        P(f"{p:48s} {stats(a, b, lev)}")
    except Exception as e:
        P(p, 'ERR', type(e).__name__, e)
c3 = first(['ml_cape_0_3km', 'cape_0_3km', 'ml3cape', 'mlcape_0_3km'])
if c3:
    real = np.maximum(ds[c3].values.astype(float), 0.0)
    proxy = np.minimum(np.maximum(ds['ml_cape'].values.astype(float), 0) * 0.15, 250.0)
    P(f"{'3CAPE proxy min(0.15*MLCAPE,250) vs file ' + c3:48s} {stats(real, proxy, 25)}")
    try:
        t1 = time.time()
        comp = core._in_strips(core.compute_mlcape_0_3km, ds, zdim)
        P(f"{'3CAPE computed here (compute_mlcape_0_3km) vs file':48s} {stats(real, comp, 25)}  ({time.time() - t1:.0f}s)")
    except Exception as e:
        P('3CAPE compute ERR', e)
if 'dcape' in have:
    try:
        dc = core._in_strips(core.compute_dcape_3d, ds, zdim)
        P(f"{'DCAPE computed here (forecast method) vs file':48s} {stats(np.abs(ds['dcape'].values), dc, 200)}")
    except Exception as e:
        P('DCAPE compute ERR', e)

# ------------------------------------------------------------------------------------------------------------
areas = rh.build_areas(core)
SUSPECT = ['Precipitable Water (in)', '100mb Mean Mixing Ratio', 'Conditional SigTor Prob. (Eqn. 1)',
           'Conditional SigTor Prob. (Eqn. 2)', 'SARS Sig. Hail Percentage', 'SARS Hail Size (in)',
           'Craven Brooks Significant Severe', 'Supercell Composite (Left-Moving)']


def disp(dsx, p):
    d, _, _ = core.get_parameter_data(dsx, p)
    if isinstance(d, tuple):
        return [None if x is None else np.asarray(x, float) for x in d]
    return [np.asarray(d, float)]


def check_views(dsf, flons, flats, tag, getds):
    full = {p: disp(dsf, p) for p in SUSPECT}
    bad = {}
    for slug, label, kind, zoom in areas:
        if label == 'Full CONUS':
            continue
        sl = core._domain_slices(flons, flats, label)
        if sl is None:
            continue
        r0, r1, c0, c1 = sl
        dsa = getds(label)
        for p in SUSPECT:
            try:
                arrs = disp(dsa, p)
            except Exception as e:
                bad.setdefault(p, []).append((slug, 'ERR ' + str(e)[:80]))
                continue
            for k, (fa, aa) in enumerate(zip(full[p], arrs)):
                if fa is None or aa is None:
                    continue
                ref = fa[r0:r1, c0:c1]
                if ref.shape != aa.shape:
                    continue
                m = np.isfinite(ref) & np.isfinite(aa)
                if not m.any():
                    continue
                diff = float(np.max(np.abs(ref[m] - aa[m])))
                scale = max(float(np.max(np.abs(ref[m]))), 1e-6)
                if diff > 0.01 * scale + 1e-6:
                    bad.setdefault(p, []).append((slug, k, round(scale, 3), round(float(np.max(np.abs(aa[m]))), 3)))
    for p in SUSPECT:
        lst = bad.get(p, [])
        txt = ', '.join(f"{x[0]}{'(fill)' if x[1] == 1 else ''} max {x[2]}->{x[3]}" if len(x) == 4 else f"{x[0]} {x[1]}"
                        for x in lst[:30])
        P(f"[{tag}] {p}: {len(lst)} of {len(areas) - 1} area views differ from the same points on Full CONUS"
          + (': ' + txt if lst else ''))
    return bad


section('D. Same hour, different view: values that change with the area shown (per-view unit guesses), ANALYSIS')
bad_ana = check_views(ds, lons, lats, 'analysis', lambda lab: core.get_domain_dataset_and_grid(path, lab)[0])
for lab_slug in ('GGW', 'MQT', 'INL', 'BOU', 'MFL', 'SLC'):
    lab = next((l for s, l, k, z in areas if s == lab_slug), None)
    if lab:
        d = core.get_domain_dataset_and_grid(path, lab)[0]
        pw = np.asarray(d['pwat'].values, float) if 'pwat' in d.data_vars else None
        if pw is not None:
            P(f"  pwat raw in {lab_slug}: median {np.nanmedian(pw):.2f}, max {np.nanmax(pw):.2f} "
              f"({'divided by 25.4' if np.nanmedian(pw) > 5 else 'NOT divided: treated as inches'})")

# ------------------------------------------------------------------------------------------------------------
section('E. HRRR forecast valid at the same hour (run H-2h, F02), drawn the way the forecast hours are')
try:
    run = (H - pd.Timedelta(hours=2)).to_pydatetime().replace(tzinfo=None)
    t1 = time.time()
    fpath, flabel = core.hrrr_forecast_file(run, 2)
    core.build_fc_eff_file(fpath)
    P('forecast file', fpath, flabel, f'{time.time() - t1:.0f}s')
    dsF, flons, flats, _, _ = core._fc_with_eff(fpath, 'Full CONUS')
    same = dsF['tmpk_2m'].shape == ds['tmpk_2m'].shape
    P('same grid as the analysis:', same)
    KEY = ['Surface-Based CAPE & CIN', '100mb Mixed-Layer CAPE & CIN', 'Downdraft CAPE & DCIN',
           'Effective Bulk Shear (kt)', 'Effective SRH & Inflow Base', 'Precipitable Water (in)',
           'Mid-Level Lapse Rate (700-500mb)', 'Low-Level Lapse Rate (0-3km)', '100mb Mixed-Layer LCL Height (m)',
           'Surface - 2km SR Winds', '4 - 6km SR Winds', '9 - 11km SR Winds'] + \
          [p for p, c in core.PARAMETERS.items() if c.get('plot_type') == 'composite_index']
    for p in KEY:
        cfg = core.PARAMETERS[p]
        try:
            a, b = disp(ds, p)[0], disp(dsF, p)[0]
            lev = abs((cfg.get('levels') or cfg.get('cin_levels') or cfg.get('cape_levels') or cfg.get('srh_levels') or [1])[0])
            if same:
                P(f"{p:48s} analysis->forecast: {stats(a, b, lev)}")
            else:
                P(f"{p:48s} 99.9th pct analysis {np.nanpercentile(np.abs(a), 99.9):.3g} forecast {np.nanpercentile(np.abs(b), 99.9):.3g}")
        except Exception as e:
            P(p, 'ERR', type(e).__name__, str(e)[:120])
    if same:
        z = np.asarray(ds['hght_sfc'].values, float)
        for nm, sc in (('pres_msl', 0.01), ('tmpk_2m', 1.0), ('dwpk_2m', 1.0), ('pres_sfc', 0.01)):
            if nm in dsF.data_vars:
                d = np.asarray(dsF[nm].values, float) * sc - np.asarray(ds[nm].values, float) * sc
                P(f"  {nm} forecast minus analysis: " + '; '.join(
                    f"terrain {lo}-{hi} m mean {np.nanmean(d[(z >= lo) & (z < hi)]):+.2f} sd {np.nanstd(d[(z >= lo) & (z < hi)]):.2f}"
                    for lo, hi in ((-100, 500), (500, 1500), (1500, 5000))))
    section('D2. Same check on the FORECAST hour')
    bad_fc = check_views(dsF, flons, flats, 'forecast', lambda lab: core._fc_with_eff(fpath, lab)[0])
except Exception:
    P('forecast part failed:\n' + traceback.format_exc())
    bad_fc = {}

# ------------------------------------------------------------------------------------------------------------
section('F. Precipitation type (analysis)')
try:
    pt = core.get_parameter_data(ds, 'Precipitation Type')[0]
    u, n = np.unique(pt, return_counts=True)
    P('codes on the grid:', dict(zip(u.tolist(), n.tolist())))
except Exception as e:
    P('ptype ERR', e)

section('G. Levels inside each storm-relative wind layer (analysis; SFCOA levels only)')
try:
    zag = np.asarray(ds['hght'].values, float) - np.asarray(ds['hght_sfc'].values, float)[None]
    for lo, hi in ((0, 2000), (4000, 6000), (9000, 11000)):
        cnt = np.sum((zag >= lo) & (zag <= hi), axis=0)
        P(f"  {lo}-{hi} m: share of points with 0 levels {np.mean(cnt == 0):.0%}, 1 level {np.mean(cnt == 1):.0%}, 2+ {np.mean(cnt >= 2):.0%}")
except Exception as e:
    P('levels ERR', e)

# ------------------------------------------------------------------------------------------------------------
section('H. Example maps for the worst view differences')
done = 0
for tag, bad, src in (('analysis', bad_ana, path), ('forecast', bad_fc, None)):
    for p in SUSPECT:
        lst = [x for x in bad.get(p, []) if len(x) == 4]
        if not lst or done >= 6:
            continue
        slug = max(lst, key=lambda x: (x[3] + 1e-9) / (x[2] + 1e-9))[0]
        lab = next(l for s, l, k, z in areas if s == slug)
        try:
            fp = src if src else fpath
            png = core._draw_map_png(fp, p, lab, show_cwa=True)
            fn = f"out/{tag}_{slug}_{p.split(' ')[0]}.png"
            open(fn, 'wb').write(png)
            P('wrote', fn, 'for', p)
            done += 1
        except Exception as e:
            P('map ERR', p, slug, e)
P(f'\ntotal {time.time() - T0:.0f}s')
