"""Fourth round: SPC's storm motion, effective SRH with it, LHP, CIN (one-off, not part of the site)."""
import os, sys, time, warnings, traceback
import numpy as np
warnings.filterwarnings('ignore')
sys.path.insert(0, os.getcwd())
import render_hourly as rh
core = rh._core()
import pandas as pd

os.makedirs('out', exist_ok=True)
LOG = open('out/log6.txt', 'w')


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
    P(f"  {name:56s} r={r:6.3f} ratio={ratio:6.3f} rmse={rmse:8.3f} max ref={np.nanmax(np.abs(a)) if a.size else np.nan:8.2f}"
      f" new={np.nanmax(np.abs(b)) if b.size else np.nan:8.2f} n>={lev:g} ref={int(big.sum())} new={int((np.abs(b) >= lev).sum())}")


runs = rh.nomads_runs()
date_str, fname, cyc, atype = runs[0]
path = core.fetch_run_file(date_str, fname)
ds, lons, lats, _, _ = core.get_cached_dataset_and_grid(path)
H = pd.to_datetime(date_str + cyc, format='%Y%m%d%H')
P('analysis', fname, H)
g = lambda n: np.asarray(ds[n].values, float)

P('\n1. SPC\'s storm motion from SPC\'s own fields')
try:
    smu, smv = g('supercell_right_mover_u'), g('supercell_right_mover_v')
    has = np.isfinite(g('eil_bottom_hght_agl'))
    for nm, mw, sh in (('0-6 km mean wind (file) + 0-6 km shear', (g('mean_wind_0_6km_u'), g('mean_wind_0_6km_v')),
                        (g('shear_0_6km_u'), g('shear_0_6km_v'))),
                       ('MU LCL-EL mean wind (file) + 0-6 km shear', (g('mean_wind_mu_lcl_el_u'), g('mean_wind_mu_lcl_el_v')),
                        (g('shear_0_6km_u'), g('shear_0_6km_v'))),
                       ('MU LCL-EL mean wind + effective shear', (g('mean_wind_mu_lcl_el_u'), g('mean_wind_mu_lcl_el_v')),
                        (g('effective_shear_u'), g('effective_shear_v')))):
        mag = np.maximum(np.hypot(*sh), 1e-3)
        ru, rv = mw[0] + 7.5 / mag * sh[1], mw[1] - 7.5 / mag * sh[0]
        for sub, msk in (('no inflow layer', ~has), ('inflow layer', has)):
            cmp(f'{nm} [{sub}] u', smu[msk], ru[msk], 3)
            cmp(f'{nm} [{sub}] v', smv[msk], rv[msk], 3)
    lmu, lmv = g('supercell_left_mover_u'), g('supercell_left_mover_v')
    mid_u, mid_v = 0.5 * (smu + lmu), 0.5 * (smv + lmv)
    cmp('midpoint of SPC right/left movers vs 0-6 km mean wind u', g('mean_wind_0_6km_u'), mid_u, 2)
    cmp('  ... at inflow-layer points', g('mean_wind_0_6km_u')[has], mid_u[has], 2)
    cmp('  ... vs MU LCL-EL mean wind u at inflow-layer points', g('mean_wind_mu_lcl_el_u')[has], mid_u[has], 2)
    dev = 0.5 * np.hypot(smu - lmu, smv - lmv)
    P(f"  half the right-left separation (Bunkers deviation): median {np.nanmedian(dev):.2f} m/s, p5 {np.nanpercentile(dev, 5):.2f}, p95 {np.nanpercentile(dev, 95):.2f}")
    # direction of the right-left separation vs shear vectors
    sep_u, sep_v = smu - lmu, smv - lmv
    for nm, sh in (('0-6 km shear', (g('shear_0_6km_u'), g('shear_0_6km_v'))), ('effective shear', (g('effective_shear_u'), g('effective_shear_v')))):
        # the separation is perpendicular to the shear used: right = mean + d * (sv, -su) / |s|
        perp_u, perp_v = sh[1], -sh[0]
        cosang = (sep_u * perp_u + sep_v * perp_v) / np.maximum(np.hypot(sep_u, sep_v) * np.hypot(perp_u, perp_v), 1e-6)
        for sub, msk in (('no inflow layer', ~has), ('inflow layer', has)):
            c = cosang[msk & np.isfinite(cosang)]
            P(f"  separation vs {nm} rotated 90 deg [{sub}]: median cos {np.median(c):.3f}, share cos > 0.99 {np.mean(c > 0.99):.3f}")
except Exception:
    P(traceback.format_exc())

P('\n2. LHP variants with SPC\'s values (analysis)')
try:
    core.precompute_derived(path)
    pr = lambda n: np.asarray(core._prof(ds, n), float)
    mucape = np.maximum(np.nan_to_num(g('mu_cape')), 0)
    shr6 = np.hypot(g('shear_0_6km_u'), g('shear_0_6km_v'))
    ta = (mucape - 2000) / 1000 + (3200 - np.nan_to_num(g('hgz_depth'))) / 500 + (g('lapse_rate_700_500hPa') - 6.5) / 2
    tb = np.nan_to_num((pr('shear_el') - 25) / 5 + (pr('grw_alpha_el') + 5) / 20 + (pr('srw_alpha_mid') - 80) / 10)
    gate = (mucape >= 400) & (shr6 >= 14)
    lhp = g('lhp')
    P(f"  in the gate: share a>0 {np.mean(ta[gate] > 0):.3f}, b>0 {np.mean(tb[gate] > 0):.3f}; SPC lhp>0 share {np.mean(lhp[gate] > 0):.3f}")
    for nm, cond in (('a>0,b>0', (ta > 0) & (tb > 0)), ('a>0,b<=0', (ta > 0) & (tb <= 0)), ('a<=0,b>0', (ta <= 0) & (tb > 0)),
                     ('a<=0,b<=0', (ta <= 0) & (tb <= 0))):
        c = gate & cond
        if c.sum():
            P(f"  {nm:10s} n={int(c.sum()):7d} SPC lhp: share 0 {np.mean(lhp[c] == 0):.3f}, share in (0,5) {np.mean((lhp[c] > 0) & (lhp[c] < 5)):.3f}, "
              f"share >= 5 {np.mean(lhp[c] >= 5):.3f}, med {np.median(lhp[c]):.2f}")
    v4 = np.where((ta < 0) & (tb < 0), 0.0, np.maximum(ta * tb + 5, 0))
    cmp('SPC lhp vs: 0 if both terms < 0, else max(a*b + 5, 0)', lhp, np.where(gate, v4, 0), 1)
    cmp('  ... points >= 4', lhp, np.where(gate, v4, 0), 4)
    # what SPC's LHP looks like against term a alone (b from SPC's own winds is unknown to us)
    for lo, hi in ((-9, -2), (-2, -1), (-1, 0), (0, 1), (1, 2), (2, 9)):
        c = gate & (ta >= lo) & (ta < hi)
        if c.sum():
            P(f"  term a in [{lo},{hi}): n={int(c.sum()):6d} SPC lhp share 0 {np.mean(lhp[c] == 0):.3f} med {np.median(lhp[c]):.2f} p90 {np.percentile(lhp[c], 90):.2f}")
except Exception:
    P(traceback.format_exc())

P('\n3. Forecast: effective SRH with other storm motions, CIN where both have CAPE')
try:
    run = (H - pd.Timedelta(hours=2)).to_pydatetime()
    fpath, flabel = core.hrrr_forecast_file(run, 2)
    core.build_fc_eff_file(fpath)
    dsF = core._fc_with_eff(fpath, 'Full CONUS')[0]
    f = lambda n: np.asarray(dsF[n].values, float)
    for n in ('sb', 'ml', 'mu'):
        both_c = (np.nan_to_num(g(f'{n}_cape')) >= 100) & (f(f'{n}_cape') >= 100)
        cmp(f'{n}_cinh where both CAPE >= 100', np.abs(np.nan_to_num(g(f'{n}_cinh')))[both_c], np.abs(np.nan_to_num(f(f'{n}_cinh')))[both_c], 25)
        small = (np.nan_to_num(g(f'{n}_cape')) > 0) & (f(f'{n}_cape') == 0)
        P(f"    SPC has {n.upper()} CAPE but ours 0: {small.mean():.3f} of points; SPC CAPE there med {np.median(g(f'{n}_cape')[small]) if small.any() else 0:.0f}")
    a_has, f_has = np.isfinite(g('eil_bottom_hght_agl')), np.isfinite(f('eil_bottom_hght_agl'))
    both = a_has & f_has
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
    base, top = sub(f('eil_bottom_hght_agl')), sub(f('eil_top_hght_agl'))
    ref = sub(g('srh_eff'))
    mnu, mnv = core._col_mean_wind(col, 0.0, 6000.0, 25, weighted=False)
    su, sv = col.wind_at(6000.0)
    su, sv = su - col.u10, sv - col.v10
    mag = np.maximum(np.hypot(su, sv), 1e-3)
    npu, npv = mnu + 7.5 / mag * sv, mnv - 7.5 / mag * su
    motions = {'ours (EIL Bunkers)': (sub(f('supercell_right_mover_u')), sub(f('supercell_right_mover_v'))),
               '0-6 km (non-parcel) Bunkers': (npu, npv),
               'HRRR USTM': None,
               'SPC (analysis)': (sub(g('supercell_right_mover_u')), sub(g('supercell_right_mover_v')))}
    try:
        base_ds = core.get_cached_dataset_and_grid(fpath)[0]
        motions['HRRR USTM'] = (sub(base_ds['supercell_right_mover_u'].values), sub(base_ds['supercell_right_mover_v'].values))
    except Exception:
        motions.pop('HRRR USTM')
    for nm, mot in motions.items():
        if mot is None:
            continue
        cmp(f'motion u at inflow-layer points: {nm} vs SPC', sub(g('supercell_right_mover_u')), mot[0], 3)
        for D in (0, 500, 750):
            cmp(f'  ESRH base..max(top, base+{D}) with {nm}', ref, col.srh(base, np.maximum(top, base + D), mot[0], mot[1]), 50)
        cmp(f'  0-1 km SRH with {nm} vs SPC srh_0_1km', sub(g('srh_0_1km')), col.srh(0 * base, 0 * base + 1000, mot[0], mot[1]), 50)
except Exception:
    P(traceback.format_exc())
P('done')
