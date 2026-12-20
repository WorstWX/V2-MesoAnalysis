"""Second round of checks for the review fixes: what SPC's effective SRH / shear, LHP, snow squall, 0-3 km CAPE and mean
wind actually are, and why some forecast-hour composites differ from the analysis (one-off, not part of the site)."""
import os, sys, time, warnings, traceback
import numpy as np
warnings.filterwarnings('ignore')
sys.path.insert(0, os.getcwd())
import render_hourly as rh
core = rh._core()
import pandas as pd

os.makedirs('out', exist_ok=True)
LOG = open('out/log4.txt', 'w')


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


def columns(dsx, idx):
    zdim = 'isobaric'
    p = dsx[zdim].values.astype(float)
    p = p / 100 if p.max() > 2000 else p
    f = lambda n: np.asarray(dsx[n].values, float).reshape(-1)[idx]
    g3 = lambda n: dsx[n].transpose(zdim, 'y', 'x').values.astype(float).reshape(len(p), -1)[:, idx]
    ps = f('pres_sfc') / 100
    td = np.minimum(f('dwpk_2m'), f('tmpk_2m'))
    q2 = core._EPS * core._es_hpa(td) / np.maximum(ps - core._es_hpa(td), 1)
    return core._Column(p, g3('tmpk'), g3('mixr'), g3('hght'), g3('uwin'), g3('vwin'), ps, f('tmpk_2m'), q2,
                        f('hght_sfc'), f('uwin_10m'), f('vwin_10m')), f


P('\n1. What is SPC\'s effective SRH? (analysis file, points with an inflow layer, SPC\'s own storm motion)')
try:
    has = np.isfinite(g('eil_bottom_hght_agl')).ravel()
    idx = np.flatnonzero(has)
    if idx.size > 150000:
        idx = idx[::idx.size // 150000 + 1]
    col, f = columns(ds, idx)
    cx, cy = f('supercell_right_mover_u'), f('supercell_right_mover_v')
    base, top, el = f('eil_bottom_hght_agl'), f('eil_top_hght_agl'), f('mu_el_hght_agl')
    esrh = f('srh_eff')
    P(f"  n={idx.size}; base med {np.median(base):.0f} (share 0: {np.mean(base == 0):.2f}); top med {np.median(top):.0f}; "
      f"SPC ESRH med {np.median(esrh):.0f} p90 {np.percentile(esrh, 90):.0f}")
    for name, val in (('SPC srh_0_500m', f('srh_0_500m')), ('SPC srh_0_1km', f('srh_0_1km')), ('SPC srh_0_3km', f('srh_0_3km'))):
        cmp(f'SPC ESRH vs {name}', esrh, val, 50)
        cmp(f'  ... where base = 0', esrh[base == 0], val[base == 0], 50)
    for name, z0, z1 in (('ours base..top', base, top), ('ours base..base+500', base, base + 500),
                         ('ours base..base+1000', base, base + 1000), ('ours base..base+3000', base, base + 3000),
                         ('ours base..max(top, base+1000)', base, np.maximum(top, base + 1000)),
                         ('ours base..top+1000', base, top + 1000), ('ours base..EL/2', base, base + 0.5 * np.maximum(el - base, 0)),
                         ('ours 0..3000', 0 * base, 0 * base + 3000)):
        cmp(f'SPC ESRH vs {name}', esrh, col.srh(z0, z1, cx, cy), 50)
    P('  same at points with a deeper layer (top - base >= 500 m):')
    deep = (top - base) >= 500
    cmp('  SPC ESRH vs ours base..top (deep layers)', esrh[deep], col.srh(base, top, cx, cy)[deep], 50)
    # effective shear
    ebwd = np.hypot(f('effective_shear_u'), f('effective_shear_v'))
    for name, frac in (('base..base+0.5(EL-base)', 0.5), ('base..base+0.6(EL-base)', 0.6), ('base..EL', 1.0)):
        hb = base + frac * np.maximum(el - base, 0)
        ub, vb = col.wind_at(base)
        ut, vt = col.wind_at(hb)
        cmp(f'SPC EBWD vs ours {name}', ebwd, np.hypot(ut - ub, vt - vb), 10)
    ub, vb = col.wind_at(base)
    ut, vt = col.wind_at(0.5 * el)
    cmp('SPC EBWD vs ours base..EL/2 (0.5 EL)', ebwd, np.hypot(ut - ub, vt - vb), 10)
    # SPC's storm motion vs Bunkers from SPC's own layer
    d = 7.5
    h65 = base + 0.65 * np.maximum(el - base, 0)
    for wt in (True, False):
        mu, mv = core._col_mean_wind(col, base, h65, weighted=wt)
        ub, vb = col.wind_at(base)
        ut, vt = col.wind_at(h65)
        su, sv = ut - ub, vt - vb
        mag = np.maximum(np.hypot(su, sv), 1e-3)
        cmp(f'SPC storm motion u vs Bunkers (EIL, weighted={wt})', cx, mu + d / mag * sv, 3)
        cmp(f'SPC storm motion v vs Bunkers (EIL, weighted={wt})', cy, mv - d / mag * su, 3)
except Exception:
    P(traceback.format_exc())

P('\n2. Mean wind 0-6 km: which definition is SPC\'s mean_wind_0_6km?')
try:
    idx = np.arange(0, ds['tmpk_2m'].size, 37)
    col, f = columns(ds, idx)
    for wt in (True, False):
        mu, mv = core._col_mean_wind(col, 0.0, 6000.0, 25, weighted=wt)
        cmp(f'mean_wind_0_6km_u vs evenly in pressure, weighted={wt}', f('mean_wind_0_6km_u'), mu, 2)
    us, vs = zip(*[col.wind_at(h) for h in np.arange(0.0, 6001.0, 250.0)])
    cmp('mean_wind_0_6km_u vs evenly in height', f('mean_wind_0_6km_u'), np.mean(us, axis=0), 2)
    cmp('mean_wind_0_6km_v vs evenly in height', f('mean_wind_0_6km_v'), np.mean(vs, axis=0), 2)
except Exception:
    P(traceback.format_exc())

P('\n3. LHP: SPC\'s values against the SHARPpy terms')
try:
    core.precompute_derived(path)
    pr = lambda n: np.asarray(core._prof(ds, n), float)
    mucape, shr6, lr75 = np.maximum(np.nan_to_num(g('mu_cape')), 0), np.hypot(g('shear_0_6km_u'), g('shear_0_6km_v')), g('lapse_rate_700_500hPa')
    ta = (mucape - 2000) / 1000 + (3200 - np.nan_to_num(g('hgz_depth'))) / 500 + (lr75 - 6.5) / 2
    tb = (pr('shear_el') - 25) / 5 + (pr('grw_alpha_el') + 5) / 20 + (pr('srw_alpha_mid') - 80) / 10
    lhp = g('lhp')
    gate = (mucape >= 400) & (shr6 >= 14)
    P(f"  gate (MUCAPE>=400, shr6>=14 m/s): {int(gate.sum())} points; SPC lhp>0 at {int((lhp > 0).sum())}, of them inside the gate "
      f"{int(((lhp > 0) & gate).sum())}")
    P(f"  SPC lhp inside the gate: share 0 {np.mean(lhp[gate] == 0):.3f}, share exactly 5 {np.mean(np.isclose(lhp[gate], 5)):.3f}, "
      f"quantiles {np.round(np.percentile(lhp[gate], [5, 25, 50, 75, 95]), 2)}")
    nz = lhp > 0
    P(f"  SPC lhp>0: min {lhp[nz].min():.3f}, share < 5 {np.mean(lhp[nz] < 5):.3f}")
    for nm, cond in (('term_a>0 & term_b>0', gate & (ta > 0) & (tb > 0)), ('term_a<=0', gate & (ta <= 0)),
                     ('term_b<=0', gate & (tb <= 0)), ('term_b NaN', gate & ~np.isfinite(tb))):
        if cond.sum():
            P(f"  {nm:22s} n={int(cond.sum()):7d}  SPC lhp share 0 {np.mean(lhp[cond] == 0):.3f}  med {np.median(lhp[cond]):.2f}")
    both = gate & (ta > 0) & (tb > 0)
    cmp('SPC lhp vs a*b+5 where both terms > 0', lhp[both], (ta * tb + 5)[both], 1)
    cmp('SPC lhp vs max(a,0)*max(b,0)+5 (SHARPpy)', lhp[gate], (np.maximum(ta, 0) * np.maximum(np.nan_to_num(tb), 0) + 5)[gate], 1)
    for nm, x in (('SB CAPE in term a', (np.maximum(g('sb_cape'), 0) - 2000) / 1000 + (3200 - np.nan_to_num(g('hgz_depth'))) / 500 + (lr75 - 6.5) / 2),):
        cmp(f'SPC lhp vs {nm}', lhp[both], (x * tb + 5)[both], 1)
except Exception:
    P(traceback.format_exc())

P('\n4. Snow squall variants vs SPC snow_squall')
try:
    idx = np.flatnonzero((g('snow_squall') > 0).ravel() | ((g('tmwk_2m') - 273.15 <= 1) & (np.arange(g('tmpk_2m').size).reshape(g('tmpk_2m').shape) % 7 == 0)).ravel())
    col, f = columns(ds, idx)
    ss = f('snow_squall')

    def es_ice(t):
        return 6.112 * np.exp(22.46 * (t - 273.15) / (t - 0.53))
    rows = {}
    for h in np.arange(0.0, 2001.0, 250.0):
        t, q = col.at_height(h, [col.T, col.q], [col.T2, col.q2])
        p = core._col_p_at(col, h)
        e = p * q / (core._EPS + q)
        u, v = col.wind_at(h)
        rows.setdefault('rhw', []).append(np.clip(100 * e / core._es_hpa(t), 0, 100))
        rows.setdefault('rhi', []).append(np.clip(100 * e / np.where(t < 273.15, es_ice(t), core._es_hpa(t)), 0, 105))
        rows.setdefault('spd', []).append(np.hypot(u, v))
        rows.setdefault('p', []).append(p)
    t2k, q2k = col.at_height(2000.0, [col.T, col.q], [col.T2, col.q2])
    p2k = core._col_p_at(col, 2000.0)
    the = lambda p, t, q: t * (1000 / p) ** (0.2854 * (1 - 0.28 * q)) * np.exp(q * (1 + 0.81 * q) * (3376 / core._lcl_t(t, np.minimum(core._td_from_q(p, q), t)) - 2.54))
    dte = the(p2k, t2k, q2k) - the(col.psfc, col.T2, col.q2)
    gate = f('tmwk_2m') - 273.15 <= 1
    for rhn in ('rhw', 'rhi'):
        for incl in (True, False):
            rh_m = np.mean(rows[rhn][(0 if incl else 1):], axis=0)
            sp_m = np.mean(rows['spd'][(0 if incl else 1):], axis=0)
            val = np.maximum((rh_m - 60) / 15, 0) * np.maximum((4 - dte) / 4, 0) * sp_m / 9
            cmp(f'SNSQ RH {rhn}, surface in the means={incl}', ss, np.where(gate, val, 0), 0.5)
    wt = np.array(rows['p'])
    rh_pw = (np.array(rows['rhi']) * wt).sum(0) / wt.sum(0)
    sp_pw = (np.array(rows['spd']) * wt).sum(0) / wt.sum(0)
    cmp('SNSQ RH ice, pressure-weighted means', ss, np.where(gate, np.maximum((rh_pw - 60) / 15, 0) * np.maximum((4 - dte) / 4, 0) * sp_pw / 9, 0), 0.5)
except Exception:
    P(traceback.format_exc())

P('\n5. Forecast hour (HRRR run H-2, F02) vs analysis: the inputs of the composites')
try:
    run = (H - pd.Timedelta(hours=2)).to_pydatetime()
    fpath, flabel = core.hrrr_forecast_file(run, 2)
    core.build_fc_eff_file(fpath)
    core.precompute_derived(fpath)
    dsF = core._fc_with_eff(fpath, 'Full CONUS')[0]
    fF = lambda n: np.asarray(dsF[n].values, float)
    prA = lambda n: np.asarray(core._prof(ds, n), float)
    prF = lambda n: np.asarray(core._prof(dsF, n), float)
    for n, lev in (('mu_cape', 100), ('ml_cape', 100), ('sb_cape', 100), ('lapse_rate_700_500hPa', 6), ('lapse_rate_0_3km', 6),
                   ('ml_lcl_hght_agl', 500)):
        cmp(f'{n}: forecast vs SPC', g(n), fF(n), lev)
    cmp('mu_cinh: forecast vs SPC', np.abs(np.nan_to_num(g('mu_cinh'))), np.abs(np.nan_to_num(fF('mu_cinh'))), 25)
    cmp('ml_cinh: forecast vs SPC', np.abs(np.nan_to_num(g('ml_cinh'))), np.abs(np.nan_to_num(fF('ml_cinh'))), 25)
    cmp('0-6 km shear: forecast vs SPC', np.hypot(g('shear_0_6km_u'), g('shear_0_6km_v')), np.hypot(fF('shear_0_6km_u'), fF('shear_0_6km_v')), 10)
    cmp('0-3 km shear: forecast vs SPC', np.hypot(g('shear_0_3km_u'), g('shear_0_3km_v')), np.hypot(fF('shear_0_3km_u'), fF('shear_0_3km_v')), 10)
    cmp('pwat: forecast vs SPC', g('pwat'), fF('pwat'), 10)
    for n, lev in (('mu_mixr', 8), ('shr9', 15), ('fzl_agl', 1000), ('tw2', 260), ('lr01', 5), ('rh02', 60), ('spd02', 5), ('dte02', 2)):
        cmp(f'profile {n}: forecast vs analysis', prA(n), prF(n), lev)
    big = np.nan_to_num(g('mu_cape')) >= 500
    P(f"  where SPC MUCAPE>=500 ({int(big.sum())} pts): forecast MUCAPE med {np.median(fF('mu_cape')[big]):.0f} vs SPC {np.median(g('mu_cape')[big]):.0f}; "
      f"MU mixr fc {np.median(prF('mu_mixr')[big]):.1f} vs an {np.median(prA('mu_mixr')[big]):.1f}")
    nst = field(dsF, 'Non-Supercell Tornado Parameter')
    top = np.argsort(nst.ravel())[-8:]
    vort = core._sfc_vorticity(dsF).ravel()
    P('  top forecast NST points: value, lr01, 3CAPE, MLCIN, shr6, vorticity(1e-5), lat, lon')
    c3 = core._cape3(dsF).ravel()
    for i in top[::-1]:
        P(f"    {nst.ravel()[i]:6.1f} {prF('lr01').ravel()[i]:5.1f} {c3[i]:6.0f} {abs(np.nan_to_num(fF('ml_cinh').ravel()[i])):5.0f} "
          f"{np.hypot(fF('shear_0_6km_u'), fF('shear_0_6km_v')).ravel()[i]:5.1f} {vort[i] * 1e5:6.1f} "
          f"{np.asarray(dsF.latitude.values).ravel()[i]:6.2f} {np.asarray(dsF.longitude.values).ravel()[i]:7.2f}")
    vA = core._sfc_vorticity(ds)
    cmp('surface vorticity (1e-5/s): forecast vs analysis', vA * 1e5, vort.reshape(vA.shape) * 1e5, 5)
    # 0-3 km CAPE variants on the forecast columns vs SPC's
    idx = np.flatnonzero((np.nan_to_num(g('ml_cape_0_3km')) > 0).ravel() | (np.arange(g('tmpk_2m').size) % 11 == 0))
    col, f = columns(dsF, idx)
    ref = np.nan_to_num(g('ml_cape_0_3km')).ravel()[idx]
    ps, t2, q2 = col.psfc, col.T2, col.q2
    th = lambda t, p: t * (1000 / p) ** core._KAPPA
    for nm, depth in (('100 hPa', 100.0), ('90 hPa', 90.0)):
        n_lev = np.ones(col.n); ths = th(t2, ps); qs_ = q2.copy()
        # pressure-weighted means at 5-hPa steps, like SHARPpy's mean_theta / mean_mixratio
        ths, qs_, ws = 0.0, 0.0, 0.0
        for dp in np.arange(0.0, depth + 0.1, 5.0):
            pm = ps - dp
            tm, qm = col.env_at_p(pm, [col.T, col.q], [col.T2, col.q2])
            ths, qs_, ws = ths + th(tm, pm) * pm, qs_ + qm * pm, ws + pm
        thm, qm = ths / ws, qs_ / ws
        tstart = thm * (ps / 1000) ** core._KAPPA
        for virt in (True, False):
            # lift from the surface to 3 km AGL, counting positive buoyancy above the LCL only
            tl = core._lcl_t(tstart, np.minimum(core._td_from_q(ps, qm), tstart))
            plcl = ps * (tl / tstart) ** (1 / core._KAPPA)
            p3 = core._col_p_at(col, 3000.0)
            k = 40
            lps = np.log(ps); dl = (np.log(p3) - lps) / k
            tp = tstart.copy(); cape = np.zeros(col.n)
            for s in range(k):
                pa, pb = np.exp(lps + s * dl), np.exp(lps + (s + 1) * dl)
                if True:
                    dry = thm * (pb / 1000) ** core._KAPPA
                    cross = (pa > plcl) & (pb <= plcl)
                    p0 = np.where(cross, plcl, pa); t0 = np.where(cross, tl, tp)
                    dln = np.log(pb) - np.log(p0)
                    tmid = t0 + 0.5 * core._moist_gamma(t0, p0) * dln
                    moist = t0 + core._moist_gamma(tmid, p0 * np.exp(0.5 * dln)) * dln
                    tpb = np.where(pb > plcl, dry, moist)
                pm = np.exp(0.5 * (np.log(pa) + np.log(pb)))
                tpm = 0.5 * (tp + tpb)
                sat = pm <= plcl
                qp = np.where(sat, core._EPS * core._es_hpa(tpm) / np.maximum(pm - core._es_hpa(tpm), 1), qm)
                te, qe = col.env_at_p(pm, [col.T, col.q], [col.T2, col.q2])
                if virt:
                    b = tpm * (1 + 0.608 * qp) - te * (1 + 0.608 * qe)
                else:
                    b = tpm - te
                cape += np.where(sat, np.maximum(core._RD * b * (-dl), 0), 0)
                tp = tpb
            cmp(f'0-3 km CAPE (ML {nm}, pressure-weighted, virtual={virt}) vs SPC', ref, cape, 25)
    cmp('0-3 km CAPE (current code) vs SPC', ref, core._cape3(dsF).ravel()[idx], 25)
except Exception:
    P(traceback.format_exc())

P('\n6. Same points, different views (max |difference| between a view and the CONUS grid)')
try:
    keys = [k for k in core.WFO_DOMAINS if k != 'Full CONUS']
    P(f"  {len(keys)} areas known here: {keys[:12]}")
    pick = [k for k in ('BTV', 'CAR', 'PSR', 'TWC', 'MRX', 'FGZ', 'HNX', 'SLC') if k in keys] or keys[:6]
    for param in ('Precipitable Water (in)', '100mb Mean Mixing Ratio', 'Conditional SigTor Prob. (Eqn. 1)',
                  'SARS Sig. Hail Percentage', 'SARS Hail Size (in)', 'MCS Maintenance', 'Precipitation Type',
                  'Supercell Composite (Left-Moving)', 'Microburst Composite'):
        full = field(ds, param)
        out = []
        for w in pick:
            dv = core.get_domain_dataset_and_grid(path, w)[0]
            crop = dv.attrs.get('_crop')
            if crop is None:
                out.append(f'{w} (whole grid)')
                continue
            r0, r1, c0, c1 = crop
            out.append(f"{w} {np.nanmax(np.abs(field(dv, param) - full[r0:r1, c0:c1])):.3g}")
        P(f"  {param:40s} " + ', '.join(out))
except Exception:
    P(traceback.format_exc())
P('done')
