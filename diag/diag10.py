"""Where does the surface-based CAPE gap come from: the surface air or the calculation? Lift SB parcels on the HRRR
1-h forecast (SPC's own first guess aloft) starting from HRRR's 2-m air and from SPC's analyzed 2-m air, with both moist
adiabats, and compare with SPC (one-off, not part of the site)."""
import os, sys, time, warnings, traceback
import numpy as np
warnings.filterwarnings('ignore')
sys.path.insert(0, os.getcwd())
import render_hourly as rh
core = rh._core()
import pandas as pd

os.makedirs('out', exist_ok=True)
LOG = open('out/log10.txt', 'w')


def P(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + '\n')
    LOG.flush()


def stats(ref, new, lev):
    ref, new = np.asarray(ref, float).ravel(), np.asarray(new, float).ravel()
    m = np.isfinite(ref) & np.isfinite(new)
    a, b = ref[m], new[m]
    big = np.abs(a) >= lev
    sel = big | (np.abs(b) >= lev)
    r = np.corrcoef(a[sel], b[sel])[0, 1] if sel.sum() > 50 else np.nan
    return f"r={r:.3f} ratio={np.nanmedian(b[big] / a[big]):.3f} median diff={np.nanmedian(b[big] - a[big]):+.1f} (n={int(big.sum())})"


runs = rh.nomads_runs()
for kind in ('firstguess', 'final'):
    try:
        date_str, fname, cyc, atype = next(r for r in runs if kind in r[1])
        H = pd.to_datetime(date_str + cyc, format='%Y%m%d%H')
        path = core.fetch_run_file(date_str, fname)
        ds = core.get_cached_dataset_and_grid(path)[0]
        g = lambda n: np.asarray(ds[n].values, float).ravel()
        fpath, label = core.hrrr_forecast_file((H - pd.Timedelta(hours=1)).to_pydatetime(), 1)
        dsF = core.get_cached_dataset_and_grid(fpath)[0]
        f = lambda n: np.asarray(dsF[n].values, float).ravel()
        P(f"\n=== SPC {kind} {fname} vs {label}")
        sb = np.nan_to_num(g('sb_cape'))
        idx = np.flatnonzero(sb >= 100)
        if idx.size > 60000:
            idx = idx[::idx.size // 60000 + 1]
        big = sb[idx] >= 1000
        P(f"  points with SPC SBCAPE >= 100: {idx.size} sampled, {int(big.sum())} of them >= 1000")
        for nm, a, b in (('2-m temperature (K)', g('tmpk_2m'), f('tmpk_2m')), ('2-m dewpoint (K)', g('dwpk_2m'), f('dwpk_2m')),
                         ('surface pressure (hPa)', g('pres_sfc') / 100, f('pres_sfc') / 100)):
            d = (b - a)[idx]
            P(f"  HRRR minus SPC {nm:22s}: median {np.median(d):+.2f}, at SBCAPE>=1000 {np.median(d[big]) if big.any() else np.nan:+.2f}")
        zd = 'isobaric'
        p = dsF[zd].values.astype(float)
        p = p / 100 if p.max() > 2000 else p
        g3 = lambda n: dsF[n].transpose(zd, 'y', 'x').values.astype(float).reshape(len(p), -1)[:, idx]
        ps = f('pres_sfc')[idx] / 100

        def q_of(td, pr):
            return core._EPS * core._es_hpa(td) / np.maximum(pr - core._es_hpa(td), 1.0)
        out = {}
        for src_name, t2, td2, psf in (('HRRR 2-m air', f('tmpk_2m')[idx], np.minimum(f('dwpk_2m'), f('tmpk_2m'))[idx], ps),
                                       ('SPC 2-m air', g('tmpk_2m')[idx], np.minimum(g('dwpk_2m'), g('tmpk_2m'))[idx], ps)):
            q2 = q_of(td2, psf)
            col = core._Column(p, g3('tmpk'), g3('mixr'), g3('hght'), g3('uwin'), g3('vwin'), psf, t2, q2,
                               f('hght_sfc')[idx], f('uwin_10m')[idx], f('vwin_10m')[idx])
            for mode in ('pseudo', 'wobus'):
                core.MOIST_ADIABAT = mode
                for steps in (50, 150):
                    cape, cin, el = col.parcel(psf, t2, q2, np.ones(idx.size, bool), p_top=100.0, n_steps=steps)
                    P(f"  SB CAPE from {src_name}, {mode}, {steps} steps: {stats(sb[idx], cape, 100)}; at >=1000: {stats(sb[idx][big], cape[big], 1000)}")
                    out[(src_name, mode, steps)] = cape
        core.MOIST_ADIABAT = 'wobus'
        # lifted index check: our 500-mb parcel vs SPC's sb_li, from SPC's 2-m air
        t2, td2 = g('tmpk_2m')[idx], np.minimum(g('dwpk_2m'), g('tmpk_2m'))[idx]
        tl = core._lcl_t(t2, td2)
        plcl = np.minimum(ps * (tl / t2) ** (1 / core._KAPPA), ps)
        t500e = dsF.sel({zd: 50000 if dsF[zd].values.max() > 2000 else 500}, method='nearest')['tmpk'].values.ravel()[idx]
        q500e = dsF.sel({zd: 50000 if dsF[zd].values.max() > 2000 else 500}, method='nearest')['mixr'].values.ravel()[idx]
        for mode in ('pseudo', 'wobus'):
            core.MOIST_ADIABAT = mode
            tp = core._moist_to(tl, plcl, np.full(idx.size, 500.0))
            qs = core._EPS * core._es_hpa(tp) / np.maximum(500 - core._es_hpa(tp), 1)
            li = t500e * (1 + 0.608 * q500e) - tp * (1 + 0.608 * qs)
            m = g('sb_li')[idx]
            P(f"  SB LI (SPC 2-m air, HRRR 500 mb), {mode}: median ours - SPC {np.nanmedian(li - m):+.2f} K; where SPC LI <= -2: {np.nanmedian((li - m)[m <= -2]):+.2f} K")
        core.MOIST_ADIABAT = 'wobus'
        if 'sb_lcl_hght_agl' in ds.data_vars:
            lclz = (core._CPD / 9.80665) * (t2 - tl)
            P(f"  SB LCL height ours - SPC: median {np.nanmedian(lclz - g('sb_lcl_hght_agl')[idx]):+.0f} m")
    except Exception:
        P(traceback.format_exc())
P('done')
