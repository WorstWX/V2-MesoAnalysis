"""CWA-Based MesoViewer core: data access, calculations and map drawing.
Shared by the Streamlit app (app.py) and the hourly static renderer (render_hourly.py).
No page layout or widgets live here."""
import io
import os
import re
import glob
import time
import traceback
import gc
import threading
import base64
import requests
from datetime import datetime, timedelta, timezone

import streamlit as st
import streamlit.components.v1 as components
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.cm
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
import matplotlib.colors as mcolors
from matplotlib import patheffects
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.io.shapereader import Reader
import cartopy.io.shapereader as shpreader
from shapely.geometry import box as shapely_box
import xarray as xr
import metpy.calc as mpcalc
from metpy.units import units
import scipy.ndimage as ndimage
from scipy.spatial import cKDTree



# --- COLOR GRADIENTS ---
_lr_grad = [mcolors.to_hex(c) for c in mcolors.LinearSegmentedColormap.from_list(
    'lr_grad', ['orange', 'darkred'])(np.linspace(0, 1, 10))]
_lcl_green_grad = [mcolors.to_hex(c) for c in mcolors.LinearSegmentedColormap.from_list(
    'lcl_green', ['darkgreen', 'lightgreen'])(np.linspace(0, 1, 4))]
_ship_grad = [mcolors.to_hex(c) for c in mcolors.LinearSegmentedColormap.from_list(
    'ship_grad', ['red', '#b19cd9'])(np.linspace(0, 1, 9))]
_lhp_grad = [mcolors.to_hex(c) for c in mcolors.LinearSegmentedColormap.from_list(
    'lhp_grad', ['#ffdd00', '#ff0000'])(np.linspace(0, 1, 8))]
_sars_base_grad = [mcolors.to_hex(c) for c in mcolors.LinearSegmentedColormap.from_list(
    'sars_base', ['#7b68ee', '#ff00ff'])(np.linspace(0, 1, 6))]
_ehi_grad = [mcolors.to_hex(c) for c in mcolors.LinearSegmentedColormap.from_list(
    'ehi_grad', ['#00cc00', '#995511', '#e60000'])(np.linspace(0, 1, 10))]

PROJECTION = ccrs.LambertConformal(
    central_longitude=-95.0,
    central_latitude=25.0,
    standard_parallels=(25.0, 25.0)
)


# Sharper maps on high-DPI (Retina / 4K) screens; the browser scales them down to fit.
# Lower to 115 if pages load slowly on poor connections.
RENDER_DPI = 150
LOG_TIMINGS = True   # per-map timing lines in the app log (Manage app > logs)

# Map line styling (SPC look). Tweak here to change every map at once.
STATE_LINE_COLOR = '#a4a2a4'   # SPC's state-line gray
STATE_LINE_WIDTH = 0.9
CWA_LINE_COLOR = '#fc0204'     # SPC's red CWA outlines
CWA_LINE_WIDTH = 0.45
ISOBAR_WIDTH = 1.4             # MSLP isobars on every map (was 1.8-2.0)
HEIGHT_LINE_WIDTH = 0.9        # upper-air height lines (was 1.5, then 1.2)
BARB_LENGTH = 5.0              # wind barb size on CWA views
BARB_LENGTH_CONUS = 4.0        # smaller barbs on Full CONUS
CONTOUR_LABEL_SIZE = 5.5       # numbers on contour lines, every map (was 7.5-9)
ISOBAR_LABEL_SIZE = 6.0        # isobar and height-line numbers, a step larger (was 9)

# Layering, top to bottom: isobars/heights > everything plotted > red CWA outlines > gray state lines.
# (Swap the two base-map numbers to put state lines over the CWA outlines instead.)
ISOBAR_ZORDER = 5.0
CWA_ZORDER = 1.3
STATE_ZORDER = 1.2
COUNTY_ZORDER = 1.1
COUNTY_LINE_COLOR = '#cccacc'  # a shade lighter than the state gray
COUNTY_LINE_WIDTH = 0.25       # thinner than the CWA outlines
OCEAN_COLOR = 'white'          # SPC leaves water white


# --- NOMADS: ONE SHARED RUN LIST + ONE-TIME FILE DOWNLOADS ---
# SPEEDUP: previously every slider position scraped NOMADS separately (its own 5-minute cache per
# offset) and then downloaded its file while you waited. Now one cached directory listing serves
# every offset, each file is downloaded exactly once, and older hours are prefetched in the
# background so the slider is ready before you touch it.
NOMADS_BASE = "https://nomads.ncep.noaa.gov/pub/data/nccf/com/spc_post/prod"
MAX_PAST_HOURS = 3   # [STREAMLIT-LIMIT] was 6; fewer files on disk and in memory

# --- [STREAMLIT-LIMIT] Community Cloud workarounds for the HRRR forecast builder (see HOSTING_NOTES.md) ---
# Sustained CPU use gets the app throttled, so background work is kept slow and polite.
FC_PREBUILD_EFF_CONUS = False   # True on a real host: pre-compute CONUS effective-layer fields each run
FC_DECODE_THREADS = 3           # 6-8 on a real host
FC_PREBUILD_PAUSE_S = 45        # pause between background builds; 0 on a real host
BACKGROUND_NICE = 19            # background threads at lowest CPU priority, so user maps go first


def _lower_thread_priority():
    """Linux: lower this thread's CPU priority (threads it starts inherit it)."""
    try:
        os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), BACKGROUND_NICE)
    except Exception:
        pass


def _nomads_session():
    s = requests.Session()
    s.headers.update({
        'User-Agent': 'Python/MesoViewer-Web',
        'Cache-Control': 'no-cache, no-store, must-revalidate',
        'Pragma': 'no-cache'
    })
    return s


@st.cache_resource(show_spinner=False)
def _shared_state():
    """Process-wide state that survives Streamlit reruns (module globals do not)."""
    return {'lock': threading.Lock(), 'file_locks': {}, 'prefetched': set(),
            'compute_lock': threading.Lock(),
            'render_slots': threading.BoundedSemaphore(MAX_CONCURRENT_RENDERS),
            'user_renders': 0,
            'fc_build_lock': threading.Lock(),   # one HRRR forecast build at a time, app-wide
            'grib_lock': threading.Lock()}       # one GRIB decode at a time (downloads stay parallel)


@st.cache_data(ttl=300, show_spinner=False)
def list_available_runs():
    """Newest-first list of (date_str, filename, cycle_hour, ana_type) for the last 2 UTC days.
    Prefers 'final' over earlier analyses for the same hour."""
    now = datetime.now(timezone.utc)
    checked_epoch_ms = int(now.timestamp() * 1000)
    checked_utc_str = now.strftime("%H:%M:%S UTC")
    session = _nomads_session()
    runs = []
    for day_offset in range(2):
        date_str = (now - timedelta(days=day_offset)).strftime("%Y%m%d")
        try:
            resp = session.get(f"{NOMADS_BASE}/spc_post.{date_str}/sfcoa-hrrr/?cb={time.time_ns()}", timeout=10)
            if resp.status_code != 200:
                continue
            # 'firstguess' per the SPC_POST v3 notice; 'prel' kept in case it is still used
            matches = re.findall(
                r'href="(spc_post\.t(\d{2})z\.sfcoa_hrrr\.(final|prel|firstguess)\.nc)"', resp.text)
            by_hour = {}
            for fname, cyc, atype in matches:
                prio = 1 if atype == 'final' else 0
                if cyc not in by_hour or prio > by_hour[cyc][0]:
                    by_hour[cyc] = (prio, fname, atype)
            for cyc, (prio, fname, atype) in by_hour.items():
                runs.append(((int(date_str), int(cyc)), date_str, fname, cyc, atype))
        except Exception:
            continue
    if not runs:
        raise RuntimeError("No SFCOA-HRRR NetCDF files found on NOMADS.")
    runs.sort(key=lambda r: r[0], reverse=True)
    return [r[1:] for r in runs], checked_epoch_ms, checked_utc_str


def fetch_run_file(date_str, fname):
    """Download one run exactly once. Writes to a .part file and renames when complete, so a
    half-downloaded file is never opened (important now that downloads also happen in the background)."""
    local_path = f"{date_str}_{fname}"
    state = _shared_state()
    with state['lock']:
        flock = state['file_locks'].setdefault(local_path, threading.Lock())
    with flock:
        if os.path.exists(local_path) and os.path.getsize(local_path) > 0:
            return local_path
        tmp_path = local_path + ".part"
        with _nomads_session().get(f"{NOMADS_BASE}/spc_post.{date_str}/sfcoa-hrrr/{fname}", stream=True, timeout=60) as dl:
            dl.raise_for_status()
            with open(tmp_path, 'wb') as f:
                for chunk in dl.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
        os.replace(tmp_path, local_path)

        # Keep the newest 7 runs on disk: latest + 3 past hours, plus 2 more so the 2-hr pressure
        # change can be drawn for the oldest slider hour
        cached = sorted(glob.glob("*_spc_post.t*z.sfcoa_hrrr.*.nc"), key=os.path.getmtime, reverse=True)
        for old_f in cached[7:]:   # [STREAMLIT-LIMIT] disk: keep 7 SFCOA files
            try:
                os.remove(old_f)
            except OSError:
                pass
    return local_path


def download_sfcoa(hour_offset=0):
    """Same return values as before: (local_path, note, checked_epoch_ms, checked_utc_str).
    hour_offset 0 = latest, -1..-6 = previous hourly analyses."""
    runs, checked_epoch_ms, checked_utc_str = list_available_runs()
    note = None
    idx = min(abs(min(hour_offset, 0)), len(runs) - 1)
    if abs(hour_offset) > idx:
        note = f"Requested {hour_offset:+d}h; showing the oldest cycle available on NOMADS."
    date_str, fname, _, _ = runs[idx]
    return fetch_run_file(date_str, fname), note, checked_epoch_ms, checked_utc_str


def file_hours_before(file_path, hours):
    """Local path of the analysis `hours` before file_path's hour (downloads it if needed), else None."""
    try:
        runs, _, _ = list_available_runs()
    except Exception:
        return None
    base = os.path.basename(file_path)
    when = {}
    for date_str, fname, cyc, _ in runs:
        when[f"{date_str}_{fname}"] = (datetime.strptime(date_str + cyc, "%Y%m%d%H"), date_str, fname)
    if base not in when:
        return None
    target = when[base][0] - timedelta(hours=hours)
    for t, date_str, fname in when.values():
        if t == target:
            try:
                return fetch_run_file(date_str, fname)
            except Exception:
                return None
    return None


# =====================================================================================
# HRRR FORECAST HOURS (+1..+3h) - PILOT
# SFCOA has no forecast files, so forward hours use the raw HRRR forecast. Only the fields the pilot
# maps need are downloaded (byte ranges from the GRIB .idx file), converted once into a small NetCDF
# with the same variable names as the SFCOA files, and then drawn by the normal map code.
# =====================================================================================
MAX_FWD_HOURS = 3
HRRR_URLS = [   # AWS first (no rate limits), NOMADS as backup
    "https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{d}/conus/hrrr.t{h:02d}z.wrf{kind}f{f:02d}.grib2",
    "https://nomads.ncep.noaa.gov/pub/data/nccf/com/hrrr/prod/hrrr.{d}/conus/hrrr.t{h:02d}z.wrf{kind}f{f:02d}.grib2",
]
# All maps work on forecast hours; these get a note in the title
FORECAST_NOTES = {}
FORECAST_PARAMS = None   # None = every map
# SFCOA variable name -> HRRR "VAR:level" in the sfc file
HRRR_SFC_FIELDS = {
    'tmpk_2m': 'TMP:2 m above ground', 'dwpk_2m': 'DPT:2 m above ground',
    'uwin_10m': 'UGRD:10 m above ground', 'vwin_10m': 'VGRD:10 m above ground',
    'pres_msl': 'MSLMA:mean sea level', 'pres_sfc': 'PRES:surface', 'hght_sfc': 'HGT:surface',
    'sb_cape': 'CAPE:surface', 'sb_cinh': 'CIN:surface',
    'ml_cape': 'CAPE:90-0 mb above ground', 'ml_cinh': 'CIN:90-0 mb above ground',
    'mu_cape': 'CAPE:255-0 mb above ground', 'mu_cinh': 'CIN:255-0 mb above ground',
    'srh_0_1km': 'HLCY:1000-0 m above ground', 'srh_0_3km': 'HLCY:3000-0 m above ground',
    'shear_0_1km_u': 'VUCSH:0-1000 m above ground', 'shear_0_1km_v': 'VVCSH:0-1000 m above ground',
    'shear_0_6km_u': 'VUCSH:0-6000 m above ground', 'shear_0_6km_v': 'VVCSH:0-6000 m above ground',
    'supercell_right_mover_u': 'USTM:0-6000 m above ground', 'supercell_right_mover_v': 'VSTM:0-6000 m above ground',
    'pwat': 'PWAT:entire atmosphere (considered as a single layer)',
}
HRRR_PRS_LEVELS = list(range(1000, 499, -25)) + [450, 400, 350, 300, 250, 200, 150, 100]
HRRR_PRS_FIELDS = {'hght': 'HGT', 'tmpk': 'TMP', 'uwin': 'UGRD', 'vwin': 'VGRD', 'mixr': 'SPFH'}
# 3D fields are stored as 16-bit integers (scale, offset): ~4x smaller on disk, plenty of precision
_PACK = {'tmpk': (0.01, 250.0), 'hght': (0.5, 8000.0), 'uwin': (0.01, 0.0), 'vwin': (0.01, 0.0),
         'mixr': (1e-6, 0.0325)}
_UNITS = {'tmpk': 'K', 'hght': 'm', 'uwin': 'm/s', 'vwin': 'm/s', 'mixr': 'kg/kg'}
# (u, v) pairs to turn from HRRR grid-relative into earth-relative
HRRR_UV_PAIRS = [('uwin_10m', 'vwin_10m'), ('shear_0_1km_u', 'shear_0_1km_v'), ('shear_0_6km_u', 'shear_0_6km_v'),
                 ('supercell_right_mover_u', 'supercell_right_mover_v')]
FC_CHEAP_NAMES = ['shear_0_3km_u', 'shear_0_3km_v', 'shear_0_8km_u', 'shear_0_8km_v', 'lapse_rate_0_3km',
                  'lapse_rate_700_500hPa', 'supercell_left_mover_u', 'supercell_left_mover_v', 'srh_0_500m',
                  'ml_lcl_hght_agl', 'sb_lcl_hght_agl']
FC_EFF_NAMES = ['eil_bottom_hght_agl', 'eil_top_hght_agl', 'srh_eff', 'srh_eff_left',
                'effective_shear_u', 'effective_shear_v', 'mu_el_hght_agl',
                # Bunkers motion computed the way SPC's file has it, replacing HRRR's own, and the SRH that uses it
                'supercell_right_mover_u', 'supercell_right_mover_v', 'supercell_left_mover_u', 'supercell_left_mover_v',
                'srh_0_500m', 'srh_0_1km', 'srh_0_3km',
                # CAPE and CIN computed like SPC's (virtual temperature; 100 mb mixed layer; most unstable parcel in the
                # lowest 300 mb) instead of HRRR's own, which ran ~0.6x SPC's for SB/MU CAPE at the same valid time
                'sb_cape', 'sb_cinh', 'ml_cape', 'ml_cinh', 'mu_cape', 'mu_cinh']
# Effective SRH: SPC's own values match SRH over the inflow layer where the layer is deep (r 0.97), but where it is
# shallow (most layers are under 200 m) they run like SRH over the lowest ~500-700 m. So on forecast hours ESRH is taken
# over at least this depth from the layer's base, which brings it in line with SPC's analysis values (calibrated Dec 19
# on HRRR forecast soundings against SPC's analysis at the same time; with 0 m it ran ~0.2-0.4x SPC's).
ESRH_MIN_DEPTH_M = 500.0
# SHIP's freezing-level term: SHARPpy (SPC's sounding code) uses the freezing level's height above sea level
SHIP_FZL_MSL = True


# ---- HRRR forecast: derived sounding fields (pure numpy; columns along axis 1) ----
_RD, _CPD, _LV, _EPS, _G0 = 287.058, 1005.7, 2.501e6, 0.62198, 9.80665
_KAPPA = _RD / _CPD


def _es_hpa(t_k):
    return 6.112 * np.exp(17.67 * (t_k - 273.15) / (t_k - 29.65))


def _td_from_q(p_hpa, q):
    e = np.maximum(p_hpa * q / (_EPS + q), 1e-5)
    ln_e = np.log(e / 6.112)
    return 243.5 * ln_e / (17.67 - ln_e) + 273.15


# Moist adiabat for every lifted or sinking saturated parcel: 'wobus' is SHARPpy's (SPC's sounding code), whose parcels
# run about 0.5 C warmer aloft than the textbook pseudo-adiabat ('pseudo', used before Dec 20)
MOIST_ADIABAT = 'wobus'


def _wobf(tc):
    """Wobus function (C), as in SHARPpy's thermo.wobf."""
    t = np.asarray(tc, dtype=np.float64) - 20.0
    npol = 1.0 + t * (-8.841660499999999e-3 + t * (1.4714143e-4 + t * (-9.671989000000001e-7 + t * (
        -3.2607217e-8 + t * (-3.8598073e-10)))))
    ppol = t * (4.9618922e-07 + t * (-6.1059365e-09 + t * (3.9401551e-11 + t * (-1.2588129e-13 + t * 1.6688280e-16))))
    ppol = 1.0 + t * (3.6182989e-03 + t * (-1.3603273e-05 + ppol))
    with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
        return np.where(t <= 0, 15.13 / npol ** 4, 29.93 / ppol ** 4 + 0.96 * t - 14.8)


def _satlift(p, thetam, conv=0.1):
    """Temperature (C) at p (hPa) of the saturated parcel whose Wobus potential temperature is thetam (C): SHARPpy's
    thermo.satlift, with its secant iteration and 0.1 C convergence, for arrays."""
    rocp, zc = 0.28571426, 273.15
    p, thetam = np.broadcast_arrays(np.asarray(p, dtype=np.float64), np.asarray(thetam, dtype=np.float64))
    pwrp = (p / 1000.0) ** rocp
    with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
        t1 = (thetam + zc) * pwrp - zc
        e1 = _wobf(t1) - _wobf(thetam)
        t2 = t1 - e1
        e2 = (t2 + zc) / pwrp - zc
        e2 = e2 + _wobf(t2) - _wobf(e2) - thetam
        eor = e2
        out = t2 - eor
        done = np.abs(eor) <= conv
        for _ in range(20):
            if done.all():
                break
            rate = np.where(e2 != e1, (t2 - t1) / np.where(e2 != e1, e2 - e1, 1.0), 0.0)
            t1, e1 = t2, e2
            t2 = t1 - e1 * rate
            e2 = (t2 + zc) / pwrp - zc
            e2 = e2 + _wobf(t2) - _wobf(e2) - thetam
            eor = e2 * rate
            out = np.where(done, out, t2 - eor)
            done |= np.abs(eor) <= conv
    return np.where(np.abs(p - 1000.0) <= 0.001, thetam, out)


def _moist_to(t_k, p0, p1):
    """Temperature (K) of a saturated parcel moved along the moist adiabat from (p0 hPa, t_k) to p1 hPa."""
    if MOIST_ADIABAT == 'wobus':
        rocp, zc = 0.28571426, 273.15
        tc = np.asarray(t_k, dtype=np.float64) - zc
        thta = (tc + zc) * (1000.0 / p0) ** rocp - zc
        return _satlift(p1, thta - _wobf(thta) + _wobf(tc)) + zc
    dl = np.log(p1) - np.log(p0)                     # textbook pseudo-adiabat, one midpoint step

    def gam(tt, pp):
        qs = _EPS * _es_hpa(tt) / np.maximum(pp - _es_hpa(tt), 1.0)
        return (_RD * tt + _LV * qs) / (_CPD + (_LV ** 2 * qs * _EPS) / (_RD * tt ** 2))
    t_mid = t_k + 0.5 * gam(t_k, p0) * dl
    return t_k + gam(t_mid, p0 * np.exp(0.5 * dl)) * dl


def _lcl_t(t_k, td_k):
    """Bolton (1980) LCL temperature."""
    return 1.0 / (1.0 / np.maximum(td_k - 56.0, 1.0) + np.log(np.maximum(t_k / td_k, 1.0)) / 800.0) + 56.0


class _Column:
    """Sounding columns (bottom-up pressure levels plus the surface) with interpolation helpers."""

    def __init__(self, p_1d, T, q, Z, U, V, psfc, T2, q2, zsfc, u10, v10):
        order = np.argsort(-p_1d)
        self.p = p_1d[order]
        self.T, self.q, self.Z, self.U, self.V = T[order], q[order], Z[order], U[order], V[order]
        self.psfc, self.T2, self.q2, self.zsfc, self.u10, self.v10 = psfc, T2, q2, zsfc, u10, v10
        self.above = (self.p[:, None] < psfc[None, :] - 0.5) & (self.Z > zsfc[None, :] + 1.0)
        self.zagl = self.Z - zsfc[None, :]
        self.Tv = self.T * (1.0 + 0.608 * self.q)
        self.Tv2 = T2 * (1.0 + 0.608 * q2)
        self.n = psfc.shape[0]

    def at_height(self, h, fields_lev, fields_sfc):
        """Linear-in-height values at h m AGL (h: scalar or per-column). Below the lowest point -> surface."""
        h = np.broadcast_to(np.asarray(h, dtype=np.float64), (self.n,))
        out = [np.full(self.n, np.nan) for _ in fields_lev]
        z_prev = np.zeros(self.n)
        prev = [np.asarray(s, dtype=np.float64).copy() for s in fields_sfc]
        done = h <= 0.0
        for k, o in enumerate(out):
            o[done] = prev[k][done]
        for lev in range(self.p.shape[0]):
            ok = self.above[lev]
            z_k = self.zagl[lev]
            hit = ok & ~done & (h <= z_k)
            if hit.any():
                w = np.clip((h - z_prev) / np.maximum(z_k - z_prev, 1e-3), 0.0, 1.0)
                for k, f in enumerate(fields_lev):
                    out[k] = np.where(hit, prev[k] + w * (f[lev] - prev[k]), out[k])
                done |= hit
            z_prev = np.where(ok, z_k, z_prev)
            for k, f in enumerate(fields_lev):
                prev[k] = np.where(ok, f[lev], prev[k])
        for k in range(len(out)):   # above the top: top value
            out[k] = np.where(done, out[k], prev[k])
        return out

    def wind_at(self, h):
        return self.at_height(h, [self.U, self.V], [self.u10, self.v10])

    def srh(self, zb, zt, cx, cy):
        """Storm-relative helicity between zb and zt m AGL (per-column arrays allowed)."""
        zb = np.broadcast_to(np.asarray(zb, dtype=np.float64), (self.n,))
        zt = np.broadcast_to(np.asarray(zt, dtype=np.float64), (self.n,))
        ub, vb = self.wind_at(zb)
        ut, vt = self.wind_at(zt)
        total = np.zeros(self.n)
        pu, pv = ub, vb
        for lev in range(self.p.shape[0]):
            inside = self.above[lev] & (self.zagl[lev] > zb) & (self.zagl[lev] < zt)
            if not inside.any():
                continue
            u, v = self.U[lev], self.V[lev]
            term = (u - cx) * (pv - cy) - (pu - cx) * (v - cy)
            total += np.where(inside, term, 0.0)
            pu, pv = np.where(inside, u, pu), np.where(inside, v, pv)
        total += (ut - cx) * (pv - cy) - (pu - cx) * (vt - cy)
        return total

    def env_at_p(self, p_m, levs, sfc):
        """Values interpolated in ln(p) at pressures p_m (per column)."""
        p = self.p
        i_hi = np.clip(np.searchsorted(-p, -p_m), 0, p.shape[0] - 1)
        i_lo = np.maximum(i_hi - 1, 0)
        cols = np.arange(self.n)
        use_sfc = (i_hi == 0) | (p[i_lo] >= self.psfc)
        p_lo = np.where(use_sfc, self.psfc, p[i_lo])
        p_hi = p[i_hi]
        w = np.clip((np.log(p_m) - np.log(p_lo)) / np.minimum(np.log(p_hi) - np.log(p_lo), -1e-6), 0.0, 1.0)
        out = []
        for f, s in zip(levs, sfc):
            lo = np.where(use_sfc, s, f[i_lo, cols])
            out.append(lo + w * (f[i_hi, cols] - lo))
        return out

    def parcel(self, p0, T0, q0, active, p_top=150.0, n_steps=40, return_lfc=False):
        """CAPE, CIN (<=0) and EL height AGL (and LFC height AGL if return_lfc) for parcels from
        (p0, T0, q0); only 'active' columns."""
        idx = np.nonzero(active)[0]
        cape = np.zeros(self.n); cin = np.zeros(self.n); el = np.full(self.n, np.nan)
        lfc = np.full(self.n, np.nan)
        if idx.size == 0:
            return (cape, cin, el, lfc) if return_lfc else (cape, cin, el)
        sub = _Column.__new__(_Column)
        sub.p = self.p
        for a in ('T', 'q', 'Z', 'U', 'V', 'Tv', 'above', 'zagl'):
            setattr(sub, a, getattr(self, a)[:, idx])
        for a in ('psfc', 'T2', 'q2', 'zsfc', 'u10', 'v10', 'Tv2'):
            setattr(sub, a, getattr(self, a)[idx])
        sub.n = idx.size
        p0, T0, q0 = p0[idx], T0[idx], q0[idx]
        theta0 = T0 * (1000.0 / p0) ** _KAPPA
        t_lcl = _lcl_t(T0, np.minimum(_td_from_q(p0, q0), T0))
        p_lcl = p0 * (t_lcl / T0) ** (1.0 / _KAPPA)
        lnp0, lnpt = np.log(p0), np.log(np.minimum(p_top, p0 - 1.0))
        dl = (lnpt - lnp0) / n_steps

        tp_a = T0.copy()
        found = np.zeros(sub.n, bool)
        c_cape = np.zeros(sub.n); c_cin = np.zeros(sub.n); c_el = np.full(sub.n, np.nan)
        c_lfc = np.full(sub.n, np.nan)
        zero = np.zeros(sub.n)
        for s in range(n_steps):
            lpa, lpb = lnp0 + s * dl, lnp0 + (s + 1) * dl
            pa, pb = np.exp(lpa), np.exp(lpb)
            dry_b = theta0 * (pb / 1000.0) ** _KAPPA
            cross = (pa > p_lcl) & (pb <= p_lcl)
            p_start = np.where(cross, p_lcl, pa)
            t_start = np.where(cross, t_lcl, tp_a)
            moist_b = _moist_to(t_start, p_start, pb)
            tp_b = np.where(pb > p_lcl, dry_b, moist_b)
            p_m = np.exp(0.5 * (lpa + lpb))
            tp_m = 0.5 * (tp_a + tp_b)
            sat = p_m <= p_lcl
            qp = np.where(sat, _EPS * _es_hpa(tp_m) / np.maximum(p_m - _es_hpa(tp_m), 1.0), q0)
            tvp = tp_m * (1.0 + 0.608 * qp)
            tve, z_m = sub.env_at_p(p_m, [sub.Tv, sub.zagl], [sub.Tv2, zero])
            de = _RD * (tvp - tve) * (-dl)            # J/kg for this step
            new_lfc = (~found) & (de > 0) & sat
            c_lfc = np.where(new_lfc, z_m, c_lfc)
            found |= new_lfc
            c_cin += np.where(~found, np.minimum(de, 0.0), 0.0)
            c_cape += np.where(found, np.maximum(de, 0.0), 0.0)
            c_el = np.where(found & (de > 0), z_m, c_el)
            tp_a = tp_b
        c_cin = np.where(found, c_cin, -9999.0)
        cape[idx], cin[idx], el[idx], lfc[idx] = c_cape, c_cin, c_el, c_lfc
        return (cape, cin, el, lfc) if return_lfc else (cape, cin, el)


def fc_derived_core(p_1d, T, q, Z, U, V, psfc, T2, Td2, zsfc, u10, v10, ustm, vstm, mucape, mucin,
                    parts='all', left_mover=None):
    """2D fields HRRR does not output. parts: 'cheap' (shear, lapse rates, LCLs, left mover, 0-500m SRH),
    'eff' (effective inflow layer, effective SRH and shear; the expensive part), or 'all'."""
    q2 = _EPS * _es_hpa(Td2) / np.maximum(psfc - _es_hpa(Td2), 1.0)
    col = _Column(p_1d, T, q, Z, U, V, psfc, T2, q2, zsfc, u10, v10)
    out = {}
    if parts == 'eff':
        lmu, lmv = left_mover
        return _fc_eff_part(col, out, psfc, T2, q2, ustm, vstm, lmu, lmv, mucape, mucin)
    # shear and lapse rates
    for name, h in (('0_3km', 3000.0), ('0_8km', 8000.0)):
        u, v = col.wind_at(h)
        out[f'shear_{name}_u'], out[f'shear_{name}_v'] = u - u10, v - v10
    (t3,) = col.at_height(3000.0, [col.T], [T2])
    out['lapse_rate_0_3km'] = (T2 - t3) / 3.0
    k7, k5 = int(np.argmin(np.abs(col.p - 700))), int(np.argmin(np.abs(col.p - 500)))
    out['lapse_rate_700_500hPa'] = (col.T[k7] - col.T[k5]) / np.maximum((col.Z[k5] - col.Z[k7]) / 1000.0, 0.1)
    # Bunkers left mover from the 0-6 km mean wind (left = 2 x mean - right)
    us, vs = zip(*[col.wind_at(h) for h in np.arange(0.0, 6001.0, 500.0)])
    um, vm = np.mean(us, axis=0), np.mean(vs, axis=0)
    out['supercell_left_mover_u'], out['supercell_left_mover_v'] = 2 * um - ustm, 2 * vm - vstm
    out['srh_0_500m'] = col.srh(0.0, 500.0, ustm, vstm)
    # 100 mb mixed-layer LCL height
    th2 = T2 * (1000.0 / psfc) ** _KAPPA
    in_ml = col.above & (col.p[:, None] >= psfc[None, :] - 100.0)
    cnt = in_ml.sum(axis=0) + 1.0
    th_ml = (th2 + np.where(in_ml, col.T * (1000.0 / col.p[:, None]) ** _KAPPA, 0).sum(axis=0)) / cnt
    q_ml = (q2 + np.where(in_ml, col.q, 0).sum(axis=0)) / cnt
    t_ml = th_ml * (psfc / 1000.0) ** _KAPPA
    out['ml_lcl_hght_agl'] = (_CPD / _G0) * (t_ml - _lcl_t(t_ml, np.minimum(_td_from_q(psfc, q_ml), t_ml)))
    out['sb_lcl_hght_agl'] = (_CPD / _G0) * (T2 - _lcl_t(T2, np.minimum(Td2, T2)))
    if parts == 'cheap':
        return out
    return _fc_eff_part(col, out, psfc, T2, q2, ustm, vstm, out['supercell_left_mover_u'],
                        out['supercell_left_mover_v'], mucape, mucin)


def _col_p_at(col, h):
    """Pressure (hPa) at h m AGL, linear in ln p with height."""
    lnp = np.broadcast_to(np.log(col.p)[:, None], col.Z.shape)
    return np.exp(col.at_height(h, [lnp], [np.log(col.psfc)])[0])


def _col_mean_wind(col, zb, zt, k=13, weighted=True):
    """Mean wind between heights zb and zt (m AGL), sampled evenly in pressure: pressure-weighted like SHARPpy's
    mean_wind, or unweighted like its mean_wind_npw."""
    pb, pt = _col_p_at(col, zb), _col_p_at(col, zt)
    su = sv = sw = 0.0
    for a in np.linspace(0.0, 1.0, k):
        pm = pb + a * (pt - pb)
        u, v = col.env_at_p(pm, [col.U, col.V], [col.u10, col.v10])
        w = pm if weighted else 1.0
        su, sv, sw = su + w * u, sv + w * v, sw + w
    return su / sw, sv / sw


def _col_parcel_at(col, h):
    """(p, T, q) of the air at h m AGL, for lifting a parcel from between pressure levels."""
    t, q = col.at_height(h, [col.T, col.q], [col.T2, col.q2])
    return _col_p_at(col, h), t, q


def _fc_eff_part(col, out, psfc, T2, q2, ustm, vstm, lmu, lmv, mucape, mucin):
    """Forecast-hour sounding fields that HRRR doesn't give, or gives differently from SPC, computed as SPC / SHARPpy do:
    SB, 100 mb ML and MU CAPE and CIN (virtual temperature); the effective inflow layer (Thompson et al. 2007: the
    lowest contiguous run of parcels with CAPE >= 100 and CIN >= -250 J/kg, its edges refined between pressure levels);
    Bunkers storm motion as in SPC's file; 0-0.5/1/3 km and effective SRH with that motion; effective bulk shear from
    the base to halfway to the MU EL (matches SPC's: r 0.96). (Dec 19: HRRR's own CAPE ran ~0.6x SPC's, the layer's
    edges sat on pressure levels only, the storm motion was HRRR's, and effective SRH came out ~0.2x SPC's.)"""
    n = col.n
    allc = np.ones(n, bool)
    # surface-based, 100 mb mixed-layer and most-unstable parcels, as SPC / SHARPpy lift them
    sb_cape, sb_cin, _ = col.parcel(psfc, T2, q2, allc, p_top=100.0, n_steps=50)
    th_sum = q_sum = w_sum = 0.0
    for dp in np.arange(0.0, 100.1, 5.0):           # pressure-weighted means over the lowest 100 mb
        pm = psfc - dp
        tm, qm = col.env_at_p(pm, [col.T, col.q], [T2, q2])
        th_sum, q_sum, w_sum = th_sum + tm * (1000.0 / pm) ** _KAPPA * pm, q_sum + qm * pm, w_sum + pm
    t_ml = (th_sum / w_sum) * (psfc / 1000.0) ** _KAPPA
    ml_cape, ml_cin, _ = col.parcel(psfc, t_ml, q_sum / w_sum, allc, p_top=100.0, n_steps=50)
    def _thetae(p0, T0, q0):
        tl = _lcl_t(T0, np.minimum(_td_from_q(p0, q0), T0))
        return T0 * (1000.0 / p0) ** (0.2854 * (1 - 0.28 * q0)) * np.exp(q0 * (1 + 0.81 * q0) * (3376.0 / tl - 2.54))
    best = _thetae(psfc, T2, q2); mp, mt, mq = psfc.copy(), T2.copy(), q2.copy()
    for lev in range(col.p.shape[0]):
        ok = col.above[lev] & (col.p[lev] >= psfc - 300.0)
        te = np.where(ok, _thetae(np.full(n, col.p[lev]), col.T[lev], col.q[lev]), -1.0)
        better = te > best
        best = np.where(better, te, best)
        mp, mt, mq = np.where(better, col.p[lev], mp), np.where(better, col.T[lev], mt), np.where(better, col.q[lev], mq)
    mucape, mucin, mu_el, mu_lfc = col.parcel(mp, mt, mq, allc, p_top=100.0, n_steps=50, return_lfc=True)
    for name, cape, cin in (('sb', sb_cape, sb_cin), ('ml', ml_cape, ml_cin), ('mu', mucape, mucin)):
        out[f'{name}_cape'] = cape
        out[f'{name}_cinh'] = np.where((cape > 0) & (cin > -9000.0), cin, np.nan)   # blank where no CAPE, like SPC
    active = (mucape >= 100.0) & (mucin >= -250.0)
    base = np.full(n, np.nan); top = np.full(n, np.nan)
    z_fail_below = np.zeros(n)              # last failing candidate under the base
    z_fail_above = np.full(n, np.nan)       # first failing candidate over the top
    ended = np.zeros(n, bool)
    cands = [(psfc, T2, q2, np.zeros(n), np.ones(n, bool))]
    for lev in range(col.p.shape[0]):
        ok = col.above[lev] & (col.p[lev] >= psfc - 300.0)
        if ok.any():
            cands.append((np.full(n, col.p[lev]), col.T[lev], col.q[lev], col.zagl[lev], ok))

    def passes(p0, T0, q0, run):
        cape, cin, _ = col.parcel(np.where(run, p0, 1000.0), T0, q0, run, p_top=200.0, n_steps=28)
        return run & (cape >= 100.0) & (cin >= -250.0)

    for p0, T0, q0, z0, ok in cands:
        run = active & ok & ~ended          # columns whose layer already ended stop here
        if not run.any():
            continue
        passed = passes(p0, T0, q0, run)
        new = passed & np.isnan(base)
        z_fail_below = np.where(run & ~passed & np.isnan(base), z0, z_fail_below)
        base = np.where(new, z0, base)
        top = np.where(passed, z0, top)
        just_ended = run & ~passed & ~np.isnan(base)
        z_fail_above = np.where(just_ended, z0, z_fail_above)
        ended |= just_ended
    # refine both edges between the pressure levels (two halvings: ~60 m)
    for _ in range(2):
        need = ~np.isnan(top) & np.isfinite(z_fail_above)
        if need.any():
            mid = np.where(need, 0.5 * (top + z_fail_above), 0.0)
            pm, tm, qm = _col_parcel_at(col, mid)
            ok_mid = passes(pm, tm, qm, need)
            top = np.where(ok_mid, mid, top)
            z_fail_above = np.where(need & ~ok_mid, mid, z_fail_above)
        need = ~np.isnan(base) & (base > 0.0)
        if need.any():
            mid = np.where(need, 0.5 * (base + z_fail_below), 0.0)
            pm, tm, qm = _col_parcel_at(col, mid)
            ok_mid = passes(pm, tm, qm, need)
            base = np.where(ok_mid, mid, base)
            z_fail_below = np.where(need & ~ok_mid, mid, z_fail_below)
    has = ~np.isnan(base)
    mu_el = np.where(mucape > 0, mu_el, np.nan)
    out['mu_el_hght_agl'], out['mu_lfc_hght_agl'] = mu_el, mu_lfc
    out['eil_bottom_hght_agl'] = base
    out['eil_top_hght_agl'] = top
    b0 = np.where(has, base, 0.0)
    # Bunkers storm motion as SPC's file has it (checked Dec 19: SPC's right mover = 0-6 km mean wind, a plain average
    # over pressure, + 7.5 m/s at right angles to the 0-6 km shear, also where there is an inflow layer: r 0.98).
    # That is SHARPpy's non_parcel_bunkers_motion (Bunkers et al. 2000).
    d = 7.5
    mnu, mnv = _col_mean_wind(col, 0.0, 6000.0, k=25, weighted=False)
    u6, v6 = col.wind_at(6000.0)
    shu, shv = u6 - col.u10, v6 - col.v10
    mag = np.maximum(np.hypot(shu, shv), 1e-3)
    rmu, rmv = mnu + d / mag * shv, mnv - d / mag * shu
    lmu, lmv = mnu - d / mag * shv, mnv + d / mag * shu
    out['supercell_right_mover_u'], out['supercell_right_mover_v'] = rmu, rmv
    out['supercell_left_mover_u'], out['supercell_left_mover_v'] = lmu, lmv
    for name, (z0, z1) in (('srh_0_500m', (0.0, 500.0)), ('srh_0_1km', (0.0, 1000.0)), ('srh_0_3km', (0.0, 3000.0))):
        out[name] = col.srh(z0, z1, rmu, rmv)
    t0 = np.where(has, np.maximum(top, b0 + ESRH_MIN_DEPTH_M), 1.0)
    out['srh_eff'] = np.where(has, col.srh(b0, t0, rmu, rmv), 0.0)
    out['srh_eff_left'] = np.where(has, col.srh(b0, t0, lmu, lmv), 0.0)
    # effective bulk shear: base to halfway from the base to the MU EL (SHARPpy's ebwd)
    ub, vb = col.wind_at(b0)
    h_half = np.where(has & np.isfinite(mu_el), b0 + 0.5 * np.maximum(np.where(np.isfinite(mu_el), mu_el, 0.0) - b0, 0.0),
                      b0)
    ut, vt = col.wind_at(h_half)
    out['effective_shear_u'] = np.where(has, ut - ub, 0.0)
    out['effective_shear_v'] = np.where(has, vt - vb, 0.0)
    return out


def _fc_strip_inputs(ds, z_dim):
    p = ds[z_dim].values.astype(np.float64)
    p = p / 100.0 if p.max() > 2000 else p
    sp = [d for d in ds['tmpk'].dims if d != z_dim]

    def g3(n):
        a = ds[n].transpose(z_dim, *sp).values.astype(np.float64)
        return a.reshape(a.shape[0], -1)

    def g2(n):
        return ds[n].values.astype(np.float64).ravel()
    args = (p, g3('tmpk'), g3('mixr'), g3('hght'), g3('uwin'), g3('vwin'), g2('pres_sfc') / 100.0,
            g2('tmpk_2m'), g2('dwpk_2m'), g2('hght_sfc'), g2('uwin_10m'), g2('vwin_10m'),
            g2('supercell_right_mover_u'), g2('supercell_right_mover_v'), g2('mu_cape'), g2('mu_cinh'))
    return args, g2, ds['tmpk_2m'].shape


def _fc_cheap_strip(ds, z_dim):
    """_in_strips worker: the inexpensive derived fields (built with the forecast file)."""
    args, _, shape = _fc_strip_inputs(ds, z_dim)
    out = fc_derived_core(*args, parts='cheap')
    return tuple(out[n].reshape(shape).astype(np.float32) for n in FC_CHEAP_NAMES)


def _fc_eff_strip(ds, z_dim):
    """_in_strips worker: effective inflow layer, effective SRH and shear (parcel lifting)."""
    args, g2, shape = _fc_strip_inputs(ds, z_dim)
    out = fc_derived_core(*args, parts='eff',
                          left_mover=(g2('supercell_left_mover_u'), g2('supercell_left_mover_v')))
    return tuple(out[n].reshape(shape).astype(np.float32) for n in FC_EFF_NAMES)


def _parse_idx(idx_text):
    """GRIB .idx -> list of (start_byte, end_byte_or_None, 'VAR:level', time_text)."""
    rows = []
    for line in idx_text.strip().splitlines():
        parts = line.split(':')
        if len(parts) < 6:
            continue
        try:
            rows.append([int(parts[1]), None, f"{parts[3]}:{parts[4]}", parts[5]])
        except ValueError:
            continue
    for i in range(len(rows) - 1):
        rows[i][1] = rows[i + 1][0] - 1
    return [tuple(r) for r in rows]


def _pick_ranges(rows, wanted):
    """For each wanted 'VAR:level', the byte range of the instantaneous field (skips max/min/ave/acc)."""
    out = {}
    for start, end, key, ttxt in rows:
        if key not in wanted:
            continue
        instant = not any(w in ttxt for w in ('max', 'min', 'ave', 'acc'))
        if key not in out or (instant and not out[key][2]):
            out[key] = (start, end, instant)
    return {k: (s, e) for k, (s, e, _) in out.items()}


@st.cache_data(ttl=300, show_spinner=False)
def _hrrr_idx(url):
    try:
        r = requests.get(url + '.idx', timeout=15)
        return r.text if r.status_code == 200 and ':' in r.text else None
    except Exception:
        return None


def _analysis_time():
    runs, _, _ = list_available_runs()
    date_str, _, cyc, _ = runs[0]
    return datetime.strptime(date_str + cyc, "%Y%m%d%H")


def hrrr_files_for(run, fhr):
    """(valid, run, fhr, sfc_url, prs_url, sfc_idx, prs_idx) for one HRRR run (naive UTC datetime) and forecast
    hour, from AWS or NOMADS, or None if that forecast hour isn't posted yet."""
    for tmpl in HRRR_URLS:
        kw = dict(d=run.strftime('%Y%m%d'), h=run.hour, f=fhr)
        sfc_url, prs_url = tmpl.format(kind='sfc', **kw), tmpl.format(kind='prs', **kw)
        sfc_idx = _hrrr_idx(sfc_url)
        prs_idx = _hrrr_idx(prs_url) if sfc_idx else None
        if sfc_idx and prs_idx:
            return run + timedelta(hours=fhr), run, fhr, sfc_url, prs_url, sfc_idx, prs_idx
    return None


def find_hrrr_run(hour_offset):
    """Newest HRRR run with a forecast valid at (latest analysis + hour_offset).
    Returns (valid, run, fhr, sfc_url, prs_url, sfc_idx, prs_idx) or None."""
    valid = _analysis_time() + timedelta(hours=hour_offset)
    for back in range(0, 4):
        run = _analysis_time() - timedelta(hours=back)
        fhr = int((valid - run).total_seconds() // 3600)
        if fhr < 1 or fhr > 18:
            continue
        found = hrrr_files_for(run, fhr)
        if found:
            return found
    return None


def hrrr_forecast_file(run, fhr):
    """(local path, label) of one HRRR run's forecast hour, built here if needed. The static renderer's forecast
    hours use this: it names the run and hour itself instead of counting from the latest analysis."""
    found = hrrr_files_for(run, fhr)
    if found is None:
        raise RuntimeError(f"HRRR {run:%Y%m%d %H}Z F{fhr:02d} is not posted (checked AWS and NOMADS).")
    return _build_hrrr_forecast(found=found)


def _rotate_to_earth(u, v, lons, lov, latin1):
    """HRRR winds are relative to the Lambert grid; turn them to true east/north components."""
    n = np.sin(np.deg2rad(latin1))
    ang = np.deg2rad(n * (((lons - lov + 180.0) % 360.0) - 180.0))
    c, s = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    return c * u + s * v, -s * u + c * v


def _decode_grib(msg, want_latlon=False):
    with _shared_state()['grib_lock']:
        return _decode_grib_unlocked(msg, want_latlon)


def _decode_grib_unlocked(msg, want_latlon=False):
    import eccodes   # imported here so the rest of the app still runs if it is missing
    gid = eccodes.codes_new_from_message(msg)
    try:
        ni, nj = eccodes.codes_get(gid, 'Ni'), eccodes.codes_get(gid, 'Nj')
        vals = np.asarray(eccodes.codes_get_values(gid), dtype=np.float32)
        try:
            if eccodes.codes_get(gid, 'bitmapPresent'):
                vals[vals == np.float32(eccodes.codes_get(gid, 'missingValue'))] = np.nan
        except Exception:
            pass
        meta = {}
        for k in ('uvRelativeToGrid', 'LoVInDegrees', 'Latin1InDegrees'):
            try:
                meta[k] = eccodes.codes_get(gid, k)
            except Exception:
                pass
        if want_latlon:
            meta['lats'] = np.asarray(eccodes.codes_get_array(gid, 'latitudes')).reshape(nj, ni)
            lo = np.asarray(eccodes.codes_get_array(gid, 'longitudes')).reshape(nj, ni)
            meta['lons'] = np.where(lo > 180.0, lo - 360.0, lo)
        return vals.reshape(nj, ni), meta
    finally:
        eccodes.codes_release(gid)


def _ranges_for(idx_text, wanted, url):
    ranges = _pick_ranges(_parse_idx(idx_text), set(wanted))
    missing = [w for w in wanted if w not in ranges]
    if missing:
        print(f"[hrrr] not in {os.path.basename(url)}: {missing}", flush=True)
    return ranges


def _group_ranges(ranges, max_gap=300_000):
    """Merge byte ranges that sit next to each other in the file into one request each."""
    items = sorted(((s, e, k) for k, (s, e) in ranges.items()), key=lambda t: t[0])
    groups = []
    for s, e, k in items:
        if groups and groups[-1][1] is not None and s - groups[-1][1] - 1 <= max_gap:
            g = groups[-1]
            groups[-1] = (g[0], e, g[2] + [(k, s, e)])
        else:
            groups.append((s, e, [(k, s, e)]))
    return groups


def _fetch_group(session, url, group, want_latlon=False):
    """Download one merged range and decode every message in it (eccodes releases the GIL,
    so several of these run in parallel threads)."""
    g0, g1, members = group
    r = session.get(url, headers={'Range': f"bytes={g0}-{'' if g1 is None else g1}"}, timeout=120)
    r.raise_for_status()
    blob = r.content
    out = []
    for i, (k, s, e) in enumerate(members):
        msg = blob[s - g0: None if e is None else e - g0 + 1]
        arr, meta = _decode_grib(msg, want_latlon=want_latlon and i == 0)
        out.append((k, arr, meta))
    return out


def _pack16(arr, sf, off):
    x = np.round((np.nan_to_num(arr, nan=off) - off) / sf)
    return np.clip(x, -32767, 32767).astype(np.int16)


FC_PREFIX = 'hrrrfc3_'
_CH2 = (265, 300)


def _fc_paths(valid, run, fhr):
    base = f"{FC_PREFIX}v{valid:%Y%m%d%H}_r{run:%Y%m%d%H}_f{fhr:02d}"
    return base + ".nc", base + "_eff.nc"


def _h5_put2d(f, name, arr):
    v = f.create_variable(name, ('y', 'x'), 'f4', data=np.asarray(arr, dtype=np.float32), chunks=_CH2,
                          compression='gzip', compression_opts=1)
    v.attrs['coordinates'] = 'latitude longitude valid_time'


def forecast_file_if_ready(hour_offset):
    """(path if already built else None, label, expected path); quick, never builds anything."""
    found = find_hrrr_run(hour_offset)
    if found is None:
        return None, None, None
    valid, run, fhr = found[:3]
    path, _ = _fc_paths(valid, run, fhr)
    label = f"HRRR {run:%H}Z run, F{fhr:02d}"
    ready = path if (os.path.exists(path) and os.path.getsize(path) > 0) else None
    return ready, label, path


class _DiskLock:
    """Lock held on a file on disk. Unlike an in-memory lock it is shared by every copy of this code,
    including the old copy still running for a while after Streamlit hot-reloads a new app.py.
    [STREAMLIT-LIMIT] mostly needed because of in-place hot reloads; harmless elsewhere."""

    def __init__(self, name):
        self.path = f".{name}.lock"
        self.f = None

    def __enter__(self):
        self.f = open(self.path, 'a')
        try:
            import fcntl
            fcntl.flock(self.f, fcntl.LOCK_EX)
        except ImportError:      # Windows (local runs): the in-memory lock is enough there
            pass
        return self

    def __exit__(self, *exc):
        try:
            import fcntl
            fcntl.flock(self.f, fcntl.LOCK_UN)
        except ImportError:
            pass
        self.f.close()


def _remove_stale_parts(max_age_s=1800):
    """Temp files left behind when the app restarted mid-build."""
    for fp in glob.glob("hrrrfc*.part"):
        try:
            if time.time() - os.path.getmtime(fp) > max_age_s:
                os.remove(fp)
        except OSError:
            pass


def download_hrrr_forecast(hour_offset):
    """(local_path, label). Returns at once if the file exists; otherwise builds it, but only one
    build runs at a time across the whole app (several at once crashed the app: memory + GRIB reader)."""
    ready, label, _ = forecast_file_if_ready(hour_offset)
    if ready:
        return ready, label
    with _shared_state()['fc_build_lock'], _DiskLock('hrrr_build'):
        ready, label, _ = forecast_file_if_ready(hour_offset)   # another builder may have just finished it
        if ready:
            return ready, label
        _remove_stale_parts()
        return _build_hrrr_forecast(hour_offset)


def request_forecast_build(hour_offset):
    """Ask a background thread to build this forecast hour (no-op if one is already on it)."""
    state = _shared_state()
    key = (hour_offset, _analysis_time())
    with state['lock']:
        reqs = state.setdefault('fc_requests', {})
        th = reqs.get(key)
        if th is not None and th.is_alive():
            return key
        state.setdefault('fc_errors', {}).pop(key, None)

        def _w():
            try:
                download_hrrr_forecast(hour_offset)
            except Exception as e:
                with state['lock']:
                    state['fc_errors'][key] = str(e)
                print(f"[hrrr] requested build {hour_offset:+d}h failed: {e}", flush=True)

        th = threading.Thread(target=_w, daemon=True, name='prefetch-hrrr-request')
        reqs[key] = th
        th.start()
    return key


def _build_hrrr_forecast(hour_offset=None, found=None):
    """(local_path, label). Builds the forecast NetCDF once per valid time / run / forecast hour:
    only the needed GRIB fields, merged into as few requests as possible and decoded in parallel,
    written one at a time (low memory), plus the inexpensive derived fields. The effective-layer
    fields go in a separate companion file (see build_fc_eff_file / _fc_with_eff)."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import h5netcdf
    found = found or find_hrrr_run(hour_offset)
    if found is None:
        raise RuntimeError(f"No HRRR forecast found yet for {hour_offset:+d}h (checked the last 4 runs on AWS and NOMADS).")
    valid, run, fhr, sfc_url, prs_url, sfc_idx, prs_idx = found
    local_path, _ = _fc_paths(valid, run, fhr)
    label = f"HRRR {run:%H}Z run, F{fhr:02d}"
    state = _shared_state()
    with state['lock']:
        flock = state['file_locks'].setdefault(local_path, threading.Lock())
    with flock:
        if os.path.exists(local_path) and os.path.getsize(local_path) > 0:
            return local_path, label
        t0 = time.perf_counter()
        session = _nomads_session()
        tmp_path = f"{local_path}.{os.getpid()}.{threading.get_ident()}.part"   # unique: builds never share a temp file
        sfc_r = _ranges_for(sfc_idx, list(HRRR_SFC_FIELDS.values()), sfc_url)
        prs_want = [f"{g}:{lev} mb" for lev in HRRR_PRS_LEVELS for g in HRRR_PRS_FIELDS.values()]
        prs_r = _ranges_for(prs_idx, prs_want, prs_url)
        # surface pressure 2 h earlier: same run F(fhr-2), or for F01 the previous run's F00
        target = valid - timedelta(hours=2)
        p_run, p_f = (run, fhr - 2) if target >= run else (target, 0)
        prev_url = next((t.format(kind='sfc', d=p_run.strftime('%Y%m%d'), h=p_run.hour, f=p_f)
                         for t in HRRR_URLS if t.split('/')[2] in sfc_url), None)
        prev_idx = _hrrr_idx(prev_url) if prev_url else None
        prev_r = _ranges_for(prev_idx, ['PRES:surface'], prev_url) if prev_idx else {}

        groups = ([('sfc', sfc_url, g) for g in _group_ranges(sfc_r)] +
                  [('prs', prs_url, g) for g in _group_ranges(prs_r)] +
                  [('prev', prev_url, g) for g in _group_ranges(prev_r)])
        if not groups:
            raise RuntimeError("HRRR index had none of the needed fields.")
        sfc_key_to_name = {v: k for k, v in HRRR_SFC_FIELDS.items()}
        prs_key = {f"{g}:{lev} mb": (name, i) for i, lev in enumerate(HRRR_PRS_LEVELS)
                   for name, g in HRRR_PRS_FIELDS.items()}
        ok3 = {n: np.zeros(len(HRRR_PRS_LEVELS), bool) for n in HRRR_PRS_FIELDS}
        n_fields = sum(len(g[2]) for _, _, g in groups)
        try:
            with h5netcdf.File(tmp_path, 'w') as f:
                # the first group also carries the grid (lat/lon) and is done before the others
                first = _fetch_group(session, groups[0][1], groups[0][2], want_latlon=True)
                meta = first[0][2]
                lats, lons = meta['lats'], meta['lons']
                ny, nx = lats.shape
                f.dimensions = {'isobaric': len(HRRR_PRS_LEVELS), 'y': ny, 'x': nx}
                f.create_variable('isobaric', ('isobaric',), 'f8',
                                  data=np.array(HRRR_PRS_LEVELS, dtype=np.float64)).attrs['units'] = 'hPa'
                f.create_variable('latitude', ('y', 'x'), 'f8', data=lats, chunks=_CH2,
                                  compression='gzip', compression_opts=1)
                f.create_variable('longitude', ('y', 'x'), 'f8', data=lons, chunks=_CH2,
                                  compression='gzip', compression_opts=1)
                vt = f.create_variable('valid_time', (), 'i8',
                                       data=np.int64((valid - datetime(1970, 1, 1)).total_seconds() // 3600))
                vt.attrs['units'] = 'hours since 1970-01-01 00:00:00'
                vt.attrs['calendar'] = 'standard'
                for name in HRRR_PRS_FIELDS:
                    v = f.create_variable(name, ('isobaric', 'y', 'x'), 'i2', chunks=(1,) + _CH2,
                                          compression='gzip', compression_opts=1)
                    v.attrs['scale_factor'] = np.float32(_PACK[name][0])
                    v.attrs['add_offset'] = np.float32(_PACK[name][1])
                    v.attrs['units'] = _UNITS[name]
                    v.attrs['coordinates'] = 'latitude longitude valid_time'
                f.attrs['hrrr_label'] = label
                lov, lat1 = meta.get('LoVInDegrees', 262.5), meta.get('Latin1InDegrees', 38.5)

                def _rot(u, v):
                    # HRRR winds are always relative to its Lambert grid (NCEP), so always rotate
                    return _rotate_to_earth(u, v, lons, lov, lat1)

                sfc_pending, uv_pending = {}, {}

                def _handle(kind, results):
                    for key, arr, _m in results:
                        if kind == 'prev':
                            _h5_put2d(f, 'pres_sfc_2h_ago', arr)
                        elif kind == 'sfc':
                            sfc_pending[sfc_key_to_name[key]] = arr
                        else:
                            name, i = prs_key[key]
                            if name in ('uwin', 'vwin'):
                                uv_pending.setdefault(i, {})[name] = arr
                                if len(uv_pending[i]) == 2:
                                    u, v = _rot(uv_pending[i]['uwin'], uv_pending[i]['vwin'])
                                    f.variables['uwin'][i, :, :] = _pack16(u, *_PACK['uwin'])
                                    f.variables['vwin'][i, :, :] = _pack16(v, *_PACK['vwin'])
                                    ok3['uwin'][i] = ok3['vwin'][i] = True
                                    del uv_pending[i]
                            else:
                                if name == 'mixr':
                                    arr = arr / np.maximum(1.0 - arr, 1e-6)   # specific humidity -> mixing ratio
                                f.variables[name][i, :, :] = _pack16(arr, *_PACK[name])
                                ok3[name][i] = True
                    for uk, vk in HRRR_UV_PAIRS:
                        if uk in sfc_pending and vk in sfc_pending:
                            u, v = _rot(sfc_pending.pop(uk), sfc_pending.pop(vk))
                            _h5_put2d(f, uk, u)
                            _h5_put2d(f, vk, v)
                    for name in [n for n in sfc_pending if not any(n in pr for pr in HRRR_UV_PAIRS)]:
                        _h5_put2d(f, name, sfc_pending.pop(name))

                _handle(groups[0][0], first)
                del first
                with ThreadPoolExecutor(max_workers=FC_DECODE_THREADS) as pool:
                    futs = {pool.submit(_fetch_group, session, url, g): kind for kind, url, g in groups[1:]}
                    for fut in as_completed(futs):
                        _yield_to_users()
                        _handle(futs[fut], fut.result())
                for n, got in ok3.items():
                    if not got.all():
                        print(f"[hrrr] {n}: {int((~got).sum())} levels missing", flush=True)
                # DCAPE is computed from the soundings on demand when this is all zeros
                _h5_put2d(f, 'dcape', np.zeros((ny, nx), np.float32))
            print(f"[hrrr] downloaded {n_fields} fields in {len(groups)} requests for {label} "
                  f"in {time.perf_counter() - t0:.0f}s", flush=True)

            t1 = time.perf_counter()
            with xr.open_dataset(tmp_path, engine='h5netcdf', cache=False) as dsr:
                cheap = _in_strips(_fc_cheap_strip, dsr, 'isobaric')
            with h5netcdf.File(tmp_path, 'a') as f:
                for name, arr in zip(FC_CHEAP_NAMES, cheap):
                    _h5_put2d(f, name, arr)
            del cheap
            print(f"[hrrr] derived fields for {label} in {time.perf_counter() - t1:.0f}s", flush=True)
            os.replace(tmp_path, local_path)
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            _release_freed_memory()
        _cleanup_forecast_files()
    return local_path, label


def _cleanup_forecast_files(keep=4):   # [STREAMLIT-LIMIT] disk: keep 4 forecast files
    bases = sorted([fp for fp in glob.glob("hrrrfc*.nc") if not fp.endswith('_eff.nc')],
                   key=os.path.getmtime, reverse=True)
    for fp in bases[keep:]:
        for x in (fp, fp[:-3] + '_eff.nc'):
            try:
                os.remove(x)
            except OSError:
                pass


def build_fc_eff_file(local_path):
    """Effective-layer fields for the whole grid, saved next to the forecast file (background job)."""
    import h5netcdf
    eff_path = local_path[:-3] + '_eff.nc'
    state = _shared_state()
    with state['lock']:
        flock = state['file_locks'].setdefault(eff_path, threading.Lock())
    with flock:
        if os.path.exists(eff_path) or not os.path.exists(local_path):
            return eff_path
        t0 = time.perf_counter()
        with xr.open_dataset(local_path, engine='h5netcdf', cache=False) as dsr:
            eff = _in_strips(_fc_eff_strip, dsr, 'isobaric')
        tmp = f"{eff_path}.{os.getpid()}.{threading.get_ident()}.part"
        try:
            with h5netcdf.File(tmp, 'w') as f:
                f.dimensions = {'y': eff[0].shape[0], 'x': eff[0].shape[1]}
                for name, arr in zip(FC_EFF_NAMES, eff):
                    f.create_variable(name, ('y', 'x'), 'f4', data=arr, chunks=_CH2,
                                      compression='gzip', compression_opts=1)
            os.replace(tmp, eff_path)
        finally:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
            del eff
            _release_freed_memory()
        print(f"[hrrr] effective-layer fields (CONUS) for {os.path.basename(local_path)} "
              f"in {time.perf_counter() - t0:.0f}s", flush=True)
    return eff_path


@st.cache_resource(max_entries=8, show_spinner=False)
def _fc_with_eff(file_path, wfo):
    """The domain dataset plus the effective-layer fields: read from the companion file when the
    background job has made it, otherwise computed now for just this domain (seconds for a WFO)."""
    ds, lons, lats, x_proj, y_proj = get_domain_dataset_and_grid(file_path, wfo)
    eff_path = file_path[:-3] + '_eff.nc'
    y_dim, x_dim = ds['tmpk_2m'].dims[-2:]
    _, full_lons, full_lats, _, _ = get_cached_dataset_and_grid(file_path)
    sl = _domain_slices(full_lons, full_lats, wfo)
    if sl is None and not os.path.exists(eff_path):
        build_fc_eff_file(file_path)   # whole grid anyway: make (or wait for) the companion file
    arrs = None
    if os.path.exists(eff_path):
        with xr.open_dataset(eff_path, engine='h5netcdf') as de:
            if all(n in de.data_vars for n in FC_EFF_NAMES):      # files from before Dec 19 lack some
                arrs = [de[n].values for n in FC_EFF_NAMES]
        if arrs is not None and sl is not None:
            r0, r1, c0, c1 = sl
            arrs = [a[r0:r1, c0:c1] for a in arrs]
    if arrs is None:
        t0 = time.perf_counter()
        arrs = list(_in_strips(_fc_eff_strip, ds, 'isobaric'))
        print(f"[hrrr] effective-layer fields for {wfo} computed on demand in {time.perf_counter() - t0:.0f}s",
              flush=True)
    ds = ds.assign({n: ((y_dim, x_dim), a) for n, a in zip(FC_EFF_NAMES, arrs)})
    return ds, lons, lats, x_proj, y_proj


_FC_NO_EFF_TYPES = ('contour', 'filled', 'sfc_composite', 'theta_e_composite', 'composite', 'moisture_convergence',
                    'pres_change', 'upper_air', 'level_diag', 'mtrans_850', 'moisture_field', 'les2',
                    'dgz_composite', 'epvg', 'custom_contour')


def _fc_needs_eff(parameter):
    """Forecast maps that use the effective-layer companion file: everything with storm motion, SRH, a composite or
    a profile quantity (the file also holds SPC-style Bunkers motion and the SRH computed with it)."""
    cfg = PARAMETERS.get(parameter, {})
    if parameter == '10m Wind Speed (kt)':
        return False
    return cfg.get('plot_type') not in _FC_NO_EFF_TYPES


def start_forecast_prebuild():
    """Build +1..+3h as soon as a new HRRR run is posted (not when someone first asks), then the
    effective-layer companion files. One at a time, in the background."""
    try:
        found = find_hrrr_run(1)
    except Exception:
        return
    if found is None:
        return
    key = (found[1], found[0])   # (run, valid time of +1h)
    state = _shared_state()
    with state['lock']:
        done = state.setdefault('fc_prebuilt', set())
        if key in done:
            return
        done.add(key)

    def _worker():
        _lower_thread_priority()
        paths = []
        for i, off in enumerate(range(1, MAX_FWD_HOURS + 1)):
            if i and FC_PREBUILD_PAUSE_S:
                time.sleep(FC_PREBUILD_PAUSE_S)   # [STREAMLIT-LIMIT] spread the CPU load out
            try:
                paths.append(download_hrrr_forecast(off)[0])
            except Exception as e:
                print(f"[hrrr] prebuild +{off}h failed: {e}", flush=True)
        if not FC_PREBUILD_EFF_CONUS:   # [STREAMLIT-LIMIT] effective layer is computed on demand instead
            return
        for pth in paths:
            try:
                build_fc_eff_file(pth)
            except Exception as e:
                print(f"[hrrr] effective-layer prebuild failed for {pth}: {e}", flush=True)

    threading.Thread(target=_worker, daemon=True, name='prefetch-hrrr').start()

def start_background_prefetch(parameter, wfo, show_cwa=True):
    """After the current map is on screen: download the previous 6 hours (once per file) and
    pre-render the current parameter/sector for each, so moving the slider is instant."""
    try:
        runs, _, _ = list_available_runs()
    except Exception:
        return
    job_key = (runs[0][1], parameter, wfo, show_cwa)  # newest file + what the user is looking at
    state = _shared_state()
    with state['lock']:
        if job_key in state['prefetched']:
            return
        state['prefetched'].add(job_key)

    def _worker():
        _lower_thread_priority()
        for date_str, fname, _, _ in runs[1:MAX_PAST_HOURS + 1]:
            try:
                path = fetch_run_file(date_str, fname)
                # [STREAMLIT-LIMIT] memory: pre-draw only sector views; a Full CONUS map is drawn when someone asks
                if wfo != 'Full CONUS':
                    render_map_png(path, parameter, wfo, show_cwa)  # warms the shared map cache
            except Exception:
                continue

    threading.Thread(target=_worker, daemon=True, name='prefetch').start()


# --- CACHING GEOMETRIES & PRE-PROJECTED COORDINATES ---
# --- Regional sectors: whole states only, so no state is ever cut off. Edit the state lists freely. ---
REGIONS = {
    'Northwest':             ['WA', 'OR', 'ID', 'MT', 'WY'],
    'Southwest':             ['CA', 'NV', 'UT', 'AZ', 'CO', 'NM'],
    'Northern Plains':       ['ND', 'SD', 'NE', 'MN', 'IA'],
    'Southern Plains':       ['KS', 'OK', 'TX'],
    'Great Lakes / Midwest': ['WI', 'MI', 'IL', 'IN', 'OH', 'MO', 'KY'],
    'Southeast':             ['AR', 'LA', 'MS', 'AL', 'TN', 'GA', 'FL', 'SC', 'NC'],
    'Northeast':             ['PA', 'NY', 'NJ', 'DE', 'MD', 'VA', 'WV', 'CT', 'RI', 'MA', 'VT', 'NH', 'ME'],
}
# Lon/lat bounds of each state (whole state incl. islands near shore); a region's map covers all its states + 1 deg
STATE_BOUNDS = {
    'WA': (-124.8, -116.9, 45.5, 49.0), 'OR': (-124.6, -116.4, 41.9, 46.3), 'ID': (-117.3, -111.0, 41.9, 49.0),
    'MT': (-116.1, -104.0, 44.3, 49.0), 'WY': (-111.1, -104.0, 40.9, 45.0), 'CA': (-124.5, -114.1, 32.5, 42.0),
    'NV': (-120.0, -114.0, 35.0, 42.0), 'UT': (-114.1, -109.0, 36.9, 42.0), 'AZ': (-114.9, -109.0, 31.3, 37.0),
    'CO': (-109.1, -102.0, 36.9, 41.0), 'NM': (-109.1, -103.0, 31.3, 37.0), 'ND': (-104.1, -96.5, 45.9, 49.0),
    'SD': (-104.1, -96.4, 42.5, 45.9), 'NE': (-104.1, -95.3, 40.0, 43.0), 'MN': (-97.3, -89.5, 43.5, 49.4),
    'IA': (-96.7, -90.1, 40.4, 43.5), 'KS': (-102.1, -94.6, 36.9, 40.0), 'OK': (-103.0, -94.4, 33.6, 37.0),
    'TX': (-106.7, -93.5, 25.8, 36.5), 'WI': (-92.9, -86.2, 42.5, 47.1), 'MI': (-90.4, -82.4, 41.7, 48.3),
    'IL': (-91.5, -87.0, 36.9, 42.5), 'IN': (-88.1, -84.8, 37.8, 41.8), 'OH': (-84.8, -80.5, 38.4, 42.0),
    'MO': (-95.8, -89.1, 36.0, 40.6), 'KY': (-89.6, -81.9, 36.5, 39.2), 'AR': (-94.6, -89.6, 33.0, 36.5),
    'LA': (-94.1, -88.8, 28.9, 33.0), 'MS': (-91.7, -88.1, 30.1, 35.0), 'AL': (-88.5, -84.9, 30.1, 35.0),
    'TN': (-90.3, -81.6, 35.0, 36.7), 'GA': (-85.6, -80.8, 30.4, 35.0), 'FL': (-87.7, -80.0, 24.5, 31.0),
    'SC': (-83.4, -78.5, 32.0, 35.2), 'NC': (-84.4, -75.4, 33.8, 36.6), 'PA': (-80.6, -74.7, 39.7, 42.3),
    'NY': (-79.8, -71.8, 40.5, 45.0), 'NJ': (-75.6, -73.9, 38.9, 41.4), 'DE': (-75.8, -75.0, 38.4, 39.9),
    'MD': (-79.5, -75.0, 37.9, 39.7), 'VA': (-83.7, -75.2, 36.5, 39.5), 'WV': (-82.7, -77.7, 37.2, 40.6),
    'CT': (-73.7, -71.8, 40.9, 42.1), 'RI': (-71.9, -71.1, 41.1, 42.0), 'MA': (-73.5, -69.9, 41.2, 42.9),
    'VT': (-73.5, -71.5, 42.7, 45.0), 'NH': (-72.6, -70.6, 42.7, 45.3), 'ME': (-71.1, -66.9, 43.0, 47.5),
}
REGION_PAD_DEG = 1.0


def region_label(name):
    return f"Region: {name} ({' '.join(REGIONS[name])})"


def region_extent(name):
    b = [STATE_BOUNDS[s] for s in REGIONS[name]]
    return [min(x[0] for x in b) - REGION_PAD_DEG, max(x[1] for x in b) + REGION_PAD_DEG,
            min(x[2] for x in b) - REGION_PAD_DEG, max(x[3] for x in b) + REGION_PAD_DEG]


def is_region(wfo):
    return isinstance(wfo, str) and wfo.startswith('Region: ')


REGION_OF_STATE = {}
for _rname, _states in REGIONS.items():
    for _s in _states:
        REGION_OF_STATE.setdefault(_s, _rname)


def _state_from_attrs(attrs):
    """2-letter state of an office from the CWA shapefile record (field names vary between versions)."""
    for k in ('ST', 'STATE', 'State'):
        v = str(attrs.get(k) or '').strip().upper()
        if len(v) == 2 and v in STATE_BOUNDS:
            return v
    for k in ('CITYSTATE', 'NAME', 'CITY'):
        v = str(attrs.get(k) or '')
        if ',' in v:
            st = v.rsplit(',', 1)[1].strip().upper()[:2]
            if st in STATE_BOUNDS:
                return st
    return None


def region_for_wfo(wfo):
    """Region label to zoom out to from an office view."""
    st = _WFO_STATE.get(wfo)
    if st is None and '(' in wfo and ',' in wfo:
        st = wfo.rsplit(',', 1)[1].strip(' )').upper()[:2]
    if st in REGION_OF_STATE:
        return region_label(REGION_OF_STATE[st])
    # fallback: the state containing the middle of the office's area
    box = WFO_DOMAINS.get(wfo)
    if not box:
        return None
    try:
        geoms = _CWA_BY_DOMAIN.get(wfo)
        c = geoms[0].centroid
        cx, cy = c.x, c.y
    except Exception:
        cx, cy = 0.5 * (box[0] + box[1]), 0.5 * (box[2] + box[3])
    # among state boxes containing the point, pick the one it sits deepest inside (boxes overlap at borders)
    hits = [(min(cx - b[0], b[1] - cx, cy - b[2], b[3] - cy), s) for s, b in STATE_BOUNDS.items()
            if b[0] <= cx <= b[1] and b[2] <= cy <= b[3]]
    if not hits:
        return None
    return region_label(REGION_OF_STATE[max(hits)[1]])


@st.cache_resource
def load_geometries():
    domains = {'Full CONUS': [-126.0, -66.0, 23.0, 50.0]}
    for _rname in REGIONS:
        domains[region_label(_rname)] = region_extent(_rname)
    cwa_geoms = None
    by_domain = {}   # dropdown name -> that office's own outline(s)
    wfo_state = {}   # dropdown name -> office's 2-letter state
    try:
        cwa_shapefile = "https://www.weather.gov/source/gis/Shapefiles/WSOM/w_18mr25.zip"
        reader = Reader(cwa_shapefile)
        records = list(reader.records())
        cwa_geoms = [rec.geometry for rec in records]
        parsed = {}
        for rec in records:
            wfo_id = rec.attributes.get('WFO', '').strip()
            if wfo_id:
                _key = f"{wfo_id} ({rec.attributes.get('NAME', 'WFO')})"
                by_domain.setdefault(_key, []).append(rec.geometry)
                _st = _state_from_attrs(rec.attributes)
                if _st:
                    wfo_state.setdefault(_key, _st)
                bounds = rec.geometry.bounds
                if len(bounds) == 4:
                    parsed[f"{wfo_id} ({rec.attributes.get('NAME', 'WFO')})"] = [
                        bounds[0] - 0.5, bounds[2] + 0.5,
                        bounds[1] - 0.5, bounds[3] + 0.5
                    ]
        domains.update(dict(sorted(parsed.items())))
    except Exception:
        domains.update({
            'SLC (Salt Lake City, UT)': [-116.5, -108.5, 36.5, 42.5],
            'GJT (Grand Junction, CO)': [-111.0, -105.0, 36.0, 41.5],
            'BOI (Boise, ID)': [-120.5, -114.0, 41.5, 46.0],
            'PIH (Pocatello, ID)': [-116.5, -110.5, 41.5, 45.5],
            'LKN (Elko, NV)': [-120.0, -113.5, 38.0, 42.5],
            'VEG (Las Vegas, NV)': [-119.0, -112.5, 34.0, 39.0]
        })
    return domains, cwa_geoms, by_domain, wfo_state


WFO_DOMAINS, _CWA_GEOMETRY_CACHE, _CWA_BY_DOMAIN, _WFO_STATE = load_geometries()

# --- Extra base-map layers: U.S. counties (Census cartographic boundaries) and two lakes ---
_NON_CONUS_STATEFP = {'02', '15', '60', '66', '69', '72', '78'}   # AK, HI, territories


@st.cache_resource(show_spinner=False)
def load_county_geometries(scale):
    """Census county outlines. scale '20m' (light, for Full CONUS) or '5m' (more detail, for CWA views)."""
    for year in (2024, 2023):
        url = f"https://www2.census.gov/geo/tiger/GENZ{year}/shp/cb_{year}_us_county_{scale}.zip"
        try:
            return [rec.geometry for rec in Reader(url).records()
                    if str(rec.attributes.get('STATEFP', '')) not in _NON_CONUS_STATEFP]
        except Exception:
            continue
    return []


@st.cache_resource(show_spinner=False)
def load_extra_lakes():
    """Great Salt Lake and Lake Okeechobee outlines (Natural Earth 10m lakes; only these two are kept)."""
    try:
        path = shpreader.natural_earth(resolution='10m', category='physical', name='lakes')
        keep = []
        for rec in shpreader.Reader(path).records():
            name = str(rec.attributes.get('name') or rec.attributes.get('NAME') or '').lower()
            if 'great salt' in name or 'okeechobee' in name:
                keep.append(rec.geometry)
        return keep
    except Exception:
        return []


def _near(geoms, lon_min, lon_max, lat_min, lat_max, pad=1.0):
    w, e, s, n = lon_min - pad, lon_max + pad, lat_min - pad, lat_max + pad
    return [g for g in geoms if g.bounds[0] < e and g.bounds[2] > w and g.bounds[1] < n and g.bounds[3] > s]



@st.cache_resource(show_spinner=False)
def _projected_grid_store():
    return {}


# SPEEDUP: room for the latest run + 6 past hours (was 4, so moving the slider evicted files and
# re-opened them), and the HRRR grid is projected once and reused for every file instead of per file.
@st.cache_resource(max_entries=4, show_spinner=False)   # [STREAMLIT-LIMIT] memory: open files
def get_cached_dataset_and_grid(file_path):
    """Opens the NetCDF once and pre-projects (lon, lat) -> native Lambert Conformal (x, y) meters."""
    # MEMORY: cache=False stops xarray from keeping every full-CONUS variable it has read in RAM
    ds = xr.open_dataset(file_path, engine='h5netcdf', cache=False).squeeze()
    lons = ds.coords['longitude'].values
    # SFCOA files store longitude as 0..360 (e.g. 248 for -112). Everything here that picks an area by longitude
    # (the per-area crop, barb spacing, "H" labels, hodograph points) uses -180..180, so convert. Projected x/y and
    # the derived fields (which use the dataset's own coordinates) are the same either way.
    lons = np.where(lons > 180.0, lons - 360.0, lons)
    lats = ds.coords['latitude'].values
    grid_key = (lons.shape, float(lons[0, 0]), float(lats[0, 0]), float(lons[-1, -1]), float(lats[-1, -1]))
    store = _projected_grid_store()
    if grid_key not in store:
        pts = PROJECTION.transform_points(ccrs.PlateCarree(), lons, lats)
        store[grid_key] = (pts[..., 0], pts[..., 1])
    x_proj, y_proj = store[grid_key]
    ds.attrs['_src'] = file_path          # lets the profile quantities computed for the whole grid be reused per area
    return ds, lons, lats, x_proj, y_proj


# SPEEDUP: crop the dataset itself to the sector BEFORE any calculation.
# Previously every derived field (metpy, divergence, smoothing, and the 3D DCAPE / 0-3km MLCAPE /
# P-type / SNSQ / DGZ fallbacks) ran on all ~1.9M CONUS points and was only cropped afterward
# for plotting. The crop is lazy, so only the sector's slice of each variable is read from disk.
DOMAIN_PAD_DEG = 3.0  # > the 1.5 deg plot pad + room for sigma=15 smoothing, so no edge artifacts in view

def _domain_slices(lons, lats, wfo):
    """(r0, r1, c0, c1) of the padded sector crop, or None for the whole grid."""
    if wfo == 'Full CONUS' or wfo not in WFO_DOMAINS:
        return None
    lon_min, lon_max, lat_min, lat_max = WFO_DOMAINS[wfo]
    p = DOMAIN_PAD_DEG
    mask = (lons >= lon_min - p) & (lons <= lon_max + p) & (lats >= lat_min - p) & (lats <= lat_max + p)
    if not np.any(mask):
        return None
    rows, cols = np.where(mask)
    return rows.min(), rows.max() + 1, cols.min(), cols.max() + 1


@st.cache_resource(max_entries=16, show_spinner=False)
def get_domain_dataset_and_grid(file_path, wfo):
    ds, lons, lats, x_proj, y_proj = get_cached_dataset_and_grid(file_path)
    sl = _domain_slices(lons, lats, wfo)
    if sl is None:
        return ds, lons, lats, x_proj, y_proj
    r0, r1, c0, c1 = sl

    y_dim, x_dim = ds['tmpk_2m'].dims[-2:]
    ds_c = ds.isel({y_dim: slice(r0, r1), x_dim: slice(c0, c1)}).copy(deep=False)
    ds_c.attrs = dict(ds.attrs, _src=file_path, _crop=(int(r0), int(r1), int(c0), int(c1)))
    return (ds_c, lons[r0:r1, c0:c1], lats[r0:r1, c0:c1],
            x_proj[r0:r1, c0:c1], y_proj[r0:r1, c0:c1])


# --- PARAMETERS DICTIONARY ---
PARAMETERS = {
    'Mean Sea Level Pressure (hPa)': {
        'var_name': 'pres_msl',
        'scale': 0.01,
        'color': 'gray',
        'contour_range': (950, 1060, 2),
        'title': 'Mean Sea Level Pressure (hPa)',
        'plot_type': 'contour'
    },
    'Surface Temp, Dewpoint, and PMSL': {
        'title': 'Surface Temp (°F), Dewpoint (°F), PMSL (hPa) & Wind',
        'plot_type': 'sfc_composite',
        # --- Matched to SPC's "Surface temp, dewpoint, and pmsl" map ---
        'ocean_color': 'none',                       # SPC leaves water white; keeps the hatching readable
        'mslp_levels': np.arange(900, 1080, 4),      # black solid, every 4 hPa
        'temp_levels': np.arange(-40, 125, 5),       # solid, every 5 F
        'temp_cold_max': 30, 'temp_mild_max': 55,    # <=30 purple | 35-55 goldenrod | >=60 red
        'temp_colors': ('#8c6acc', '#cc8604', '#fc0204'),
        'freeze_color': '#942eec',                   # bold 32 F line
        'dwpt_levels': np.arange(-40, 92, 4),        # blue dashed, every 4 F
        'dwpt_color': '#1c92fc',
        'dwpt_fill_levels': [56, 60, 64, 68, 72, 200],                         # hatched shading >= 56 F
        'dwpt_fill_colors': ['#04eeec', '#048a04', '#04ce04', '#7cfe04', '#fcd604'],
        'barb_color': '#8c4624',
        'smooth_sigma_km': 12.0,                     # light smoothing of 3-km HRRR noise for readability
    },
    'Mixing Ratio / Theta': {
        'title': 'Theta (K, Red) & Mixing Ratio (g/kg, Filled)',
        'plot_type': 'composite',
        'mr_levels': [7, 9, 11, 13, 15, 17, 20, 22],
        'mr_colors': ['#FCECE7', 'cyan', 'forestgreen', 'limegreen', 'greenyellow', 'gold', 'lightpink']
    },
    '10m Wind Speed (kt)': {
        'scale': 1.94384,
        'cmap': 'Purples',
        'contour_range': (0, 60, 5),
        'title': '10m Wind Speed (kt) & Barbs',
        'plot_type': 'filled'
    },
    '850mb Wind Speed (kt)': {
        'level': 850,
        'scale': 1.94384,
        'cmap': 'YlOrRd',
        'contour_range': (25, 80, 5),
        'title': '850mb Wind Speed (kt), Barbs, Temp (°C) & Heights (dam)',
        'plot_type': 'upper_air',
        'height_levels': np.arange(120, 165, 3),
        'temp_levels': np.arange(-20, 35, 2),
        'temp_dynamic_color': True
    },
    '700mb Wind Speed (kt)': {
        'level': 700,
        'scale': 1.94384,
        'cmap': 'Greens',
        'contour_range': (70, 101, 10),
        'title': '700mb Wind Barbs, Temp (°C), Heights (dam) & 700-500mb Mean RH >= 70%',
        'plot_type': 'upper_air',
        'height_levels': np.arange(270, 330, 3),
        'temp_levels': np.arange(-30, 20, 2),
        'temp_dynamic_color': True,
        'plot_rh': True
    },
    '500mb Wind Speed (kt)': {
        'level': 500,
        'scale': 1.94384,
        'cmap': 'YlOrRd',
        'contour_range': (40, 120, 5),
        'title': '500mb Wind Speed (kt), Barbs, Temp (°C) & Heights (dam)',
        'plot_type': 'upper_air',
        'height_levels': np.arange(500, 610, 6),
        'temp_levels': np.arange(-40, 10, 2),
        'temp_dynamic_color': False
    },
    '300mb Wind Speed (kt)': {
        'level': 300,
        'scale': 1.94384,
        'cmap': 'cool',
        'contour_range': (60, 150, 5),
        'title': '300mb Wind Speed (kt), Barbs, Heights (dam) & Divergence (1e-5/s)',
        'plot_type': 'upper_air',
        'height_levels': np.arange(804, 1150, 12),
        'plot_divergence': True,
        'div_levels': np.arange(2, 12, 2)
    },
    'MSLP, Theta-E, & Wind': {
        'title': 'MSLP (hPa), Theta-E (K) & 10m Wind',
        'plot_type': 'theta_e_composite',
        # --- Matched to SPC's "MSLP, Theta-E, Sfc Wind" map ---
        'ocean_color': 'none',
        'mslp_levels': np.arange(900, 1080, 2),      # black solid, every 2 hPa
        'te_levels': np.arange(230, 392, 2),         # dashed, every 2 K (old range stopped at 340 K)
        # color by value: <=322 blue | 324-334 green | 336-346 orange | >=348 red
        'te_color_breaks': [(322, '#1c92fc'), (334, '#04ce04'), (346, '#fc7e04'), (9999, '#cc0204')],
        'barb_color': '#cc8604',
        'smooth_sigma_km': 12.0,
    },
    'Moisture Convergence & Mixing Ratio': {
        'title': 'Moisture Convergence, Mixing Ratio (g/kg) & 10m Wind',
        'plot_type': 'moisture_convergence',
        'mr_levels': [7, 9, 11, 13, 15, 17, 20, 22],
        'mr_colors': ['#FCECE7', 'cyan', 'forestgreen', 'limegreen', 'greenyellow', 'gold', 'lightpink'],
        'mconv_levels': np.arange(5, 35, 5)
    },
    'Surface-Based CAPE & CIN': {
        'title': 'Surface-Based CAPE (J/kg) & CIN (J/kg)',
        'plot_type': 'cape_cin',
        'var_name_cape': 'sb_cape',
        'var_name_cin': 'sb_cinh',
        'cape_levels': [100] + list(np.arange(250, 7250, 250)),
        'cape_colors': 'red',
        'cin_levels': [25, 100, 5000],
        'cin_colors': ['lightblue', 'darkblue'],
        'smoothing': 1.5
    },
    '100mb Mixed-Layer CAPE & CIN': {
        'title': '100mb Mixed-Layer CAPE (J/kg) & CIN (J/kg)',
        'plot_type': 'cape_cin',
        'var_name_cape': 'ml_cape',
        'var_name_cin': 'ml_cinh',
        'cape_levels': [100] + list(np.arange(250, 7250, 250)),
        'cape_colors': 'red',
        'cin_levels': [25, 100, 5000],
        'cin_colors': ['lightblue', 'darkblue'],
        'smoothing': 1.5
    },
    'Downdraft CAPE & DCIN': {
        'title': 'Downdraft CAPE (J/kg) & DCIN (J/kg)',
        'plot_type': 'cape_cin',
        'var_name_cape': 'dcape',
        'var_name_cin': 'dcinh',
        'cape_levels': list(np.arange(200, 4000, 200)),
        'cape_dynamic_colors': True,
        'cin_levels': [25, 100, 5000],
        'cin_colors': ['lightblue', 'darkblue'],
        'smoothing': 1.5
    },
    'Mid-Level Lapse Rate (700-500mb)': {
        'title': '700-500mb Lapse Rate (°C/km)',
        'plot_type': 'custom_contour',
        'var_name': 'lapse_rate_700_500hPa',
        'scale': 1.0,
        'levels': list(np.arange(5.5, 12.0, 0.5)),
        'colors': ['blue', 'green', 'green'] + _lr_grad,
        'linestyles': ['dashed'] + ['solid'] * 12,
        'label_fmt': '%g',
        'smoothing': 2.0,
        'smooth_sigma_km': 6.0, 'smooth_sigma_km_conus': 18.0
    },
    'Low-Level Lapse Rate (0-3km)': {
        'title': '0-3km Lapse Rate (°C/km)',
        'plot_type': 'custom_contour',
        'var_name': 'lapse_rate_0_3km',
        'scale': 1.0,
        'levels': list(np.arange(5.5, 12.0, 0.5)),
        'colors': ['blue', 'green', 'green'] + _lr_grad,
        'linestyles': ['dashed'] + ['solid'] * 12,
        'label_fmt': '%g',
        'smoothing': 2.0,
        'smooth_sigma_km': 6.0, 'smooth_sigma_km_conus': 18.0
    },
    '100mb Mixed-Layer LCL Height (m)': {
        'title': '100mb Mixed-Layer LCL Height (m AGL)',
        'plot_type': 'custom_contour',
        'var_name': 'ml_lcl_hght_agl',
        'scale': 1.0,
        'levels': [500, 750, 1000, 1250, 1500, 1750, 2000, 2500, 3000, 3500, 4000],
        'colors': _lcl_green_grad + ['black'] * 7,
        'linestyles': 'solid',
        'label_fmt': '%d',
        'smoothing': 2.0,
        'smooth_sigma_km': 6.0, 'smooth_sigma_km_conus': 18.0
    },
    'Effective Bulk Shear (kt)': {
        'title': 'Effective Bulk Shear (kt) & Vectors',
        'plot_type': 'shear',
        'var_u': 'effective_shear_u',
        'var_v': 'effective_shear_v',
        'scale': 1.94384,
        'levels': list(np.arange(20, 105, 5)),
        'colors': ['#004c99'] * 17,
        'linestyles': ['dotted'] + ['solid'] * 16,
        'linewidths': [0.8] + [0.9] * 3 + [1.8] * 13,
        'smoothing': 1.0
    },
    'Surface - 1km Shear (kt)': {
        'title': '0-1km Bulk Shear (kt) & Vectors',
        'plot_type': 'shear',
        'var_u': 'shear_0_1km_u',
        'var_v': 'shear_0_1km_v',
        'scale': 1.94384,
        'levels': list(np.arange(10, 55, 5)),
        'colors': ['#0099ff'] * 2 + ['#004488'] * 7,
        'linestyles': 'solid',
        'linewidths': [0.9] * 2 + [1.8] * 7,
        'smoothing': 2.0
    },
    'Surface - 3km Shear (kt)': {
        'title': '0-3km Bulk Shear (kt) & Vectors',
        'plot_type': 'shear',
        'var_u': 'shear_0_3km_u',
        'var_v': 'shear_0_3km_v',
        'scale': 1.94384,
        'levels': list(np.arange(20, 75, 5)),
        'colors': ['#0099ff'] * 2 + ['#004488'] * 9,
        'linestyles': 'solid',
        'linewidths': [0.9] * 2 + [1.8] * 9,
        'smoothing': 2.0
    },
    'Surface - 6km Shear (kt)': {
        'title': '0-6km Bulk Shear (kt) & Vectors',
        'plot_type': 'shear',
        'var_u': 'shear_0_6km_u',
        'var_v': 'shear_0_6km_v',
        'scale': 1.94384,
        'levels': [25, 30, 40, 50, 60, 70, 80, 90],
        'colors': ['#0099ff'] + ['#0077ee'] * 2 + ['#004488'] * 5,
        'linestyles': ['dashed'] + ['solid'] * 7,
        'linewidths': [0.9] + [1.2] * 2 + [1.8] * 5,
        'smoothing': 2.0
    },
    'Surface - 8km Shear (kt)': {
        'title': '0-8km Bulk Shear (kt) & Vectors',
        'plot_type': 'shear',
        'var_u': 'shear_0_8km_u',
        'var_v': 'shear_0_8km_v',
        'scale': 1.94384,
        'levels': list(np.arange(40, 130, 10)),
        'colors': ['#0088ff'] * 2 + ['#004488'] * 7,
        'linestyles': 'solid',
        'linewidths': [1.0] * 2 + [1.8] * 7,
        'smoothing': 2.0
    },
    'Effective SRH & Inflow Base': {
        'title': 'Eff. Inflow Base (fill, m AGL), ESRH (m²/s²) & Storm Motion (kt)',
        'plot_type': 'esrh_composite',
        'var_srh': 'srh_eff',
        'var_eil_base': 'eil_bottom_hght_agl',
        'var_u': 'supercell_right_mover_u',
        'var_v': 'supercell_right_mover_v',
        'srh_levels': [25, 50, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000],
        'srh_colors': ['#0088ff', '#0088ff', '#0077ee'] + ['#004488'] * 9,
        'srh_linestyles': ['dotted'] + ['solid'] * 11,
        'srh_linewidths': [0.9, 0.9, 1.1] + [1.9] * 9,
        'eil_levels': [10, 250, 1000, 6000],
        'eil_colors': ['#f9a8a8', '#e84848', '#cc0000'],
        'smoothing': 1.5
    },
    'Sfc-500m SRH & Inflow Base': {
        'title': 'Eff. Inflow Base (fill, m AGL), 0-500m SRH (m²/s²) & Storm Motion (kt)',
        'plot_type': 'esrh_composite',
        'plot_eil': True,
        'var_srh': ['srh_0_500m', 'esrh_0_500m'],
        'var_eil_base': 'eil_bottom_hght_agl',
        'var_u': 'supercell_right_mover_u',
        'var_v': 'supercell_right_mover_v',
        'srh_levels': [25, 50, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000],
        'srh_colors': ['#0088ff', '#0088ff'] + ['#004488'] * 10,
        'srh_linestyles': ['dotted'] + ['solid'] * 11,
        'srh_linewidths': [0.9, 0.9] + [1.9] * 10,
        'eil_levels': [10, 25, 100, 6000],
        'eil_colors': ['#f9a8a8', '#e84848', '#cc0000'],
        'eil_ticks': [25, 100],
        'eil_ticklabels': ['25', '100'],
        'smoothing': 1.5
    },
    'Sfc-1km SRH & Inflow Base': {
        'title': 'Eff. Inflow Base (fill, m AGL), 0-1km SRH (m²/s²) & Storm Motion (kt)',
        'plot_type': 'esrh_composite',
        'plot_eil': True,
        'var_srh': 'srh_0_1km',
        'var_eil_base': 'eil_bottom_hght_agl',
        'var_u': 'supercell_right_mover_u',
        'var_v': 'supercell_right_mover_v',
        'srh_levels': [50, 100, 150, 200, 300, 400, 500, 600, 700, 800, 900, 1000],
        'srh_colors': ['#0088ff', '#0088ff', '#0066dd'] + ['#0055cc'] * 9,
        'srh_linestyles': 'solid',
        'srh_linewidths': [0.9, 0.9, 1.4] + [1.9] * 9,
        'eil_levels': [10, 250, 1000, 6000],
        'eil_colors': ['#f9a8a8', '#e84848', '#cc0000'],
        'smoothing': 1.5
    },
    'Sfc-3km SRH & Inflow Base': {
        'title': '0-3km SRH (m²/s²) & Bunkers Storm Motion (kt)',
        'plot_type': 'esrh_composite',
        'plot_eil': False,
        'var_srh': 'srh_0_3km',
        'var_u': 'supercell_right_mover_u',
        'var_v': 'supercell_right_mover_v',
        'srh_levels': list(np.arange(100, 1250, 50)),
        'srh_colors': ['#0088ff', '#0088ff', '#0066dd', '#0066dd'] + ['#004488'] * 19,
        'srh_linestyles': 'solid',
        'srh_linewidths': [0.9, 0.9, 1.4, 1.4] + [1.9] * 19,
        'smoothing': 1.5
    },
    'Surface - 2km SR Winds': {
        'title': '0-2km Storm-Relative Winds (kt)',
        'plot_type': 'shear',
        'var_u': ['srw_0_2km_u', 'sr_wind_0_2km_u', 'storm_rel_wind_0_2km_u', 'srw_0_2_u'],
        'var_v': ['srw_0_2km_v', 'sr_wind_0_2km_v', 'storm_rel_wind_0_2km_v', 'srw_0_2_v'],
        'srw_layer_m': (0, 2000),
        'scale': 1.94384,
        'levels': list(np.arange(15, 105, 5)),
        'colors': ['#0099ff'] + ['#004488'] * 17,
        'linestyles': 'solid',
        'linewidths': [0.9] + [1.7] * 17,
        'smoothing': 2.0
    },
    '4 - 6km SR Winds': {
        'title': '4-6km (Mid-Level) Storm-Relative Winds (kt)',
        'plot_type': 'shear',
        'var_u': ['srw_4_6km_u', 'sr_wind_4_6km_u', 'storm_rel_wind_4_6km_u', 'srw_4_6_u'],
        'var_v': ['srw_4_6km_v', 'sr_wind_4_6km_v', 'storm_rel_wind_4_6km_v', 'srw_4_6_v'],
        'srw_layer_m': (4000, 6000),
        'scale': 1.94384,
        'levels': list(np.arange(15, 105, 5)),
        'colors': ['#0099ff'] + ['#004488'] * 17,
        'linestyles': 'solid',
        'linewidths': [0.9] + [1.7] * 17,
        'smoothing': 2.0
    },
    '9 - 11km SR Winds': {
        'title': '9-11km (Upper-Level) Storm-Relative Winds (kt)',
        'plot_type': 'shear',
        'var_u': ['srw_9_11km_u', 'sr_wind_9_11km_u', 'storm_rel_wind_9_11km_u', 'srw_9_11_u'],
        'var_v': ['srw_9_11km_v', 'sr_wind_9_11km_v', 'storm_rel_wind_9_11km_v', 'srw_9_11_v'],
        'srw_layer_m': (9000, 11000),
        'scale': 1.94384,
        'levels': [15, 20] + list(np.arange(30, 150, 10)),
        'colors': ['#0099ff'] + ['#0077ee'] * 3 + ['#004488'] * 10,
        'linestyles': 'solid',
        'linewidths': [0.9] + [1.3] * 3 + [1.7] * 10,
        'smoothing': 2.0
    },
    'Supercell Composite (Right-Moving)': {
        'title': 'Supercell Composite Parameter (Eff. Layer w/ muCIN) & Bunkers Storm Motion (kt)',
        'plot_type': 'composite_index',
        'var_index': ['scp_eff', 'scp', 'supercell_composite_eff', 'supercell_composite'],
        'fallback_type': 'scp_right',
        'levels': [0.5, 1, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 25, 30, 35, 40, 45, 50],
        'colors': ['#0099ff', '#0088ff'] + ['#0066dd'] * 3 + ['#004488'] * 13,
        'linestyles': ['dashed'] + ['solid'] * 17,
        'linewidths': [0.9, 1.0] + [1.4] * 3 + [1.9] * 13,
        'cin_var': ['mu_cinh', 'mucin'],
        'cin_levels': [40, 80, 120, 160, 5000],
        'cin_colors': ['#f9c6c6', '#f08080', '#d63030', '#800000'],
        'cin_ticks': [40, 80, 120, 160],
        'cin_ticklabels': ['40', '80', '120', '160'],
        'cin_label': 'MUCIN (J/kg)',
        'wind_u': 'supercell_right_mover_u',
        'wind_v': 'supercell_right_mover_v',
        'smoothing': 1.5
    },
    'Supercell Composite (Left-Moving)': {
        'title': 'Left-Moving Supercell Composite (Eff. Layer w/ muCIN) & Bunkers Left Motion (kt)',
        'plot_type': 'composite_index',
        'var_index': ['scp_eff_left', 'scp_left', 'supercell_composite_left', 'left_scp'],
        'fallback_type': 'scp_left',
        'levels': [-50, -45, -40, -35, -30, -25, -20, -18, -16, -14, -12, -10, -8, -6, -4, -2, -1, -0.5],
        'colors': ['#004488'] * 13 + ['#0066dd'] * 3 + ['#0088ff', '#0099ff'],
        'linestyles': ['solid'] * 17 + ['dashed'],
        'linewidths': [1.9] * 13 + [1.4] * 3 + [1.0, 0.9],
        'cin_var': ['mu_cinh', 'mucin'],
        'cin_levels': [40, 80, 120, 160, 5000],
        'cin_colors': ['#f9c6c6', '#f08080', '#d63030', '#800000'],
        'cin_ticks': [40, 80, 120, 160],
        'cin_ticklabels': ['40', '80', '120', '160'],
        'cin_label': 'MUCIN (J/kg)',
        'wind_u': 'supercell_left_mover_u',
        'wind_v': 'supercell_left_mover_v',
        'smoothing': 1.5
    },
    'Significant Tornado Parameter (Fixed Layer)': {
        'title': 'Significant Tornado Parameter (Fixed Layer) & SBCIN (J/kg)',
        'plot_type': 'composite_index',
        'var_index': ['stp_fixed', 'stp_fix', 'sig_tor_fixed', 'stp'],
        'fallback_type': 'stp_fixed',
        'levels': [0.5] + list(range(1, 17)) + list(range(18, 32, 2)),
        'colors': ['#ff8c00', '#ff8c00'] + ['#e60000'] * 3 + ['#990033'] * 19,
        'linestyles': ['dashed'] + ['solid'] * 23,
        'linewidths': [1.1, 1.4] + [1.7] * 3 + [2.0] * 19,
        'cin_var': ['sb_cinh', 'sbcin'],
        'cin_levels': [25, 100, 5000],
        'cin_colors': ['#00ffff', '#00aaff'],
        'cin_ticks': [25, 100],
        'cin_ticklabels': ['25', '100'],
        'cin_label': 'SBCIN (J/kg)',
        'smoothing': 1.5
    },
    'Significant Tornado Parameter (Effective Layer)': {
        'title': 'Significant Tornado Parameter (Effective Layer) & MLCIN (J/kg)',
        'plot_type': 'composite_index',
        'var_index': ['stp_eff', 'sig_tor_eff', 'stp_effective'],
        'fallback_type': 'stp_eff',
        'levels': [0.5] + list(range(1, 17)) + list(range(18, 32, 2)),
        'colors': ['#ff8c00', '#ff8c00'] + ['#e60000'] * 3 + ['#990033'] * 19,
        'linestyles': ['dashed'] + ['solid'] * 23,
        'linewidths': [1.1, 1.4] + [1.7] * 3 + [2.0] * 19,
        'cin_var': ['ml_cinh', 'mlcin'],
        'cin_levels': [25, 100, 5000],
        'cin_colors': ['#00ffff', '#00aaff'],
        'cin_ticks': [25, 100],
        'cin_ticklabels': ['25', '100'],
        'cin_label': 'MLCIN (J/kg)',
        'smoothing': 1.5
    },
    'Significant Tornado Parameter (0-500m SRH)': {
        'title': 'Significant Tornado Parameter (0-500m SRH, Eff. Layer) & MLCIN (J/kg)',
        'plot_type': 'composite_index',
        'var_index': ['stp_0_500m', 'stp_500m', 'stp_eff_500m', 'stp_0_500'],
        'fallback_type': 'stp_500m',
        'levels': [0.25, 0.5] + list(range(1, 13)),
        'colors': ['#ff8c00'] * 3 + ['#e60000'] * 3 + ['#990033'] * 8,
        'linestyles': ['dashed', 'dashed'] + ['solid'] * 12,
        'linewidths': [1.1, 1.1, 1.4] + [1.7] * 3 + [2.0] * 8,
        'cin_var': ['ml_cinh', 'mlcin'],
        'cin_levels': [25, 100, 5000],
        'cin_colors': ['#00ffff', '#00aaff'],
        'cin_ticks': [25, 100],
        'cin_ticklabels': ['25', '100'],
        'cin_label': 'MLCIN (J/kg)',
        'smoothing': 1.5
    },
    'Conditional SigTor Prob. (Eqn. 1)': {
        'title': 'Conditional Probability of Significant Tornado (Eqn 1 - mlcape;shr6;srh1;mlcin) (%)',
        'plot_type': 'composite_index',
        'var_index': ['cond_prob_sigtor_1', 'cprob_sigtor_1', 'sigtor_prob_1', 'prob_sigtor_1'],
        'fallback_type': 'cprob_1',
        'is_percent': True,
        'levels': [10, 20, 30, 40, 50, 60, 70, 80, 90],
        'colors': ['black'] * 9,
        'linestyles': 'solid',
        'linewidths': [0.9, 1.3, 1.9, 1.9, 1.9, 1.0, 1.0, 1.0, 1.0],
        'smoothing': 2.0
    },
    'Conditional SigTor Prob. (Eqn. 2)': {
        'title': 'Conditional Probability of Significant Tornado (Eqn 2 - mlcape;shr6;shr1;mlcin) (%)',
        'plot_type': 'composite_index',
        'var_index': ['cond_prob_sigtor_2', 'cprob_sigtor_2', 'sigtor_prob_2', 'prob_sigtor_2'],
        'fallback_type': 'cprob_2',
        'is_percent': True,
        'levels': [10, 20, 30, 40, 50, 60, 70, 80, 90],
        'colors': ['black'] * 9,
        'linestyles': 'solid',
        'linewidths': [0.9, 1.3, 1.9, 1.9, 1.9, 1.0, 1.0, 1.0, 1.0],
        'smoothing': 2.0
    },
    'Non-Supercell Tornado Parameter': {
        'title': 'Non-Supercell Tornado Parameter',
        'plot_type': 'composite_index',
        'var_index': ['nstp', 'nst', 'nonsupercell_tor', 'non_supercell_tor'],
        'fallback_type': 'nstp',
        'levels': [0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10],
        'colors': ['#ff8c00'] * 3 + ['#e60000'] * 7,
        'linestyles': 'solid',
        'linewidths': [1.2] * 3 + [1.6] * 7,
        'smoothing': 1.5
    },
    'Violent Tornado Parameter': {
        'title': 'Violent Tornado Parameter & MLCIN (J/kg)',
        'plot_type': 'composite_index',
        'var_index': ['vtp', 'violent_tor', 'violent_tornado'],
        'fallback_type': 'vtp',
        'levels': [0.25, 0.5, 1, 2, 3] + list(range(4, 16)),
        'colors': ['#ff8c00'] * 3 + ['#e60000'] * 3 + ['#990033'] * 11,
        'linestyles': ['dashed', 'dashed'] + ['solid'] * 15,
        'linewidths': [1.1, 1.1, 1.4] + [1.7] * 3 + [2.0] * 11,
        'cin_var': ['ml_cinh', 'mlcin'],
        'cin_levels': [25, 100, 5000],
        'cin_colors': ['#00ffff', '#00aaff'],
        'cin_ticks': [25, 100],
        'cin_ticklabels': ['25', '100'],
        'cin_label': 'MLCIN (J/kg)',
        'smoothing': 1.5
    },
    'Significant Hail Parameter': {
        'title': 'Significant Hail Parameter (SHIP)',
        'plot_type': 'composite_index',
        'var_index': ['shp', 'ship', 'sig_hail', 'significant_hail'],
        'fallback_type': 'ship',
        'levels': [0.5, 1, 1.5] + list(range(2, 11)),
        'colors': ['#8b4513', '#e68a00', '#e69900'] + _ship_grad,
        'linestyles': ['dashed'] + ['solid'] * 11,
        'linewidths': [0.9, 1.1, 1.2] + [1.6] * 9,
        'smoothing': 1.5
    },
    'SARS Hail Size (in)': {
        'title': 'SARS Hail Size (in)',
        'plot_type': 'composite_index',
        'var_index': ['sars_hail_size', 'sars_size', 'hail_size_sars'],
        'fallback_type': 'sars_size',
        'no_contours': True,
        'fill_self': True,
        'cin_levels': [0.75, 1.00, 1.75, 2.00, 2.50, 2.75, 3.00, 4.00, 10.0],
        'cin_colors': ['#ffffff00', '#ffff00', '#ff0000', '#0000e6', '#1e90ff', '#00bfff', '#00ffff', '#fce4ec'],
        'cin_alpha': 0.85,
        'cin_ticks': [0.75, 1.00, 1.75, 2.00, 2.50, 2.75, 3.00, 4.00],
        'cin_ticklabels': ['0.75', '1.00', '1.75', '2.00', '2.50', '2.75', '3.00', '4.00'],
        'cin_label': 'SARS Hail Size (in)',
        'smoothing': 1.0
    },
    'SARS Sig. Hail Percentage': {
        'title': 'SARS Significant Hail Percentage (%)',
        'plot_type': 'composite_index',
        'var_index': ['sars_sig_hail_prob', 'sars_prob_sig_hail', 'sars_sig_hail'],
        'fallback_type': 'sars_sig_pct',
        'is_percent': True,
        'levels': [10, 20, 30, 40, 50, 60, 70, 80, 90],
        'colors': ['black'] * 9,
        'linestyles': 'solid',
        'linewidths': [0.9, 0.9, 1.2, 1.2, 1.7, 1.7, 1.7, 1.7, 1.7],
        'fill_self': True,
        'cin_levels': [50, 60, 70, 80, 90, 105],
        'cin_colors': ['#008000', '#66ff00', '#ccff00', '#ffcc00', '#cc0000'],
        'cin_alpha': 0.85,
        'cin_ticks': [50, 60, 70, 80, 90, 100],
        'cin_ticklabels': ['50', '60', '70', '80', '90', '100'],
        'cin_label': 'SARS Sig. Hail Percentage (%)',
        'smoothing': 1.5
    },
    'Large Hail Parameter': {
        'title': 'Large Hail Parameter (LHP)',
        'plot_type': 'composite_index',
        'var_index': ['lhp', 'large_hail', 'large_hail_param'],
        'fallback_type': 'lhp',
        'levels': list(range(2, 28, 2)),
        'colors': ['#b8860b', '#cc7a00', '#e69900', '#ffcc00', '#ffe600'] + _lhp_grad,
        'linestyles': ['dashed'] + ['solid'] * 12,
        'linewidths': [0.9, 1.1, 1.2, 1.3, 1.4] + [1.7] * 8,
        'smoothing': 1.5
    },
    'Derecho Composite': {
        'title': 'Derecho Composite Parameter (DCP)',
        'plot_type': 'composite_index',
        'var_index': ['dcp', 'derecho_composite', 'derecho'],
        'fallback_type': 'dcp',
        'levels': list(range(1, 21)),
        'colors': ['#ff8c00'] + ['#e63900'] * 19,
        'linestyles': 'solid',
        'linewidths': [1.0] + [1.8] * 19,
        'smoothing': 1.5
    },
    'Craven Brooks Significant Severe': {
        'title': 'Craven-Brooks Significant Severe (x1000 m³/s³)',
        'plot_type': 'composite_index',
        'var_index': ['craven_sigsig', 'cbsigsvr', 'craven_brooks', 'sigsig'],
        'fallback_type': 'craven_sigsig',
        'levels': [5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100],
        'colors': ['#0033ff'] * 3 + ['#ff00ff'] * 2 + ['#ff0000'] * 8,
        'linestyles': 'solid',
        'linewidths': [0.9] * 3 + [1.1] * 2 + [1.8] * 8,
        'fill_self': True,
        'cin_levels': [30, 1000],
        'cin_colors': ['#d2b48c'],
        'cin_alpha': 0.32,
        'cin_ticks': [30],
        'cin_ticklabels': ['> 30'],
        'cin_label': 'Craven-Brooks SigSvr (> 30k m³/s³)',
        'smoothing': 1.5
    },
    'Bulk Richardson Number': {
        'title': 'Bulk Richardson Number (BRN, based on MLCAPE)',
        'plot_type': 'composite_index',
        'var_index': ['brn', 'bulk_rich', 'bulk_richardson'],
        'fallback_type': 'brn',
        'levels': [5, 10, 15, 20, 30, 40, 50, 60, 70, 80, 100, 120, 140],
        'colors': ['#b8860b', '#ff0000'] + ['#ff00ff'] * 5 + ['#ff0000'] * 3 + ['#b8860b'] * 3,
        'linestyles': ['dashed'] + ['solid'] * 9 + ['dashed'] * 3,
        'linewidths': [1.1, 1.4] + [1.2] * 5 + [1.4] * 3 + [1.1] * 3,
        'fill_self': True,
        'cin_levels': [10, 50],
        'cin_colors': ['#ff99cc'],
        'cin_alpha': 0.45,
        'cin_ticks': [10, 50],
        'cin_ticklabels': ['10', '50'],
        'cin_label': 'BRN Supercell Regime (10 - 50)',
        'smoothing': 1.5
    },
    'MCS Maintenance': {
        'title': 'MCS Maintenance Probability (%)',
        'plot_type': 'composite_index',
        'var_index': ['mcsm', 'mcs_maint', 'mcs_maintenance'],
        'fallback_type': 'mcsm',
        'levels': list(range(10, 110, 10)),
        'colors': ['#cc8400'] * 4 + ['#ff0000'] * 6,
        'linestyles': 'solid',
        'linewidths': [1.0] * 4 + [1.7] * 6,
        'smoothing': 2.0
    },
    'Microburst Composite': {
        'title': 'Microburst Composite Parameter',
        'plot_type': 'composite_index',
        'var_index': ['mbcp', 'microburst', 'microburst_composite'],
        'fallback_type': 'mbcp',
        'levels': list(range(1, 11)),
        'colors': ['#8b5a2b'] + ['#e68a00'] * 3 + ['#e60000'] * 6,
        'linestyles': ['dashed'] + ['solid'] * 9,
        'linewidths': [1.0] + [1.1] * 3 + [1.3] * 3 + [2.0] * 3,
        'smoothing': 1.5
    },
    'Enhanced Stretching Potential': {
        'title': 'Enhanced Stretching Potential (ESP)',
        'plot_type': 'composite_index',
        'var_index': ['esp', 'enhanced_stretching'],
        'fallback_type': 'esp',
        'levels': [0.5, 1, 1.5] + list(range(2, 16)),
        'colors': ['#ff8c00', '#ff8c00', '#ff6600'] + ['#e60000'] * 14,
        'linestyles': ['dashed'] + ['solid'] * 16,
        'linewidths': [1.0, 1.1, 1.2] + [1.8] * 14,
        'smoothing': 1.5
    },
    'Sfc - 1km EHI': {
        'title': '0-1km Energy Helicity Index (EHI)',
        'plot_type': 'composite_index',
        'var_index': ['ehi_0_1km', 'ehi1', 'ehi_1km'],
        'fallback_type': 'ehi1',
        'levels': [0.5] + list(range(1, 11)),
        'colors': ['#008000'] + _ehi_grad,
        'linestyles': ['dashed'] + ['solid'] * 10,
        'linewidths': [1.1] + [1.5] * 10,
        'smoothing': 1.5
    },
    'Sfc - 3km EHI': {
        'title': '0-3km Energy Helicity Index (EHI)',
        'plot_type': 'composite_index',
        'var_index': ['ehi_0_3km', 'ehi3', 'ehi_3km'],
        'fallback_type': 'ehi3',
        'levels': [0.5] + list(range(1, 11)),
        'colors': ['#008000'] + _ehi_grad,
        'linestyles': ['dashed'] + ['solid'] * 10,
        'linewidths': [1.1] + [1.5] * 10,
        'smoothing': 1.5
    },
    'Sfc - 3km VGP': {
        'title': '0-3km Vorticity Generation Parameter (VGP) & 0-3km Shear Vectors (kt)',
        'plot_type': 'composite_index',
        'var_index': ['vgp_0_3km', 'vgp3', 'vgp', 'vgp_3km'],
        'fallback_type': 'vgp3',
        'levels': [round(x, 1) for x in np.arange(0.1, 1.1, 0.1)],
        'colors': ['#0077ee'] * 10,
        'linestyles': 'solid',
        'linewidths': [1.4] * 10,
        'wind_u': 'shear_0_3km_u',
        'wind_v': 'shear_0_3km_v',
        'smoothing': 2.0
    },
    'Sfc Vorticity / Sfc - 3km MLCAPE': {
        'title': '0-3km MLCAPE (J/kg, Red), Surface Vorticity (1e-5/s, Blue) & 10m Wind (kt)',
        'plot_type': 'vort_mlcape3',
        'vort_levels': list(range(1, 26)),
        'cape3_levels': list(np.arange(25, 310, 15)),
        'cape3_colors': ['#ff6666'] + ['#e60000'] * 18,
        'cape3_linewidths': [1.0] + [1.6] * 18,
        'vort_smoothing': 4.0,
        'cape_smoothing': 1.5
    },
    'Precipitable Water (in)': {
        'title': 'Precipitable Water (in)',
        'plot_type': 'moisture_field',
        'var_field': ['pwat', 'pwat_400mb', 'precip_water', 'pw'],
        'fallback_type': 'pwat',
        'levels': list(np.round(np.arange(0.1, 3.1, 0.1), 1)),
        'contour_color': 'black',
        'contour_width': 0.95,
        'fill_levels': [1.0, 1.5, 2.0, 5.0],
        'fill_colors': ['#7cfc00', '#00cc00', '#008000'],
        'fill_alpha': 0.55,
        'fill_ticks': [1.0, 1.5, 2.0],
        'fill_ticklabels': ['1.0', '1.5', '2.0'],
        'fill_label': 'Precipitable Water (in)',
        'smoothing': 1.5
    },
    # SPC's "850mb Moisture Transport": wind speed (m/s) x mixing ratio (g/g) x 100, so 20 m/s with 12 g/kg = 24
    # (SPC help: the first pink shade). Fill + vectors, 850mb heights (m, black), 850mb theta-e (K, dashed green).
    '850mb Moisture Transport': {
        'title': '850mb Moisture Transport (fill & vectors), Heights (m, black) & Theta-E (K, dashed green)',
        'plot_type': 'mtrans_850',
        'level': 850,
        'fill_levels': [10, 15, 20, 25, 30, 500],
        'fill_colors': ['#7cfe04', '#04ce04', '#f47c7c', '#e42c2c', '#b40404'],
        'fill_label': '850mb Moisture Transport (m/s x g/g x 100)',
        'height_levels': list(range(600, 2001, 24)),
        'theta_e_levels': list(range(250, 381, 5)),
        'theta_e_color': '#048a04',
        'vector_color': '#8c0204',
        'smooth_sigma_km': 12.0,                  # fill and vectors
        'smooth_sigma_km_conus': 36.0,
        # heights 18/36/54 km (office/region/CONUS), like the MSLP lines; theta-e 12/24/36 km like the other surface
        # and moisture fields (Dec 19: both were 30/45/60 km, which blurred 850mb fronts and theta-e ridges away)
        'line_smooth_km': 18.0,
        'line_smooth_km_conus': 54.0,
        'theta_e_smooth_km': 12.0,
        'theta_e_smooth_km_conus': 36.0,
    },
    '100mb Mean Mixing Ratio': {
        'title': '100mb Mean Mixing Ratio (g/kg) & Surface Streamlines',
        'plot_type': 'moisture_field',
        'var_field': ['mixr_mean_100hPa', 'mixr_100mb', 'ml_mixr', 'mean_mixr_100mb', 'mixr_mean_100mb'],
        'fallback_type': 'ml_mixr',
        'levels': [6, 8, 10, 12, 14, 16, 18, 20],
        'contour_color': 'black',
        'contour_width': 1.35,
        'fill_levels': [10, 12, 14, 16, 18, 30],
        'fill_colors': ['#7cfc00', '#00cc00', '#008000', '#ffff00', '#ffcc00'],
        'fill_alpha': 0.65,
        'fill_ticks': [10, 12, 14, 16, 18],
        'fill_ticklabels': ['10', '12', '14', '16', '18'],
        'fill_label': '100mb Mean Mixing Ratio (g/kg)',
        'vector_mode': 'streamlines_sfc',
        'smoothing': 1.5
    },
    'Precipitation Type': {
        'title': 'Precipitation Type (0=RA 1=ZL-/ZR 2=ZR 3=ZR/IP 4=IP- 5=IP 6=IP/SN 7=SN- 8=SN 9=SN+ 10=Uk)',
        'plot_type': 'winter_ptype',
    },
    'Lake Effect Snow 1': {
        'title': 'Boundary-Layer RH (fill, %), Sfc-850mb Temp Diff (°C, Orange) & SBCAPE (J/kg, Red)',
        'plot_type': 'les1',
        'rh_levels': [70, 75, 80, 85, 90, 95],
        'rh_fill_levels': [70, 80, 90, 105],
        'rh_fill_colors': ['#7cfc00', '#00cc00', '#008000'],
        'dt_levels': [10, 12, 14, 16, 18, 20, 22, 24],
        'cape_levels': list(range(50, 1050, 50)),
        'smoothing': 1.5
    },
    'Lake Effect Snow 2': {
        'title': 'Boundary-Layer Wind (kt), Streamlines (Black) & Convergence (1e-5/s, Red)',
        'plot_type': 'les2',
        'conv_levels': list(range(-20, 0, 2)),
        'smoothing': 2.5
    },
    'Snow Squall Parameter': {
        'title': 'Snow Squall Parameter (SNSQ)',
        'plot_type': 'composite_index',
        'var_index': ['snsq', 'snow_squall', 'snow_squall_param'],
        'fallback_type': 'snsq',
        'no_contours': True,
        'fill_self': True,
        'show_max_h': True,
        'cin_levels': [0.1, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 20.0],
        'cin_colors': [
            '#084594', '#0077ee', '#00aaff', '#00eeee',
            '#7b68ee', '#9932cc', '#8b008b', '#ff00ff', '#f4a6c0'
        ],
        'cin_alpha': 0.90,
        'cin_ticks': [0.1, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0],
        'cin_ticklabels': ['0.1', '0.5', '1.0', '1.5', '2.0', '2.5', '3.0', '4.0', '5.0'],
        'cin_label': 'Snow Squall Parameter',
        'smoothing': 1.5
    },
    'Dendritic Growth Layer Depth & RH': {
        'title': 'Dendritic Layer (-12 to -17°C) Depth (m, Purple) & Mean RH (%, Green/Orange)',
        'plot_type': 'dgz_composite',
        'depth_levels': [600, 700, 800, 900, 1000, 1200, 1400, 1600, 1800, 2000],
        'depth_colors': ['#8a2be2'] * 5 + ['#6a0dad'] * 5,
        'depth_linewidths': [0.9, 1.2, 1.2, 1.2, 1.2, 2.1, 2.1, 2.1, 2.1, 2.1],
        'rh_levels': [50, 60, 70, 80, 90],
        'rh_colors': ['#cc7a00', '#cc7a00', '#228b22', '#009900', '#008000'],
        'rh_linewidths': [1.0, 1.0, 1.2, 1.6, 1.8],
        'smoothing': 1.5
    }
}

# =====================================================================================
# SPC STYLE MATCHING (batch 1). Levels and colors read from SPC's own mesoanalysis images
# (archive, 2024-05-21 20Z). Applied on top of PARAMETERS so the originals stay visible above.
# =====================================================================================
SPC_BARB = '#cc8604'   # SPC draws most wind/shear/storm-motion vectors in this goldenrod


def _by_level(levels, breaks):
    """Color for each level from [(upper_bound, color), ...] (first bound the level fits under)."""
    out = []
    for v in levels:
        for upper, col in breaks:
            if v <= upper:
                out.append(col)
                break
    return out


def _spc_set(name, **kw):
    if name in PARAMETERS:
        PARAMETERS[name].update(kw)


# --- CAPE / CIN ---
_cape_lv = [100, 250, 1000, 2000, 3000, 4000, 5000, 6000, 7000]
for _n in ('Surface-Based CAPE & CIN', '100mb Mixed-Layer CAPE & CIN'):
    _spc_set(_n,
             cape_levels=_cape_lv,
             cape_colors=_by_level(_cape_lv, [(250, '#fc6a6c'), (3000, '#ec2e2c'), (5000, '#cc0204'), (1e9, '#8c0204')]),
             cape_linewidths=[0.9 if v < 1000 else 1.7 for v in _cape_lv],
             cin_levels=[25, 100, 5000], cin_colors=['#04eeec', '#04b2ec'], cin_hatch=True)

_dcape_lv = list(range(200, 3100, 100))
_spc_set('Downdraft CAPE & DCIN',
         cape_levels=_dcape_lv,
         cape_colors=_by_level(_dcape_lv, [(700, '#cc8604'), (900, '#ec4204'), (1e9, '#8c0204')]),
         cape_linewidths=[0.9 if v <= 700 else (1.3 if v <= 900 else 1.7) for v in _dcape_lv],
         cape_dynamic_colors=False,
         cin_levels=[25, 100, 5000], cin_colors=['#04eeec', '#04b2ec'], cin_hatch=True)

# --- Lapse rates: blue dashed <=5.5, green 6-6.5, orange 7-7.5, red >=8 with tan hatching ---
_lr_lv = [float(v) for v in np.arange(5.0, 12.5, 0.5)]
for _n, _lw in (('Mid-Level Lapse Rate (700-500mb)', 1.5), ('Low-Level Lapse Rate (0-3km)', 1.0)):
    _spc_set(_n,
             levels=_lr_lv,
             colors=_by_level(_lr_lv, [(5.5, '#04b2ec'), (6.5, '#048a04'), (7.5, '#fc7e04'), (1e9, '#ec2e2c')]),
             linestyles=['dashed' if v <= 5.5 else 'solid' for v in _lr_lv],
             linewidths=_lw,
             hatch_levels=[8.0, 99.0], hatch_colors=['#fca64c'])

# --- LCL: green <=1250 m, black above; hatched 2000/3000/4000 m ---
_lcl_lv = [500, 750, 1000, 1250, 1500, 1750, 2000, 2500, 3000, 3500, 4000]
_spc_set('100mb Mixed-Layer LCL Height (m)',
         levels=_lcl_lv,
         colors=_by_level(_lcl_lv, [(750, '#048a04'), (1250, '#04ce04'), (1e9, 'black')]),
         linestyles='solid',
         linewidths=[1.7 if v <= 1250 else 0.8 for v in _lcl_lv],
         hatch_levels=[2000, 3000, 4000, 99999], hatch_colors=['#fcd604', '#cc8604', '#8c4624'],
         hatch_legend='LCL Height (m AGL)')

# --- Bulk shear (kt): light blue -> blue -> navy, goldenrod shear vectors ---
def _shear(name, levels, breaks):
    _spc_set(name, levels=levels, colors=_by_level(levels, breaks), linestyles='solid',
             linewidths=[0.9 if c != '#144e8c' else 1.8 for c in _by_level(levels, breaks)], barb_color=SPC_BARB)

_shear('Effective Bulk Shear (kt)', list(range(20, 110, 10)), [(30, '#04b2ec'), (40, '#1c92fc'), (1e9, '#144e8c')])
_shear('Surface - 1km Shear (kt)', list(range(10, 90, 10)), [(10, '#1c92fc'), (1e9, '#144e8c')])
_shear('Surface - 3km Shear (kt)', list(range(20, 110, 10)), [(30, '#04b2ec'), (40, '#1c92fc'), (1e9, '#144e8c')])
_shear('Surface - 6km Shear (kt)', list(range(30, 130, 10)), [(30, '#04b2ec'), (40, '#1c92fc'), (1e9, '#144e8c')])
_shear('Surface - 8km Shear (kt)', list(range(30, 130, 10)), [(30, '#04b2ec'), (40, '#1c92fc'), (1e9, '#144e8c')])

# --- Storm-relative winds (kt) ---
_shear('Surface - 2km SR Winds', list(range(15, 105, 5)), [(15, '#1c92fc'), (1e9, '#144e8c')])
_shear('4 - 6km SR Winds', list(range(15, 105, 5)), [(15, '#1c92fc'), (1e9, '#144e8c')])
_shear('9 - 11km SR Winds', [15] + list(range(20, 160, 10)), [(15, '#04b2ec'), (40, '#1c92fc'), (1e9, '#144e8c')])

# --- SRH ---
_esrh_lv = [50, 100] + list(range(200, 1100, 100))
# Effective inflow base, hatched in reds (m AGL): on all four SRH maps (0-1 and 0-3 km added Dec 14)
_eil_hatched = dict(plot_eil=True, var_eil_base='eil_bottom_hght_agl',
                    eil_levels=[10, 250, 1000, 6000], eil_colors=['#fcaebc', '#fc6a6c', '#ec2e2c'],
                    eil_ticks=[10, 250, 1000], eil_ticklabels=['10', '250', '1000'], eil_hatch=True)
for _n in ('Effective SRH & Inflow Base', 'Sfc-500m SRH & Inflow Base'):
    _spc_set(_n,
             srh_levels=_esrh_lv, srh_colors=['#144e8c'] * len(_esrh_lv), srh_linestyles='solid',
             srh_linewidths=[1.0] + [1.7] * (len(_esrh_lv) - 1),
             barb_color='black', **_eil_hatched)
_srh1_lv = [50, 100, 150, 200] + list(range(300, 1100, 100))
_spc_set('Sfc-1km SRH & Inflow Base',
         **_eil_hatched,
         srh_levels=_srh1_lv,
         srh_colors=_by_level(_srh1_lv, [(100, '#04b2ec'), (200, '#1c92fc'), (1e9, '#144e8c')]),
         srh_linestyles='solid',
         srh_linewidths=[0.9 if v <= 100 else (1.2 if v <= 200 else 1.8) for v in _srh1_lv],
         barb_color=SPC_BARB)
_srh3_lv = list(range(100, 1300, 100))
_spc_set('Sfc-3km SRH & Inflow Base',
         **_eil_hatched,
         title='Eff. Inflow Base (fill, m AGL), 0-3km SRH (m²/s²) & Bunkers Storm Motion (kt)',
         srh_levels=_srh3_lv,
         srh_colors=_by_level(_srh3_lv, [(100, '#04b2ec'), (200, '#1c92fc'), (1e9, '#144e8c')]),
         srh_linestyles='solid',
         srh_linewidths=[0.9 if v <= 100 else (1.2 if v <= 200 else 1.8) for v in _srh3_lv],
         barb_color=SPC_BARB)

# --- Supercell Composite: blue family; muCIN hatched in reds ---
_scp_lv = [1, 2, 4, 8, 12, 16, 20, 25, 30, 35, 40, 45, 50]
_scp_cols = _by_level(_scp_lv, [(1, '#049acc'), (2, '#04b2ec'), (4, '#1c92fc'), (1e9, '#144e8c')])
_scp_lw = [0.8 if v <= 2 else (1.2 if v <= 4 else 1.9) for v in _scp_lv]
_scp_cin = dict(cin_levels=[40, 80, 120, 160, 5000], cin_colors=['#fcaebc', '#fc6a6c', '#ec2e2c', '#8c0204'],
                cin_hatch=True, barb_color=SPC_BARB)
_spc_set('Supercell Composite (Right-Moving)', levels=_scp_lv, colors=_scp_cols, linestyles='solid',
         linewidths=_scp_lw, **_scp_cin)
_spc_set('Supercell Composite (Left-Moving)', levels=[-v for v in reversed(_scp_lv)],
         colors=list(reversed(_scp_cols)), linestyles='solid', linewidths=list(reversed(_scp_lw)), **_scp_cin)

# --- STP (fixed, effective, 0-500m): orange dashed <1, orange 1, red 2-4, dark red 5-9, maroon 10+ ---
_stp_lv = [0.25, 0.5, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20]
for _n in ('Significant Tornado Parameter (Fixed Layer)', 'Significant Tornado Parameter (Effective Layer)',
           'Significant Tornado Parameter (0-500m SRH)'):
    _spc_set(_n, levels=_stp_lv,
             colors=_by_level(_stp_lv, [(1, '#fc7e04'), (4, '#fc0204'), (9, '#cc0204'), (1e9, '#8c0204')]),
             linestyles=['dashed' if v < 1 else 'solid' for v in _stp_lv],
             linewidths=[1.0 if v < 1 else (1.4 if v == 1 else 1.9) for v in _stp_lv],
             cin_levels=[25, 100, 5000], cin_colors=['#04eeec', '#04b2ec'], cin_alpha=0.85, barb_color=SPC_BARB)


# --- SPC STYLE MATCHING (batch 2): remaining composite indices ---
# NSTP: orange dashed 0.5, orange 1, red 2+
_nstp_lv = [0.5, 1, 2, 3, 4, 5, 6, 8, 10]
_spc_set('Non-Supercell Tornado Parameter', levels=_nstp_lv,
         colors=_by_level(_nstp_lv, [(1, '#fc7e04'), (1e9, '#fc0204')]),
         linestyles=['dashed' if v < 1 else 'solid' for v in _nstp_lv],
         linewidths=[1.0 if v < 1 else (1.3 if v == 1 else 1.8) for v in _nstp_lv])

# VTP: STP-style colors; CIN hatched like SPC's VTP map
_vtp_lv = [0.25, 0.5, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14]
_spc_set('Violent Tornado Parameter', levels=_vtp_lv,
         colors=_by_level(_vtp_lv, [(1, '#fc7e04'), (4, '#fc0204'), (9, '#cc0204'), (1e9, '#8c0204')]),
         linestyles=['dashed' if v < 1 else 'solid' for v in _vtp_lv],
         linewidths=[1.0 if v < 1 else (1.4 if v == 1 else 1.9) for v in _vtp_lv],
         cin_levels=[25, 100, 5000], cin_colors=['#04eeec', '#04b2ec'], cin_hatch=True)

# SHIP: brown dashed 0.5, goldenrod 1-1.5, yellow 2, red 3-4, magenta 5+
_ship_lv = [0.5, 1, 1.5, 2, 3, 4, 5, 6, 7, 8]
_spc_set('Significant Hail Parameter', levels=_ship_lv,
         colors=_by_level(_ship_lv, [(0.5, '#8c4624'), (1.5, '#cc8604'), (2, '#fcd604'), (4, '#fc0204'), (1e9, '#fc02fc')]),
         linestyles=['dashed' if v < 1 else 'solid' for v in _ship_lv],
         linewidths=[0.9 if v < 2 else 1.7 for v in _ship_lv])

# LHP: goldenrod dashed 4, yellow 8-12, red 16-20, magenta 24+
_lhp_lv = list(range(4, 44, 4))
_spc_set('Large Hail Parameter', levels=_lhp_lv,
         colors=_by_level(_lhp_lv, [(4, '#cc8604'), (12, '#fcd604'), (20, '#fc0204'), (1e9, '#fc02fc')]),
         linestyles=['dashed' if v == 4 else 'solid' for v in _lhp_lv],
         linewidths=[0.9 if v <= 4 else (1.3 if v <= 12 else 1.8) for v in _lhp_lv])

# DCP: thin orange 1, orange-red 2-4, red 6-10, maroon 12+
_dcp_lv = [1, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20]
_spc_set('Derecho Composite', levels=_dcp_lv,
         colors=_by_level(_dcp_lv, [(1, '#fc7e04'), (4, '#ec4204'), (10, '#cc0204'), (1e9, '#8c0204')]),
         linestyles='solid', linewidths=[0.9 if v == 1 else 1.6 for v in _dcp_lv])

# Craven-Brooks: blue 5-15, magenta 20-25, red 30+ (SPC shows no shading)
_cb = PARAMETERS.get('Craven Brooks Significant Severe', {}).get('levels', [])
_spc_set('Craven Brooks Significant Severe',
         colors=_by_level(_cb, [(15, '#0402fc'), (25, '#fc02fc'), (1e9, '#fc0204')]), fill_self=False)

# BRN: same layout as before, SPC's exact colors and pink shading
_spc_set('Bulk Richardson Number',
         colors=[{'#b8860b': '#cc8604', '#ff0000': '#fc0204', '#ff00ff': '#fc02fc'}.get(c, c)
                 for c in PARAMETERS.get('Bulk Richardson Number', {}).get('colors', [])],
         cin_colors=['#fcaebc'])

# MCS maintenance: goldenrod 10-40, red 50+
_mcs = PARAMETERS.get('MCS Maintenance', {}).get('levels', [])
_spc_set('MCS Maintenance', colors=_by_level(_mcs, [(40, '#cc8604'), (1e9, '#fc0204')]))

# Microburst composite: brown dashed 1, orange 2-4, red 5+
_mb = PARAMETERS.get('Microburst Composite', {}).get('levels', [])
_spc_set('Microburst Composite', colors=_by_level(_mb, [(1, '#8c4624'), (4, '#fc7e04'), (1e9, '#fc0204')]))

# ESP: orange (0.5 dashed) up to 1.5, red 2-4, magenta 5+
_esp = PARAMETERS.get('Enhanced Stretching Potential', {}).get('levels', [])
_spc_set('Enhanced Stretching Potential', colors=_by_level(_esp, [(1.5, '#fc7e04'), (4, '#fc0204'), (1e9, '#fc02fc')]))

# EHI (0-1 and 0-3 km): green dashed 0.5, dark green 1, bright green 2, goldenrod 3+
_ehi_lv = [0.5, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
for _n in ('Sfc - 1km EHI', 'Sfc - 3km EHI'):
    _spc_set(_n, levels=_ehi_lv,
             colors=_by_level(_ehi_lv, [(0.5, '#04ce04'), (1, '#048a04'), (2, '#04ce04'), (1e9, '#cc8604')]),
             linestyles=['dashed' if v < 1 else 'solid' for v in _ehi_lv],
             linewidths=[0.9 if v <= 1 else 1.8 for v in _ehi_lv])

# VGP: blue contours every 0.1, goldenrod shear vectors
_spc_set('Sfc - 3km VGP', colors=['#1c92fc'] * len(PARAMETERS.get('Sfc - 3km VGP', {}).get('levels', [])),
         barb_color=SPC_BARB)

# 0-3 km MLCAPE (red, every 25 J/kg) + surface vorticity (light blue) + goldenrod winds
_c3 = list(range(25, 325, 25))
_spc_set('Sfc Vorticity / Sfc - 3km MLCAPE', cape3_levels=_c3, cape3_colors=['#fc0204'] * len(_c3),
         cape3_linewidths=[1.6] * len(_c3), vort_color='#04b2ec', barb_color=SPC_BARB)

# SARS hail size: same bands, SPC's exact colors
_spc_set('SARS Hail Size (in)',
         cin_colors=['#ffffff00', '#fcfe04', '#fc0204', '#0402fc', '#1c92fc', '#04b2ec', '#04eeec', '#fce6dc'])

# SARS sig-hail %: fill in SPC greens/yellow/red, lines every 10% (salmon, red, then dark red)
_sh = PARAMETERS.get('SARS Sig. Hail Percentage', {}).get('levels', [])
_spc_set('SARS Sig. Hail Percentage',
         colors=_by_level(_sh, [(20, '#fc6a6c'), (40, '#cc0204'), (1e9, '#8c0204')]),
         cin_colors=['#048a04', '#7cfe04', '#ecee04', '#fcd604', '#cc0204'])


# --- SPC STYLE MATCHING (batch 3): surface, upper air, moisture ---
# MSLP: black isobars every 2 hPa with goldenrod 10 m wind barbs
_spc_set('Mean Sea Level Pressure (hPa)', color='black', linewidth=ISOBAR_WIDTH, contour_range=(940, 1072, 2),
         title='MSL Pressure (hPa) & 10m Wind (kt)', sfc_barbs=True, barb_color=SPC_BARB)

# Mixing ratio / theta: hatched MR bands (SPC legend 9/11/13/15/17/20), blue dashed MR lines,
# red theta every 2 K, black surface barbs
_spc_set('Mixing Ratio / Theta',
         mr_levels=[9, 11, 13, 15, 17, 20, 40],
         mr_colors=['#04eeec', '#048a04', '#04ce04', '#7cfe04', '#fcd604', '#fcaebc'],
         mr_hatch=True, mr_contour_levels=list(range(1, 31)), mr_contour_color='#1c92fc',
         theta_color='#fc0204', sfc_barbs=True, barb_color='black',
         title='Theta (K, Red), Mixing Ratio (g/kg) & 10m Wind (kt)')

# Moisture convergence: no fill; black MR every 2 g/kg, red convergence, brown barbs
_spc_set('Moisture Convergence & Mixing Ratio', mr_fill=False, mr_contour_levels=list(range(2, 32, 2)),
         mconv_color='#fc0204', barb_color='#8c4624')

# 850mb: heights black (3 dam), temp dashed red / blue at or below 0, dewpoint green; no isotach shading
_spc_set('850mb Wind Speed (kt)', temp_dynamic_color=True,
         temp_cold_color='#0402fc', temp_warm_color='#fc0204', dwpt_levels=None,
         isotach_levels=[25, 30, 35, 40, 45, 50, 55, 60, 70, 80, 400],
         isotach_colors=['#04eeec', '#1c92fc', '#1c92fc', '#04b2ec', '#04b2ec',
                         '#8c6acc', '#8c6acc', '#942eec', '#942eec', '#8c028c'],
         isotach_outline=None, barb_color=SPC_BARB,
         title='850mb Heights (dam), Temp (°C) & Wind (kt, hatched >= 25 kt)')

# 700mb: same temps; 700-500mb mean RH >= 70% hatched dark green with bright green 70/80/90 lines
_spc_set('700mb Wind Speed (kt)', temp_dynamic_color=True, temp_cold_color='#0402fc', temp_warm_color='#fc0204',
         rh_hatch=True)

# 500mb: temps all red dashed; hatched isotachs 40/60/80/100/120/140 kt
_spc_set('500mb Wind Speed (kt)', temp_dynamic_color=False, temp_warm_color='#fc0204',
         isotach_levels=[40, 60, 80, 100, 120, 140, 400],
         isotach_colors=['#1c92fc', '#04b2ec', '#04eeec', '#8c6acc', '#942eec', '#8c028c'],
         title='500mb Heights (dam), Temp (°C), Isotachs (kt, hatched) & Wind (kt)')

# 300mb: hatched isotachs 60/80/100/120/140/160 kt; magenta divergence
_spc_set('300mb Wind Speed (kt)',
         isotach_levels=[60, 80, 100, 120, 140, 160, 400],
         isotach_colors=['#1c92fc', '#04b2ec', '#04eeec', '#8c6acc', '#942eec', '#8c028c'],
         div_color='#fc02fc',
         title='300mb Heights (dam), Isotachs (kt, hatched), Divergence (1e-5/s) & Wind (kt)')

# Precipitable water: hatched 1.0/1.5/2.0 in. greens; black lines every 0.1 in.
for _n in ('Precipitable Water (in)',):
    _spc_set(_n, fill_colors=['#7cfe04', '#04ce04', '#048a04'], fill_hatch=True, vector_color='#8c0204',
             smooth_sigma_km=12.0, smooth_sigma_km_conus=36.0)    # km-based, like the other maps

# 100mb mean mixing ratio: hatched 10-18 g/kg; brown surface streamlines
_spc_set('100mb Mean Mixing Ratio', fill_colors=['#7cfe04', '#04ce04', '#048a04', '#ecee04', '#fcd604'],
         fill_hatch=True, vector_color='#8c4624')


# --- SPC STYLE MATCHING (batch 4): winter (read from SPC archive 2024-01-13 18Z; SNSQ from live) ---
_spc_set('Precipitation Type', ptype_fontsize=8.5, ptype_colors={
    0: '#a4a2a4', 1: '#8c0204', 2: '#ec2e2c', 3: '#ec2e2c', 4: '#942eec', 5: '#942eec',
    6: '#8c6acc', 7: '#04eeec', 8: '#04b2ec', 9: '#04b2ec', 10: '#04b2ec'})
_spc_set('Lake Effect Snow 1', rh_fill_colors=['#7cfe04', '#04ce04', '#048a04'],
         dt_color='#fc7e04', cape_color='#fc0204')
_spc_set('Lake Effect Snow 2', conv_color='#fc0204', barb_color=SPC_BARB)
_spc_set('Snow Squall Parameter', cin_colors=['#144e8c', '#1c92fc', '#04b2ec', '#04eeec',
                                              '#8c6acc', '#942eec', '#8c028c', '#fc02fc', '#fcaebc'])
_dgz_d = PARAMETERS.get('Dendritic Growth Layer Depth & RH', {}).get('depth_levels', [])
_spc_set('Dendritic Growth Layer Depth & RH',
         depth_colors=['#942eec'] * len(_dgz_d), depth_linewidths=[1.1] * len(_dgz_d),
         rh_colors=['#cc8604', '#cc8604', '#04ce04', '#04ce04', '#048a04'],
         rh_fill_hatch=True, rh_fill_color='#048a04')
# Dec 9: winter maps on the same km-based smoothing as the rest (they had a fixed 1.5-2.5 grid points on every view)
for _n in ('Lake Effect Snow 1', 'Dendritic Growth Layer Depth & RH'):
    _spc_set(_n, smooth_sigma_km=12.0, smooth_sigma_km_conus=36.0)     # like Theta-E, Mixing Ratio and PWAT
# SBCAPE lines stay light like the CAPE maps (~4.5 km), so small lake-induced CAPE pockets still show
_spc_set('Lake Effect Snow 1', cape_smooth_km=4.5, cape_smooth_km_conus=12.0)
_spc_set('Lake Effect Snow 2',
         conv_input_sigma_pts=5.0,                       # ~15 km on the winds before the derivative (like Moisture Convergence)
         smooth_sigma_km=12.0, smooth_sigma_km_conus=24.0,   # convergence lines, like Moisture Convergence
         wind_smooth_km=9.0, wind_smooth_km_conus=24.0)      # barbs and streamlines, like the wind maps

# --- Readability round 2 ---
_spc_set('Surface Temp, Dewpoint, and PMSL', temp_linewidth=0.55, freeze_linewidth=1.5, dwpt_linewidth=0.9,
         smooth_sigma_km_conus=36.0)
_spc_set('MSLP, Theta-E, & Wind', smooth_sigma_km_conus=36.0)
for _n in ('850mb Wind Speed (kt)', '500mb Wind Speed (kt)', '300mb Wind Speed (kt)'):
    _spc_set(_n, isotach_outline='#144e8c', isotach_tint=0.35)

# --- Readability round 3: thinner contours, smaller / sparser CONUS barbs ---
for _n in ('500mb Wind Speed (kt)', '300mb Wind Speed (kt)'):
    _spc_set(_n, conus_barb_thin=1.5)                     # ~1/3 fewer barbs each way on Full CONUS
_spc_set('300mb Wind Speed (kt)', div_linewidth=0.9, div_smoothing=12)
# Nov 29: Composite Indices bundle on the same system; 3CAPE contours on the vorticity/3CAPE map
_spc_set('Sfc Vorticity / Sfc - 3km MLCAPE', cape3_smooth_km=9.0, cape3_smooth_km_conus=24.0)
# Nov 29: whole Wind Shear bundle on one smoothing system: ~9 km WFO, ~24 km CONUS (halfway on regions)
for _n in ('Effective Bulk Shear (kt)', 'Surface - 1km Shear (kt)', 'Surface - 3km Shear (kt)',
           'Surface - 6km Shear (kt)', 'Surface - 8km Shear (kt)', 'Effective SRH & Inflow Base',
           'Sfc-500m SRH & Inflow Base', 'Sfc-1km SRH & Inflow Base', 'Sfc-3km SRH & Inflow Base',
           'Surface - 2km SR Winds', '4 - 6km SR Winds', '9 - 11km SR Winds'):
    _spc_set(_n, smooth_sigma_km=9.0, smooth_sigma_km_conus=24.0)  # 12 grid pts x 3 km = ~36 km (was 6 / ~18 km)
# Nov 29: smooth winds (barbs + isotachs) on the 850/500/300mb maps
for _n in ('850mb Wind Speed (kt)', '500mb Wind Speed (kt)', '300mb Wind Speed (kt)'):
    _spc_set(_n, wind_smooth_km=9.0, wind_smooth_km_conus=24.0)
_spc_set('Sfc Vorticity / Sfc - 3km MLCAPE', vort_linewidth=0.7,
         cape3_linewidths=[1.0] * len(PARAMETERS.get('Sfc Vorticity / Sfc - 3km MLCAPE', {}).get('cape3_levels', [])))
_spc_set('Moisture Convergence & Mixing Ratio', mconv_linewidth=0.9)
# Nov 29: SPC colors (navy convergence, green mixing ratio from 10 g/kg, goldenrod barbs), SPC units, smoother
_spc_set('Moisture Convergence & Mixing Ratio',
         title='Surface Moisture Convergence (10^-4 g/kg/s), Mixing Ratio (g/kg) & 10m Wind',
         mconv_color='#144e8c', mconv_linewidth=1.1, mconv_levels=list(range(5, 105, 5)),
         mr_contour_levels=list(range(10, 32, 2)), mr_contour_color='#048a04',
         barb_color=SPC_BARB,
         mconv_input_sigma_pts=5.0,            # ~15 km on wind and moisture before the derivative
         smooth_sigma_km=12.0,                 # final smoothing, WFO views
         smooth_sigma_km_conus=24.0)           # final smoothing, Full CONUS
_spc_set('Mixing Ratio / Theta', theta_linewidth=0.7)
# Nov 29: smoothing like the Theta-E map (raw 3-km theta over terrain is unreadable)
_spc_set('Mixing Ratio / Theta', smooth_sigma_km=12.0, smooth_sigma_km_conus=36.0)
for _n in ('Surface-Based CAPE & CIN', '100mb Mixed-Layer CAPE & CIN'):
    _spc_set(_n, cape_linewidths=[0.6 if v < 1000 else 1.1 for v in PARAMETERS[_n]['cape_levels']])
_spc_set('Mid-Level Lapse Rate (700-500mb)', linewidths=1.0)   # same as low-level lapse rates
_spc_set('100mb Mixed-Layer LCL Height (m)',
         linewidths=[1.1 if v <= 1250 else 0.6 for v in PARAMETERS['100mb Mixed-Layer LCL Height (m)']['levels']])

# Surface vorticity: same smoothing (~12 km), contours from 4 every 2, only near 0-3km CAPE >= 10 J/kg (+15 km buffer)
_spc_set('Sfc Vorticity / Sfc - 3km MLCAPE', vort_levels=list(range(4, 42, 2)),
         vort_cape_min=10.0, vort_cape_buffer_km=15.0,
         vort_faint_color='#b4b4b4', vort_faint_linewidth=0.4)   # outside the CAPE area: faint gray

PARAMETERS.pop('10m Wind Speed (kt)', None)   # removed from the app

# --- Frontogenesis, temperature advection and 2-hr pressure change (added Nov 2026) ---
# Colors approximate SPC's maps; easy to adjust here.
FGEN_LEVELS = [1, 2, 4, 6, 8, 10, 1000]                      # K/100 km/3 hr
FGEN_COLORS = ['#1c92fc', '#144e8c', '#fc8204', '#048a04', '#7cdc04', '#fcfc04']
TADV_LEVELS = [-1000, -40, -20, -10, -5, 5, 10, 20, 40, 1000]  # 10^-5 C/s
TADV_COLORS = ['#144e8c', '#1c78dc', '#04b2ec', '#04eeec', 'none', '#fcb4b4', '#f47c7c', '#e42c2c', '#b40404']
for _lev, _hrange in ((925, None), (850, None), (700, None)):
    PARAMETERS[f'{_lev}mb Frontogenesis'] = {
        'title': f'{_lev}mb Petterssen Frontogenesis (K/100km/3hr), Heights (m), Temp (°C) & Wind (kt)',
        'plot_type': 'level_diag', 'diag': 'fgen', 'level': _lev,
        'smooth_sigma_km': 9.0, 'smooth_sigma_km_conus': 24.0,
    }
    PARAMETERS[f'{_lev}mb Temperature Advection'] = {
        'title': f'{_lev}mb Temperature Advection (10^-5 °C/s), Heights (m), Temp (°C) & Wind (kt)',
        'plot_type': 'level_diag', 'diag': 'tadv', 'level': _lev,
        'smooth_sigma_km': 9.0, 'smooth_sigma_km_conus': 24.0,
    }
# Layer frontogenesis: Petterssen frontogenesis of the layer-mean potential temperature and wind. The SFCOA file
# has 925/850/700/500/250 mb only, so each layer is the mean of its top and bottom levels; it has no 1000 mb, so
# SPC's 1000-925mb layer becomes surface (2-m theta, 10-m wind) to 925 mb.
for _bot, _top in (('sfc', 925), (925, 850), (850, 700), (700, 500)):
    _name = f"{'Sfc' if _bot == 'sfc' else _bot}-{_top}mb Frontogenesis"
    PARAMETERS[_name] = {
        'title': f"{'Sfc' if _bot == 'sfc' else _bot}-{_top}mb Petterssen Frontogenesis (K/100km/3hr), "
                 f"Layer-Mean Theta (K) & Wind (kt)",
        'plot_type': 'level_diag', 'diag': 'fgen', 'level': (_bot, _top),
        'smooth_sigma_km': 9.0, 'smooth_sigma_km_conus': 24.0,
        'theta_color': '#b40404',
    }
# EPVg (geostrophic equivalent potential vorticity) of a layer, over the frontogenesis at the layer's base, like
# SPC's 800-750mb / 650-500mb EPVg maps (the SFCOA file has 925/850/700/500/250 mb only, so the layers here are
# 850-700 and 700-500 mb). EPVg < 0: unstable to slantwise (CSI) or upright motion. Favors banded snow where
# frontogenesis drives ascent and the layer is near saturation. SPC's color steps and colors (PVU), so a color
# means the same value on both sites; 'none' = no fill (0 to 1).
EPVG_LEVELS = [-1000, -3.0, -2.0, -1.0, 0.0, 1.0, 1000]      # PVU
EPVG_COLORS = ['#1f3c88', '#e020e0', '#20a020', '#f4a3a3', 'none', '#7fd3f7']
EPVG_FGEN_LINES = [2, 4, 6, 8, 10, 15, 20, 30]                # K/100km/3hr, red
for _bot, _top in ((850, 700), (700, 500)):
    PARAMETERS[f'{_bot}-{_top}mb EPVg'] = {
        'title': f'{_bot}-{_top}mb EPVg (PVU), {_bot}mb Frontogenesis (red, K/100km/3hr) & Layer RH ≥ 80% (hatched)',
        'plot_type': 'epvg', 'layer': (_bot, _top),
        'smooth_sigma_km': 12.0, 'smooth_sigma_km_conus': 30.0,
        'height_smooth_km': 45.0,      # heights are smoothed this much before the geostrophic wind is taken
    }
PARAMETERS['Surface Frontogenesis'] = {
    'title': 'Surface Petterssen Frontogenesis (K/100km/3hr), Theta (K) & 10m Wind (kt)',
    'plot_type': 'level_diag', 'diag': 'fgen', 'level': 'sfc',
    'smooth_sigma_km': 9.0, 'smooth_sigma_km_conus': 24.0,
    'theta_color': '#b40404', 'barb_color': SPC_BARB,
}
PARAMETERS['2-hr Surface Pressure Change (mb)'] = {
    'title': '2-hr Surface Pressure Change (mb), MSLP (hPa) & 10m Wind (kt)',
    'plot_type': 'pres_change', 'hours_back': 2,
    'smooth_sigma_km': 9.0, 'smooth_sigma_km_conus': 18.0,
    'mslp_levels': np.arange(900, 1080, 4), 'barb_color': SPC_BARB,
}

PARAMETERS['Hodographs'] = {
    'title': 'Hodographs (kt), Effective Inflow Layer (fill) & Bunkers Storm Motion',
    'plot_type': 'hodograph',
    'hodo_spacing_km_region': 140.0,   # distance between hodographs on Region views
    'hodo_spacing_km_wfo': 50.0,       # ... and on WFO views
    'hodo_avg_pts_region': 3,          # winds averaged over a (2n+1)^2 box of 3-km points (~21 km)
    'hodo_avg_pts_wfo': 2,             # (~15 km)
    'hodo_min_mucape': 100.0,          # J/kg: SPC plots hodographs only where MUCAPE >= 100
    'hodo_ring_kt': 40.0,              # dashed ring speed
    'hodo_top_m': 9000.0,
    'hodo_show_lfc_line': False,       # SPC's orange dashed "LFC above effective layer" line; off until we know
                                       # exactly what SPC draws (currently RM -> wind at the MU LFC)
    # (top of layer m, color): SPC-style layer colors
    'hodo_layers': [(1000, '#d02fd0'), (3000, '#e00000'), (6000, '#00a800'), (9000, '#e0b800')],
}

# ---------------------------------------------------------------------------
# Dec 9: SPC "Beta" maps (SPC computes these but doesn't put them in the SFCOA file, so they're
# computed here from the file's own fields with SPC's published formulas).
#   Not included: Modified SHERBE (needs vertical velocity, which the file doesn't have),
#   CWASP (its 33 weighted ingredients aren't published) and OPRH (left out on request).
_tehi_lv = [0.5, 1, 2, 3, 4, 5, 6, 8, 10]
_tts_lv = [0.5, 1, 2, 3, 4, 5, 6, 8, 10]
_sherbe_lv = [0.5, 1, 1.5, 2, 2.5, 3, 4]
# Conditional tornado probabilities given a right-moving supercell, by effective-layer STP bin:
# the 2014-15 severe right-mover sample (tornadic + hail/wind supercells) that SPC's maps use,
# read from Thompson et al. (2017, Wea. Forecasting 32, Fig. 16, solid lines).
PROB_EF_STP_BINS = [1.0, 2.0, 3.0, 4.0, 6.0, 8.0]          # bin edges: <1, 1-2, 2-3, 3-4, 4-6, 6-8, 8+
PROB_EF_TABLE = {                                           # % per bin; sample climatology in the comment
    'EF0+': [13.5, 21.0, 27.2, 37.2, 41.5, 38.7, 40.5],     # 18.1% (1202 of 6624)
    'EF2+': [1.0, 3.6, 4.8, 9.9, 10.5, 12.7, 18.7],         # 2.5% (166)
    'EF4+': [0.1, 0.1, 0.3, 1.5, 1.5, 1.6, 6.1],            # 0.18% (12)
}
# SPC colors the numbers by the sample climatology: brown below it, yellow near it,
# then red, magenta and dark purple increasingly above it.
_PROB_EF_COLORS = ['#8b5a2b', '#d4a000', '#e00000', '#d000c8', '#4b1a7a']
_PROB_EF_BANDS = {'EF0+': [0, 15, 25, 35, 45, 100], 'EF2+': [0, 2, 4, 8, 15, 100], 'EF4+': [0, 0.15, 0.3, 1, 3, 100]}
_BETA_SMOOTH = {'smooth_sigma_km': 9.0, 'smooth_sigma_km_conus': 24.0}   # like the composite indices
PARAMETERS.update({
    'SHERBE': {
        'title': 'SHERBE (Effective Bulk Shear x 0-3km Lapse Rate x 700-500mb Lapse Rate)',
        'plot_type': 'composite_index', 'var_index': ['sherbe'], 'fallback_type': 'sherbe',
        'levels': _sherbe_lv,
        'colors': _by_level(_sherbe_lv, [(0.5, '#049acc'), (1, '#049acc'), (1.5, '#1c92fc'), (1e9, '#144e8c')]),
        'linestyles': ['dashed' if v < 1 else 'solid' for v in _sherbe_lv],
        'linewidths': [1.0 if v < 1 else (1.4 if v == 1 else 1.9) for v in _sherbe_lv],
        **_BETA_SMOOTH,
    },
    'Tornadic 0-1km EHI': {
        'title': 'Tornadic 0-1km Energy-Helicity Index (TEHI)',
        'plot_type': 'composite_index', 'var_index': ['tehi'], 'fallback_type': 'tehi',
        'levels': _tehi_lv,       # SPC's EHI colors: green dashed 0.5, dark green 1, bright green 2, goldenrod 3+
        'colors': _by_level(_tehi_lv, [(0.5, '#04ce04'), (1, '#048a04'), (2, '#04ce04'), (1e9, '#cc8604')]),
        'linestyles': ['dashed' if v < 1 else 'solid' for v in _tehi_lv],
        'linewidths': [0.9 if v <= 1 else 1.8 for v in _tehi_lv],
        **_BETA_SMOOTH,
    },
    'Tornadic Tilting & Stretching': {
        'title': 'Tornadic Tilting & Stretching Parameter (TTS)',
        'plot_type': 'composite_index', 'var_index': ['tts'], 'fallback_type': 'tts',
        'levels': _tts_lv,        # STP colors: orange dashed <1, orange 1, red 2-4, dark red 5+
        'colors': _by_level(_tts_lv, [(1, '#fc7e04'), (4, '#fc0204'), (9, '#cc0204'), (1e9, '#8c0204')]),
        'linestyles': ['dashed' if v < 1 else 'solid' for v in _tts_lv],
        'linewidths': [1.0 if v < 1 else (1.4 if v == 1 else 1.9) for v in _tts_lv],
        **_BETA_SMOOTH,
    },
})
for _ef in ('EF0+', 'EF2+', 'EF4+'):
    PARAMETERS[f'Prob {_ef} (conditional on RM supercell)'] = {
        'title': f'Conditional Probability of {_ef} Tornado given a Right-Moving Supercell (%, from Effective-Layer STP)',
        'plot_type': 'prob_ef', 'ef_class': _ef,
        'band_levels': _PROB_EF_BANDS[_ef], 'band_colors': _PROB_EF_COLORS,
        'fill_label': f'{_ef} probability (%): brown below the 2014-15 sample average, yellow near it, '
                      'red / magenta / purple increasingly above',
        'min_stp': 0.5,                       # blank where effective STP < 0.5
        'text_spacing_in': 0.30, 'text_spacing_in_conus': 0.27,
        **_BETA_SMOOTH,
    }


def _prob_ef_lookup(stp, ef_class):
    """Conditional EF probability (%) for each effective-layer STP value (bin lookup, like SPC)."""
    vals = np.asarray(PROB_EF_TABLE[ef_class], dtype=np.float64)
    idx = np.searchsorted(PROB_EF_STP_BINS, np.nan_to_num(stp, nan=0.0), side='right')
    return vals[idx]


SPC_CATEGORIES = {
    'Surface': [
        'Surface Temp, Dewpoint, and PMSL',
        'Mean Sea Level Pressure (hPa)',
        'MSLP, Theta-E, & Wind',
        'Moisture Convergence & Mixing Ratio',
        'Mixing Ratio / Theta',
        '2-hr Surface Pressure Change (mb)',
    ],
    'Upper Air': [
        '850mb Wind Speed (kt)',
        '700mb Wind Speed (kt)',
        '500mb Wind Speed (kt)',
        '300mb Wind Speed (kt)',
        'Surface Frontogenesis',
        '925mb Frontogenesis',
        '850mb Frontogenesis',
        '700mb Frontogenesis',
        'Sfc-925mb Frontogenesis',
        '925-850mb Frontogenesis',
        '850-700mb Frontogenesis',
        '700-500mb Frontogenesis',
        '925mb Temperature Advection',
        '850mb Temperature Advection',
        '700mb Temperature Advection',
    ],
    'Thermodynamics': [
        'Surface-Based CAPE & CIN',
        '100mb Mixed-Layer CAPE & CIN',
        'Downdraft CAPE & DCIN',
        'Mid-Level Lapse Rate (700-500mb)',
        'Low-Level Lapse Rate (0-3km)',
        '100mb Mixed-Layer LCL Height (m)',
        '100mb Mean Mixing Ratio',
    ],
    'Wind Shear': [
        'Effective Bulk Shear (kt)',
        'Surface - 1km Shear (kt)',
        'Surface - 3km Shear (kt)',
        'Surface - 6km Shear (kt)',
        'Surface - 8km Shear (kt)',
        'Effective SRH & Inflow Base',
        'Sfc-500m SRH & Inflow Base',
        'Sfc-1km SRH & Inflow Base',
        'Sfc-3km SRH & Inflow Base',
        'Surface - 2km SR Winds',
        '4 - 6km SR Winds',
        '9 - 11km SR Winds',
        'Hodographs',
    ],
    'Composite Indices': [
        'Supercell Composite (Right-Moving)',
        'Supercell Composite (Left-Moving)',
        'Significant Tornado Parameter (Fixed Layer)',
        'Significant Tornado Parameter (Effective Layer)',
        'Significant Tornado Parameter (0-500m SRH)',
        'Conditional SigTor Prob. (Eqn. 1)',
        'Conditional SigTor Prob. (Eqn. 2)',
        'Non-Supercell Tornado Parameter',
        'Violent Tornado Parameter',
        'Significant Hail Parameter',
        'SARS Hail Size (in)',
        'SARS Sig. Hail Percentage',
        'Large Hail Parameter',
        'Derecho Composite',
        'Craven Brooks Significant Severe',
        'Bulk Richardson Number',
        'MCS Maintenance',
        'Microburst Composite',
        'Enhanced Stretching Potential',
        'Sfc - 1km EHI',
        'Sfc - 3km EHI',
        'Sfc - 3km VGP',
    ],
    'Multi-Parameter Fields': [
        'Sfc Vorticity / Sfc - 3km MLCAPE',
    ],
    'Heavy Rainfall': [
        'Precipitable Water (in)',
        '850mb Moisture Transport',
    ],
    'Winter Weather': [
        'Precipitation Type',
        'Lake Effect Snow 1',
        'Lake Effect Snow 2',
        'Snow Squall Parameter',
        'Dendritic Growth Layer Depth & RH',
        '850-700mb EPVg',
        '700-500mb EPVg',
    ],
    'Beta': [
        'SHERBE',
        'Tornadic 0-1km EHI',
        'Tornadic Tilting & Stretching',
        'Prob EF0+ (conditional on RM supercell)',
        'Prob EF2+ (conditional on RM supercell)',
        'Prob EF4+ (conditional on RM supercell)',
    ],
}


# --- 3D THERMODYNAMIC & WINTER SOLVER HELPERS ---
# --- MEMORY: RUN 3D CALCULATIONS IN STRIPS OF ROWS ---
# On Full CONUS the 3D fallbacks (DCAPE, 0-3km MLCAPE, P-type, SNSQ, DGZ, lake-effect) used to hold
# the whole 3D column (~37 levels x 1.9M points, float64) plus temporaries at once: several GB.
# Each works column-by-column, so running them on strips of rows gives identical results with a
# peak of a few hundred MB. Only one heavy calculation runs at a time.
STRIP_MAX_POINTS = 60_000   # [STREAMLIT-LIMIT] memory: 3D calcs in strips; larger (or whole grid) on a big host


def _mixr_is_g_per_kg(ds_main, z_dim):
    """Decide mixing-ratio units ONCE for the whole domain. The per-function check looks at the
    median of whatever it is handed, which could flip between strips over dry or cold areas."""
    units_attr = str(ds_main['mixr'].attrs.get('units', '')).lower().replace(' ', '')
    if units_attr in ('g/kg', 'gkg-1', 'gkg**-1'):
        return True
    if units_attr in ('kg/kg', 'kgkg-1', 'kgkg**-1'):
        return False
    bottom = int(np.argmax(ds_main[z_dim].values))  # highest pressure = lowest level
    return float(np.nanmedian(ds_main['mixr'].isel({z_dim: bottom}).values)) > 0.1


def _is_background_thread():
    return threading.current_thread().name.startswith('prefetch')


def _yield_to_users(max_wait_s=120.0):
    """Background threads pause here while a user's map is being drawn. Python runs one thread's
    Python code at a time, so a busy background thread slows user maps even at low CPU priority."""
    if not _is_background_thread():
        return
    state, waited = _shared_state(), 0.0
    while state.get('user_renders', 0) > 0 and waited < max_wait_s:
        time.sleep(0.25)
        waited += 0.25


def _in_strips(func, ds_main, z_dim, max_points=STRIP_MAX_POINTS):
    y_dim, x_dim = ds_main['tmpk_2m'].dims[-2:]
    ny, nx = ds_main.sizes[y_dim], ds_main.sizes[x_dim]
    g_per_kg = _mixr_is_g_per_kg(ds_main, z_dim) if 'mixr' in ds_main.data_vars else False

    def _prep(ds_part):
        # Every strip gets kg/kg, so all strips are handled the same way
        return ds_part.assign(mixr=ds_part['mixr'] * 0.001) if g_per_kg else ds_part

    lock = _shared_state()['compute_lock']
    if ny * nx <= max_points:
        _yield_to_users()
        with lock:
            return func(_prep(ds_main), z_dim)
    step = max(1, max_points // nx)
    parts = []
    for r in range(0, ny, step):
        _yield_to_users()        # background work steps aside between strips while someone's map draws
        with lock:               # one strip at a time (memory), so a user's map can get in between strips
            parts.append(func(_prep(ds_main.isel({y_dim: slice(r, r + step)})), z_dim))
    if isinstance(parts[0], tuple):
        return tuple(np.concatenate([p[k] for p in parts], axis=0) for k in range(len(parts[0])))
    return np.concatenate(parts, axis=0)


# =====================================================================================================================
# PROFILE QUANTITIES FOR THE COMPOSITE MAPS (Dec 19 review)
# Several maps need numbers from each point's sounding that neither SPC's analysis file nor the HRRR forecast file
# carries. They are computed here the same way for both files, following SHARPpy (the sounding code behind SPC's
# NSHARP) wherever it defines them. The static renderer computes them once per file on the whole grid before it
# forks its workers (precompute_derived), and every area's maps take their slice; elsewhere they are computed per
# area view and kept for that view's other maps.
# =====================================================================================================================
def _thetae_bolton(p, t, q):
    """Equivalent potential temperature (K), Bolton (1980); p hPa, t K, q kg/kg."""
    tl = _lcl_t(t, np.minimum(_td_from_q(p, q), t))
    return t * (1000.0 / p) ** (0.2854 * (1 - 0.28 * q)) * np.exp(q * (1 + 0.81 * q) * (3376.0 / tl - 2.54))


def _wetbulb_k(p, t, q, iters=6):
    """Wet-bulb temperature (K) by Newton iteration on cp (T - Tw) = Lv (qs(Tw) - q)."""
    tw = np.array(t, dtype=np.float64, copy=True)
    for _ in range(iters):
        es = _es_hpa(tw)
        qs = _EPS * es / np.maximum(p - es, 1.0)
        des = es * (17.67 * 243.5) / ((tw - 29.65) ** 2)
        dqs = (_EPS * p / (np.maximum(p - es, 1.0) ** 2)) * des
        tw = tw - (_CPD * (tw - t) + _LV * (qs - q)) / (_CPD + _LV * dqs)
    return tw


def _rh_pct(p, t, q):
    return np.clip(100.0 * (p * q / (_EPS + q)) / np.maximum(_es_hpa(t), 1e-5), 0.0, 100.0)


def _sfc_height(ds, z3):
    v = next((n for n in ('hght_sfc', 'orog', 'sfc_hght') if n in ds.data_vars), None)
    return ds[v].values.astype(np.float64).ravel() if v else np.nanmin(z3, axis=0)


class _Prof:
    """Each point's sounding as monotone columns (surface first, then the levels above the ground, levels below the
    ground folded onto the point under them), so a value at any height or pressure is one count and two lookups."""

    def __init__(self, ds, z_dim):
        p = ds[z_dim].values.astype(np.float64)
        p = p / 100.0 if p.max() > 2000 else p
        sp = [d for d in ds['tmpk'].dims if d != z_dim]
        order = np.argsort(-p)

        def g3(n):
            a = ds[n].transpose(z_dim, *sp).values.astype(np.float64)
            return a.reshape(a.shape[0], -1)[order]

        def g2(n):
            return ds[n].values.astype(np.float64).ravel()
        self.shape = ds['tmpk_2m'].shape
        self.p_lev = p[order]
        psfc = g2('pres_sfc')
        self.psfc = psfc / 100.0 if np.nanmax(psfc) > 2000 else psfc
        self.t2 = g2('tmpk_2m')
        self.td2 = np.minimum(g2('dwpk_2m'), self.t2)
        self.q2 = _EPS * _es_hpa(self.td2) / np.maximum(self.psfc - _es_hpa(self.td2), 1.0)
        self.u10, self.v10 = g2('uwin_10m'), g2('vwin_10m')
        T, q, Z, U, V = g3('tmpk'), g3('mixr'), g3('hght'), g3('uwin'), g3('vwin')
        zsfc = _sfc_height(ds, Z)
        n, L = self.t2.size, T.shape[0]
        self.n, self.g2 = n, g2
        z = np.zeros((L + 1, n))
        f = {k: np.zeros((L + 1, n)) for k in ('T', 'q', 'u', 'v', 'lnp')}
        z[0] = 0.0
        f['T'][0], f['q'][0], f['u'][0], f['v'][0] = self.t2, self.q2, self.u10, self.v10
        f['lnp'][0] = np.log(self.psfc)
        self.valid = np.zeros((L, n), bool)
        for k in range(L):
            ok = ((self.p_lev[k] < self.psfc - 0.5) & (Z[k] > zsfc + 1.0) & np.isfinite(T[k]) & np.isfinite(q[k])
                  & np.isfinite(U[k]) & np.isfinite(V[k]) & np.isfinite(Z[k]) & (Z[k] - zsfc > z[k]))
            self.valid[k] = ok
            z[k + 1] = np.where(ok, Z[k] - zsfc, z[k])
            for key, arr in (('T', T[k]), ('q', q[k]), ('u', U[k]), ('v', V[k]),
                             ('lnp', np.full(n, np.log(self.p_lev[k])))):
                f[key][k + 1] = np.where(ok, arr, f[key][k])
        self.z, self.f = z, f
        self.s = -f['lnp']                 # increases upward, like z
        self.top = z[-1]

    def _interp(self, axis, x, names):
        x = np.broadcast_to(np.asarray(x, dtype=np.float64), (self.n,))
        j = (axis <= x[None, :]).sum(axis=0)
        lo = np.clip(j - 1, 0, axis.shape[0] - 1)[None, :]
        hi = np.clip(j, 0, axis.shape[0] - 1)[None, :]
        a0 = np.take_along_axis(axis, lo, 0)[0]
        a1 = np.take_along_axis(axis, hi, 0)[0]
        w = np.clip((x - a0) / np.where(a1 > a0, a1 - a0, 1.0), 0.0, 1.0)
        out = []
        for nm in names:
            arr = self.f[nm]
            f0 = np.take_along_axis(arr, lo, 0)[0]
            out.append(f0 + w * (np.take_along_axis(arr, hi, 0)[0] - f0))
        return out

    def at(self, h, *names):
        """Values at h m AGL (scalar or per point); below the ground the surface value, above the top the top one."""
        return self._interp(self.z, h, names)

    def at_p(self, p_hpa, *names):
        """Values at pressure p (hPa), linear in ln p."""
        return self._interp(self.s, -np.log(p_hpa), names)

    def p_at(self, h):
        return np.exp(self.at(h, 'lnp')[0])

    def z_at_p(self, p_hpa):
        self.f['_z'] = self.z
        out = self._interp(self.s, -np.log(p_hpa), ['_z'])[0]
        del self.f['_z']
        return out

    def mean_wind(self, zb, zt, k=13, weighted=True):
        """Mean wind between heights zb and zt (m AGL), sampled evenly in pressure: pressure-weighted like SHARPpy's
        mean_wind, or a plain average like its mean_wind_npw (which is what SPC's file's 0-6 km mean wind is)."""
        pb, pt = self.p_at(zb), self.p_at(zt)
        su = sv = sw = 0.0
        for a in np.linspace(0.0, 1.0, k):
            pm = pb + a * (pt - pb)
            u, v = self.at_p(pm, 'u', 'v')
            w = pm if weighted else 1.0
            su, sv, sw = su + w * u, sv + w * v, sw + w
        return su / sw, sv / sw

    def crossing(self, c):
        """Lowest height AGL (m) where temperature falls through c (K) going up; 0 if the ground is already colder,
        NaN if it never does."""
        T, z = self.f['T'], self.z
        out = np.where(T[0] < c, 0.0, np.nan)
        for k in range(1, z.shape[0]):
            hit = np.isnan(out) & (T[k - 1] >= c) & (T[k] < c) & (z[k] > z[k - 1])
            out = np.where(hit, z[k - 1] + (T[k - 1] - c) / np.maximum(T[k - 1] - T[k], 1e-6) * (z[k] - z[k - 1]), out)
        return out


def _wdir(u, v):
    """Meteorological direction (degrees) the wind blows from."""
    return (270.0 - np.degrees(np.arctan2(v, u))) % 360.0


PROFILE_NAMES = ('mu_mixr', 'fzl_agl', 'hgz_depth', 'shr1', 'shr9', 'u06', 'v06', 'u06p', 'v06p', 'u005', 'v005', 'mean312',
                 'maxshr_mmp', 'lr38', 'lr01', 'vt', 'tei', 'sb_li', 'shear_el', 'grw_alpha_el', 'srw_alpha_mid',
                 'tw2', 'rh02', 'spd02', 'dte02')


def _profile_strip(ds, z_dim):
    """_in_strips worker: the PROFILE_NAMES quantities for one strip of rows."""
    P = _Prof(ds, z_dim)
    g2, n = P.g2, P.n
    t2, q2, psfc, u10, v10 = P.t2, P.q2, P.psfc, P.u10, P.v10
    # most-unstable parcel: highest theta-e in the lowest 300 hPa (as for the effective inflow layer); its mixing ratio
    best, mq = _thetae_bolton(psfc, t2, q2), q2.copy()
    for k in range(P.p_lev.shape[0]):
        ok = P.valid[k] & (P.p_lev[k] >= psfc - 300.0)
        te = np.where(ok, _thetae_bolton(np.full(n, P.p_lev[k]), P.f['T'][k + 1], P.f['q'][k + 1]), -1.0)
        better = te > best
        best, mq = np.where(better, te, best), np.where(better, P.f['q'][k + 1], mq)
    fzl = P.crossing(273.15)
    hgz = P.crossing(243.15) - P.crossing(263.15)       # -10 to -30 C layer depth (SHARPpy's hgz)
    u1, v1 = P.at(1000.0, 'u', 'v')
    u9, v9 = P.at(9000.0, 'u', 'v')
    u06, v06 = P.mean_wind(0.0, 6000.0, 17, weighted=False)     # SPC's 0-6 km mean wind (DCP)
    u06p, v06p = P.mean_wind(0.0, 6000.0, 17)                    # SHARPpy's (BRN)
    u005, v005 = P.mean_wind(0.0, 500.0, 6)
    u312, v312 = P.mean_wind(3000.0, 12000.0, 19)
    # MCS maintenance: largest bulk shear between any height in the lowest 1 km and any height 6-10 km (Coniglio)
    lows = [P.at(h, 'u', 'v') for h in (0.0, 250.0, 500.0, 750.0, 1000.0)]
    maxshr = np.zeros(n)
    for h in np.arange(6000.0, 10001.0, 500.0):
        uh, vh = P.at(h, 'u', 'v')
        for ul, vl in lows:
            maxshr = np.maximum(maxshr, np.hypot(uh - ul, vh - vl))
    (t3,), (t8,), (t1,) = P.at(3000.0, 'T'), P.at(8000.0, 'T'), P.at(1000.0, 'T')
    lr38, lr01 = (t3 - t8) / 5.0, (t2 - t1) / 1.0
    # vertical totals (850 - 500 mb temperature); blank where 850 mb is below the ground
    t850, = P.at_p(850.0, 'T')
    t500, = P.at_p(500.0, 'T')
    vt = np.where(psfc > 850.0, t850 - t500, np.nan)
    # 0-2 km (every 250 m above the ground): mean RH (over ice below 0 C) and wind speed, theta-e change (Snow Squall
    # Parameter; this reproduces SPC's own values: ratio 1.01, r 0.94)
    rhs, sps = [], []
    for h in np.arange(250.0, 2001.0, 250.0):
        t, q, lnp, u, v = P.at(h, 'T', 'q', 'lnp', 'u', 'v')
        p_h = np.exp(lnp)
        e = p_h * q / (_EPS + q)
        es = np.where(t < 273.15, 6.112 * np.exp(22.46 * (t - 273.15) / (t - 0.53)), _es_hpa(t))
        rhs.append(np.clip(100.0 * e / np.maximum(es, 1e-5), 0.0, 105.0))
        sps.append(np.hypot(u, v))
    t2k, q2k, lnp2k = P.at(2000.0, 'T', 'q', 'lnp')
    dte02 = _thetae_bolton(np.exp(lnp2k), t2k, q2k) - _thetae_bolton(psfc, t2, q2)
    # theta-e difference in the lowest 3 km (SHARPpy thetae_diff): max - min, 0 if the max is above the min
    hs = np.arange(0.0, 3001.0, 250.0)
    tes = []
    for h in hs:
        t, q, lnp = P.at(h, 'T', 'q', 'lnp')
        tes.append(_thetae_bolton(np.exp(lnp), t, q))
    tes = np.array(tes)
    tei = np.where(hs[np.argmax(tes, axis=0)] > hs[np.argmin(tes, axis=0)], 0.0, tes.max(axis=0) - tes.min(axis=0))
    # surface-based lifted index at 500 mb (virtual temperatures, like SHARPpy's li5)
    tl = _lcl_t(t2, P.td2)
    p_lcl = np.minimum(psfc * (tl / t2) ** (1.0 / _KAPPA), psfc)
    lp0, lp1 = np.log(p_lcl), np.log(500.0)
    dl = (lp1 - lp0) / 24
    tp = tl.copy()
    for s in range(24):
        pa = np.exp(lp0 + s * dl)
        tp = _moist_to(tp, pa, pa * np.exp(dl))
    tp = np.where(p_lcl <= 500.0, t2 * (500.0 / psfc) ** _KAPPA, tp)
    qs5 = _EPS * _es_hpa(tp) / np.maximum(500.0 - _es_hpa(tp), 1.0)
    t5, q5 = P.at_p(500.0, 'T', 'q')
    sb_li = t5 * (1.0 + 0.608 * q5) - tp * (1.0 + 0.608 * qs5)
    # Large Hail Parameter wind terms (Johnson and Sugden 2014, as SHARPpy computes them)
    el = g2('mu_el_hght_agl') if 'mu_el_hght_agl' in ds.data_vars else np.full(n, np.nan)
    has_el = np.isfinite(el)
    ue, ve = P.at(np.where(has_el, el, 0.0), 'u', 'v')
    shear_el = np.where(has_el, np.hypot(ue - u10, ve - v10), np.nan)
    u36, v36 = P.mean_wind(3000.0, 6000.0, 7)
    grw = _wdir(ue, ve) - _wdir(u36, v36)
    grw = np.where(grw > 180.0, -10.0, grw)
    smu, smv = g2('supercell_right_mover_u'), g2('supercell_right_mover_v')
    u01, v01 = P.mean_wind(0.0, 1000.0, 5)
    srw = _wdir(u36 - smu, v36 - smv) - _wdir(u01 - smu, v01 - smv)
    tw2 = _wetbulb_k(psfc, t2, q2)
    out = (mq * 1000.0, fzl, hgz, np.hypot(u1 - u10, v1 - v10), np.hypot(u9 - u10, v9 - v10), u06, v06, u06p, v06p,
           u005, v005,
           np.hypot(u312, v312), maxshr, lr38, lr01, vt, tei, sb_li, shear_el, grw, srw, tw2,
           np.mean(rhs, axis=0), np.mean(sps, axis=0), dte02)
    return tuple(np.asarray(a, dtype=np.float32).reshape(P.shape) for a in out)


def _is_forecast(ds):
    return 'hrrr_label' in getattr(ds, 'attrs', {})


def _zdim_of(ds):
    return 'isobaric' if 'isobaric' in ds.dims else ('isobaricInhPa' if 'isobaricInhPa' in ds.dims else 'pressure')


_DERIVED = {}           # (id(ds), group) -> (ds, {name: array}) for views computed one at a time
_DERIVED_FULL = {}      # (file path, group) -> {name: whole-grid array}, filled by precompute_derived
_DERIVED_MAX = 32


def _derived_compute(ds_main, group):
    z_dim = _zdim_of(ds_main)
    if group == 'profile':
        return dict(zip(PROFILE_NAMES, _in_strips(_profile_strip, ds_main, z_dim)))
    if group == 'cape3':
        return {'cape3': _in_strips(compute_mlcape_0_3km, ds_main, z_dim)}
    if group == 'dcape':
        return {'dcape': _in_strips(compute_dcape_3d, ds_main, z_dim)}
    if group == 'ptype':
        return {'ptype': _in_strips(compute_ptype_bourgouin, ds_main, z_dim)}
    if group == 'sars':
        return _sars_fields(ds_main, z_dim)
    raise KeyError(group)


def _derived(ds_main, group):
    """{name: 2-D array} for one group of profile quantities ('profile', 'cape3', 'dcape', 'ptype', 'sars'): the
    renderer's whole-grid copy sliced to this view when there is one, otherwise computed for this view and kept."""
    src = ds_main.attrs.get('_src')
    full = _DERIVED_FULL.get((src, group)) if src else None
    if full is not None:
        crop = ds_main.attrs.get('_crop')
        if crop is None:
            return full
        r0, r1, c0, c1 = crop
        return {k: a[r0:r1, c0:c1] for k, a in full.items()}
    key = (id(ds_main), group)
    hit = _DERIVED.get(key)
    if hit is not None and hit[0] is ds_main:
        return hit[1]
    t0 = time.perf_counter()
    out = _derived_compute(ds_main, group)
    if LOG_TIMINGS:
        print(f"[derived] {group} for {ds_main['tmpk_2m'].shape} in {time.perf_counter() - t0:.1f}s", flush=True)
    while len(_DERIVED) >= _DERIVED_MAX:
        _DERIVED.pop(next(iter(_DERIVED)))
    _DERIVED[key] = (ds_main, out)
    return out


def precompute_derived(file_path):
    """Static renderer: the profile quantities for the whole grid of one file, once, before the workers fork (each
    worker then has them, and every area takes its slice)."""
    for k in [k for k in _DERIVED_FULL if k[0] != file_path]:
        del _DERIVED_FULL[k]
    ds = get_domain_dataset_and_grid(file_path, 'Full CONUS')[0]
    if _is_forecast(ds):
        ds = _fc_with_eff(file_path, 'Full CONUS')[0]
    groups = ['profile', 'ptype', 'sars']
    if not any(n in ds.data_vars for n in ('ml_cape_0_3km', 'cape_0_3km', 'ml3cape', 'mlcape_0_3km')):
        groups.append('cape3')
    if _is_forecast(ds) or 'dcape' not in ds.data_vars:
        groups.append('dcape')
    for group in groups:
        if (file_path, group) in _DERIVED_FULL:
            continue
        t0 = time.perf_counter()
        try:
            _DERIVED_FULL[(file_path, group)] = _derived_compute(ds, group)
            print(f"[derived] {group} (whole grid) in {time.perf_counter() - t0:.0f}s", flush=True)
        except Exception as e:
            print(f"[derived] {group}: {type(e).__name__}: {e}", flush=True)


def _cape3(ds_main):
    """0-3 km mixed-layer CAPE (J/kg): SPC's own where the file has it, else computed (SHARPpy's b3km)."""
    v = next((n for n in ('ml_cape_0_3km', 'cape_0_3km', 'ml3cape', 'mlcape_0_3km') if n in ds_main.data_vars), None)
    if v is not None:
        return np.maximum(np.nan_to_num(ds_main[v].values.astype(np.float64), nan=0.0), 0.0)
    return np.asarray(_derived(ds_main, 'cape3')['cape3'], dtype=np.float64)


def _dcape(ds_main):
    """Downdraft CAPE (J/kg, positive): SPC's own on analysis hours, computed on forecast hours (the HRRR file has none)."""
    if 'dcape' in ds_main.data_vars and not _is_forecast(ds_main):
        return np.abs(np.nan_to_num(ds_main['dcape'].values.astype(np.float64), nan=0.0))
    return np.asarray(_derived(ds_main, 'dcape')['dcape'], dtype=np.float64)


def _prof(ds_main, name):
    return np.asarray(_derived(ds_main, 'profile')[name], dtype=np.float64)


def _units_of(ds_main, var):
    return str(ds_main[var].attrs.get('units', '')).strip().lower().replace(' ', '')


def _pwat_inches(ds_main, var):
    a = ds_main[var].values.astype(np.float64)
    return a if _units_of(ds_main, var) in ('in', 'inch', 'inches') else a / 25.4   # kg m-2 (= mm) in both files


def _file_or(ds_main, names, fallback):
    """The first of names the file has (as float64), else fallback() -- for quantities SPC's file carries but the
    HRRR forecast file doesn't."""
    v = next((n for n in names if n in ds_main.data_vars), None)
    return ds_main[v].values.astype(np.float64) if v is not None else np.asarray(fallback(), dtype=np.float64)


def _sfc_vorticity(ds_main):
    """Surface (10 m) relative vorticity (1/s), from winds smoothed ~15 km first (as for the other derivatives)."""
    grad = _earth_gradient_fn(ds_main.longitude.values, ds_main.latitude.values)
    u = _smooth(ds_main['uwin_10m'].values.astype(np.float64), DIAG_INPUT_SMOOTH_PTS)
    v = _smooth(ds_main['vwin_10m'].values.astype(np.float64), DIAG_INPUT_SMOOTH_PTS)
    vx, _ = grad(v)
    _, uy = grad(u)
    return np.asarray(vx - uy, dtype=np.float64)


# ---- SARS hail (Jewell 2010; SHARPpy's sars.hail with its sounding database, data/sars_hail.txt) ----
_SARS_DB = None


def _sars_db():
    global _SARS_DB
    if _SARS_DB is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'sars_hail.txt')
        rows = []
        with open(path) as f:
            next(f)
            for line in f:
                parts = line.split()
                if len(parts) >= 13:
                    rows.append([float(x) for x in parts[2:13]])
        _SARS_DB = np.array(rows, dtype=np.float32)
    return _SARS_DB


def sars_hail(mumr, mucape, t500, lr75, shr6, shr9, shr3, chunk=8000):
    """SARS hail for each point: (mean reported hail size of the loose analog matches in inches, NaN without matches;
    share of those matches with hail 2 inches or larger, in %). Inputs: MU parcel mixing ratio (g/kg), MUCAPE (J/kg),
    500 mb temperature (C), 700-500 mb lapse rate (C/km), 0-6 / 0-9 / 0-3 km bulk shear (m/s). Loose-match ranges as
    in SHARPpy's sars.hail; database columns: size, MUCAPE, MUMR, 500T, 300T, 7-5 LR, 5-3 LR, 0-3, 0-6, 0-9 km shear,
    SRH3."""
    db = _sars_db()
    size, d_cape, d_mr, d_t5, d_lr, d_s3, d_s6, d_s9 = (db[:, i] for i in (0, 1, 2, 3, 5, 7, 8, 9))
    sig = (size >= 2.0)
    shape = np.shape(mucape)
    ins = [np.asarray(a, dtype=np.float32).ravel() for a in (mumr, mucape, t500, lr75, shr6, shr9, shr3)]
    avg = np.full(ins[0].size, np.nan, dtype=np.float32)
    pct = np.zeros(ins[0].size, dtype=np.float32)
    ok = (ins[1] > 0) & np.all([np.isfinite(a) for a in ins], axis=0)
    idx = np.flatnonzero(ok)
    for i0 in range(0, idx.size, chunk):
        j = idx[i0:i0 + chunk]
        mr, cape, t5, lr, s6, s9, s3 = (a[j][:, None] for a in ins)
        m = np.abs(cape - d_cape) <= 0.30 * cape
        m &= np.abs(mr - d_mr) <= 2.0
        m &= np.abs(lr - d_lr) <= 2.0
        m &= np.abs(t5 - d_t5) <= 9.0
        m &= np.abs(s6 - d_s6) <= 12.0
        m &= np.abs(s9 - d_s9) <= 22.0
        m &= np.abs(s3 - d_s3) <= 10.0
        nm = m.sum(axis=1)
        has = nm > 0
        avg[j] = np.where(has, (m * size).sum(axis=1) / np.maximum(nm, 1), np.nan)
        pct[j] = np.where(has, 100.0 * (m & sig).sum(axis=1) / np.maximum(nm, 1), 0.0)
    return avg.reshape(shape), pct.reshape(shape)


def _sars_fields(ds_main, z_dim):
    g = lambda n: ds_main[n].values.astype(np.float64)
    target_500 = 500 * 100 if ds_main[z_dim].values[0] > 2000 else 500
    t500 = ds_main.sel({z_dim: target_500}, method='nearest')['tmpk'].values.astype(np.float64) - 273.15
    avg, pct = sars_hail(_prof(ds_main, 'mu_mixr'), np.maximum(np.nan_to_num(g('mu_cape'), nan=0.0), 0.0), t500,
                         g('lapse_rate_700_500hPa'), np.hypot(g('shear_0_6km_u'), g('shear_0_6km_v')),
                         _prof(ds_main, 'shr9'), np.hypot(g('shear_0_3km_u'), g('shear_0_3km_v')))
    return {'sars_size': avg, 'sars_sig_pct': pct}


# ---- Precipitation type: Bourgouin (2000) energy method, with NCEP's decision tree (calwxt_bourg) ----
PTYPE_CODES = {'RA': 0, 'FZRA': 2, 'FZRA_IP': 3, 'IP': 5, 'SN': 8}


def compute_ptype_bourgouin(ds_main, z_dim):
    """Codes on SPC's precipitation-type scale (0 RA, 2 ZR, 3 ZR/IP, 5 IP, 8 SN; -1 where the surface and the lowest
    150 hPa average drier than 70% RH, standing in for 'no precipitation', since neither file has precipitation).
    Melting / refreezing energy of each 100-m slab up to 5 km: g ln(T/273.15) dz. NCEP's transition zones (5.6-13.2
    J/kg of surface warm layer) are split at the midpoint instead of its coin toss. Ground already above freezing
    under a rain profile stays rain; below freezing it is freezing rain."""
    P = _Prof(ds_main, z_dim)
    hs = np.arange(0.0, 5001.0, 100.0)
    ts = np.array([P.at(h, 'T')[0] for h in hs])                     # (51, n)
    tm = 0.5 * (ts[1:] + ts[:-1])
    e = 9.80665 * np.log(np.maximum(tm, 150.0) / 273.15) * 100.0      # J/kg per slab (+ warm, - cold)
    warm = tm > 273.15
    k = np.arange(tm.shape[0])[:, None]
    first_cold = np.where((~warm).any(axis=0), np.argmax(~warm, axis=0), tm.shape[0])
    sfc_top = np.where(warm[0], first_cold, 0)                        # slabs in the surface-based warm layer
    any_warm = warm.any(axis=0)
    hi = np.where(any_warm, tm.shape[0] - 1 - np.argmax(warm[::-1], axis=0), -1)   # highest warm slab
    sfc_layer = k < sfc_top[None, :]
    aloft = (k >= sfc_top[None, :]) & (k <= hi[None, :])
    surfw = np.where(sfc_layer & warm, e, 0.0).sum(axis=0)
    areape = np.where(aloft & warm, e, 0.0).sum(axis=0)
    areane = np.where(aloft & ~warm, -e, 0.0).sum(axis=0)
    c = PTYPE_CODES
    no_aloft = np.where(surfw < 5.6, c['SN'], np.where(surfw > 13.2, c['RA'], np.where(surfw < 9.4, c['SN'], c['RA'])))
    pellets = np.where(surfw < 5.6, c['IP'], np.where(surfw > 13.2, c['RA'], np.where(surfw < 9.4, c['IP'], c['RA'])))
    fz = np.where(P.t2 < 273.15, c['FZRA'], c['RA'])
    code = np.where(areape < 2.0, no_aloft,
                    np.where(areane > 66.0 + 0.66 * areape, pellets,
                             np.where(areane < 46.0 + 0.66 * areape, fz, c['FZRA_IP'])))
    tot, cnt = _rh_pct(P.psfc, P.t2, P.q2), np.ones(P.n)
    for lev in range(P.p_lev.shape[0]):
        ok = P.valid[lev] & (P.p_lev[lev] >= P.psfc - 150.0)
        rh = _rh_pct(np.full(P.n, P.p_lev[lev]), P.f['T'][lev + 1], P.f['q'][lev + 1])
        tot, cnt = tot + np.where(ok, rh, 0.0), cnt + ok
    code = np.where(tot / cnt >= 70.0, code, -1)
    return code.reshape(P.shape).astype(np.int16)


def compute_les1_fields(ds_main, z_dim):
    """Lake Effect Snow 1 fields: BL RH, Sfc-850mb temp difference, SBCAPE (column-by-column)."""
    p_1d = ds_main[z_dim].values.astype(np.float64)
    if p_1d[0] > 2000:
        p_1d = p_1d / 100.0
    spatial_dims = [d for d in ds_main['tmpk'].dims if d != z_dim]
    T_3d = ds_main['tmpk'].transpose(z_dim, *spatial_dims).values.astype(np.float64)
    q_3d = ds_main['mixr'].transpose(z_dim, *spatial_dims).values.astype(np.float64)
    if np.nanmedian(q_3d) > 0.1:
        q_3d = q_3d * 0.001

    p_sfc = ds_main['pres_sfc'].values.astype(np.float64) / 100.0
    T_sfc = ds_main['tmpk_2m'].values.astype(np.float64)
    Td_sfc = ds_main['dwpk_2m'].values.astype(np.float64)

    es_sfc = 6.112 * np.exp(17.67 * (T_sfc - 273.15) / np.maximum(T_sfc - 29.65, 1.0))
    e_sfc = 6.112 * np.exp(17.67 * (Td_sfc - 273.15) / np.maximum(Td_sfc - 29.65, 1.0))
    rh_sfc = np.clip((e_sfc / np.maximum(es_sfc, 1e-5)) * 100.0, 0.0, 100.0)

    p_3d = p_1d[:, None, None]
    es_3d = 6.112 * np.exp(17.67 * (T_3d - 273.15) / np.maximum(T_3d - 29.65, 1.0))
    e_3d = (p_3d * q_3d) / (0.62198 + q_3d)
    rh_3d = np.clip((e_3d / np.maximum(es_3d, 1e-5)) * 100.0, 0.0, 100.0)

    in_bl = (p_3d <= p_sfc[None, :, :]) & (p_3d >= (p_sfc[None, :, :] - 100.0))
    cnt = np.sum(in_bl, axis=0)
    bl_rh = (rh_sfc + np.sum(np.where(in_bl, rh_3d, 0.0), axis=0)) / (cnt + 1.0)

    target_850 = 850 * 100 if ds_main[z_dim].values[0] > 2000 else 850
    T_850 = ds_main.sel({z_dim: target_850}, method='nearest')['tmpk'].values.astype(np.float64)
    dt_sfc_850 = T_sfc - T_850
    sbcape = np.maximum(ds_main['sb_cape'].values.astype(np.float64), 0.0)
    return bl_rh, dt_sfc_850, sbcape


def compute_bl_wind(ds_main, z_dim):
    """Lowest-100 hPa mean wind (column-by-column)."""
    p_1d = ds_main[z_dim].values.astype(np.float64)
    if p_1d[0] > 2000:
        p_1d = p_1d / 100.0
    spatial_dims = [d for d in ds_main['uwin'].dims if d != z_dim]
    u_3d = ds_main['uwin'].transpose(z_dim, *spatial_dims).values.astype(np.float64)
    v_3d = ds_main['vwin'].transpose(z_dim, *spatial_dims).values.astype(np.float64)

    p_sfc = ds_main['pres_sfc'].values.astype(np.float64) / 100.0
    u_10m = ds_main['uwin_10m'].values.astype(np.float64)
    v_10m = ds_main['vwin_10m'].values.astype(np.float64)

    p_3d = p_1d[:, None, None]
    in_bl = (p_3d <= p_sfc[None, :, :]) & (p_3d >= (p_sfc[None, :, :] - 100.0))
    cnt = np.sum(in_bl, axis=0)
    u_bl = (u_10m + np.sum(np.where(in_bl, u_3d, 0.0), axis=0)) / (cnt + 1.0)
    v_bl = (v_10m + np.sum(np.where(in_bl, v_3d, 0.0), axis=0)) / (cnt + 1.0)
    return u_bl, v_bl


def compute_dcape_3d(ds_main, z_dim):
    """Downdraft CAPE (J/kg) as SHARPpy computes it: the parcel starts in the middle of the 100-hPa layer with the
    lowest mean theta-e among layers starting in the lowest 400 hPa, at that level's wet-bulb temperature, and sinks
    along a moist adiabat to the ground; DCAPE is the energy of its negative buoyancy (from temperature, as SHARPpy
    does). Used on forecast hours (SPC's analysis file has its own). (Dec 19: was the single level with the lowest
    theta-e 50-450 hPa above the ground, with virtual temperatures: correlation 0.62 with SPC's values.)"""
    P = _Prof(ds_main, z_dim)
    psfc = P.psfc
    te = []
    for d in np.arange(0.0, 501.0, 25.0):           # theta-e every 25 hPa from the ground up 500 hPa
        t, q = P.at_p(psfc - d, 'T', 'q')
        te.append(_thetae_bolton(psfc - d, t, q))
    te = np.array(te)
    best, start = np.full(P.n, np.inf), psfc - 50.0
    for i in range(17):                             # layer bottoms 0..400 hPa above the ground
        m = te[i:i + 5].mean(axis=0)
        better = m < best
        best, start = np.where(better, m, best), np.where(better, psfc - 25.0 * i - 50.0, start)
    t0, q0 = P.at_p(start, 'T', 'q')
    tp, tenv = _wetbulb_k(start, t0, q0), t0
    k = 24
    lp = np.log(start)
    dl = (np.log(psfc) - lp) / k
    dcape = np.zeros(P.n)
    for _ in range(k):
        pa = np.exp(lp)
        tp2 = _moist_to(tp, pa, pa * np.exp(dl))
        lp = lp + dl
        tenv2, = P.at_p(np.exp(lp), 'T')
        # g (Te - Tp) / Te dz, with g dz = Rd Te dln(p) (hypsometric): Rd (Te - Tp) dln(p)
        dcape += _RD * 0.5 * ((tenv - tp) + (tenv2 - tp2)) * dl
        tp, tenv = tp2, tenv2
    return np.maximum(dcape, 0.0).reshape(P.shape)


def compute_mlcape_0_3km(ds_main, z_dim):
    """0-3 km CAPE (J/kg) of the 100 mb mixed-layer parcel, counted only above its LCL like SHARPpy's b3km (0 when the
    LCL is above 3 km). The parcel's potential temperature and mixing ratio are pressure-weighted means over the lowest
    100 mb (every 5 mb), like SHARPpy's. Used on forecast hours (SPC's file has ml_cape_0_3km); this reproduces SPC's
    values on HRRR forecast soundings (ratio 0.98). (Dec 19: it averaged the 2-m values with whole pressure levels,
    which leaned on the surface, and counted warm air below the LCL: ~1.3-1.5x SPC's values.)"""
    P = _Prof(ds_main, z_dim)
    psfc = P.psfc
    th_sum = q_sum = w_sum = 0.0
    for dp in np.arange(0.0, 100.1, 5.0):
        pm = psfc - dp
        tm, qm = P.at_p(pm, 'T', 'q')
        th_sum, q_sum, w_sum = th_sum + tm * (1000.0 / pm) ** _KAPPA * pm, q_sum + qm * pm, w_sum + pm
    thm, qm = th_sum / w_sum, q_sum / w_sum
    t0 = thm * (psfc / 1000.0) ** _KAPPA
    tl = _lcl_t(t0, np.minimum(_td_from_q(psfc, qm), t0))
    plcl = psfc * (tl / t0) ** (1.0 / _KAPPA)
    p3 = np.minimum(P.p_at(3000.0), psfc - 1.0)
    k = 40
    lps = np.log(psfc)
    dl = (np.log(p3) - lps) / k
    tp = t0.copy()
    cape = np.zeros(P.n)
    for s_ in range(k):
        pa, pb = np.exp(lps + s_ * dl), np.exp(lps + (s_ + 1) * dl)
        dry = thm * (pb / 1000.0) ** _KAPPA
        cross = (pa > plcl) & (pb <= plcl)
        p0, tt = np.where(cross, plcl, pa), np.where(cross, tl, tp)
        tpb = np.where(pb > plcl, dry, _moist_to(tt, p0, pb))
        pm = np.exp(0.5 * (np.log(pa) + np.log(pb)))
        tpm = 0.5 * (tp + tpb)
        sat = pm <= plcl
        qp = np.where(sat, _EPS * _es_hpa(tpm) / np.maximum(pm - _es_hpa(tpm), 1.0), qm)
        te, qe = P.at_p(pm, 'T', 'q')
        b = tpm * (1.0 + 0.608 * qp) - te * (1.0 + 0.608 * qe)
        cape += np.where(sat, np.maximum(_RD * b * (-dl), 0.0), 0.0)
        tp = tpb
    return cape.reshape(P.shape)


def compute_dgz_depth_and_rh(ds_main, z_dim):
    """Depth (m) of the -12 to -17 C layer and its mean RH (%).

    The SFCOA file has temperature on only 925/850/700/500/250 mb, blank below the ground. So each column's
    profile starts at the surface (2-m temperature and dewpoint at ground height) and goes up through the
    levels above the ground; the layer's edges are where that profile crosses -12 and -17 C, and its mean RH is
    the profile's RH (linear in height) averaged over 7 even steps through the layer. Ground already colder than
    -17 C means no layer above it: depth 0, RH blank. (Dec 10: before this, RH came from the level nearest the
    layer's middle and went blank wherever a level below it was underground -- most of the West -- and the depth
    went blank on high terrain, so the lines broke up.)
    """
    eps = 0.62198
    p_1d = ds_main[z_dim].values.astype(np.float64)
    if p_1d[0] > 2000:
        p_1d = p_1d / 100.0
    spatial_dims = [d for d in ds_main['tmpk'].dims if d != z_dim]
    T_3d = ds_main['tmpk'].transpose(z_dim, *spatial_dims).values.astype(np.float64)
    q_3d = ds_main['mixr'].transpose(z_dim, *spatial_dims).values.astype(np.float64)
    z_3d = ds_main['hght'].transpose(z_dim, *spatial_dims).values.astype(np.float64)
    if np.nanmedian(q_3d) > 0.1:
        q_3d = q_3d * 0.001
    if p_1d[0] < p_1d[-1]:                       # bottom level first
        p_1d = p_1d[::-1]
        T_3d, q_3d, z_3d = T_3d[::-1], q_3d[::-1], z_3d[::-1]

    p_sfc = ds_main['pres_sfc'].values.astype(np.float64) / 100.0
    sfc_var = next((v for v in ['hght_sfc', 'orog', 'sfc_hght'] if v in ds_main.data_vars), None)
    z_sfc = ds_main[sfc_var].values.astype(np.float64) if sfc_var else np.nanmin(z_3d, axis=0)

    def _es(t_k):
        return 6.112 * np.exp(17.67 * (t_k - 273.15) / np.maximum(t_k - 29.65, 1.0))

    T_c = T_3d - 273.15
    e = (p_1d[:, None, None] * q_3d) / (eps + q_3d)
    rh_3d = np.clip(e / np.maximum(_es(T_3d), 1e-5) * 100.0, 0.0, 100.0)

    t2k = ds_main['tmpk_2m'].values.astype(np.float64)
    t_sfc = t2k - 273.15
    if 'dwpk_2m' in ds_main.data_vars:
        rh_sfc = np.clip(_es(ds_main['dwpk_2m'].values.astype(np.float64)) / np.maximum(_es(t2k), 1e-5) * 100.0, 0.0, 100.0)
    else:
        rh_sfc = np.full_like(t_sfc, np.nan)     # then RH comes from the levels above the ground only

    # the profile's segments, bottom up: surface -> first level above the ground -> next level ...
    segs = []
    have = np.isfinite(z_sfc) & np.isfinite(t_sfc)
    zp, tp, rp = z_sfc.copy(), t_sfc.copy(), rh_sfc.copy()
    for k in range(len(p_1d)):
        ok = np.isfinite(T_c[k]) & np.isfinite(z_3d[k]) & (p_1d[k] <= p_sfc) & (z_3d[k] > np.where(np.isfinite(z_sfc), z_sfc, -1e9))
        segs.append((zp.copy(), tp.copy(), rp.copy(), z_3d[k], T_c[k], rh_3d[k], have & ok))
        zp, tp, rp = np.where(ok, z_3d[k], zp), np.where(ok, T_c[k], tp), np.where(ok, rh_3d[k], rp)
        have = have | ok

    def _first_crossing(c, z_floor):
        """Lowest height (at or above z_floor) where the profile cools through c going up."""
        out = np.full_like(t_sfc, np.nan)
        for z0, t0, _, z1, t1, _, use in segs:
            hit = use & np.isnan(out) & (t0 >= c) & (t1 < c)
            if np.any(hit):
                zc = z0 + (t0 - c) / np.where(t0 - t1 > 1e-6, t0 - t1, 1e-6) * (z1 - z0)
                out = np.where(hit & (np.isnan(z_floor) | (zc >= z_floor)), zc, out)
        return out

    z_m12 = _first_crossing(-12.0, np.full_like(t_sfc, np.nan))
    sfc_in = np.isfinite(z_sfc) & (t_sfc < -12.0) & (t_sfc >= -17.0)      # the layer starts at the ground
    z_m12 = np.where(np.isnan(z_m12) & sfc_in, z_sfc, z_m12)
    z_m17 = _first_crossing(-17.0, z_m12)
    dgz_depth = np.where(np.isfinite(z_m12) & np.isfinite(z_m17), np.maximum(z_m17 - z_m12, 0.0), np.nan)
    too_cold = np.isnan(z_m12) & np.isfinite(t_sfc) & (t_sfc < -17.0)    # no layer above the ground
    dgz_depth = np.where(too_cold, 0.0, dgz_depth)

    # mean RH: the profile's RH at 7 even steps from the bottom of the layer to the top
    tot = np.zeros_like(t_sfc)
    cnt = np.zeros_like(t_sfc)
    layer = np.isfinite(dgz_depth) & (dgz_depth > 0)
    for f in np.linspace(0.0, 1.0, 7):
        h = z_m12 + f * (z_m17 - z_m12)
        val = np.full_like(t_sfc, np.nan)
        for z0, _, r0, z1, _, r1, use in segs:
            m = layer & use & np.isnan(val) & (z0 <= h) & (h <= z1)
            if np.any(m):
                w = (h - z0) / np.where(z1 - z0 > 1e-6, z1 - z0, 1e-6)
                val = np.where(m, r0 + w * (r1 - r0), val)
        good = np.isfinite(val)
        tot += np.where(good, val, 0.0)
        cnt += good
    dgz_rh = np.where(layer & (cnt > 0), tot / np.maximum(cnt, 1), np.nan)
    return dgz_depth, dgz_rh


def compute_ptype_spc(ds_main, z_dim):
    direct_var = next((v for v in ['ptype', 'wx_type', 'precip_type', 'spc_ptype'] if v in ds_main.data_vars), None)
    if direct_var is not None:
        return np.rint(ds_main[direct_var].values).astype(int)

    mask_keys = {
        'rain': next((v for v in ['crain', 'rain_mask', 'cat_rain'] if v in ds_main.data_vars), None),
        'frzr': next((v for v in ['cfrzr', 'frzr_mask', 'cat_frzr'] if v in ds_main.data_vars), None),
        'icep': next((v for v in ['cicep', 'icep_mask', 'cat_icep'] if v in ds_main.data_vars), None),
        'snow': next((v for v in ['csnow', 'snow_mask', 'cat_snow'] if v in ds_main.data_vars), None),
    }
    if any(mask_keys.values()):
        ny, nx = ds_main['tmpk_2m'].shape
        ptype = np.full((ny, nx), -1, dtype=int)
        r = (ds_main[mask_keys['rain']].values > 0.5) if mask_keys['rain'] else np.zeros((ny, nx), dtype=bool)
        z = (ds_main[mask_keys['frzr']].values > 0.5) if mask_keys['frzr'] else np.zeros((ny, nx), dtype=bool)
        i = (ds_main[mask_keys['icep']].values > 0.5) if mask_keys['icep'] else np.zeros((ny, nx), dtype=bool)
        s = (ds_main[mask_keys['snow']].values > 0.5) if mask_keys['snow'] else np.zeros((ny, nx), dtype=bool)
        ptype = np.where(r, 0, ptype)
        ptype = np.where(s, 7, ptype)
        ptype = np.where(i, 5, ptype)
        ptype = np.where(z, 2, ptype)
        ptype = np.where(z & i, 3, ptype)
        ptype = np.where(i & s, 6, ptype)
        return ptype

    return compute_ptype_bourgouin(ds_main, z_dim)


# --- DATA EXTRACTION ---
# --- BELOW-GROUND FILL FOR PRESSURE-LEVEL MAPS ---
# The SFCOA-HRRR file leaves 850/700mb blank wherever that level is underground (most of the West).
# Model pressure-level output used for maps like SPC's normally extrapolates there instead. We do the
# same: start from the nearest level above ground and come down to the target level using a standard
# 6.5 K/km lapse rate (temperature) and the hypsometric equation (height). Winds and moisture take the
# value from that nearest above-ground level. These are not real observations, only continuity.
_LAPSE_EXP = 0.190263          # Rd * 6.5 K/km / g
_RD_OVER_G = 287.05 / 9.80665


def _level_fields_filled(ds_main, z_dim, ds_level, level_hpa):
    names = [n for n in ('tmpk', 'hght', 'uwin', 'vwin', 'mixr') if n in ds_level.data_vars]
    out = {n: ds_level[n].values.astype(np.float64) for n in names}
    if 'tmpk' not in out or 'hght' not in out:
        return out
    need = ~(np.isfinite(out['tmpk']) & np.isfinite(out['hght']))
    if not need.any():
        return out
    p_all = ds_main[z_dim].values.astype(np.float64)
    p_hpa = p_all / 100.0 if np.nanmax(p_all) > 2000 else p_all
    # levels above the target (lower pressure), nearest first
    for k in [int(k) for k in np.argsort(-p_hpa) if p_hpa[k] < level_hpa - 0.5]:
        if not need.any():
            break
        lev_k = ds_main.isel({z_dim: k})
        t_k = lev_k['tmpk'].values.astype(np.float64)
        z_k = lev_k['hght'].values.astype(np.float64)
        use = need & np.isfinite(t_k) & np.isfinite(z_k)
        if not use.any():
            continue
        p_k = p_hpa[k]
        t_new = t_k * (level_hpa / p_k) ** _LAPSE_EXP
        z_new = z_k - _RD_OVER_G * 0.5 * (t_k + t_new) * np.log(level_hpa / p_k)
        out['tmpk'] = np.where(use, t_new, out['tmpk'])
        out['hght'] = np.where(use, z_new, out['hght'])
        for n in ('uwin', 'vwin', 'mixr'):
            if n in out:
                out[n] = np.where(use & ~np.isfinite(out[n]), lev_k[n].values.astype(np.float64), out[n])
        need &= ~use
    return out


def _layer_mean_theta_wind(ds_main, z_dim, layer):
    """Layer-mean potential temperature (K) and wind (m/s): the mean of the layer's bottom and top levels.
    Levels below the ground are filled from above, as on the single-level maps. A 'sfc' bottom uses the 2-m theta
    and 10-m wind, and the surface alone where the top level is below the ground. Returns (theta, u, v, note)."""
    p_vals = ds_main[z_dim].values.astype(np.float64)
    p_hpa = p_vals / 100.0 if np.nanmax(p_vals) > 2000 else p_vals
    parts, note = [], ''
    for lev in layer:
        if lev == 'sfc':
            t2m = ds_main['tmpk_2m'].values.astype(np.float64)
            psfc = ds_main['pres_sfc'].values.astype(np.float64)
            parts.append((t2m * (100000.0 / psfc) ** 0.2857, ds_main['uwin_10m'].values.astype(np.float64),
                          ds_main['vwin_10m'].values.astype(np.float64)))
            continue
        k = int(np.argmin(np.abs(p_hpa - lev)))
        actual = float(p_hpa[k])
        if abs(actual - lev) > 1:
            note = f" (file has no {lev}mb; using {actual:.0f}mb)"
        lv = _level_fields_filled(ds_main, z_dim, ds_main.isel({z_dim: k}), actual)
        parts.append((lv['tmpk'] * (1000.0 / actual) ** 0.2857, lv['uwin'], lv['vwin']))
    theta, u, v = (0.5 * (parts[0][i] + parts[1][i]) for i in range(3))
    if layer[0] == 'sfc':
        under = ds_main['pres_sfc'].values.astype(np.float64) / 100.0 < layer[1]
        theta, u, v = (np.where(under, parts[0][i], x) for i, x in enumerate((theta, u, v)))
    return theta, u, v, note


def _epvg_fields(ds_main, z_dim, cfg):
    """(EPVg in PVU, frontogenesis at the layer's base in K/100km/3hr, layer-mean RH in %) for cfg['layer'].

    EPVg = -g [ (f + zeta_g) d(theta_e)/dp - d(v_g)/dp d(theta_e)/dx + d(u_g)/dp d(theta_e)/dy ], from the layer's
    two levels: vertical derivatives as differences across the layer, horizontal ones from the layer means.
    Geostrophic wind from heights smoothed by cfg['height_smooth_km'] (raw 3-km heights make it noisy). All three
    fields are blank where the layer's base is below the ground (those levels are only filled in from above)."""
    grad = _earth_gradient_fn(ds_main.longitude.values, ds_main.latitude.values)
    lat = np.asarray(ds_main.latitude.values, dtype=np.float64)
    f_cor = 2.0 * 7.2921e-5 * np.sin(np.deg2rad(lat))
    p_vals = ds_main[z_dim].values.astype(np.float64)
    p_hpa = p_vals / 100.0 if np.nanmax(p_vals) > 2000 else p_vals
    g_per_kg = _mixr_is_g_per_kg(ds_main, z_dim)
    sh = cfg.get('height_smooth_km', 45.0) / 3.0          # grid points (3 km)
    s_in = DIAG_INPUT_SMOOTH_PTS
    lv = []
    for lev in cfg['layer']:
        k = int(np.argmin(np.abs(p_hpa - lev)))
        pa = float(p_hpa[k])
        fl = _level_fields_filled(ds_main, z_dim, ds_main.isel({z_dim: k}), pa)
        t = fl['tmpk']
        q = np.maximum(fl['mixr'] * (0.001 if g_per_kg else 1.0), 1e-7)
        td = np.minimum(_td_from_q(pa, q), t)
        th_e = t * (1000.0 / pa) ** (0.2854 * (1 - 0.28 * q)) * np.exp(q * (1 + 0.81 * q) * (3376.0 / _lcl_t(t, td) - 2.54))
        rh = np.clip(_es_hpa(td) / _es_hpa(t) * 100.0, 0.0, 100.0)
        zx, zy = grad(_smooth(fl['hght'], sh))
        ug, vg = -9.80665 / f_cor * zy, 9.80665 / f_cor * zx
        lv.append(dict(p=pa, t=t, u=fl['uwin'], v=fl['vwin'], th_e=_smooth(th_e, s_in), rh=rh, ug=ug, vg=vg))
    b, t_ = lv
    dp = (t_['p'] - b['p']) * 100.0                          # Pa (negative: the top has the lower pressure)
    dth_dp = (t_['th_e'] - b['th_e']) / dp
    dug_dp, dvg_dp = (t_['ug'] - b['ug']) / dp, (t_['vg'] - b['vg']) / dp
    tx, ty = grad(0.5 * (b['th_e'] + t_['th_e']))
    vgx, _ = grad(0.5 * (b['vg'] + t_['vg']))
    _, ugy = grad(0.5 * (b['ug'] + t_['ug']))
    epv = -9.80665 * ((f_cor + vgx - ugy) * dth_dp - dvg_dp * tx + dug_dp * ty) * 1e6
    fgen = _fgen_and_tadv(grad, b['t'] * (1000.0 / b['p']) ** 0.2857, b['u'], b['v'], 'fgen')
    rh = 0.5 * (b['rh'] + t_['rh'])
    under = ds_main['pres_sfc'].values.astype(np.float64) / 100.0 < cfg['layer'][0]
    return tuple(np.where(under, np.nan, x) for x in (epv, fgen, rh))


_EARTH_R = 6371000.0


def _earth_gradient_fn(lons, lats):
    """Returns grad(f) -> (df/dx east, df/dy north) in per-meter units on the curvilinear grid.
    Uses each point's real east/north spacing, so it matches the earth-relative winds."""
    lon_r = np.deg2rad(np.asarray(lons, dtype=np.float64))
    lat_r = np.deg2rad(np.asarray(lats, dtype=np.float64))
    coslat = np.cos(lat_r)
    dlon_j, dlon_i = np.gradient(lon_r)
    dlat_j, dlat_i = np.gradient(lat_r)
    xe_i = (_EARTH_R * coslat * dlon_i).astype(np.float32); yn_i = (_EARTH_R * dlat_i).astype(np.float32)
    xe_j = (_EARTH_R * coslat * dlon_j).astype(np.float32); yn_j = (_EARTH_R * dlat_j).astype(np.float32)
    det = xe_i * yn_j - xe_j * yn_i
    det = np.where(np.abs(det) < 1.0, np.float32(1.0), det)
    del lon_r, lat_r, coslat, dlon_j, dlon_i, dlat_j, dlat_i

    def grad(f):
        f_j, f_i = np.gradient(np.asarray(f, dtype=np.float32))
        return (f_i * yn_j - f_j * yn_i) / det, (xe_i * f_j - xe_j * f_i) / det
    return grad


DIAG_INPUT_SMOOTH_PTS = 5.0   # ~15 km Gaussian on temperature and wind before taking derivatives


def _fgen_and_tadv(grad, temp, u, v, which):
    """Petterssen frontogenesis (K/100km/3hr) of temp (potential temperature) or
    temperature advection (10^-5 C/s) of temp."""
    s = DIAG_INPUT_SMOOTH_PTS
    t = _smooth(temp, s).astype(np.float32)
    us = _smooth(u, s).astype(np.float32)
    vs = _smooth(v, s).astype(np.float32)
    tx, ty = grad(t)
    if which == 'tadv':
        return -(us * tx + vs * ty) * 1e5
    ux, uy = grad(us)
    vx, vy = grad(vs)
    mag = np.maximum(np.hypot(tx, ty), 1e-12)
    f = -(tx * (tx * ux + ty * vx) + ty * (tx * uy + ty * vy)) / mag
    return f * 1.08e9   # K/m/s -> K/100km/3hr


def get_parameter_data(ds_main, param_key):
    cfg = PARAMETERS[param_key]

    if 'isobaric' in ds_main.dims:
        z_dim = 'isobaric'
    elif 'isobaricInhPa' in ds_main.dims:
        z_dim = 'isobaricInhPa'
    else:
        z_dim = 'pressure'

    if cfg.get('plot_type') == 'hodograph':
        return None, None, {}    # drawn directly from the sounding columns (see _draw_hodographs)

    if cfg.get('plot_type') == 'level_diag':
        grad = _earth_gradient_fn(ds_main.longitude.values, ds_main.latitude.values)
        extra_fields = {}
        if cfg['level'] == 'sfc':
            t2m = ds_main['tmpk_2m'].values.astype(np.float64)
            psfc = ds_main['pres_sfc'].values.astype(np.float64)
            temp = t2m * (100000.0 / psfc) ** 0.2857          # potential temperature (K)
            u = ds_main['uwin_10m'].values.astype(np.float64)
            v = ds_main['vwin_10m'].values.astype(np.float64)
            extra_fields['theta_k'] = temp
        elif isinstance(cfg['level'], tuple):
            temp, u, v, note = _layer_mean_theta_wind(ds_main, z_dim, cfg['level'])
            extra_fields['theta_k'] = temp
            if note:
                extra_fields['level_note'] = note
        else:
            p_vals = ds_main[z_dim].values.astype(np.float64)
            p_hpa = p_vals / 100.0 if np.nanmax(p_vals) > 2000 else p_vals
            k = int(np.argmin(np.abs(p_hpa - cfg['level'])))
            actual = float(p_hpa[k])
            lv = _level_fields_filled(ds_main, z_dim, ds_main.isel({z_dim: k}), actual)
            u, v = lv['uwin'], lv['vwin']
            temp = lv['tmpk'] * (1000.0 / actual) ** 0.2857 if cfg['diag'] == 'fgen' else lv['tmpk']
            extra_fields['heights_m'] = lv['hght']
            extra_fields['temp_c'] = lv['tmpk'] - 273.15
            if abs(actual - cfg['level']) > 1:
                extra_fields['level_note'] = f" (file has no {cfg['level']}mb; showing {actual:.0f}mb)"
        field = _fgen_and_tadv(grad, temp, u, v, cfg['diag'])
        return field, (u * 1.94384, v * 1.94384), extra_fields

    elif cfg.get('plot_type') == 'pres_change':
        return ((ds_main['pres_msl'].values * 0.01, ds_main['pres_sfc'].values * 0.01),
                (ds_main['uwin_10m'].values * 1.94384, ds_main['vwin_10m'].values * 1.94384), None)

    elif cfg.get('plot_type') == 'upper_air':
        level = cfg['level']
        target_level = level * 100 if ds_main[z_dim].values[0] > 2000 else level
        ds_level = ds_main.sel({z_dim: target_level}, method='nearest')
        # Fill points where this level is below ground (the SFCOA file leaves them blank), so contours
        # run continuously across the high terrain like SPC's maps.
        lv = _level_fields_filled(ds_main, z_dim, ds_level, level)

        u = lv['uwin'] * cfg['scale']
        v = lv['vwin'] * cfg['scale']
        speed = np.hypot(u, v)

        extra_fields = {}
        if 'height_levels' in cfg:
            extra_fields['heights_dam'] = lv['hght'] / 10.0
        if 'temp_levels' in cfg:
            extra_fields['temp_c'] = lv['tmpk'] - 273.15
        if cfg.get('plot_rh'):
            target_500 = 500 * 100 if ds_main[z_dim].values[0] > 2000 else 500
            ds_500 = ds_main.sel({z_dim: target_500}, method='nearest')
            rh_700 = mpcalc.relative_humidity_from_mixing_ratio(700 * units.hPa, lv['tmpk'] * units.K, lv['mixr']).to('percent')
            rh_500 = mpcalc.relative_humidity_from_mixing_ratio(500 * units.hPa, ds_500['tmpk'].values * units.K, ds_500['mixr'].values).to('percent')
            extra_fields['mean_rh'] = (rh_700.magnitude + rh_500.magnitude) / 2.0
        if cfg.get('dwpt_levels') is not None and 'mixr' in lv:
            q = lv['mixr'].astype(np.float64)
            if _mixr_is_g_per_kg(ds_main, z_dim):
                q = q * 0.001
            e_hpa = np.maximum(level * q / (0.62198 + q), 1e-3)
            ln_e = np.log(e_hpa / 6.112)
            extra_fields['dwpt_c'] = 243.5 * ln_e / (17.67 - ln_e)
        if cfg.get('plot_divergence'):
            u_metric = lv['uwin'] * units('m/s')
            v_metric = lv['vwin'] * units('m/s')
            dx, dy = mpcalc.lat_lon_grid_deltas(ds_main.longitude.values, ds_main.latitude.values)
            div = mpcalc.divergence(u_metric, v_metric, dx=dx, dy=dy) * 1e5
            extra_fields['divergence'] = ndimage.gaussian_filter(div.magnitude, sigma=cfg.get('div_smoothing', 15))  # grid pts (3 km each)

        return speed, (u, v), extra_fields

    elif cfg.get('plot_type') == 'mtrans_850':
        mt_u, mt_v, lv, q = _mtrans_850_fields(ds_main, z_dim, cfg.get('level', 850))
        level = cfg.get('level', 850)
        t = lv['tmpk']
        e_hpa = np.maximum(level * q / (0.62198 + q), 1e-5)
        ln_e = np.log(e_hpa / 6.112)
        td = np.minimum(243.5 * ln_e / (17.67 - ln_e) + 273.15, t)
        tl = 1.0 / (1.0 / np.maximum(td - 56.0, 1.0) + np.log(np.maximum(t / td, 1.0)) / 800.0) + 56.0
        theta_e = t * (1000.0 / level) ** (0.2854 * (1.0 - 0.28 * q)) * np.exp(   # Bolton (1980), as elsewhere here
            q * (1.0 + 0.81 * q) * (3376.0 / tl - 2.54))
        return np.hypot(mt_u, mt_v), (mt_u, mt_v), {'hght': lv['hght'], 'theta_e': theta_e}

    elif param_key == '10m Wind Speed (kt)':
        u = ds_main['uwin_10m'].values * cfg['scale']
        v = ds_main['vwin_10m'].values * cfg['scale']
        return np.hypot(u, v), (u, v), None

    elif cfg.get('plot_type') == 'theta_e_composite':
        t2m = ds_main['tmpk_2m'].values * units.K
        d2m = ds_main['dwpk_2m'].values * units.K
        sp = ds_main['pres_sfc'].values * units.Pa
        theta_e = mpcalc.equivalent_potential_temperature(sp, t2m, d2m).to('kelvin')
        mslp = ds_main['pres_msl'].values * 0.01
        return (theta_e.magnitude, mslp), (ds_main['uwin_10m'].values * 1.94384, ds_main['vwin_10m'].values * 1.94384), None

    elif cfg.get('plot_type') == 'sfc_composite':
        t2m_f = (ds_main['tmpk_2m'].values - 273.15) * 9/5 + 32
        d2m_f = (ds_main['dwpk_2m'].values - 273.15) * 9/5 + 32
        mslp = ds_main['pres_msl'].values * 0.01
        return (t2m_f, d2m_f, mslp), (ds_main['uwin_10m'].values * 1.94384, ds_main['vwin_10m'].values * 1.94384), None

    elif cfg.get('plot_type') == 'composite':
        t2m = ds_main['tmpk_2m'].values * units.K
        d2m = ds_main['dwpk_2m'].values * units.K
        sp = ds_main['pres_sfc'].values * units.Pa
        theta = mpcalc.potential_temperature(sp, t2m).to('kelvin')
        mixing_ratio = mpcalc.mixing_ratio_from_relative_humidity(sp, t2m, mpcalc.relative_humidity_from_dewpoint(t2m, d2m)).to('g/kg')
        return (theta.magnitude, mixing_ratio.magnitude), None, None

    elif cfg.get('plot_type') == 'moisture_convergence':
        t2m = ds_main['tmpk_2m'].values * units.K
        d2m = ds_main['dwpk_2m'].values * units.K
        sp = ds_main['pres_sfc'].values * units.Pa
        u_ms = ds_main['uwin_10m'].values * units('m/s')
        v_ms = ds_main['vwin_10m'].values * units('m/s')
        mixing_ratio = mpcalc.mixing_ratio_from_relative_humidity(sp, t2m, mpcalc.relative_humidity_from_dewpoint(t2m, d2m)).to('g/kg')
        dx, dy = mpcalc.lat_lon_grid_deltas(ds_main.longitude.values, ds_main.latitude.values)
        # Smooth wind and moisture first (~15 km) so the derivative isn't taken on 3-km grid noise,
        # then express in SPC's units: 10^-4 g/kg/s (the old 10^-5 scale made every value 10x larger)
        s_in = cfg.get('mconv_input_sigma_pts', 5.0)
        q_s = _smooth(mixing_ratio.magnitude, s_in) * units('g/kg')
        u_s = _smooth(ds_main['uwin_10m'].values, s_in) * units('m/s')
        v_s = _smooth(ds_main['vwin_10m'].values, s_in) * units('m/s')
        mfc = -mpcalc.divergence(u_s * q_s, v_s * q_s, dx=dx, dy=dy).to('g/kg/s').magnitude * 1e4
        return (mixing_ratio.magnitude, mfc), (ds_main['uwin_10m'].values * 1.94384, ds_main['vwin_10m'].values * 1.94384), None

    elif cfg.get('plot_type') == 'shear':
        scale = cfg.get('scale', 1.94384)
        u_candidates = cfg['var_u'] if isinstance(cfg['var_u'], list) else [cfg['var_u']]
        v_candidates = cfg['var_v'] if isinstance(cfg['var_v'], list) else [cfg['var_v']]
        u_var = next((v for v in u_candidates if v in ds_main.data_vars), None)
        v_var = next((v for v in v_candidates if v in ds_main.data_vars), None)

        if u_var is not None and v_var is not None:
            u_kt = ds_main[u_var].values * scale
            v_kt = ds_main[v_var].values * scale
        elif 'srw_layer_m' in cfg:
            z_bot, z_top = cfg['srw_layer_m']
            spatial_dims = [d for d in ds_main['uwin'].dims if d != z_dim]
            u_3d = ds_main['uwin'].transpose(z_dim, *spatial_dims).values
            v_3d = ds_main['vwin'].transpose(z_dim, *spatial_dims).values
            z_3d = ds_main['hght'].transpose(z_dim, *spatial_dims).values

            sfc_var = next((v for v in ['hght_sfc', 'orog', 'sfc_hght'] if v in ds_main.data_vars), None)
            z_sfc = ds_main[sfc_var].values if sfc_var else np.nanmin(z_3d, axis=0)
            z_agl = z_3d - z_sfc[None, :, :]

            in_layer = (z_agl >= z_bot) & (z_agl <= z_top)
            count = np.sum(in_layer, axis=0)
            u_mean = np.where(count > 0, np.nansum(np.where(in_layer, u_3d, 0.0), axis=0) / np.maximum(count, 1), np.nan)
            v_mean = np.where(count > 0, np.nansum(np.where(in_layer, v_3d, 0.0), axis=0) / np.maximum(count, 1), np.nan)

            if np.any(count == 0):
                z_mid = 0.5 * (z_bot + z_top)
                # levels below the ground are blank: skip them (argmin would pick a blank one)
                nearest_k = np.argmin(np.where(np.isfinite(z_agl), np.abs(z_agl - z_mid), np.inf), axis=0)
                jj, ii = np.meshgrid(np.arange(u_mean.shape[0]), np.arange(u_mean.shape[1]), indexing='ij')
                u_mean = np.where(count > 0, u_mean, u_3d[nearest_k, jj, ii])
                v_mean = np.where(count > 0, v_mean, v_3d[nearest_k, jj, ii])

            u_kt = (u_mean - ds_main['supercell_right_mover_u'].values) * scale
            v_kt = (v_mean - ds_main['supercell_right_mover_v'].values) * scale
        else:
            raise KeyError(f"Variables {u_candidates} / {v_candidates} not found in dataset.")

        return np.hypot(u_kt, v_kt), (u_kt, v_kt), None

    elif cfg.get('plot_type') == 'cape_cin':
        if cfg['var_name_cape'] == 'dcape':
            cape = _dcape(ds_main)      # SPC's on analysis hours, computed on forecast hours
        else:
            cape = ds_main[cfg['var_name_cape']].values
        try:
            cin = np.abs(ds_main[cfg['var_name_cin']].values)
        except KeyError:
            cin = np.zeros_like(cape)
        return (cape, cin), None, None

    elif cfg.get('plot_type') == 'esrh_composite':
        srh_candidates = cfg['var_srh'] if isinstance(cfg['var_srh'], list) else [cfg['var_srh']]
        srh_var = next((v for v in srh_candidates if v in ds_main.data_vars), None)
        if srh_var is None:
            raise KeyError(f"None of {srh_candidates} found in file.")
        srh = ds_main[srh_var].values
        eil_base = ds_main[cfg['var_eil_base']].values if cfg.get('plot_eil', True) else None
        return (srh, eil_base), (ds_main[cfg['var_u']].values * 1.94384, ds_main[cfg['var_v']].values * 1.94384), None

    elif cfg.get('plot_type') == 'composite_index':
        candidates = cfg['var_index'] if isinstance(cfg['var_index'], list) else [cfg['var_index']]
        found_var = next((v for v in candidates if v in ds_main.data_vars), None)

        def _compute_fallback_field(fb_type):
            # Composites SPC's file doesn't carry (and, on HRRR forecast hours, all of them), each as SPC or SHARPpy
            # defines it (Dec 19 review; the old stand-ins were rough guesses, see CHANGELOG). Blank CIN (no CAPE)
            # counts as no CIN, blank effective-layer fields (no inflow layer) as zero.
            g = lambda n: ds_main[n].values.astype(np.float64)
            z0 = lambda a: np.nan_to_num(a, nan=0.0)
            ebwd = z0(np.hypot(g('effective_shear_u'), g('effective_shear_v')))
            shr6 = np.hypot(g('shear_0_6km_u'), g('shear_0_6km_v'))
            mlcape = np.maximum(z0(g('ml_cape')), 0.0)
            mucape = np.maximum(z0(g('mu_cape')), 0.0)
            sbcape = np.maximum(z0(g('sb_cape')), 0.0)
            mlcin = np.abs(z0(g('ml_cinh')))
            mucin = np.abs(z0(g('mu_cinh')))
            lr75 = g('lapse_rate_700_500hPa')
            lr3 = g('lapse_rate_0_3km')
            esrh = z0(g('srh_eff'))
            srh1 = g('srh_0_1km')
            eil_base = g('eil_bottom_hght_agl')
            sfc_based = np.isfinite(eil_base) & (eil_base <= 0.5)     # SPC: 0 when the inflow base is aloft

            def stp_terms():
                lcl_term = np.clip((2000.0 - g('ml_lcl_hght_agl')) / 1000.0, 0.0, 1.0)
                cin_term = np.clip((200.0 - mlcin) / 150.0, 0.0, 1.0)
                ebwd_term = np.where(ebwd < 12.5, 0.0, np.minimum(ebwd / 20.0, 1.5))
                return (mlcape / 1500.0) * lcl_term * ebwd_term * cin_term

            if fb_type in ('scp_right', 'scp_left'):
                # SCP = (muCAPE/1000) (ESRH/50) (EBWD/20) (-40/muCIN): the EBWD term 0 under 10 m/s and at most 1
                # (checked against SPC's own values: identical), the muCIN term 1 above -40 J/kg
                cin_term = np.where(mucin <= 40.0, 1.0, 40.0 / np.maximum(mucin, 1e-6))
                ebwd_term = np.where(ebwd < 10.0, 0.0, np.minimum(ebwd / 20.0, 1.0))
                if fb_type == 'scp_right':
                    srh = np.maximum(esrh, 0.0)
                else:
                    srh = np.minimum(z0(g('srh_eff_left')), 0.0) if 'srh_eff_left' in ds_main.data_vars else 0.0 * esrh
                return (mucape / 1000.0) * (srh / 50.0) * ebwd_term * cin_term

            elif fb_type == 'stp_fixed':
                lcl_term = np.clip((2000.0 - g('sb_lcl_hght_agl')) / 1000.0, 0.0, 1.0)
                shr_term = np.where(shr6 < 12.5, 0.0, np.minimum(shr6 / 20.0, 1.5))
                return (sbcape / 1500.0) * lcl_term * (np.maximum(srh1, 0.0) / 150.0) * shr_term

            elif fb_type == 'stp_eff':
                return np.where(sfc_based, stp_terms() * np.maximum(esrh, 0.0) / 150.0, 0.0)

            elif fb_type == 'stp_500m':
                # Coffer et al. (2019): ESRH replaced by 0-500 m SRH / 75
                return np.where(sfc_based, stp_terms() * np.maximum(g('srh_0_500m'), 0.0) / 75.0, 0.0)

            elif fb_type == 'vtp':
                # SPC: STP (effective) x (0-3 km MLCAPE / 50) x (0-3 km lapse rate / 6.5), the lapse-rate term set to
                # 2.0 where 0-3 km MLCAPE > 100 J/kg
                cape3 = _cape3(ds_main)
                lr_term = np.where(cape3 > 100.0, 2.0, np.maximum(lr3, 0.0) / 6.5)
                return np.where(sfc_based, stp_terms() * np.maximum(esrh, 0.0) / 150.0 * (cape3 / 50.0) * lr_term, 0.0)

            elif fb_type in ('cprob_1', 'cprob_2'):
                # Togstad et al. (2011) conditional probability of a significant tornado, given a right-moving
                # supercell (MLCIN negative)
                cape_shr = (np.sqrt(mlcape) / 40.7) * (shr6 / 23.4)
                if fb_type == 'cprob_1':
                    z = -4.6886 + 2.9814 * cape_shr + 1.6658 * (srh1 / 164.8) + 1.8234 * (-mlcin / 58.1)
                else:
                    shr1 = np.hypot(g('shear_0_1km_u'), g('shear_0_1km_v'))
                    z = -5.6731 + 3.1108 * cape_shr + 2.2267 * (shr1 / 11.0) + 1.3799 * (-mlcin / 58.1)
                return np.where(mlcape > 0.0, 100.0 / (1.0 + np.exp(-z)), 0.0)

            elif fb_type == 'nstp':
                # NST = (0-1 km LR / 9) (0-3 km MLCAPE / 100) ((225 - MLCIN) / 200) ((18 - 0-6 km BWD) / 5)
                #       (surface vorticity / 8e-5), each term at least 0
                lr1 = _file_or(ds_main, ['lapse_rate_0_1km'], lambda: _prof(ds_main, 'lr01'))
                terms = (np.maximum(lr1, 0.0) / 9.0, _cape3(ds_main) / 100.0, np.maximum(225.0 - mlcin, 0.0) / 200.0,
                         np.maximum(18.0 - shr6, 0.0) / 5.0, np.maximum(_sfc_vorticity(ds_main), 0.0) / 8e-5)
                return np.prod(terms, axis=0)

            elif fb_type == 'ship':
                # SHARPpy's SHIP (corrected by SPC's Ryan Jewell): MU mixing ratio 11-13.6 g/kg, 0-6 km shear 7-27 m/s,
                # 500 mb temperature at most -5.5 C; reduced where MUCAPE < 1300, LR75 < 5.8 or freezing level < 2400 m
                target_500 = 500 * 100 if ds_main[z_dim].values[0] > 2000 else 500
                t500 = ds_main.sel({z_dim: target_500}, method='nearest')['tmpk'].values.astype(np.float64) - 273.15
                mumr = np.clip(_prof(ds_main, 'mu_mixr'), 11.0, 13.6)
                shr = np.clip(shr6, 7.0, 27.0)
                h5 = np.minimum(t500, -5.5)
                fzl = _file_or(ds_main, ['fzl_hght_agl'], lambda: _prof(ds_main, 'fzl_agl'))
                if SHIP_FZL_MSL:
                    fzl = fzl + g('hght_sfc')
                ship = -(mucape * mumr * lr75 * h5 * shr) / 42000000.0
                ship = np.where(mucape < 1300.0, ship * (mucape / 1300.0), ship)
                ship = np.where(lr75 < 5.8, ship * (lr75 / 5.8), ship)
                ship = np.where(fzl < 2400.0, ship * (np.maximum(fzl, 0.0) / 2400.0), ship)
                return np.maximum(np.nan_to_num(ship, nan=0.0), 0.0)

            elif fb_type in ('sars_size', 'sars_sig_pct'):
                return np.asarray(_derived(ds_main, 'sars')[fb_type], dtype=np.float64)

            elif fb_type == 'lhp':
                # Large Hail Parameter (Johnson & Sugden 2014): (term A x term B) + 5 where MUCAPE >= 400 J/kg and 0-6 km
                # shear >= 14 m/s. SPC's own values show how it treats negative terms (checked Dec 19): the product
                # is used as it is, so one negative term gives 0-5; both negative gives 0; never below 0. (SHARPpy
                # instead sets a negative term to 0, which makes LHP 5 wherever the two thresholds are met.)
                hgz = _file_or(ds_main, ['hgz_depth'], lambda: _prof(ds_main, 'hgz_depth'))
                term_a = (mucape - 2000.0) / 1000.0 + (3200.0 - z0(hgz)) / 500.0 + (lr75 - 6.5) / 2.0
                term_b = z0((_prof(ds_main, 'shear_el') - 25.0) / 5.0 + (_prof(ds_main, 'grw_alpha_el') + 5.0) / 20.0
                            + (_prof(ds_main, 'srw_alpha_mid') - 80.0) / 10.0)
                lhp = np.where((term_a < 0) & (term_b < 0), 0.0, np.maximum(term_a * term_b + 5.0, 0.0))
                return np.where((mucape >= 400.0) & (shr6 >= 14.0), lhp, 0.0)

            elif fb_type == 'dcp':
                # DCP = (DCAPE/980) (MUCAPE/2000) (0-6 km shear / 20 kt) (0-6 km mean wind / 16 kt)
                mu6 = _file_or(ds_main, ['mean_wind_0_6km_u'], lambda: _prof(ds_main, 'u06'))
                mv6 = _file_or(ds_main, ['mean_wind_0_6km_v'], lambda: _prof(ds_main, 'v06'))
                return ((_dcape(ds_main) / 980.0) * (mucape / 2000.0) * (shr6 * 1.94384 / 20.0)
                        * (np.hypot(mu6, mv6) * 1.94384 / 16.0))

            elif fb_type == 'mbcp':
                # SHARPpy's microburst composite (weighted sum of terms, at least 0)
                pw = _pwat_inches(ds_main, next(n for n in ('pwat', 'pwat_400mb', 'precip_water', 'pw')
                                                if n in ds_main.data_vars))
                the2 = _file_or(ds_main, ['thetae_2m'], lambda: _thetae_bolton(
                    g('pres_sfc') / 100.0, g('tmpk_2m'), _EPS * _es_hpa(np.minimum(g('dwpk_2m'), g('tmpk_2m')))
                    / np.maximum(g('pres_sfc') / 100.0 - _es_hpa(np.minimum(g('dwpk_2m'), g('tmpk_2m'))), 1.0)))
                li = _file_or(ds_main, ['sb_li'], lambda: _prof(ds_main, 'sb_li'))
                vt = _prof(ds_main, 'vt')
                tei = _prof(ds_main, 'tei')
                dc = _dcape(ds_main)
                score = ((the2 >= 355.0) * 1.0
                         + np.select([sbcape >= 4300, sbcape >= 3700, sbcape >= 3300, sbcape >= 2000], [4, 2, 1, 0], -5)
                         + np.select([li <= -10.0, li <= -9.0, li <= -7.5], [3, 2, 1], 0)
                         + np.where(pw < 1.5, -3.0, 0.0)
                         + ((pw > 1.70) & (dc > 900.0)) * 1.0
                         + (lr3 > 8.4) * 1.0
                         + np.select([~np.isfinite(vt), vt >= 29.0, vt >= 28.0, vt >= 27.0], [0, 3, 2, 1], 0)
                         + (z0(tei) >= 35.0) * 1.0)
                return np.maximum(score, 0.0)

            elif fb_type == 'craven_sigsig':
                return (mlcape * shr6) / 1000.0                  # x1000 m3/s3 (Craven & Brooks 2004)

            elif fb_type == 'brn':
                # BRN = MLCAPE / (0.5 |0-6 km mean wind - 0-500 m mean wind|^2), pressure-weighted means (SHARPpy)
                du = _prof(ds_main, 'u06p') - _prof(ds_main, 'u005')
                dv = _prof(ds_main, 'v06p') - _prof(ds_main, 'v005')
                return np.where(mlcape >= 50.0, mlcape / np.maximum(0.5 * (du ** 2 + dv ** 2), 0.5), np.nan)

            elif fb_type == 'mcsm':
                # MCS Maintenance Probability (Coniglio et al. 2007), as SHARPpy computes it, in %
                arg = (13.0 - 4.59e-2 * _prof(ds_main, 'maxshr_mmp') - 1.16 * _prof(ds_main, 'lr38')
                       - 6.17e-4 * mucape - 0.17 * _prof(ds_main, 'mean312'))
                return np.where(mucape >= 100.0, 100.0 / (1.0 + np.exp(np.clip(arg, -50.0, 50.0))), 0.0)

            elif fb_type == 'esp':
                # ESP = (0-3 km MLCAPE / 50) (0-3 km LR - 7); 0 where that LR < 7 or MLCAPE < 250
                cape3 = _cape3(ds_main)
                return np.where((lr3 >= 7.0) & (mlcape >= 250.0), (cape3 / 50.0) * (lr3 - 7.0), 0.0)

            elif fb_type in ('ehi1', 'ehi3'):
                # EHI = MLCAPE x SRH / 160000 (checked against SPC's own values: identical)
                srh = srh1 if fb_type == 'ehi1' else g('srh_0_3km')
                return (mlcape * np.maximum(srh, 0.0)) / 160000.0

            elif fb_type == 'vgp3':
                shr3 = np.hypot(g('shear_0_3km_u'), g('shear_0_3km_v'))
                return np.sqrt(sbcape) * (shr3 / 3000.0)

            elif fb_type == 'snsq':
                # Snow Squall Parameter: ((0-2 km mean RH - 60) / 15) ((4 - 0-2 km theta-e change) / 4)
                # (0-2 km mean wind / 9 m/s), each term at least 0, and 0 where the 2-m wet bulb is above 1 C (where
                # SPC's own values stop)
                tw2 = _file_or(ds_main, ['tmwk_2m'], lambda: _prof(ds_main, 'tw2'))
                val = (np.maximum((_prof(ds_main, 'rh02') - 60.0) / 15.0, 0.0)
                       * np.maximum((4.0 - _prof(ds_main, 'dte02')) / 4.0, 0.0) * (_prof(ds_main, 'spd02') / 9.0))
                return np.where(tw2 - 273.15 <= 1.0, val, 0.0)

            elif fb_type == 'sherbe':
                # SHERBE (Sherburn & Parker 2014): (EBWD / 27 m/s) * (0-3 km LR / 5.2 K/km) * (700-500 mb LR / 5.6 K/km)
                return (ebwd / 27.0) * (np.maximum(lr3, 0.0) / 5.2) * (np.maximum(lr75, 0.0) / 5.6)

            elif fb_type in ('tehi', 'tts'):
                # Jon Davies' parameters, as SPC's help pages give them
                srh1p = np.maximum(srh1, 0.0)
                cape3 = _cape3(ds_main)
                shr6_term = np.where(shr6 < 12.5, 0.0, np.minimum(shr6 / 20.0, 1.5))
                if fb_type == 'tehi':
                    # TEHI = (SRH1 * MLCAPE / 160000) * (MLCAPE3 / 200) * (6BWD / 20); the MLCAPE3 term is 1.0 when
                    # MLCAPE > 1500 and capped at 1.5
                    cape3_term = np.where(mlcape > 1500.0, 1.0, np.minimum(cape3 / 200.0, 1.5))
                    val = (srh1p * mlcape / 160000.0) * cape3_term * shr6_term
                else:
                    # TTS = (SRH1 * min(MLCAPE3, 150) / 6500) * (MLCAPE / 2000) * (6BWD / 20); the MLCAPE term is 1.0
                    # below 2000 and capped at 1.5
                    cape_term = np.where(mlcape < 2000.0, 1.0, np.minimum(mlcape / 2000.0, 1.5))
                    val = (srh1p * np.minimum(cape3, 150.0) / 6500.0) * cape_term * shr6_term
                # zero when MLLCL > 1700 m, MLCIN < -100, SBCIN < -200 or the value < 0
                sbcin = np.abs(z0(g('sb_cinh')))
                return np.where((g('ml_lcl_hght_agl') > 1700.0) | (mlcin > 100.0) | (sbcin > 200.0) | (val < 0.0),
                                0.0, val)

            raise KeyError(f"no calculation for {fb_type}")

        def _file_index(var):
            """A composite from SPC's file, in the map's units (decided from the variable's units, never its values)."""
            a = ds_main[var].values.astype(np.float64)
            u = _units_of(ds_main, var)
            if cfg.get('is_percent') and u in ('fraction', '0-1'):
                a = a * 100.0
            return a

        idx_val = _file_index(found_var) if found_var is not None else _compute_fallback_field(cfg.get('fallback_type'))

        cin_val = None
        if cfg.get('fill_self'):
            cin_val = idx_val.copy()
        elif 'cin_var' in cfg:
            cin_candidates = cfg['cin_var'] if isinstance(cfg['cin_var'], list) else [cfg['cin_var']]
            c_var = next((v for v in cin_candidates if v in ds_main.data_vars), None)
            if c_var is not None:
                cin_val = ds_main[c_var].values.astype(np.float64)
                if cfg.get('cin_is_percent'):
                    if _units_of(ds_main, c_var) in ('fraction', '0-1'):
                        cin_val = cin_val * 100.0
                else:
                    cin_val = np.abs(cin_val)
            elif 'fallback_cin' in cfg:
                cin_val = _compute_fallback_field(cfg['fallback_cin'])

        wind_tuple = None
        if 'wind_u' in cfg and 'wind_v' in cfg:
            wind_tuple = (ds_main[cfg['wind_u']].values * 1.94384, ds_main[cfg['wind_v']].values * 1.94384)

        return (idx_val, cin_val), wind_tuple, None

    elif cfg.get('plot_type') == 'prob_ef':
        stp_var = next((v for v in ['stp_eff', 'sig_tor_eff', 'stp_effective'] if v in ds_main.data_vars), None)
        if stp_var is not None:
            stp = ds_main[stp_var].values.astype(np.float64)
        else:   # HRRR forecast hours: the same effective-layer STP the STP map draws (0 where there's no inflow layer)
            (stp, _), _, _ = get_parameter_data(ds_main, 'Significant Tornado Parameter (Effective Layer)')
            stp = np.nan_to_num(np.asarray(stp, dtype=np.float64), nan=0.0)
        return np.maximum(stp, 0.0), None, None

    elif cfg.get('plot_type') == 'vort_mlcape3':
        u_ms = ds_main['uwin_10m'].values * units('m/s')
        v_ms = ds_main['vwin_10m'].values * units('m/s')
        dx, dy = mpcalc.lat_lon_grid_deltas(ds_main.longitude.values, ds_main.latitude.values)
        vort_1e5 = (mpcalc.vorticity(u_ms, v_ms, dx=dx, dy=dy) * 1e5).magnitude
        cape_3km = _cape3(ds_main)
        return (vort_1e5, cape_3km), (ds_main['uwin_10m'].values * 1.94384, ds_main['vwin_10m'].values * 1.94384), None

    elif cfg.get('plot_type') == 'moisture_field':
        candidates = cfg['var_field'] if isinstance(cfg['var_field'], list) else [cfg['var_field']]
        found_var = next((v for v in candidates if v in ds_main.data_vars), None)
        fb = cfg.get('fallback_type')

        if found_var is not None:
            field = ds_main[found_var].values.astype(np.float64)
            # units from the variable's units, never from its values (Dec 19: a dry or cold view's median decided,
            # so precipitable water over New England showed 22-24 "inches")
            if fb == 'pwat':
                field = _pwat_inches(ds_main, found_var)
            elif fb == 'ml_mixr' and not _units_of(ds_main, found_var).startswith('g'):
                field = field * 1000.0          # kg/kg in SPC's file
        else:
            p_1d = ds_main[z_dim].values.astype(np.float64)
            if p_1d[0] > 2000:
                p_1d = p_1d / 100.0
            spatial_dims = [d for d in ds_main['mixr'].dims if d != z_dim]
            q_3d = ds_main['mixr'].transpose(z_dim, *spatial_dims).values.astype(np.float64)
            if np.nanmedian(q_3d) > 0.1:
                q_3d = q_3d * 0.001
            if p_1d[0] < p_1d[-1]:
                p_1d = p_1d[::-1]
                q_3d = q_3d[::-1]

            p_sfc = ds_main['pres_sfc'].values.astype(np.float64) / 100.0
            t2m = ds_main['tmpk_2m'].values * units.K
            d2m = ds_main['dwpk_2m'].values * units.K
            sp = ds_main['pres_sfc'].values * units.Pa
            q_sfc = mpcalc.mixing_ratio_from_relative_humidity(
                sp, t2m, mpcalc.relative_humidity_from_dewpoint(t2m, d2m)
            ).to('kg/kg').magnitude

            p_3d = p_1d[:, None, None]
            if fb == 'pwat':
                pw_mm = np.zeros_like(p_sfc)
                for k in range(len(p_1d) - 1):
                    p_bot = np.minimum(p_1d[k], p_sfc)
                    p_top = np.minimum(p_1d[k + 1], p_sfc)
                    dp_pa = np.maximum(p_bot - p_top, 0.0) * 100.0
                    pw_mm += (0.5 * (q_3d[k] + q_3d[k + 1]) * dp_pa) / 9.80665
                field = pw_mm / 25.4
            else:
                in_ml = (p_3d <= p_sfc[None, :, :]) & (p_3d >= (p_sfc[None, :, :] - 100.0))
                cnt = np.sum(in_ml, axis=0)
                field = ((q_sfc + np.sum(np.where(in_ml, q_3d, 0.0), axis=0)) / (cnt + 1.0)) * 1000.0

        vec_mode = cfg.get('vector_mode')
        vec_data = None
        if vec_mode == 'streamlines_sfc':
            vec_data = (ds_main['uwin_10m'].values, ds_main['vwin_10m'].values)

        return field, vec_data, None

    elif cfg.get('plot_type') == 'winter_ptype':
        given = ('ptype', 'wx_type', 'precip_type', 'spc_ptype', 'crain', 'rain_mask', 'cat_rain', 'cfrzr', 'frzr_mask',
                 'cat_frzr', 'cicep', 'icep_mask', 'cat_icep', 'csnow', 'snow_mask', 'cat_snow')
        if any(v in ds_main.data_vars for v in given):
            return _in_strips(compute_ptype_spc, ds_main, z_dim), None, None
        return np.asarray(_derived(ds_main, 'ptype')['ptype']), None, None

    elif cfg.get('plot_type') == 'les1':
        return _in_strips(compute_les1_fields, ds_main, z_dim), None, None

    elif cfg.get('plot_type') == 'les2':
        u_bl, v_bl = _in_strips(compute_bl_wind, ds_main, z_dim)
        dx, dy = mpcalc.lat_lon_grid_deltas(ds_main.longitude.values, ds_main.latitude.values)
        s_in = cfg.get('conv_input_sigma_pts', 0.0)      # smooth first so the derivative isn't taken on 3-km noise
        u_s, v_s = _smooth(u_bl, s_in), _smooth(v_bl, s_in)
        div_1e5 = (mpcalc.divergence(u_s * units('m/s'), v_s * units('m/s'), dx=dx, dy=dy) * 1e5).magnitude
        return div_1e5, (u_bl, v_bl), None

    elif cfg.get('plot_type') == 'dgz_composite':
        return _in_strips(compute_dgz_depth_and_rh, ds_main, z_dim), None, None

    elif cfg.get('plot_type') == 'epvg':
        return _epvg_fields(ds_main, z_dim, cfg), None, None

    else:
        return ds_main[cfg['var_name']].values * cfg['scale'], None, None


# --- SHARED DRAWING HELPERS ---
HRRR_DX_KM = 3.0

def _mtrans_850_fields(ds_main, z_dim, level=850):
    """SPC's 850mb moisture transport components: wind (m/s) x mixing ratio (g/g) x 100.
    Uses the below-ground-filled level so the field stays continuous over high terrain.
    Returns (mt_u, mt_v, level fields, q in g/g)."""
    target_level = level * 100 if ds_main[z_dim].values[0] > 2000 else level
    ds_level = ds_main.sel({z_dim: target_level}, method='nearest')
    lv = _level_fields_filled(ds_main, z_dim, ds_level, level)
    q = lv['mixr'].astype(np.float64)
    if _mixr_is_g_per_kg(ds_main, z_dim):
        q = q * 0.001
    return lv['uwin'] * q * 100.0, lv['vwin'] * q * 100.0, lv, q


# Moisture transport arrows. Sizes are inches on the saved picture,
# so tall WFO maps and wide region maps look alike. Any key can be overridden in a map's PARAMETERS entry.
MT_VECTOR_STYLE = {
    'vector_spacing_in': 0.42,          # between arrows: WFO, region, Full CONUS
    'vector_spacing_in_region': 0.45,
    'vector_spacing_in_conus': 0.30,
    'vector_len_base_in': 0.07,         # arrow length = base + per_unit x transport, capped
    'vector_len_per_unit_in': 0.016,
    'vector_len_max_in': 0.50,
    'vector_len_conus_factor': 0.75,    # shorter on the crowded Full CONUS map
}


def _mtrans_quiver(ax, fig, cfg, wfo, wind_data, sigma, lons_c, lats_c, crop):
    """SPC-like transport arrows: a sparse even grid; every arrow long enough to read its direction,
    longer with more transport, capped so strong flow doesn't run into the next arrow."""
    st = {**MT_VECTOR_STYLE, **cfg}
    if wfo == 'Full CONUS':
        spacing, len_k = st['vector_spacing_in_conus'], st['vector_len_conus_factor']
    else:
        spacing, len_k = st['vector_spacing_in_region' if is_region(wfo) else 'vector_spacing_in'], 1.0
    ax.apply_aspect()
    ax_w_in = max(ax.get_position().width * fig.get_figwidth(), 1.0)
    x0, x1 = ax.get_xlim()
    skip = max(3, int(round(abs(x1 - x0) / (HRRR_DX_KM * 1000.0) * spacing / ax_w_in)))
    uq = _smooth(crop(wind_data[0]), sigma)[::skip, ::skip]
    vq = _smooth(crop(wind_data[1]), sigma)[::skip, ::skip]
    mag = np.hypot(uq, vq)
    length = len_k * np.minimum(st['vector_len_base_in'] + st['vector_len_per_unit_in'] * mag, st['vector_len_max_in'])
    f = np.where(mag > 0, length / np.maximum(mag, 1e-9), 0.0)
    ax.quiver(lons_c[::skip, ::skip], lats_c[::skip, ::skip],
              np.ma.masked_invalid(uq * f), np.ma.masked_invalid(vq * f),
              color=cfg.get('vector_color', '#8c0204'), units='inches', scale_units='inches', scale=1.0,
              width=0.016, headwidth=4.0, headlength=4.5, headaxislength=4.0, minlength=0.5,
              transform=ccrs.PlateCarree(), zorder=3)


def _sigma_pts(cfg, wfo, key='smooth_sigma_km'):
    """Gaussian smoothing width in grid points from a width in km (0 = off).
    Full CONUS uses '<key>_conus' when set, since a whole-country view needs smoother lines."""
    km = cfg.get(key, 0.0)
    if wfo == 'Full CONUS':
        km = cfg.get(key + '_conus', km)
    elif is_region(wfo):   # regional view: halfway between WFO and CONUS smoothing
        km = 0.5 * (km + cfg.get(key + '_conus', km))
    return float(km) / HRRR_DX_KM


def _smooth(arr, sigma):
    """NaN-safe Gaussian smoothing; contours from raw 3-km HRRR are noisy and hard to read."""
    arr = np.asarray(arr, dtype=np.float64)
    if sigma <= 0:
        return arr
    nan_mask = ~np.isfinite(arr)
    if not nan_mask.any():
        return ndimage.gaussian_filter(arr, sigma=sigma)
    filled = np.where(nan_mask, 0.0, arr)
    weights = ndimage.gaussian_filter((~nan_mask).astype(np.float64), sigma=sigma)
    out = ndimage.gaussian_filter(filled, sigma=sigma) / np.maximum(weights, 1e-8)
    out[nan_mask] = np.nan
    return out


def _smooth_patches(arr, sigma, min_cover=0.35):
    """_smooth() for a field with real gaps, like CIN where there is no CAPE: only points with a value are averaged,
    and places where less than min_cover of the surroundings has one stay blank, so lone points don't make specks."""
    out = _smooth(arr, sigma)
    if sigma > 0:
        cover = ndimage.gaussian_filter(np.isfinite(arr).astype(np.float64), sigma=sigma)
        out = np.where(cover >= min_cover, out, np.nan)
    return out


def _hatched_bands(ax, x, y, z, levels, colors, hatch='////', zorder=1.5, tint_alpha=0.0):
    """SPC-style colored diagonal hatching, one color per band, transparent between lines.
    tint_alpha > 0 adds a see-through fill in a lighter shade of each band's color underneath."""
    if tint_alpha > 0:
        tints = [tuple(0.5 + 0.5 * c for c in mcolors.to_rgb(col)) for col in colors]   # halfway to white
        ax.contourf(x, y, z, levels=levels, colors=tints, alpha=tint_alpha, zorder=zorder - 0.05)
    for lo, hi, col in zip(levels[:-1], levels[1:], colors):
        with matplotlib.rc_context({'hatch.color': col, 'hatch.linewidth': 0.9}):
            cs = ax.contourf(x, y, z, levels=[lo, hi], colors='none', hatches=[hatch], zorder=zorder)
        if hasattr(cs, 'set_hatchcolor'):  # newer Matplotlib
            cs.set_hatchcolor(col)


# --- Fixed map layout (Dec 14) ---------------------------------------------------------------------------------
# Every map of an area is the same size, with the map frame in the same place, so switching parameters doesn't
# move or resize the map. Above the map: a title band (the map's menu name; the area and hour). Under it: a legend
# band (color keys, one key line saying what the lines/shading/barbs are, a small credit). Text that doesn't fit
# gets smaller, then wraps; the image never gets wider.
TITLE_BAND_IN = 0.85        # inches above the map
LEGEND_BAND_IN = 1.4        # inches under the map
SIDE_MARGIN_IN = 0.25       # at least this much on each side of the map
MAP_MAX_W_IN, MAP_MAX_H_IN = 9.4, 6.8
MIN_FIG_W_IN = 7.2          # tall areas: wide enough for the title and legends
LEGEND_BAR_Y_IN, LEGEND_BAR_H_IN = 1.0, 0.15
KEY_Y_IN, CREDIT_Y_IN = 0.17, 0.04
TITLE_SIZE, TITLE_MIN_SIZE = 13.5, 10.0
SUBTITLE_SIZE = 10.5
KEY_SIZE, KEY_MIN_SIZE = 8.8, 7.6
LEGEND_LABEL_SIZE, LEGEND_LABEL_MIN_SIZE = 9.5, 8.0
CREDIT_TEXT = 'SPC SFCOA-HRRR  ·  V2 MesoAnalysis'
CREDIT_TEXT_FORECAST = 'HRRR forecast  ·  V2 MesoAnalysis'
_LAYOUTS = {}


def map_layout(wfo):
    """((figure width, figure height) in inches, map frame [left, bottom, width, height] as figure fractions)
    for an area. The same for every map of the area."""
    lay = _LAYOUTS.get(wfo)
    if lay is None:
        probe = matplotlib.figure.Figure(figsize=(10, 8))     # plain Figure: never a recording stand-in
        a = probe.add_subplot(1, 1, 1, projection=PROJECTION)
        a.set_extent(WFO_DOMAINS.get(wfo, [-126.0, -66.0, 23.0, 50.0]), crs=ccrs.PlateCarree())
        x0, x1, y0, y1 = a.get_extent()
        asp = abs(y1 - y0) / abs(x1 - x0)
        fw = min(MAP_MAX_W_IN, MAP_MAX_H_IN / asp)
        fh = fw * asp
        w = max(fw + 2 * SIDE_MARGIN_IN, MIN_FIG_W_IN)
        h = TITLE_BAND_IN + fh + LEGEND_BAND_IN
        lay = _LAYOUTS[wfo] = ((round(w, 3), round(h, 3)),
                               [(w - fw) / 2 / w, LEGEND_BAND_IN / h, fw / w, fh / h])
    return lay


_OFFICE_NAMES = None


def area_display_name(wfo):
    """The area as the web page names it: 'Full CONUS', 'Northwest region', 'SLC · Salt Lake City, UT'."""
    global _OFFICE_NAMES
    if wfo == 'Full CONUS':
        return wfo
    if is_region(wfo):
        return wfo[len('Region: '):].split(' (')[0] + ' region'
    m = re.fullmatch(r'([A-Z]{3}) \((.*)\)', str(wfo))
    if not m:
        return str(wfo)
    if _OFFICE_NAMES is None:
        try:
            import json
            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'docs', 'offices.json')) as f:
                _OFFICE_NAMES = {o['c']: (o['n'], o['s']) for o in json.load(f)['offices']}
        except Exception:
            _OFFICE_NAMES = {}
    name, st_ = _OFFICE_NAMES.get(m.group(1), (m.group(2), _WFO_STATE.get(wfo) or ''))
    if st_ and not re.search(r',\s*[A-Z]{2}$', name):
        name = f"{name}, {st_}"
    return f"{m.group(1)}  ·  {name}"


def _legend_axes(fig):
    """An axes for one color key; _place_legends moves it into the legend band before the map is saved."""
    cax = fig.add_axes([0.0, 0.0, 0.01, 0.01])
    cax._meso_legend = True
    return cax


def _colorbar(fig, mappable, **kw):
    """Horizontal color key in the legend band (never takes space from the map)."""
    return fig.colorbar(mappable, cax=_legend_axes(fig), orientation='horizontal', **kw)


def _band_legend(fig, ax, levels, colors, label):
    """Solid color-box legend under the map, like SPC's (boxes labeled by their lower bound)."""
    cmap = mcolors.ListedColormap(colors)
    norm = mcolors.BoundaryNorm(levels[:len(colors) + 1], cmap.N)
    sm = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = _colorbar(fig, sm, ticks=levels[:len(colors)], spacing='uniform', label=label)
    cb.ax.set_xticklabels([str(v) for v in levels[:len(colors)]])
    return cb


def _fit_text(t, renderer, max_w_in, min_size, max_lines=2, seps=('  ·  ', ' ')):
    """Fit rule for one text: smaller (down to min_size), then wrapped (at the separators first, then at spaces)
    onto up to max_lines lines. Never wider than max_w_in."""
    max_px = max_w_in * t.figure.dpi

    def width():
        return t.get_window_extent(renderer).width
    size = t.get_fontsize()
    while width() > max_px and size > min_size:
        size = max(min_size, size - 0.25)
        t.set_fontsize(size)
    if width() <= max_px or max_lines < 2:
        return

    def fits(s):
        t.set_text(s)
        return width() <= max_px

    def wrap(s, sep):                 # greedy: as much as fits on each line, breaking only at sep
        lines, cur = [], ''
        for p in s.split(sep):
            trial = cur + sep + p if cur else p
            if cur and not fits(trial):
                lines.append(cur)
                cur = p
            else:
                cur = trial
        return lines + [cur]
    text = t.get_text().replace('\n', ' ')
    for i in range(len(seps)):        # break at seps[i] (lines still too wide at the later ones); the first
        lines = [text]                # way that fits in max_lines lines wins, else plain word wrap
        for sep in seps[i:]:
            lines = [piece for ln in lines for piece in (wrap(ln, sep) if not fits(ln) else [ln])]
        lines = [ln.strip(' ·') for ln in lines]
        if len(lines) <= max_lines and all(fits(ln) for ln in lines):
            break
    if len(lines) > max_lines:        # still too long: the last line ends in '…'
        last = ' '.join(lines[max_lines - 1:])
        while not fits(last + '…') and len(last) > 4:
            last = last[:-1].rstrip()
        lines = lines[:max_lines - 1] + [last + '…']
    t.set_text('\n'.join(lines))


def _place_legends(fig, renderer):
    """Puts the color keys made with _colorbar into the legend band: one key centered (60% of the width),
    two or more side by side. Long labels get smaller, then wrap."""
    legs = [a for a in fig.axes if getattr(a, '_meso_legend', False)]
    if not legs:
        return
    w_in, h_in = fig.get_size_inches()
    n = len(legs)
    total = (0.6 if n == 1 else 0.92) * w_in
    gap = 0.5
    each = (total - gap * (n - 1)) / n
    x = (w_in - total) / 2
    for cax in legs:
        cax.set_position([x / w_in, LEGEND_BAR_Y_IN / h_in, each / w_in, LEGEND_BAR_H_IN / h_in])
        cax.tick_params(labelsize=8.5, length=2.5, pad=1.5)
        lab = cax.xaxis.label
        if lab.get_text():
            lab.set_fontsize(LEGEND_LABEL_SIZE)
            cax.xaxis.labelpad = 2.0
            _fit_text(lab, renderer, each + 0.6, LEGEND_LABEL_MIN_SIZE, max_lines=2, seps=('   ·   ', ': ', ' '))
        x += each + gap


def _title_and_key(fig, renderer, parameter, wfo, when, note='', fc_label=None):
    """Title band (menu name; area and hour) and the key line + credit in the legend band."""
    w_in, h_in = fig.get_size_inches()
    t1 = fig.text(0.5, 1 - 0.33 / h_in, parameter, ha='center', va='center',
                  fontsize=TITLE_SIZE, fontweight='bold', color='#111111')
    _fit_text(t1, renderer, w_in - 0.4, TITLE_MIN_SIZE, max_lines=1)
    line2 = f"{area_display_name(wfo)}  ·  " + (f"{fc_label}  ·  valid {when}" if fc_label else when)
    t2 = fig.text(0.5, 1 - 0.645 / h_in, line2, ha='center', va='center', fontsize=SUBTITLE_SIZE, color='#333333')
    _fit_text(t2, renderer, w_in - 0.4, 8.5, max_lines=1)
    key = MAP_KEYS.get(parameter) or PARAMETERS[parameter].get('title', '')
    if note:
        key = f"{key}  ·  Note: {note}"
    tk = fig.text(0.5, KEY_Y_IN / h_in, key, ha='center', va='bottom', fontsize=KEY_SIZE, color='#3a3a3a',
                  linespacing=1.25)
    _fit_text(tk, renderer, w_in - 2 * 0.3, KEY_MIN_SIZE, max_lines=2)
    fig.text(1 - 0.06 / w_in, CREDIT_Y_IN / h_in, CREDIT_TEXT_FORECAST if fc_label else CREDIT_TEXT,
             ha='right', va='bottom', fontsize=6.5, color='#9a9a9a')


# One short line under each map saying what its lines, shading, hatching and barbs are (the title is the menu name).
# Color keys in the legend band already label their own fill, so these stay short. Keep in step with what is drawn.
_FG = 'frontogenesis (K/100km/3hr)'
_TA = 'temperature advection (10⁻⁵ °C/s)'
_RM = 'Bunkers right-mover motion (kt)'
MAP_KEYS = {
    # Surface
    'Surface Temp, Dewpoint, and PMSL':
        'Lines: temperature (°F, bold purple 32°F), dewpoint (°F, blue dashed), MSLP (hPa, black)'
        '  ·  Hatching: dewpoint  ·  Barbs: 10m wind (kt)',
    'Mean Sea Level Pressure (hPa)': 'Lines: MSLP (hPa)  ·  Barbs: 10m wind (kt)',
    'MSLP, Theta-E, & Wind': 'Lines: theta-e (K, colored dashed), MSLP (hPa, black)  ·  Barbs: 10m wind (kt)',
    'Moisture Convergence & Mixing Ratio':
        'Lines: moisture convergence (10⁻⁴ g/kg/s, blue), mixing ratio (g/kg, green)  ·  Barbs: 10m wind (kt)',
    'Mixing Ratio / Theta':
        'Lines: theta (K, red), mixing ratio (g/kg, blue dashed)  ·  Hatching: mixing ratio  ·  Barbs: 10m wind (kt)',
    '2-hr Surface Pressure Change (mb)':
        'Lines: 2-hr pressure change (mb; red rises, blue dashed falls), MSLP (hPa, black)  ·  Barbs: 10m wind (kt)',
    # Upper Air
    '850mb Wind Speed (kt)':
        'Lines: 850mb heights (dam, black), temperature (°C, dashed)  ·  Hatching: wind speed  ·  Barbs: 850mb wind (kt)',
    '700mb Wind Speed (kt)':
        'Lines: 700mb heights (dam, black), temperature (°C, dashed), 700-500mb mean RH (%, green)'
        '  ·  Hatching: RH ≥ 70%  ·  Barbs: 700mb wind (kt)',
    '500mb Wind Speed (kt)':
        'Lines: 500mb heights (dam, black), temperature (°C, red dashed)  ·  Hatching: isotachs  ·  Barbs: 500mb wind (kt)',
    '300mb Wind Speed (kt)':
        'Lines: 300mb heights (dam, black), divergence (10⁻⁵/s, magenta)  ·  Hatching: isotachs  ·  Barbs: 300mb wind (kt)',
    'Surface Frontogenesis': f'Shading: surface {_FG}  ·  Lines: theta (K)  ·  Barbs: 10m wind (kt)',
    **{f'{lv}mb Frontogenesis': f'Shading: {lv}mb {_FG}  ·  Lines: heights (m, black), temperature (°C, dashed)'
                                f'  ·  Barbs: {lv}mb wind (kt)' for lv in (925, 850, 700)},
    **{f'{a}-{b}mb Frontogenesis': f'Shading: {a}-{b}mb {_FG}  ·  Lines: layer-mean theta (K)'
                                   f'  ·  Barbs: layer-mean wind (kt)'
       for a, b in (('Sfc', 925), (925, 850), (850, 700), (700, 500))},
    **{f'{lv}mb Temperature Advection': f'Shading and orange lines: {lv}mb {_TA}  ·  Lines: heights (m, black),'
                                       f' temperature (°C, dashed)  ·  Barbs: {lv}mb wind (kt)'
       for lv in (925, 850, 700)},
    # Thermodynamics
    'Surface-Based CAPE & CIN': 'Lines: SBCAPE (J/kg)  ·  Hatching: SBCIN (J/kg)',
    '100mb Mixed-Layer CAPE & CIN': 'Lines: 100mb mixed-layer CAPE (J/kg)  ·  Hatching: MLCIN (J/kg)',
    'Downdraft CAPE & DCIN': 'Lines: downdraft CAPE (J/kg)  ·  Hatching: downdraft CIN (J/kg)',
    'Mid-Level Lapse Rate (700-500mb)': 'Lines: 700-500mb lapse rate (°C/km)  ·  Hatching: 8 °C/km or more',
    'Low-Level Lapse Rate (0-3km)': 'Lines: 0-3km lapse rate (°C/km)  ·  Hatching: 8 °C/km or more',
    '100mb Mixed-Layer LCL Height (m)': 'Lines: 100mb mixed-layer LCL height (m AGL)  ·  Hatching: high LCLs',
    '100mb Mean Mixing Ratio':
        'Lines and hatching: 100mb mean mixing ratio (g/kg)  ·  Streamlines: 10m wind',
    # Wind Shear
    'Effective Bulk Shear (kt)': 'Lines: effective bulk shear (kt)  ·  Barbs: effective shear vector (kt)',
    **{f'Surface - {k}km Shear (kt)': f'Lines: 0-{k}km bulk shear (kt)  ·  Barbs: 0-{k}km shear vector (kt)'
       for k in (1, 3, 6, 8)},
    'Effective SRH & Inflow Base':
        f'Lines: effective SRH (m²/s²)  ·  Hatching: effective inflow base (m AGL)  ·  Barbs: {_RM}',
    'Sfc-500m SRH & Inflow Base':
        f'Lines: 0-500m SRH (m²/s²)  ·  Hatching: effective inflow base (m AGL)  ·  Barbs: {_RM}',
    'Sfc-1km SRH & Inflow Base':
        f'Lines: 0-1km SRH (m²/s²)  ·  Hatching: effective inflow base (m AGL)  ·  Barbs: {_RM}',
    'Sfc-3km SRH & Inflow Base':
        f'Lines: 0-3km SRH (m²/s²)  ·  Hatching: effective inflow base (m AGL)  ·  Barbs: {_RM}',
    **{f'{a} SR Winds': f'Lines: {b} storm-relative wind speed (kt)  ·  Barbs: {b} storm-relative wind'
                        f' (kt, relative to the Bunkers right mover)'
       for a, b in (('Surface - 2km', '0-2km'), ('4 - 6km', '4-6km'), ('9 - 11km', '9-11km'))},
    'Hodographs': 'Hodographs: 0-9km wind profile (kt), colored by height layer  ·  Markers: Bunkers storm motions',
    # Composite Indices
    'Supercell Composite (Right-Moving)':
        f'Lines: supercell composite (effective layer, with MUCIN)  ·  Hatching: MUCIN (J/kg)  ·  Barbs: {_RM}',
    'Supercell Composite (Left-Moving)':
        'Lines: left-moving supercell composite  ·  Hatching: MUCIN (J/kg)  ·  Barbs: Bunkers left-mover motion (kt)',
    'Significant Tornado Parameter (Fixed Layer)': 'Lines: significant tornado parameter (fixed layer)  ·  Shading: SBCIN',
    'Significant Tornado Parameter (Effective Layer)':
        'Lines: significant tornado parameter (effective layer)  ·  Shading: MLCIN',
    'Significant Tornado Parameter (0-500m SRH)':
        'Lines: significant tornado parameter (effective layer, using 0-500m SRH)  ·  Shading: MLCIN',
    'Conditional SigTor Prob. (Eqn. 1)':
        'Lines: chance (%) of a significant tornado with a supercell, equation 1 (MLCAPE, 0-6km shear, 0-1km SRH, MLCIN)',
    'Conditional SigTor Prob. (Eqn. 2)':
        'Lines: chance (%) of a significant tornado with a supercell, equation 2 (MLCAPE, 0-6km shear, 0-1km shear, MLCIN)',
    'Non-Supercell Tornado Parameter': 'Lines: non-supercell tornado parameter',
    'Violent Tornado Parameter': 'Lines: violent tornado parameter  ·  Hatching: MLCIN (J/kg)',
    'Significant Hail Parameter': 'Lines: significant hail parameter (SHIP)',
    'SARS Hail Size (in)': 'Shading: SARS hail size (in): mean report size of the analog soundings',
    'SARS Sig. Hail Percentage': 'Lines and shading: share of SARS analog soundings with 2-inch or larger hail (%)',
    'Large Hail Parameter': 'Lines: large hail parameter (LHP)',
    'Derecho Composite': 'Lines: derecho composite parameter (DCP)',
    'Craven Brooks Significant Severe': 'Lines: MLCAPE × 0-6km shear (x1000 m³/s³)',
    'Bulk Richardson Number': 'Lines: bulk Richardson number (from MLCAPE)  ·  Shading: supercell range (10-50)',
    'MCS Maintenance': 'Lines: MCS maintenance probability (%)',
    'Microburst Composite': 'Lines: microburst composite parameter',
    'Enhanced Stretching Potential': 'Lines: enhanced stretching potential (ESP)',
    'Sfc - 1km EHI': 'Lines: 0-1km energy-helicity index (EHI)',
    'Sfc - 3km EHI': 'Lines: 0-3km energy-helicity index (EHI)',
    'Sfc - 3km VGP': 'Lines: 0-3km vorticity generation parameter (VGP)  ·  Barbs: 0-3km shear vector (kt)',
    # Multi-Parameter Fields
    'Sfc Vorticity / Sfc - 3km MLCAPE':
        'Lines: 0-3km MLCAPE (J/kg, red), surface vorticity (10⁻⁵/s, blue; gray away from CAPE)  ·  Barbs: 10m wind (kt)',
    # Heavy Rainfall
    'Precipitable Water (in)': 'Lines and hatching: precipitable water (in)',
    '850mb Moisture Transport':
        'Hatching and arrows: 850mb moisture transport  ·  Lines: heights (m, black), theta-e (K, green dashed)',
    # Winter Weather
    'Precipitation Type': 'Numbers: 0 = RA, 1 = ZL-/ZR, 2 = ZR, 3 = ZR/IP, 4 = IP-, 5 = IP, 6 = IP/SN, 7 = SN-, 8 = SN,'
                          ' 9 = SN+, 10 = unknown',
    'Lake Effect Snow 1':
        'Shading: boundary-layer RH (%)  ·  Lines: RH (dotted), sfc-850mb temperature difference (°C, orange),'
        ' SBCAPE (J/kg, red)',
    'Lake Effect Snow 2':
        'Lines: boundary-layer convergence (10⁻⁵/s, red)  ·  Barbs and streamlines: boundary-layer wind (kt)',
    'Snow Squall Parameter': 'Shading: snow squall parameter  ·  H: local highs, with the value',
    'Dendritic Growth Layer Depth & RH':
        'Lines: depth of the -12 to -17°C layer (m, purple), its mean RH (%, green/orange)  ·  Hatching: RH ≥ 90%',
    '850-700mb EPVg':
        'Shading: 850-700mb EPVg (PVU)  ·  Red lines: 850mb frontogenesis (K/100km/3hr)  ·  Hatching: layer RH ≥ 80%',
    '700-500mb EPVg':
        'Shading: 700-500mb EPVg (PVU)  ·  Red lines: 700mb frontogenesis (K/100km/3hr)  ·  Hatching: layer RH ≥ 80%',
    # Beta
    'SHERBE': 'Lines: SHERBE (effective bulk shear × 0-3km lapse rate × 700-500mb lapse rate)',
    'Tornadic 0-1km EHI': 'Lines: tornadic 0-1km energy-helicity index (TEHI)',
    'Tornadic Tilting & Stretching': 'Lines: tornadic tilting and stretching parameter (TTS)',
    **{f'Prob {c} (conditional on RM supercell)':
       f'Numbers: chance (%) of an {c} tornado if a right-moving supercell occurs, from effective-layer STP'
       for c in ('EF0+', 'EF2+', 'EF4+')},
}


def _barb_uv(u, v, skip_barb):
    """Winds for barbs drawn every skip_barb points, smoothed first over a quarter of that spacing (Gaussian sigma), so
    each barb shows the wind around it rather than one 3-km point's gust or eddy. (Dec 19: surface and level barbs
    were raw single points, so neighbours could disagree wildly in hilly terrain.)"""
    sig = max(skip_barb / 4.0, 1.0)
    return _smooth(u, sig), _smooth(v, sig)


def _draw_sfc_barbs(ax, cfg, ds_active, _crop, lons_c, lats_c, skip_barb, barb_len=5.0):
    """10 m wind barbs (kt) for maps that SPC draws with surface wind, when the map's cfg sets 'sfc_barbs'."""
    if not cfg.get('sfc_barbs'):
        return
    try:
        u, v = _barb_uv(_crop(ds_active['uwin_10m'].values) * 1.94384, _crop(ds_active['vwin_10m'].values) * 1.94384,
                        skip_barb)
    except Exception:
        return
    ax.barbs(lons_c[::skip_barb, ::skip_barb], lats_c[::skip_barb, ::skip_barb],
             u[::skip_barb, ::skip_barb], v[::skip_barb, ::skip_barb],
             length=barb_len, color=cfg.get('barb_color', 'black'), linewidth=0.6,
             transform=ccrs.PlateCarree(), zorder=3)


# --- CACHED FAST PNG RENDERER (Native Lambert Conformal Grid + Spatial Crop) ---
# SPEEDUP: no ttl. The file path is already part of the cache key, so a new NOMADS cycle gets
# new maps automatically; the old ttl=300 threw away every finished map every 5 minutes.
def _draw_hodographs(ax, ds, wfo, cfg, lons, lats, x_proj, y_proj):
    """Grid of hodographs over the view: 0-9 km winds colored by layer, effective inflow layer shaded,
    Bunkers right/left movers and 0-6 km mean wind. Only where SBCAPE >= hodo_min_sbcape."""
    import warnings
    from matplotlib.collections import LineCollection, PolyCollection
    from matplotlib.patches import Circle
    from matplotlib.lines import Line2D
    region = is_region(wfo)
    spacing_km = cfg['hodo_spacing_km_region'] if region else cfg['hodo_spacing_km_wfo']
    k = cfg['hodo_avg_pts_region'] if region else cfg['hodo_avg_pts_wfo']
    step = max(2, int(round(spacing_km / HRRR_DX_KM)))
    lon_min, lon_max, lat_min, lat_max = WFO_DOMAINS[wfo]
    inset = 0.45 * spacing_km / 111.0
    ny, nx = lats.shape
    RR, CC = np.meshgrid(np.arange(step // 2, ny, step), np.arange(step // 2, nx, step), indexing='ij')
    RR, CC = RR.ravel(), CC.ravel()
    plat, plon = lats[RR, CC], lons[RR, CC]
    keep = ((plon > lon_min + inset) & (plon < lon_max - inset) & (plat > lat_min + inset) & (plat < lat_max - inset)
            & (RR >= k) & (RR < ny - k) & (CC >= k) & (CC < nx - k))
    RR, CC = RR[keep], CC[keep]

    y_dim, x_dim = ds['tmpk_2m'].dims[-2:]
    z_dim = 'isobaric' if 'isobaric' in ds.dims else ('isobaricInhPa' if 'isobaricInhPa' in ds.dims else 'pressure')
    offs = np.arange(-k, k + 1)
    dR, dC = np.meshgrid(offs, offs, indexing='ij')
    nn = dR.size

    def gather(name, rows, cols):
        """Box-average of a 2D or 3D field around each point. 2D -> (npts,), 3D -> (nz, npts)."""
        if name not in ds:
            return None
        R = (rows[:, None] + dR.ravel()[None, :]).ravel()
        C = (cols[:, None] + dC.ravel()[None, :]).ravel()
        da = ds[name].isel({y_dim: xr.DataArray(R, dims='pt'), x_dim: xr.DataArray(C, dims='pt')})
        if z_dim in da.dims:
            da = da.transpose(z_dim, 'pt')
        v = np.asarray(da.values, dtype=np.float64)
        v = v.reshape(v.shape[:-1] + (rows.size, nn))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            return np.nanmean(v, axis=-1)

    msg = None
    if RR.size:
        mucape_pts = gather('mu_cape', RR, CC)
        ok = np.nan_to_num(mucape_pts) >= cfg['hodo_min_mucape']
        RR, CC = RR[ok], CC[ok]
    if RR.size == 0:
        msg = f"No hodographs: MUCAPE is below {cfg['hodo_min_mucape']:.0f} J/kg everywhere in this view"
    if msg:
        ax.text(0.5, 0.5, msg, transform=ax.transAxes, ha='center', va='center', fontsize=12, zorder=10,
                bbox=dict(facecolor='white', alpha=0.9, edgecolor='#888', boxstyle='round,pad=0.6'))
        return

    # sounding columns at each hodograph point
    p_1d = ds[z_dim].values.astype(np.float64)
    p_1d = p_1d / 100.0 if p_1d.max() > 2000 else p_1d
    U, V, Z, T = (gather(n, RR, CC) for n in ('uwin', 'vwin', 'hght', 'tmpk'))
    q = gather('mixr', RR, CC)
    if q is None:
        q = np.zeros_like(T)
    elif _mixr_is_g_per_kg(ds, z_dim):
        q = q / 1000.0
    g2 = {n: gather(n, RR, CC) for n in ('uwin_10m', 'vwin_10m', 'hght_sfc', 'pres_sfc', 'tmpk_2m', 'dwpk_2m',
                                          'supercell_right_mover_u', 'supercell_right_mover_v',
                                          'supercell_left_mover_u', 'supercell_left_mover_v',
                                          'mu_cape', 'mu_cinh', 'eil_bottom_hght_agl', 'eil_top_hght_agl')}
    psfc = g2['pres_sfc'] / 100.0 if np.nanmax(g2['pres_sfc']) > 2000 else g2['pres_sfc']
    zsfc = g2['hght_sfc'] if g2['hght_sfc'] is not None else np.zeros(RR.size)
    td2 = np.minimum(g2['dwpk_2m'], g2['tmpk_2m'])
    q2 = _EPS * _es_hpa(td2) / np.maximum(psfc - _es_hpa(td2), 1.0)
    col = _Column(p_1d, T, q, Z, U, V, psfc, g2['tmpk_2m'], q2, zsfc, g2['uwin_10m'], g2['vwin_10m'])
    heights = np.arange(0.0, cfg['hodo_top_m'] + 1.0, 250.0)
    uh, vh = map(np.array, zip(*[col.wind_at(h) for h in heights]))          # (nh, npts) m/s
    rmu, rmv = g2['supercell_right_mover_u'], g2['supercell_right_mover_v']
    # Effective inflow layer and the MU parcel's LFC / EL, computed for these columns with the same
    # parcel code everywhere (SFCOA files only carry the layer base).
    nan = np.full(RR.size, np.nan)
    eb = et = mu_el = mu_lfc = nan
    if g2['mu_cape'] is not None and g2['mu_cinh'] is not None:
        eff = fc_derived_core(p_1d, T, q, Z, U, V, psfc, g2['tmpk_2m'], td2, zsfc, g2['uwin_10m'], g2['vwin_10m'],
                              rmu, rmv, g2['mu_cape'], -np.abs(g2['mu_cinh']), parts='eff',
                              left_mover=(rmu, rmv))   # left mover only feeds a field not used here
        eb, et = eff['eil_bottom_hght_agl'], eff['eil_top_hght_agl']
        mu_el, mu_lfc = eff['mu_el_hght_agl'], eff['mu_lfc_hght_agl']
    # Bunkers mean wind (brown square), SPC definition: pressure-weighted mean from the effective inflow
    # base to 65% of the MU equilibrium level height. Without an effective layer: 0-6 km mean.
    m6 = heights <= 6000.0
    mean_u, mean_v = uh[m6].mean(axis=0), vh[m6].mean(axis=0)
    deep = np.isfinite(eb) & np.isfinite(mu_el) & (0.65 * mu_el > eb + 250.0)
    if deep.any():
        frac = np.linspace(0.0, 1.0, 31)[:, None]
        zb, zt = np.where(deep, eb, 0.0), np.where(deep, 0.65 * mu_el, 6000.0)
        lnp_lev = np.broadcast_to(np.log(col.p)[:, None], col.Z.shape)
        su, sv, sp = 0.0, 0.0, 0.0
        for f in frac[:, 0]:
            h = zb + f * (zt - zb)
            u_, v_ = col.wind_at(h)
            (lnp_,) = col.at_height(h, [lnp_lev], [np.log(psfc)])
            w = np.exp(lnp_)
            su, sv, sp = su + w * u_, sv + w * v_, sp + w
        mean_u, mean_v = np.where(deep, su / sp, mean_u), np.where(deep, sv / sp, mean_v)
    if g2['supercell_left_mover_u'] is not None:
        lmu, lmv = g2['supercell_left_mover_u'], g2['supercell_left_mover_v']
    else:
        lmu, lmv = 2 * mean_u - rmu, 2 * mean_v - rmv

    # map placement: rotate earth-relative winds so north points to local map north
    x0, y0 = x_proj[RR, CC], y_proj[RR, CC]
    lon0, lat0 = lons[RR, CC], lats[RR, CC]
    north = PROJECTION.transform_points(ccrs.PlateCarree(), lon0, lat0 + 0.05)
    ang = np.arctan2(north[:, 0] - x0, north[:, 1] - y0)          # clockwise from map +y
    ca, sa = np.cos(ang), np.sin(ang)
    ring_r = 0.40 * spacing_km * 1000.0                              # map meters
    s = ring_r / cfg['hodo_ring_kt']                                 # map meters per kt
    KT = 1.94384

    def to_map(u_ms, v_ms):
        uk, vk = u_ms * KT, v_ms * KT
        return x0 + s * (uk * ca + vk * sa), y0 + s * (-uk * sa + vk * ca)

    hx, hy = to_map(uh, vh)                                          # (nh, npts)
    lw = 1.25 if region else 1.6
    # dashed rings and center crosses
    for i in range(RR.size):
        ax.add_patch(Circle((x0[i], y0[i]), ring_r, fill=False, ls=(0, (3, 3)), lw=0.5, ec='#8c8c8c', zorder=2.6))
    cross = [[(x0[i] - 0.12 * ring_r, y0[i]), (x0[i] + 0.12 * ring_r, y0[i])] for i in range(RR.size)] + \
            [[(x0[i], y0[i] - 0.12 * ring_r), (x0[i], y0[i] + 0.12 * ring_r)] for i in range(RR.size)]
    ax.add_collection(LineCollection(cross, colors='#8c8c8c', linewidths=0.5, zorder=2.6))
    # effective inflow layer: area swept between the right-mover and the hodograph through the layer
    rx, ry = to_map(rmu, rmv)
    polys = []
    has_eil = np.isfinite(eb) & np.isfinite(et) & (et > eb)
    bx, by = to_map(*col.wind_at(np.where(has_eil, eb, 0.0)))
    tx, ty = to_map(*col.wind_at(np.where(has_eil, et, 0.0)))
    for i in np.nonzero(has_eil)[0]:
        sel = (heights > eb[i]) & (heights < et[i])
        polys.append([(rx[i], ry[i]), (bx[i], by[i])] + list(zip(hx[sel, i], hy[sel, i])) + [(tx[i], ty[i])])
    if polys:
        ax.add_collection(PolyCollection(polys, facecolors='#7ec8f0', edgecolors='none', alpha=0.75, zorder=2.8))
    # LFC above the effective inflow layer: orange dashed line from the right-mover to the LFC wind
    lfc_high = np.isfinite(et) & np.isfinite(mu_lfc) & (mu_lfc > et)
    if cfg.get('hodo_show_lfc_line') and lfc_high.any():
        fx, fy = to_map(*col.wind_at(np.where(lfc_high, mu_lfc, 0.0)))
        lines = [[(rx[i], ry[i]), (fx[i], fy[i])] for i in np.nonzero(lfc_high)[0]]
        ax.add_collection(LineCollection(lines, colors='#ff8c00', linewidths=lw * 0.9, linestyles=(0, (3, 2)),
                                         zorder=3.3))
    # hodograph lines colored by layer
    segs, cols = [], []
    for j in range(len(heights) - 1):
        color = next(c for top, c in cfg['hodo_layers'] if heights[j] < top)
        for i in range(RR.size):
            if np.isfinite(hx[j, i]) and np.isfinite(hx[j + 1, i]):
                segs.append([(hx[j, i], hy[j, i]), (hx[j + 1, i], hy[j + 1, i])])
                cols.append(color)
    ax.add_collection(LineCollection(segs, colors=cols, linewidths=lw, capstyle='round', zorder=3.2))
    # storm motions
    lx, ly = to_map(lmu, lmv)
    mx, my = to_map(mean_u, mean_v)
    ms = 3.2 if region else 4.2
    ax.plot(rx, ry, 'o', color='#e00000', ms=ms, mec='white', mew=0.4, zorder=3.4, linestyle='none')
    ax.plot(lx, ly, 'o', color='#1e5ae6', ms=ms, mec='white', mew=0.4, zorder=3.4, linestyle='none')
    ax.plot(mx, my, 's', mfc='none', mec='#6b2a00', ms=ms * 0.9, mew=0.9, zorder=3.4, linestyle='none')
    handles = [Line2D([], [], color=c, lw=2, label=f"{lo/1000:.0f}-{top/1000:.0f} km")
               for (lo, (top, c)) in zip([0] + [t for t, _ in cfg['hodo_layers'][:-1]], cfg['hodo_layers'])]
    handles += [Line2D([], [], marker='o', color='#e00000', ls='none', label='Bunkers RM'),
                Line2D([], [], marker='o', color='#1e5ae6', ls='none', label='Bunkers LM'),
                Line2D([], [], marker='s', mfc='none', mec='#6b2a00', ls='none', label='Bunkers mean wind'),
                Line2D([], [], color='#7ec8f0', lw=6, alpha=0.75, label='Effective inflow layer')]
    if cfg.get('hodo_show_lfc_line'):
        handles.append(Line2D([], [], color='#ff8c00', ls=(0, (3, 2)), lw=1.5, label='LFC above eff. layer'))
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.015), ncol=4, fontsize=7,
              frameon=False, handlelength=1.6, columnspacing=1.2, title_fontsize=7,
              title=(f"Dashed ring = {cfg['hodo_ring_kt']:.0f} kt  |  plotted where MUCAPE ≥ {cfg['hodo_min_mucape']:.0f} J/kg  |  "
                     f"winds averaged over ~{(2 * k + 1) * HRRR_DX_KM:.0f} km"))


def cwa_geometries_for(wfo):
    """CWA outlines drawn for a view: every office on Full CONUS, only the selected office on a WFO view,
    and all offices touching the area on a region view."""
    if _CWA_GEOMETRY_CACHE is None:
        return []
    if wfo == 'Full CONUS':
        return _CWA_GEOMETRY_CACHE
    geoms = _CWA_BY_DOMAIN.get(wfo)
    if geoms:
        return geoms
    lon_min, lon_max, lat_min, lat_max = WFO_DOMAINS.get(wfo, [-126.0, -66.0, 23.0, 50.0])
    bbox_poly = shapely_box(lon_min - 1.0, lat_min - 1.0, lon_max + 1.0, lat_max + 1.0)
    return [g for g in _CWA_GEOMETRY_CACHE if g.intersects(bbox_poly)]


def _lines_layer_png(fig, ax):
    """The map's line work alone -- contours and their labels, barbs, arrows, text, state/county/CWA lines -- on a
    transparent PNG with the same size and frame as the map (the whole fixed-layout figure). The static viewer stacks
    it over the radar layer so the lines stay on top of the radar, as on SPC's page. Left out: the color fills
    (filled contours and hatching, meshes, images, the ocean) and everything outside the frame (titles, legends).
    Call right after savefig, before fig.clear()."""
    from matplotlib.collections import QuadMesh
    from matplotlib.contour import ContourSet
    from matplotlib.image import AxesImage
    hidden = []

    def hide(a):
        if a is not None and a.get_visible():
            a.set_visible(False)
            hidden.append(a)
    keep_axes = {ax, *getattr(ax, 'child_axes', [])}
    for other in fig.axes:
        if other not in keep_axes:
            hide(other)
    for t in fig.texts:
        hide(t)
    for t in (ax.title, getattr(ax, '_left_title', None), getattr(ax, '_right_title', None)):
        hide(t)
    for a in ax.get_children():
        if isinstance(a, ContourSet) and a.filled:
            hide(a)
        elif isinstance(a, (QuadMesh, AxesImage)):
            hide(a)
        elif type(a).__name__ == 'FeatureArtist' and str(getattr(a, '_kwargs', {}).get('facecolor', 'none')).lower() != 'none':
            hide(a)                                                 # the ocean fill
    try:
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=RENDER_DPI, transparent=True)
        return buf.getvalue()
    finally:
        for a in hidden:
            a.set_visible(True)


def _draw_map_png(file_path, parameter, wfo='Full CONUS', show_cwa=True, return_box=False, lines_layer=False):
    """PNG bytes of one map. return_box=True (static renderer): returns (png, box), box = the map frame's
    [left, top, width, height] as fractions of the image, used to line up the CWA outline overlay.
    lines_layer=True (with return_box): returns (png, box, lines_png), see _lines_layer_png."""
    from matplotlib.colors import LinearSegmentedColormap

    t_start = time.perf_counter()
    ds_active, lons, lats, x_proj, y_proj = get_domain_dataset_and_grid(file_path, wfo)
    if os.path.basename(str(file_path)).startswith(FC_PREFIX) and _fc_needs_eff(parameter) \
            and 'srh_eff' not in ds_active.data_vars:
        ds_active, lons, lats, x_proj, y_proj = _fc_with_eff(file_path, wfo)
    data, wind_data, extra_fields = get_parameter_data(ds_active, parameter)
    t_data = time.perf_counter()

    extent = WFO_DOMAINS.get(wfo, [-126.0, -66.0, 23.0, 50.0])
    lon_min, lon_max, lat_min, lat_max = extent

    # Crop 2D grid to the selected sector (+buffer) for 15x faster plotting & zero contour artifacts
    cfg_pre = PARAMETERS[parameter]
    ny, nx = lons.shape
    if wfo == 'Full CONUS':
        r0, r1, c0, c1 = 0, ny, 0, nx
        skip_fill = 4
        skip_barb = int(45 * cfg_pre.get('conus_barb_thin', 1.0))
    else:
        pad = 1.5
        mask = (
            (lons >= lon_min - pad) & (lons <= lon_max + pad) &
            (lats >= lat_min - pad) & (lats <= lat_max + pad)
        )
        if np.any(mask):
            rows, cols = np.where(mask)
            r0, r1 = max(0, rows.min() - 2), min(ny, rows.max() + 3)
            c0, c1 = max(0, cols.min() - 2), min(nx, cols.max() + 3)
        else:
            r0, r1, c0, c1 = 0, ny, 0, nx
        skip_fill = 2 if is_region(wfo) else 1
        skip_barb = max(6, int(min(r1 - r0, c1 - c0) / (20 if is_region(wfo) else 14)))

    barb_len = BARB_LENGTH_CONUS if wfo == 'Full CONUS' else BARB_LENGTH

    def _crop(arr):
        return arr[r0:r1, c0:c1]

    lons_c = _crop(lons)
    lats_c = _crop(lats)
    x_c = _crop(x_proj)
    y_c = _crop(y_proj)

    x_sub = x_c[::skip_fill, ::skip_fill]
    y_sub = y_c[::skip_fill, ::skip_fill]
    lons_sub = lons_c[::skip_fill, ::skip_fill]
    lats_sub = lats_c[::skip_fill, ::skip_fill]

    # Object-oriented Figure (thread/session safe — zero global plt state!)
    # Fixed layout: the same figure size and map frame for every map of this area (see map_layout)
    (fig_w, fig_h), frame = map_layout(wfo)
    fig = Figure(figsize=(fig_w, fig_h), dpi=RENDER_DPI)
    ax = fig.add_axes(frame, projection=PROJECTION)
    ax.set_extent(extent, crs=ccrs.PlateCarree())

    # MEMORY: fixed 50m detail. Cartopy's default switches to the very large 10m files when zoomed in.
    ax.add_feature(cfeature.OCEAN.with_scale('50m'), facecolor=PARAMETERS[parameter].get('ocean_color', OCEAN_COLOR), zorder=1)
    # SPC look: thin red CWA outlines underneath, gray state lines drawn on top of them
    ax.add_feature(cfeature.STATES.with_scale('50m'), edgecolor=STATE_LINE_COLOR, linewidth=STATE_LINE_WIDTH, zorder=STATE_ZORDER)
    # Coastlines and country borders in the same gray (outlines Mexico; the states layer has no Mexican states)
    ax.add_feature(cfeature.COASTLINE.with_scale('50m'), edgecolor=STATE_LINE_COLOR, linewidth=STATE_LINE_WIDTH, zorder=STATE_ZORDER)
    ax.add_feature(cfeature.BORDERS.with_scale('50m'), edgecolor=STATE_LINE_COLOR, linewidth=STATE_LINE_WIDTH, zorder=STATE_ZORDER)
    # Great Salt Lake and Lake Okeechobee, same gray as the states
    lakes = _near(load_extra_lakes(), lon_min, lon_max, lat_min, lat_max)
    if lakes:
        ax.add_geometries(lakes, ccrs.PlateCarree(), edgecolor=STATE_LINE_COLOR, facecolor='none',
                          linewidth=STATE_LINE_WIDTH, zorder=STATE_ZORDER)
    # U.S. counties: lightest gray, thinnest line, underneath everything else on the base map
    counties = load_county_geometries('20m' if (wfo == 'Full CONUS' or is_region(wfo)) else '5m')
    if wfo != 'Full CONUS':
        counties = _near(counties, lon_min, lon_max, lat_min, lat_max)
    if counties:
        ax.add_geometries(counties, ccrs.PlateCarree(), edgecolor=COUNTY_LINE_COLOR, facecolor='none',
                          linewidth=COUNTY_LINE_WIDTH, zorder=COUNTY_ZORDER)

    if show_cwa:
        geoms_to_draw = cwa_geometries_for(wfo)
        if geoms_to_draw:
            ax.add_geometries(
                geoms_to_draw, ccrs.PlateCarree(),
                edgecolor=CWA_LINE_COLOR, facecolor='none', linewidth=CWA_LINE_WIDTH, alpha=1.0, zorder=CWA_ZORDER
            )

    t_base = time.perf_counter()
    cfg = PARAMETERS[parameter]
    title_note = ''

    # Note: All contour / contourf calls plot directly in native (x_sub, y_sub) Lambert Conformal meters
    # without transform=ccrs.PlateCarree(), preventing Cartopy curvilinear wrap lines!
    if cfg['plot_type'] == 'composite':
        theta, mixing_ratio = data
        sig = _sigma_pts(cfg, wfo)
        mr_sub = _smooth(_crop(mixing_ratio), sig)[::skip_fill, ::skip_fill]
        th_sub = _smooth(_crop(theta), sig)[::skip_fill, ::skip_fill]
        if cfg.get('mr_hatch'):
            _hatched_bands(ax, x_sub, y_sub, mr_sub, cfg['mr_levels'], cfg['mr_colors'], zorder=1.5)
            _band_legend(fig, ax, cfg['mr_levels'], cfg['mr_colors'], 'Mixing Ratio (g/kg)')
        else:
            cf_mr = ax.contourf(x_sub, y_sub, mr_sub, levels=cfg['mr_levels'], colors=cfg['mr_colors'], alpha=0.6, zorder=1.5)
            _colorbar(fig, cf_mr, label='Mixing Ratio (g/kg)')
        if cfg.get('mr_contour_levels') is not None:
            cs_mrl = ax.contour(x_sub, y_sub, mr_sub, levels=cfg['mr_contour_levels'], colors=cfg.get('mr_contour_color', '#1c92fc'),
                                linestyles='dashed', linewidths=0.9, zorder=1.8)
            ax.clabel(cs_mrl, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE)
        th_c = cfg.get('theta_color', 'red')
        cs_theta = ax.contour(x_sub, y_sub, th_sub, levels=np.arange(240, 360, 2), colors=th_c,
                              linewidths=cfg.get('theta_linewidth', 1.2), zorder=2)
        ax.clabel(cs_theta, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE, colors=th_c)
        _draw_sfc_barbs(ax, cfg, ds_active, _crop, lons_c, lats_c, skip_barb, barb_len)

    elif cfg['plot_type'] == 'sfc_composite':
        t2m_f, d2m_f, mslp = data
        u_val, v_val = wind_data
        sig = _sigma_pts(cfg, wfo)
        t_s = _smooth(_crop(t2m_f), sig)[::skip_fill, ::skip_fill]
        td_s = _smooth(_crop(d2m_f), sig)[::skip_fill, ::skip_fill]
        p_s = _smooth(_crop(mslp), sig * 1.5)[::skip_fill, ::skip_fill]

        # 1. Hatched dewpoint shading >= 56 F, with SPC-style legend
        _hatched_bands(ax, x_sub, y_sub, td_s, cfg['dwpt_fill_levels'], cfg['dwpt_fill_colors'], zorder=1.5)
        _band_legend(fig, ax, cfg['dwpt_fill_levels'], cfg['dwpt_fill_colors'], 'Dewpoint (°F)')

        # 2. Dewpoint: blue dashed every 4 F
        cs_td = ax.contour(x_sub, y_sub, td_s, levels=cfg['dwpt_levels'], colors=cfg['dwpt_color'],
                           linestyles='dashed', linewidths=cfg.get('dwpt_linewidth', 1.5), zorder=2.0)
        ax.clabel(cs_td, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE, colors=cfg['dwpt_color'])

        # 3. Temperature: solid every 5 F, colored by range, plus a bold 32 F line
        cold_max, mild_max = cfg['temp_cold_max'], cfg['temp_mild_max']
        c_cold, c_mild, c_warm = cfg['temp_colors']
        t_levels = list(cfg['temp_levels'])
        t_colors = [c_cold if t <= cold_max else (c_mild if t <= mild_max else c_warm) for t in t_levels]
        cs_t = ax.contour(x_sub, y_sub, t_s, levels=t_levels, colors=t_colors, linewidths=cfg.get('temp_linewidth', 1.0), zorder=2.1)
        ax.clabel(cs_t, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE)
        cs_frz = ax.contour(x_sub, y_sub, t_s, levels=[32], colors=cfg['freeze_color'], linewidths=cfg.get('freeze_linewidth', 2.6), zorder=2.2)
        ax.clabel(cs_frz, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE)

        # 4. MSLP: black solid every 4 hPa
        cs_mslp = ax.contour(x_sub, y_sub, p_s, levels=cfg['mslp_levels'], colors='black', linewidths=ISOBAR_WIDTH, zorder=ISOBAR_ZORDER)
        ax.clabel(cs_mslp, inline=True, fmt='%d', fontsize=ISOBAR_LABEL_SIZE, colors='black')

        # 5. 10 m wind barbs
        u_c, v_c = _barb_uv(_crop(u_val), _crop(v_val), skip_barb)
        ax.barbs(lons_c[::skip_barb, ::skip_barb], lats_c[::skip_barb, ::skip_barb],
                 u_c[::skip_barb, ::skip_barb], v_c[::skip_barb, ::skip_barb],
                 length=barb_len, color=cfg['barb_color'], linewidth=0.6, transform=ccrs.PlateCarree(), zorder=3)

    elif cfg['plot_type'] == 'theta_e_composite':
        theta_e, mslp = data
        u_val, v_val = wind_data
        sig = _sigma_pts(cfg, wfo)
        te_s = _smooth(_crop(theta_e), sig)[::skip_fill, ::skip_fill]
        p_s = _smooth(_crop(mslp), sig * 1.5)[::skip_fill, ::skip_fill]

        # 1. Theta-E: dashed every 2 K, colored by value like SPC (no fill)
        te_levels = list(cfg['te_levels'])
        def _te_color(v):
            for upper, col in cfg['te_color_breaks']:
                if v <= upper:
                    return col
        te_colors = [_te_color(v) for v in te_levels]
        cs_te = ax.contour(x_sub, y_sub, te_s, levels=te_levels, colors=te_colors,
                           linestyles='dashed', linewidths=1.1, zorder=2.0)
        ax.clabel(cs_te, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE)

        # 2. MSLP: black solid every 2 hPa
        cs_mslp = ax.contour(x_sub, y_sub, p_s, levels=cfg['mslp_levels'], colors='black', linewidths=ISOBAR_WIDTH, zorder=ISOBAR_ZORDER)
        ax.clabel(cs_mslp, inline=True, fmt='%d', fontsize=ISOBAR_LABEL_SIZE, colors='black')

        # 3. 10 m wind barbs
        u_c, v_c = _barb_uv(_crop(u_val), _crop(v_val), skip_barb)
        ax.barbs(lons_c[::skip_barb, ::skip_barb], lats_c[::skip_barb, ::skip_barb],
                 u_c[::skip_barb, ::skip_barb], v_c[::skip_barb, ::skip_barb],
                 length=barb_len, color=cfg['barb_color'], linewidth=0.6, transform=ccrs.PlateCarree(), zorder=3)

    elif cfg['plot_type'] == 'moisture_convergence':
        mr, mconv = data
        u_val, v_val = wind_data
        if cfg.get('mr_fill', True):
            cf_mr = ax.contourf(x_sub, y_sub, _crop(mr)[::skip_fill, ::skip_fill], levels=cfg['mr_levels'],
                                colors=cfg['mr_colors'], alpha=0.6, zorder=1.5)
            _colorbar(fig, cf_mr, label='Mixing Ratio (g/kg)')
        if cfg.get('mr_contour_levels') is not None:
            mr_c = cfg.get('mr_contour_color', 'black')
            cs_mrl = ax.contour(x_sub, y_sub, _smooth(_crop(mr), 1.5)[::skip_fill, ::skip_fill], levels=cfg['mr_contour_levels'],
                                colors=mr_c, linewidths=0.7, zorder=1.8)
            ax.clabel(cs_mrl, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE, colors=mr_c)
        mc_c = cfg.get('mconv_color', 'darkblue')
        mconv_s = _smooth(_crop(mconv), _sigma_pts(cfg, wfo))
        cs_mc = ax.contour(x_sub, y_sub, mconv_s[::skip_fill, ::skip_fill], levels=cfg['mconv_levels'],
                           colors=mc_c, linewidths=cfg.get('mconv_linewidth', 1.5), zorder=2)
        ax.clabel(cs_mc, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE, colors=mc_c)
        u_c, v_c = _barb_uv(_crop(u_val), _crop(v_val), skip_barb)
        ax.barbs(lons_c[::skip_barb, ::skip_barb], lats_c[::skip_barb, ::skip_barb],
                 u_c[::skip_barb, ::skip_barb], v_c[::skip_barb, ::skip_barb],
                 length=barb_len, color=cfg.get('barb_color', 'black'), linewidth=0.6, transform=ccrs.PlateCarree(), zorder=3)

    elif cfg['plot_type'] == 'custom_contour':
        data_values = _crop(data)
        # km-based by view, before thinning (Dec 19: a fixed 6 km, then every 4th point on CONUS: aliased lines)
        sigma_val = _sigma_pts(cfg, wfo) if 'smooth_sigma_km' in cfg else cfg.get('smoothing', 0)
        if sigma_val > 0:
            nan_mask = np.isnan(data_values)
            if np.any(nan_mask):
                data_values = ndimage.gaussian_filter(np.where(nan_mask, 0.0, data_values), sigma=sigma_val) / np.maximum(
                    ndimage.gaussian_filter(np.where(nan_mask, 0.0, 1.0), sigma=sigma_val), 1e-8)
                data_values[nan_mask] = np.nan
            else:
                data_values = ndimage.gaussian_filter(data_values, sigma=sigma_val)
        if cfg.get('hatch_levels'):
            _hatched_bands(ax, x_sub, y_sub, data_values[::skip_fill, ::skip_fill],
                           cfg['hatch_levels'], cfg['hatch_colors'], zorder=1.5)
            if cfg.get('hatch_legend'):
                _band_legend(fig, ax, cfg['hatch_levels'], cfg['hatch_colors'], cfg['hatch_legend'])
        cs = ax.contour(x_sub, y_sub, data_values[::skip_fill, ::skip_fill], levels=cfg['levels'],
                        colors=cfg['colors'], linestyles=cfg.get('linestyles', 'solid'),
                        linewidths=cfg.get('linewidths', 1.4), zorder=2)
        ax.clabel(cs, inline=True, fmt=cfg.get('label_fmt', '%g'), fontsize=CONTOUR_LABEL_SIZE)

    elif cfg['plot_type'] == 'shear':
        # Nov 29: always smoothed (km-based, by view); barbs use the same smoothed winds.
        # Effective-layer maps: no effective layer counts as 0, so values taper to 0 at the layer's edge.
        sig = _sigma_pts(cfg, wfo)
        mag_kt = _crop(data)
        if 'Effective' in parameter:
            mag_kt = np.nan_to_num(mag_kt, nan=0.0)
        mag_kt = _smooth(mag_kt, sig)
        u_kt, v_kt = _smooth(_crop(wind_data[0]), sig), _smooth(_crop(wind_data[1]), sig)
        cs = ax.contour(x_sub, y_sub, mag_kt[::skip_fill, ::skip_fill], levels=cfg['levels'],
                        colors=cfg['colors'], linestyles=cfg.get('linestyles', 'solid'),
                        linewidths=cfg.get('linewidths', 1.4), zorder=2)
        ax.clabel(cs, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE)
        ax.barbs(lons_c[::skip_barb, ::skip_barb], lats_c[::skip_barb, ::skip_barb],
                 u_kt[::skip_barb, ::skip_barb], v_kt[::skip_barb, ::skip_barb],
                 length=barb_len, color=cfg.get('barb_color', 'peru'), linewidth=0.65, transform=ccrs.PlateCarree(), zorder=3)

    elif cfg['plot_type'] == 'esrh_composite':
        srh, eil_base = data
        u_kt, v_kt = _crop(wind_data[0]), _crop(wind_data[1])
        # Nov 29: same km-based smoothing as the shear maps; barbs smoothed too
        sig = _sigma_pts(cfg, wfo)
        srh_vals = _crop(srh)
        if 'Effective' in parameter:
            srh_vals = np.nan_to_num(srh_vals, nan=0.0)
        srh_vals = _smooth(srh_vals, sig)
        u_kt, v_kt = _smooth(u_kt, sig), _smooth(v_kt, sig)

        if cfg.get('plot_eil', True) and eil_base is not None:
            eil_vals = _crop(eil_base)
            if cfg.get('eil_hatch'):
                _hatched_bands(ax, x_sub, y_sub, eil_vals[::skip_fill, ::skip_fill],
                               cfg['eil_levels'], cfg['eil_colors'], zorder=1.5)
                _band_legend(fig, ax, cfg['eil_levels'], cfg['eil_colors'], 'Effective Inflow Base (m AGL)')
            else:
                cf_eil = ax.contourf(x_sub, y_sub, eil_vals[::skip_fill, ::skip_fill],
                                     levels=cfg['eil_levels'], colors=cfg['eil_colors'], alpha=0.38, zorder=1.5)
                cbar = _colorbar(fig, cf_eil, ticks=cfg.get('eil_ticks', [10, 250, 1000]),
                                 label='Effective Inflow Base (m AGL)')
                cbar.ax.set_xticklabels(cfg.get('eil_ticklabels', ['10', '250', '1000+']))

        cs_srh = ax.contour(x_sub, y_sub, srh_vals[::skip_fill, ::skip_fill], levels=cfg['srh_levels'],
                            colors=cfg['srh_colors'], linestyles=cfg.get('srh_linestyles', 'solid'),
                            linewidths=cfg.get('srh_linewidths', 1.4), zorder=2)
        ax.clabel(cs_srh, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE)
        ax.barbs(lons_c[::skip_barb, ::skip_barb], lats_c[::skip_barb, ::skip_barb],
                 u_kt[::skip_barb, ::skip_barb], v_kt[::skip_barb, ::skip_barb],
                 length=barb_len, color=cfg.get('barb_color', 'peru'), linewidth=0.65, transform=ccrs.PlateCarree(), zorder=3)

    elif cfg['plot_type'] == 'composite_index':
        idx_val, cin_val = data
        # Nov 29: km-based smoothing by view (same convention as the Wind Shear bundle); barbs too
        sig = _sigma_pts(cfg, wfo)
        idx_vals = _smooth(_crop(idx_val), sig)
        idx_sub = idx_vals[::skip_fill, ::skip_fill]

        if cin_val is not None:
            cin_vals = _crop(cin_val)
            if cfg.get('cin_hatch'):
                _hatched_bands(ax, x_sub, y_sub, cin_vals[::skip_fill, ::skip_fill],
                               cfg['cin_levels'], cfg['cin_colors'], zorder=1.5)
                _band_legend(fig, ax, cfg['cin_levels'], cfg['cin_colors'], cfg.get('cin_label', 'CIN (J/kg)'))
            else:
                cf_cin = ax.contourf(x_sub, y_sub, cin_vals[::skip_fill, ::skip_fill],
                                     levels=cfg['cin_levels'], colors=cfg['cin_colors'],
                                     alpha=cfg.get('cin_alpha', 0.42), zorder=1.5)
                cbar = _colorbar(fig, cf_cin, ticks=cfg['cin_ticks'], label=cfg.get('cin_label', 'CIN (J/kg)'))
                cbar.ax.set_xticklabels(cfg['cin_ticklabels'])

        if cfg.get('show_max_h', False):
            local_max = (idx_sub == ndimage.maximum_filter(idx_sub, size=18)) & (idx_sub >= 1.5)
            my, mx = np.where(local_max)
            for r_i, c_i in zip(my, mx):
                lo_v, la_v = lons_sub[r_i, c_i], lats_sub[r_i, c_i]
                if lon_min <= lo_v <= lon_max and lat_min <= la_v <= lat_max:
                    ax.text(lo_v, la_v, f"H\n{idx_sub[r_i, c_i]:.1f}", color='white',
                            fontsize=7.5, fontweight='bold', ha='center', va='center',
                            transform=ccrs.PlateCarree(), zorder=4)

        if not cfg.get('no_contours', False):
            cs_idx = ax.contour(x_sub, y_sub, idx_sub, levels=cfg['levels'],
                                colors=cfg['colors'], linestyles=cfg.get('linestyles', 'solid'),
                                linewidths=cfg.get('linewidths', 1.4), zorder=2)
            ax.clabel(cs_idx, inline=True, fmt='%g', fontsize=CONTOUR_LABEL_SIZE)

        if wind_data is not None:
            u_kt, v_kt = _smooth(_crop(wind_data[0]), sig), _smooth(_crop(wind_data[1]), sig)
            ax.barbs(lons_c[::skip_barb, ::skip_barb], lats_c[::skip_barb, ::skip_barb],
                     u_kt[::skip_barb, ::skip_barb], v_kt[::skip_barb, ::skip_barb],
                     length=barb_len, color=cfg.get('barb_color', 'peru'), linewidth=0.65, transform=ccrs.PlateCarree(), zorder=3)

    elif cfg['plot_type'] == 'vort_mlcape3':
        vort_1e5, cape_3km = data
        u_kt, v_kt = _crop(wind_data[0]), _crop(wind_data[1])
        vort_full = ndimage.gaussian_filter(np.nan_to_num(_crop(vort_1e5), nan=0.0), sigma=cfg.get('vort_smoothing', 4.0))
        cape_full = ndimage.gaussian_filter(np.nan_to_num(_crop(cape_3km), nan=0.0), sigma=cfg.get('cape_smoothing', 1.5))
        # Draw vorticity only where there is some 0-3km CAPE to stretch it (plus a distance buffer for
        # uncertainty in where the CAPE edge is). The vorticity values themselves are untouched.
        thr = cfg.get('vort_cape_min')
        if thr is not None:
            near_cape = cape_full >= thr
            buf_pts = int(round(cfg.get('vort_cape_buffer_km', 0.0) / HRRR_DX_KM))
            if buf_pts > 0:
                near_cape = ndimage.binary_dilation(near_cape, iterations=buf_pts)
            vort_faint = np.where(near_cape, np.nan, vort_full)[::skip_fill, ::skip_fill]
            vort_full = np.where(near_cape, vort_full, np.nan)
            # Vorticity away from CAPE: thin light-gray lines, no labels, kept for boundary awareness
            if cfg.get('vort_faint_color') and np.isfinite(vort_faint).any():
                ax.contour(x_sub, y_sub, vort_faint, levels=cfg['vort_levels'], colors=cfg['vort_faint_color'],
                           linewidths=cfg.get('vort_faint_linewidth', 0.4), zorder=1.9)
        vort_sub = vort_full[::skip_fill, ::skip_fill]
        # Nov 29: 3CAPE contours smoothed ~9 km WFO / ~24 km CONUS (the CAPE mask above keeps its light smoothing)
        cape_sub = _smooth(np.nan_to_num(_crop(cape_3km), nan=0.0),
                           _sigma_pts(cfg, wfo, 'cape3_smooth_km'))[::skip_fill, ::skip_fill]
        cs_vort = ax.contour(x_sub, y_sub, vort_sub, levels=cfg['vort_levels'], colors=cfg.get('vort_color', '#0099ff'), linewidths=cfg.get('vort_linewidth', 1.0), zorder=2)
        ax.clabel(cs_vort, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE)
        cs_cape3 = ax.contour(x_sub, y_sub, cape_sub, levels=cfg['cape3_levels'],
                              colors=cfg['cape3_colors'], linewidths=cfg['cape3_linewidths'], zorder=2.2)
        ax.clabel(cs_cape3, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE)
        ax.barbs(lons_c[::skip_barb, ::skip_barb], lats_c[::skip_barb, ::skip_barb],
                 u_kt[::skip_barb, ::skip_barb], v_kt[::skip_barb, ::skip_barb],
                 length=barb_len, color=cfg.get('barb_color', 'peru'), linewidth=0.65, transform=ccrs.PlateCarree(), zorder=3)

    elif cfg['plot_type'] == 'moisture_field':
        field_vals = _crop(data)
        if 'smooth_sigma_km' in cfg:
            field_vals = _smooth(field_vals, _sigma_pts(cfg, wfo))
        elif cfg.get('smoothing', 0) > 0:
            field_vals = ndimage.gaussian_filter(np.nan_to_num(field_vals, nan=0.0), sigma=cfg['smoothing'])
        field_sub = field_vals[::skip_fill, ::skip_fill]
        if cfg.get('fill_hatch'):
            _hatched_bands(ax, x_sub, y_sub, field_sub, cfg['fill_levels'], cfg['fill_colors'], zorder=1.5)
            _band_legend(fig, ax, cfg['fill_levels'], cfg['fill_colors'], cfg['fill_label'])
        else:
            cf_m = ax.contourf(x_sub, y_sub, field_sub, levels=cfg['fill_levels'],
                               colors=cfg['fill_colors'], alpha=cfg.get('fill_alpha', 0.55), zorder=1.5)
            cbar = _colorbar(fig, cf_m, ticks=cfg['fill_ticks'], label=cfg['fill_label'])
            cbar.ax.set_xticklabels(cfg['fill_ticklabels'])
        cs_m = ax.contour(x_sub, y_sub, field_sub, levels=cfg['levels'],
                          colors=cfg.get('contour_color', 'black'), linewidths=cfg.get('contour_width', 1.0), zorder=2)
        ax.clabel(cs_m, inline=True, fmt='%g', fontsize=CONTOUR_LABEL_SIZE)

        vec_mode = cfg.get('vector_mode')
        if vec_mode == 'streamlines_sfc' and wind_data is not None:
            u_c = np.nan_to_num(_crop(wind_data[0]), nan=0.0)
            v_c = np.nan_to_num(_crop(wind_data[1]), nan=0.0)
            u_rot, v_rot = PROJECTION.transform_vectors(ccrs.PlateCarree(), lons_c, lats_c, u_c, v_c)
            x_1d = np.linspace(x_c.min(), x_c.max(), 110)
            y_1d = np.linspace(y_c.min(), y_c.max(), 110)
            x_reg, y_reg = np.meshgrid(x_1d, y_1d)
            tree = cKDTree(np.column_stack([x_c.ravel(), y_c.ravel()]))
            _, idx = tree.query(np.column_stack([x_reg.ravel(), y_reg.ravel()]), k=1)
            ax.streamplot(x_1d, y_1d, u_rot.ravel()[idx].reshape(x_reg.shape),
                          v_rot.ravel()[idx].reshape(x_reg.shape),
                          density=1.6, color=cfg.get('vector_color', '#8b4513'), linewidth=0.85, arrowsize=1.0, zorder=3)

    elif cfg['plot_type'] == 'mtrans_850':
        sig, sig_l = _sigma_pts(cfg, wfo), _sigma_pts(cfg, wfo, 'line_smooth_km')
        mt_sub = _smooth(_crop(data), sig)[::skip_fill, ::skip_fill]
        _hatched_bands(ax, x_sub, y_sub, mt_sub, cfg['fill_levels'], cfg['fill_colors'], zorder=1.5)
        _band_legend(fig, ax, cfg['fill_levels'], cfg['fill_colors'], cfg['fill_label'])
        te_sub = _smooth(_crop(extra_fields['theta_e']), _sigma_pts(cfg, wfo, 'theta_e_smooth_km'))[::skip_fill, ::skip_fill]
        cs_te = ax.contour(x_sub, y_sub, te_sub, levels=cfg['theta_e_levels'], colors=cfg['theta_e_color'],
                           linestyles=[(0, (6.0, 3.5))], linewidths=0.9, zorder=2.5)
        ax.clabel(cs_te, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE, colors=cfg['theta_e_color'])
        hg_sub = _smooth(_crop(extra_fields['hght']), sig_l)[::skip_fill, ::skip_fill]
        cs_h = ax.contour(x_sub, y_sub, hg_sub, levels=cfg['height_levels'], colors='black',
                          linewidths=1.2, zorder=ISOBAR_ZORDER)
        ax.clabel(cs_h, inline=True, fmt='%d', fontsize=ISOBAR_LABEL_SIZE, colors='black')
        _mtrans_quiver(ax, fig, cfg, wfo, wind_data, sig, lons_c, lats_c, _crop)

    elif cfg['plot_type'] == 'prob_ef':
        # SPC style: rounded % at evenly spaced grid points, colored against the sample climatology
        stp_s = _smooth(_crop(data), _sigma_pts(cfg, wfo))
        prob = _prob_ef_lookup(stp_s, cfg['ef_class'])
        lv, cols = cfg['band_levels'], cfg['band_colors']
        _band_legend(fig, ax, lv, cols, cfg['fill_label'])
        ax.apply_aspect()
        ax_w_in = max(ax.get_position().width * fig.get_figwidth(), 1.0)
        x0, x1 = sorted(ax.get_xlim()); y0, y1 = sorted(ax.get_ylim())
        spacing = cfg['text_spacing_in_conus'] if wfo == 'Full CONUS' else cfg['text_spacing_in']
        skip = max(3, int(round((x1 - x0) / (HRRR_DX_KM * 1000.0) * spacing / ax_w_in)))
        o = skip // 2
        # keep numbers a little inside the frame so none are cut in half
        m = (x1 - x0) / ax_w_in * 0.35 * spacing          # map units per inch (equal aspect) x 0.35 spacing
        x0, x1, y0, y1 = x0 + m, x1 - m, y0 + m, y1 - m
        fs = 5.6 if wfo == 'Full CONUS' else 6.6
        halo = [patheffects.withStroke(linewidth=2.0, foreground='white')]
        for p_v, s_v, xx, yy in zip(prob[o::skip, o::skip].ravel(), stp_s[o::skip, o::skip].ravel(),
                                    x_c[o::skip, o::skip].ravel(), y_c[o::skip, o::skip].ravel()):
            if not np.isfinite(s_v) or s_v < cfg['min_stp'] or not (x0 <= xx <= x1 and y0 <= yy <= y1):
                continue
            col = cols[min(max(int(np.searchsorted(lv, p_v, side='right')) - 1, 0), len(cols) - 1)]
            ax.text(xx, yy, f'{p_v:.0f}', color=col, fontsize=fs, fontweight='bold', ha='center', va='center',
                    zorder=4, path_effects=halo, clip_on=True)

    elif cfg['plot_type'] == 'winter_ptype':
        ptype = _crop(data)
        step_txt = 28 if wfo == 'Full CONUS' else max(5, int(min(ptype.shape) / 18))
        color_map = cfg.get('ptype_colors') or {
            0: '#888888', 1: '#cc0000', 2: '#cc0000', 3: '#cc0000',
            4: '#9900cc', 5: '#9900cc', 6: '#9900cc',
            7: '#00aadd', 8: '#0066cc', 9: '#0044aa', 10: '#555555'
        }
        for r_i in range(0, ptype.shape[0], step_txt):
            for c_i in range(0, ptype.shape[1], step_txt):
                code = int(ptype[r_i, c_i])
                if 0 <= code <= 10:
                    lo_v, la_v = lons_c[r_i, c_i], lats_c[r_i, c_i]
                    if lon_min <= lo_v <= lon_max and lat_min <= la_v <= lat_max:
                        # placed in the map's own (projected) coordinates: no per-label reprojection, much faster
                        ax.text(x_c[r_i, c_i], y_c[r_i, c_i], str(code), color=color_map.get(code, '#555555'),
                                fontsize=cfg.get('ptype_fontsize', 8.0),
                                fontweight='normal' if cfg.get('ptype_colors') or code == 0 else 'bold',
                                ha='center', va='center', zorder=3)

    elif cfg['plot_type'] == 'les1':
        bl_rh, dt_sfc_850, sbcape = data
        sig = _sigma_pts(cfg, wfo) if 'smooth_sigma_km' in cfg else cfg.get('smoothing', 1.5)
        rh_s = _smooth(_crop(bl_rh), sig)[::skip_fill, ::skip_fill]
        dt_s = _smooth(_crop(dt_sfc_850), sig)[::skip_fill, ::skip_fill]
        sig_c = _sigma_pts(cfg, wfo, 'cape_smooth_km') if 'cape_smooth_km' in cfg else sig
        cape_s = _smooth(_crop(sbcape), sig_c)[::skip_fill, ::skip_fill]
        cf_rh = ax.contourf(x_sub, y_sub, rh_s, levels=cfg['rh_fill_levels'],
                            colors=cfg['rh_fill_colors'], alpha=0.55, zorder=1.5)
        cbar = _colorbar(fig, cf_rh, ticks=[70, 80, 90], label='Boundary-Layer RH (%)')
        cbar.ax.set_xticklabels(['70', '80', '90'])
        cs_rh = ax.contour(x_sub, y_sub, rh_s, levels=cfg['rh_levels'],
                           colors='black', linestyles='dotted', linewidths=0.8, zorder=2)
        ax.clabel(cs_rh, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE)
        cs_dt = ax.contour(x_sub, y_sub, dt_s, levels=cfg['dt_levels'], colors=cfg.get('dt_color', '#ff7700'), linewidths=1.4, zorder=2.2)
        ax.clabel(cs_dt, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE)
        cs_cape = ax.contour(x_sub, y_sub, cape_s, levels=cfg['cape_levels'], colors=cfg.get('cape_color', 'red'), linewidths=1.1, zorder=2.4)
        ax.clabel(cs_cape, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE)

    elif cfg['plot_type'] == 'les2':
        sig = _sigma_pts(cfg, wfo) if 'smooth_sigma_km' in cfg else cfg.get('smoothing', 2.5)
        sig_w = _sigma_pts(cfg, wfo, 'wind_smooth_km')
        u_bl, v_bl = _smooth(_crop(wind_data[0]), sig_w), _smooth(_crop(wind_data[1]), sig_w)
        div_sub = _smooth(_crop(data), sig)[::skip_fill, ::skip_fill]
        cs_conv = ax.contour(x_sub, y_sub, div_sub, levels=cfg['conv_levels'], colors=cfg.get('conv_color', 'red'), linewidths=1.2, zorder=2.2)
        ax.clabel(cs_conv, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE)
        ax.barbs(lons_c[::skip_barb, ::skip_barb], lats_c[::skip_barb, ::skip_barb],
                 (u_bl * 1.94384)[::skip_barb, ::skip_barb], (v_bl * 1.94384)[::skip_barb, ::skip_barb],
                 length=barb_len, color=cfg.get('barb_color', 'peru'), linewidth=0.6, transform=ccrs.PlateCarree(), zorder=2.5)
        u_c, v_c = np.nan_to_num(u_bl, nan=0.0), np.nan_to_num(v_bl, nan=0.0)
        u_rot, v_rot = PROJECTION.transform_vectors(ccrs.PlateCarree(), lons_c, lats_c, u_c, v_c)
        x_1d = np.linspace(x_c.min(), x_c.max(), 110)
        y_1d = np.linspace(y_c.min(), y_c.max(), 110)
        x_reg, y_reg = np.meshgrid(x_1d, y_1d)
        tree = cKDTree(np.column_stack([x_c.ravel(), y_c.ravel()]))
        _, idx = tree.query(np.column_stack([x_reg.ravel(), y_reg.ravel()]), k=1)
        ax.streamplot(x_1d, y_1d, u_rot.ravel()[idx].reshape(x_reg.shape),
                      v_rot.ravel()[idx].reshape(x_reg.shape),
                      density=1.6, color='black', linewidth=0.85, arrowsize=1.0, zorder=3)

    elif cfg['plot_type'] == 'dgz_composite':
        dgz_depth, dgz_rh = data
        sig = _sigma_pts(cfg, wfo) if 'smooth_sigma_km' in cfg else cfg.get('smoothing', 1.5)
        depth_s = _smooth(_crop(dgz_depth), sig)[::skip_fill, ::skip_fill]
        # NaN-safe: where there is no -12 to -17 C layer the mean RH stays blank (it used to count as 0%,
        # which drew 50/60% lines around the edge of every such area)
        rh_s = _smooth(_crop(dgz_rh), sig)[::skip_fill, ::skip_fill]
        if cfg.get('rh_fill_hatch'):
            _hatched_bands(ax, x_sub, y_sub, rh_s, [90, 105], [cfg.get('rh_fill_color', '#048a04')], zorder=1.5)
        else:
            ax.contourf(x_sub, y_sub, rh_s, levels=[90, 105], colors=['#00cc00'], alpha=0.35, zorder=1.5)
        cs_rh = ax.contour(x_sub, y_sub, rh_s, levels=cfg['rh_levels'],
                           colors=cfg['rh_colors'], linewidths=cfg['rh_linewidths'], zorder=2)
        ax.clabel(cs_rh, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE)
        cs_depth = ax.contour(x_sub, y_sub, depth_s, levels=cfg['depth_levels'],
                              colors=cfg['depth_colors'], linewidths=cfg['depth_linewidths'], zorder=2.3)
        ax.clabel(cs_depth, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE)

    elif cfg['plot_type'] == 'epvg':
        epv, fgen, rh = data
        sig = _sigma_pts(cfg, wfo)
        e_s = _smooth(_crop(epv), sig)[::skip_fill, ::skip_fill]
        f_s = _smooth(_crop(fgen), sig)[::skip_fill, ::skip_fill]
        r_s = _smooth(_crop(rh), sig)[::skip_fill, ::skip_fill]
        # each run of colored bands in its own contourf: a 'none' band inside one call turns black with alpha
        run_lv, run_c = [EPVG_LEVELS[0]], []
        for hi, col in zip(EPVG_LEVELS[1:], EPVG_COLORS):
            if col == 'none':
                if run_c:
                    ax.contourf(x_sub, y_sub, e_s, levels=run_lv, colors=run_c, alpha=0.8, zorder=1.5)
                run_lv, run_c = [hi], []
            else:
                run_c.append(col); run_lv.append(hi)
        if run_c:
            ax.contourf(x_sub, y_sub, e_s, levels=run_lv, colors=run_c, alpha=0.8, zorder=1.5)
        # no data where the layer's base is below the ground: light gray, so it isn't read as 0 to 1 (white)
        ax.contourf(x_sub, y_sub, np.isnan(e_s).astype(np.float32), levels=[0.5, 1.5], colors=['#d4d4d4'],
                    alpha=0.7, zorder=1.45)
        with matplotlib.rc_context({'hatch.color': '#6b6b6b', 'hatch.linewidth': 0.6}):
            cs_h = ax.contourf(x_sub, y_sub, r_s, levels=[80, 101], colors='none', hatches=['////'], zorder=1.6)
        if hasattr(cs_h, 'set_hatchcolor'):
            cs_h.set_hatchcolor('#6b6b6b')
        cs_f = ax.contour(x_sub, y_sub, f_s, levels=EPVG_FGEN_LINES, colors='#e00000', linewidths=1.3, zorder=2.4)
        ax.clabel(cs_f, inline=True, fmt='%g', fontsize=CONTOUR_LABEL_SIZE, colors='#e00000')
        inner = EPVG_LEVELS[1:-1]                                   # -3 -2 -1 0 1: labels between the boxes, like SPC's
        edges = [inner[0] - 1] + inner + [inner[-1] + 1]
        leg_c = [c if c != 'none' else 'white' for c in EPVG_COLORS]
        cb = _band_legend(fig, ax, edges, leg_c, f"EPVg (PVU)   ·   gray: no data ({cfg['layer'][0]}mb below ground)")
        cb.set_ticks(inner)
        cb.ax.set_xticklabels([f'{v:g}' for v in inner])

    elif cfg['plot_type'] == 'contour':
        start, stop, step = cfg['contour_range']
        clevs = np.arange(start, stop, step)
        cs = ax.contour(x_sub, y_sub, _crop(data)[::skip_fill, ::skip_fill], levels=clevs,
                        colors=cfg['color'], linewidths=cfg.get('linewidth', 1.5), zorder=ISOBAR_ZORDER)
        ax.clabel(cs, inline=True, fmt='%d', fontsize=ISOBAR_LABEL_SIZE)
        _draw_sfc_barbs(ax, cfg, ds_active, _crop, lons_c, lats_c, skip_barb, barb_len)

    elif cfg['plot_type'] == 'filled':
        start, stop, step = cfg['contour_range']
        clevs = np.arange(start, stop, step)
        data_sub = _crop(data)[::skip_fill, ::skip_fill]
        cf = ax.contourf(x_sub, y_sub, data_sub, levels=clevs, cmap=cfg['cmap'], alpha=0.7, zorder=2)
        _colorbar(fig, cf, label=cfg['title'])
        cs = ax.contour(x_sub, y_sub, data_sub, levels=clevs, colors='black', linewidths=0.3, alpha=0.5, zorder=2)
        ax.clabel(cs, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE, colors='black')
        if wind_data:
            u_c, v_c = _barb_uv(_crop(wind_data[0]), _crop(wind_data[1]), skip_barb)
            sb = 15 if wfo == 'Full CONUS' else max(4, skip_barb // 2)
            ax.barbs(lons_c[::sb, ::sb], lats_c[::sb, ::sb], u_c[::sb, ::sb], v_c[::sb, ::sb],
                     length=barb_len, color='black', linewidth=0.6, transform=ccrs.PlateCarree(), zorder=3)

    elif cfg['plot_type'] == 'upper_air':
        sig_w = _sigma_pts(cfg, wfo, 'wind_smooth_km')
        u_c, v_c = _smooth(_crop(wind_data[0]), sig_w), _smooth(_crop(wind_data[1]), sig_w)
        if sig_w > 0:
            data = np.asarray(data, dtype=np.float64).copy()
            data[r0:r1, c0:c1] = _smooth(_crop(data), sig_w)   # isotachs from the same smoothed winds' speed
        if cfg.get('plot_rh') and 'mean_rh' in extra_fields:
            rh_sub = _crop(extra_fields['mean_rh'])[::skip_fill, ::skip_fill]
            if cfg.get('rh_hatch'):
                _hatched_bands(ax, x_sub, y_sub, rh_sub, [70, 101], ['#048a04'], zorder=1.5)
                _band_legend(fig, ax, [70, 101], ['#048a04'], '700-500mb Mean RH (%)')
                cs_rh = ax.contour(x_sub, y_sub, rh_sub, levels=[70, 80, 90], colors='#04ce04', linewidths=1.2, zorder=2.2)
                ax.clabel(cs_rh, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE, colors='#04ce04')
            else:
                ax.contourf(x_sub, y_sub, rh_sub, levels=[70, 100], colors=['#a1d99b'], alpha=0.5, zorder=2)
                cs_rh = ax.contour(x_sub, y_sub, rh_sub, levels=[70], colors='darkgreen', linewidths=1.2, zorder=2.2)
                ax.clabel(cs_rh, inline=True, fmt='70%% RH', fontsize=CONTOUR_LABEL_SIZE, colors='darkgreen')
        elif cfg.get('isotach_levels'):
            # SPC style: hatched isotach bands + legend, thin navy outlines
            speed_sub = _crop(data)[::skip_fill, ::skip_fill]
            _hatched_bands(ax, x_sub, y_sub, speed_sub, cfg['isotach_levels'], cfg['isotach_colors'], zorder=1.5,
                           tint_alpha=cfg.get('isotach_tint', 0.0))
            _band_legend(fig, ax, cfg['isotach_levels'], cfg['isotach_colors'], 'Isotachs (kt)')
            if cfg.get('isotach_outline', '#144e8c'):
                ax.contour(x_sub, y_sub, speed_sub, levels=cfg['isotach_levels'][:-1],
                           colors=cfg.get('isotach_outline', '#144e8c'), linewidths=0.6, zorder=1.6)
        elif cfg.get('speed_fill', True):
            speed_sub = _crop(data)[::skip_fill, ::skip_fill]
            start, stop, step = cfg['contour_range']
            clevs = np.arange(start, stop, step)
            cf = ax.contourf(x_sub, y_sub, speed_sub, levels=clevs, cmap=cfg['cmap'], alpha=0.7, zorder=2)
            _colorbar(fig, cf, label=cfg['title'])
            cs = ax.contour(x_sub, y_sub, speed_sub, levels=clevs, colors='black', linewidths=0.3, alpha=0.5, zorder=2)
            ax.clabel(cs, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE, colors='black')

        if 'height_levels' in cfg and 'heights_dam' in extra_fields:
            hght_sub = ndimage.gaussian_filter(_crop(extra_fields['heights_dam']), sigma=3)[::skip_fill, ::skip_fill]
            cs_h = ax.contour(x_sub, y_sub, hght_sub, levels=cfg['height_levels'], colors='black', linewidths=HEIGHT_LINE_WIDTH, zorder=ISOBAR_ZORDER)
            ax.clabel(cs_h, inline=True, fmt='%d', fontsize=ISOBAR_LABEL_SIZE, colors='black')

        if 'temp_levels' in cfg and 'temp_c' in extra_fields:
            temp_sub = ndimage.gaussian_filter(_crop(extra_fields['temp_c']), sigma=3)[::skip_fill, ::skip_fill]
            t_levels = cfg['temp_levels']
            cold_c, warm_c = cfg.get('temp_cold_color', 'blue'), cfg.get('temp_warm_color', 'red')
            t_colors = [cold_c if t <= 0 else warm_c for t in t_levels] if cfg.get('temp_dynamic_color') else warm_c
            cs_t = ax.contour(x_sub, y_sub, temp_sub, levels=t_levels, colors=t_colors, linestyles='dashed', linewidths=1.0, zorder=2.5)
            ax.clabel(cs_t, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE)

        if cfg.get('dwpt_levels') is not None and 'dwpt_c' in extra_fields:
            td_sub = ndimage.gaussian_filter(_crop(extra_fields['dwpt_c']), sigma=3)[::skip_fill, ::skip_fill]
            cs_td = ax.contour(x_sub, y_sub, td_sub, levels=cfg['dwpt_levels'], colors=cfg.get('dwpt_color', '#048a04'),
                               linewidths=1.0, zorder=2.5)
            ax.clabel(cs_td, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE)

        if 'plot_divergence' in cfg and 'divergence' in extra_fields:
            div_sub = _crop(extra_fields['divergence'])[::skip_fill, ::skip_fill]
            div_c = cfg.get('div_color', 'magenta')
            cs_d = ax.contour(x_sub, y_sub, div_sub, levels=cfg['div_levels'], colors=div_c,
                              linewidths=cfg.get('div_linewidth', 1.5), zorder=2.5)
            ax.clabel(cs_d, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE, colors=div_c)

        ax.barbs(lons_c[::skip_barb, ::skip_barb], lats_c[::skip_barb, ::skip_barb],
                 u_c[::skip_barb, ::skip_barb], v_c[::skip_barb, ::skip_barb],
                 length=barb_len, color=cfg.get('barb_color', 'black'), linewidth=0.6, transform=ccrs.PlateCarree(), zorder=3)

    elif cfg['plot_type'] == 'level_diag':
        sig = _sigma_pts(cfg, wfo)
        f_sub = _smooth(_crop(data), sig)[::skip_fill, ::skip_fill]
        if cfg['diag'] == 'fgen':
            f_levels, f_colors, f_label = FGEN_LEVELS, FGEN_COLORS, 'Frontogenesis (K/100km/3hr)'
        else:
            f_levels, f_colors, f_label = TADV_LEVELS, TADV_COLORS, 'Temperature Advection (10⁻⁵ °C/s)'
        # Fill each run of colored bands separately and skip the 'none' (neutral) band: a 'none' color inside
        # one contourf call turns black once alpha is applied.
        run_lv, run_c = [f_levels[0]], []
        for lo, hi, col in zip(f_levels[:-1], f_levels[1:], f_colors):
            if col == 'none':
                if run_c:
                    ax.contourf(x_sub, y_sub, f_sub, levels=run_lv, colors=run_c, alpha=0.85, zorder=1.5)
                run_lv, run_c = [hi], []
            else:
                run_c.append(col); run_lv.append(hi)
        if run_c:
            ax.contourf(x_sub, y_sub, f_sub, levels=run_lv, colors=run_c, alpha=0.85, zorder=1.5)
        line_lv = [lv for lv in f_levels if abs(lv) < 1000]
        cs_f = ax.contour(x_sub, y_sub, f_sub, levels=line_lv, colors='#fc8204', linewidths=0.5, zorder=1.6)
        if cfg['diag'] == 'tadv':
            ax.clabel(cs_f, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE, colors='#fc8204')
        # Legend: every color box, labeled at the box edges (open-ended boxes at the ends)
        leg_c = [c if c != 'none' else 'white' for c in f_colors]
        inner = [lv for lv in f_levels if abs(lv) < 1000]
        edges = ([inner[0] - 1] if f_levels[0] <= -1000 else []) + inner + [inner[-1] + 1]
        cb = _band_legend(fig, ax, edges, leg_c, f_label)
        cb.set_ticks(inner)
        cb.ax.set_xticklabels([str(v) for v in inner])

        if extra_fields.get('heights_m') is not None:
            h_sub = _smooth(_crop(extra_fields['heights_m']), 3)[::skip_fill, ::skip_fill]
            cs_h = ax.contour(x_sub, y_sub, h_sub, levels=np.arange(0, 6000, 30), colors='black',
                              linewidths=HEIGHT_LINE_WIDTH, zorder=ISOBAR_ZORDER)
            ax.clabel(cs_h, inline=True, fmt='%d', fontsize=ISOBAR_LABEL_SIZE, colors='black')
        if extra_fields.get('temp_c') is not None:
            t_sub = _smooth(_crop(extra_fields['temp_c']), 3)[::skip_fill, ::skip_fill]
            t_levels = np.arange(-50, 40, 2)
            cs_t = ax.contour(x_sub, y_sub, t_sub, levels=t_levels,
                              colors=['#0402fc' if t <= 0 else '#fc0204' for t in t_levels],
                              linestyles='dashed', linewidths=0.7, zorder=2.5)
            ax.clabel(cs_t, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE)
        if extra_fields.get('theta_k') is not None:
            th_sub = _smooth(_crop(extra_fields['theta_k']), max(sig, 3))[::skip_fill, ::skip_fill]
            th_c = cfg.get('theta_color', '#b40404')
            cs_th = ax.contour(x_sub, y_sub, th_sub, levels=np.arange(240, 360, 2), colors=th_c,
                               linewidths=0.7, zorder=2.5)
            ax.clabel(cs_th, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE, colors=th_c)
        title_note = extra_fields.get('level_note', '')
        u_c, v_c = _barb_uv(_crop(wind_data[0]), _crop(wind_data[1]), skip_barb)
        ax.barbs(lons_c[::skip_barb, ::skip_barb], lats_c[::skip_barb, ::skip_barb],
                 u_c[::skip_barb, ::skip_barb], v_c[::skip_barb, ::skip_barb],
                 length=barb_len, color=cfg.get('barb_color', 'black'), linewidth=0.6,
                 transform=ccrs.PlateCarree(), zorder=3)

    elif cfg['plot_type'] == 'pres_change':
        mslp, psfc_now = data
        sig = _sigma_pts(cfg, wfo)
        p_s = _smooth(_crop(mslp), sig * 1.5)[::skip_fill, ::skip_fill]
        if 'pres_sfc_2h_ago' in ds_active.data_vars:      # HRRR forecast file: same run, 2 h earlier
            prev_p = ds_active['pres_sfc_2h_ago'].values * 0.01
        else:
            prev_path = file_hours_before(file_path, cfg.get('hours_back', 2))
            prev_p = (get_domain_dataset_and_grid(prev_path, wfo)[0]['pres_sfc'].values * 0.01
                      if prev_path is not None else None)
        if prev_p is not None:
            dp = psfc_now - prev_p
            dp_sub = _smooth(_crop(dp), sig)[::skip_fill, ::skip_fill]
            pos = np.arange(0, 21, 1); neg = np.arange(-20, 0, 1)
            cs_pos = ax.contour(x_sub, y_sub, dp_sub, levels=pos, colors='#fc0204', linewidths=0.8, zorder=2.5)
            cs_neg = ax.contour(x_sub, y_sub, dp_sub, levels=neg, colors='#0402fc', linestyles='dashed',
                                linewidths=1.0, zorder=2.5)
            ax.clabel(cs_pos, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE, colors='#fc0204')
            ax.clabel(cs_neg, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE, colors='#0402fc')
        else:
            title_note = ' (2-hr change unavailable: earlier analysis not on NOMADS)'
        cs_p = ax.contour(x_sub, y_sub, p_s, levels=cfg['mslp_levels'], colors='black',
                          linewidths=ISOBAR_WIDTH, zorder=ISOBAR_ZORDER)
        ax.clabel(cs_p, inline=True, fmt='%d', fontsize=ISOBAR_LABEL_SIZE, colors='black')
        u_c, v_c = _barb_uv(_crop(wind_data[0]), _crop(wind_data[1]), skip_barb)
        ax.barbs(lons_c[::skip_barb, ::skip_barb], lats_c[::skip_barb, ::skip_barb],
                 u_c[::skip_barb, ::skip_barb], v_c[::skip_barb, ::skip_barb],
                 length=barb_len, color=cfg.get('barb_color', SPC_BARB), linewidth=0.6,
                 transform=ccrs.PlateCarree(), zorder=3)

    elif cfg['plot_type'] == 'hodograph':
        if wfo == 'Full CONUS':
            ax.text(0.5, 0.5, "Hodographs are only available in Regional and CWA views",
                    transform=ax.transAxes, ha='center', va='center', fontsize=15, fontweight='bold', color='#333',
                    bbox=dict(facecolor='white', alpha=0.9, edgecolor='#888', boxstyle='round,pad=0.7'), zorder=10)
        else:
            _draw_hodographs(ax, ds_active, wfo, cfg, lons, lats, x_proj, y_proj)

    elif cfg['plot_type'] == 'cape_cin':
        cape, cin = data
        # Smoothed at full resolution, then thinned (Dec 19: thinned first, so the CONUS view sampled every 4th point
        # of the raw 3-km field and small CAPE maxima came and went between hours). Same widths as before: 1.5 thinned
        # points = 4.5 / 9 / 18 km (office / region / CONUS).
        sigma_val = cfg.get('smoothing', 0) * skip_fill
        cape_clean = np.nan_to_num(np.asarray(_crop(cape), dtype=np.float64), nan=0.0)
        # No CAPE is a true 0, but CIN is missing there, not 0: averaging in zeros pulled the cap down along CAPE edges
        cin_full = np.asarray(_crop(cin), dtype=np.float64)
        cin_full = np.where((cin_full > 0) | (cape_clean > 0), cin_full, np.nan)
        cape_plot = (ndimage.gaussian_filter(cape_clean, sigma=sigma_val) if sigma_val > 0 else cape_clean)[::skip_fill, ::skip_fill]
        cin_plot = _smooth_patches(cin_full, sigma_val)[::skip_fill, ::skip_fill]
        if not np.isfinite(cin_plot).any():            # no CAPE anywhere in this view: nothing to hatch
            cin_plot = np.zeros_like(cape_plot)

        if cfg.get('cin_hatch'):
            _hatched_bands(ax, x_sub, y_sub, cin_plot, cfg['cin_levels'], cfg['cin_colors'], zorder=1.5)
            _band_legend(fig, ax, cfg['cin_levels'], cfg['cin_colors'], 'CIN (J/kg)')
        else:
            cf_cin = ax.contourf(x_sub, y_sub, cin_plot, levels=cfg['cin_levels'],
                                 colors=cfg['cin_colors'], alpha=0.5, zorder=1.5)
            cbar = _colorbar(fig, cf_cin, ticks=[25, 100], label='CIN (J/kg)')
            cbar.ax.set_xticklabels(['25', '100'])
        c_levels = cfg['cape_levels']
        c_colors = ['saddlebrown' if val < 800 else 'red' for val in c_levels] if cfg.get('cape_dynamic_colors') else cfg['cape_colors']
        cs_cape = ax.contour(x_sub, y_sub, cape_plot, levels=c_levels, colors=c_colors,
                             linewidths=cfg.get('cape_linewidths', 1.2), zorder=2)
        ax.clabel(cs_cape, inline=True, fmt='%d', fontsize=CONTOUR_LABEL_SIZE)

    when = 'time N/A'
    for _tc in ('time', 'valid_time'):
        if _tc in ds_active.coords:
            _t = pd.to_datetime(ds_active.coords[_tc].values)
            when = f"{_t:%H}Z {_t:%a %b} {_t.day} {_t:%Y}"         # 20Z Mon Dec 14 2026
            break

    fc_label = ds_active.attrs.get('hrrr_label') if hasattr(ds_active, 'attrs') else None
    if fc_label:
        title_note += FORECAST_NOTES.get(parameter, '')
    renderer = FigureCanvasAgg(fig).get_renderer()
    _title_and_key(fig, renderer, parameter, wfo, when, note=title_note.strip().strip('()[]').strip(),
                   fc_label=fc_label)
    _place_legends(fig, renderer)

    t_plot = time.perf_counter()
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=RENDER_DPI)          # whole figure: same size for every map of the area
    box = None
    if return_box:                                          # map frame [left, top, width, height], image fractions
        p = ax.get_position()                               # after the draw, so the equal-aspect fit is applied
        box = [round(p.x0, 5), round(1 - p.y1, 5), round(p.width, 5), round(p.height, 5)]
    lines_png = None
    if lines_layer:
        try:
            lines_png = _lines_layer_png(fig, ax)
        except Exception as e:
            print(f"[lines layer] {parameter} | {wfo}: {type(e).__name__}: {e}", flush=True)
    fig.clear()
    t_end = time.perf_counter()
    if LOG_TIMINGS:
        who = 'background' if threading.current_thread().name.startswith('prefetch') else 'user'
        src_kind = 'hrrr-fcst' if os.path.basename(str(file_path)).startswith('hrrrfc') else 'sfcoa'
        print(f"[timing] {parameter} | {wfo} | {src_kind} | data {t_data - t_start:.1f}s | base map {t_base - t_data:.1f}s"
              f" | fields {t_plot - t_base:.1f}s | save {t_end - t_plot:.1f}s | total {t_end - t_start:.1f}s | {who}",
              flush=True)
    if return_box and lines_layer:
        return buf.getvalue(), box, lines_png
    return (buf.getvalue(), box) if return_box else buf.getvalue()


# MEMORY: only MAX_CONCURRENT_RENDERS new maps are drawn at once; other requests wait their turn
# instead of piling up in memory. Maps already drawn come straight from the cache and never wait.
MAX_CONCURRENT_RENDERS = 1   # [STREAMLIT-LIMIT] memory: 3-4 on a host with 16 GB


def _release_freed_memory():   # [STREAMLIT-LIMIT] memory (harmless to keep anywhere)
    """Return freed memory to the operating system. Python and NumPy keep freed blocks by default,
    so memory use only ratchets upward after each big map, and the host counts that against the limit."""
    try:
        import ctypes
        gc.collect()
        ctypes.CDLL('libc.so.6').malloc_trim(0)
    except Exception:
        pass


@st.cache_data(max_entries=64, show_spinner=False)   # [STREAMLIT-LIMIT] memory: 64 maps; raise on a big host
def render_map_png(file_path, parameter, wfo='Full CONUS', show_cwa=True):
    state = _shared_state()
    user = not _is_background_thread()
    if user:                       # tells background work to pause until this map is done
        with state['lock']:
            state['user_renders'] += 1
    try:
        with state['render_slots']:
            try:
                return _draw_map_png(file_path, parameter, wfo, show_cwa)
            finally:
                _release_freed_memory()
    finally:
        if user:
            with state['lock']:
                state['user_renders'] -= 1



for _n in SPC_CATEGORIES.get('Composite Indices', []):   # Nov 29: ~9 km WFO, ~24 km CONUS
    _spc_set(_n, smooth_sigma_km=9.0, smooth_sigma_km_conus=24.0)
# Other maps drawn the same way keep their old fixed smoothing (grid points x 3 km)
for _n, _c in PARAMETERS.items():
    if _c.get('plot_type') == 'composite_index' and 'smooth_sigma_km' not in _c:
        _c['smooth_sigma_km'] = float(_c.get('smoothing', 0)) * 3.0

MENU_TREE = {
    cat: [p for p in items if p in PARAMETERS]
    for cat, items in SPC_CATEGORIES.items()
}
MENU_TREE = {cat: items for cat, items in MENU_TREE.items() if items}
