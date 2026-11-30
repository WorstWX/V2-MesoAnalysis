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
import matplotlib.colors as mcolors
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


from meso_core import *  # noqa: F401,F403  (all map code lives in meso_core.py)
from meso_core import _shared_state  # noqa: F401

# --- PAGE CONFIG ---
st.set_page_config(page_title="SPC Mesoanalysis", page_icon="🌪️", layout="wide")
st.markdown(
    """
    <style>
        .block-container { padding-top: 1.2rem; padding-bottom: 1rem; }
    </style>
    """,
    unsafe_allow_html=True,
)
st.title("🌪️ SPC Mesoanalysis Dashboard")

# --- LIVE GREEN STATUS BANNER ---
def render_green_status_banner(file_basename, hour_offset, checked_epoch_ms, checked_utc_str):
    (st.iframe if hasattr(st, 'iframe') else components.html)(
        f"""
        <div style="
            background: linear-gradient(90deg, #14532d 0%, #166534 100%);
            border: 1px solid #22c55e;
            border-radius: 8px;
            padding: 10px 16px;
            color: #f0fdf4;
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, monospace;
            font-size: 13.5px;
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            box-shadow: 0 2px 6px rgba(0,0,0,0.25);
        ">
            <div>
                <span style="display:inline-block; width:10px; height:10px; background:#4ade80; border-radius:50%; margin-right:8px; box-shadow:0 0 6px #4ade80;"></span>
                <strong>AUTO-POLL ACTIVE</strong>  |
                Active File: <code style="background:rgba(0,0,0,0.3); padding:2px 6px; border-radius:4px; color:#bbf7d0;">{file_basename}</code>
                 (Offset: <strong>{hour_offset:+d}h</strong>)
            </div>
            <div style="margin-top: 2px;">
                Last Check: <strong>{checked_utc_str}</strong>
                (<span id="elapsed-txt">0m 00s ago</span>)  |
                Next Check in: <strong id="countdown-txt" style="color:#86efac;">05:00</strong>
            </div>
        </div>
        <script>
            const checkedMs = {checked_epoch_ms};
            function updateTimers() {{
                const nowMs = Date.now();
                const elapsedSec = Math.max(0, Math.floor((nowMs - checkedMs) / 1000));
                const elM = Math.floor(elapsedSec / 60);
                const elS = elapsedSec % 60;
                const elSpan = document.getElementById('elapsed-txt');
                if (elSpan) elSpan.textContent = elM + 'm ' + String(elS).padStart(2, '0') + 's ago';

                const remSec = Math.max(0, 300 - (elapsedSec % 300));
                const rM = Math.floor(remSec / 60);
                const rS = remSec % 60;
                const cdSpan = document.getElementById('countdown-txt');
                if (cdSpan) cdSpan.textContent = String(rM).padStart(2, '0') + ':' + String(rS).padStart(2, '0');
            }}
            updateTimers();
            setInterval(updateTimers, 1000);
        </script>
        """,
        height=56,
    )



# --- TOP CONTROL BAR & TIMELINE SLIDER ---

col1, col2, col3 = st.columns([1.1, 1.5, 1.4])
with col1:
    menu_sel = st.selectbox("SPC Menu", list(MENU_TREE.keys()), key="spc_menu_sel")
with col2:
    param_sel = st.selectbox("Parameter", MENU_TREE[menu_sel], key="spc_param_sel")
with col3:
    wfo_sel = st.selectbox("Sector / WFO", list(WFO_DOMAINS.keys()), key="spc_wfo_sel")
    _zoom_target = None if (wfo_sel == 'Full CONUS' or is_region(wfo_sel)) else region_for_wfo(wfo_sel)

    def _zoom_out(target):
        st.session_state['spc_wfo_sel'] = target

    if _zoom_target:
        st.button("Zoom out to region", on_click=_zoom_out, args=(_zoom_target,),
                  help=_zoom_target.replace('Region: ', ''), width='stretch')


def _offset_label(off):
    """Slider labels show the real cycle time, e.g. '-3h · 16Z' or 'Latest · 19Z'."""
    try:
        runs, _, _ = list_available_runs()
        if off > 0:
            return f"+{off}h · {(int(runs[0][2]) + off) % 24:02d}Z (HRRR fcst)"
        cyc = runs[min(-off, len(runs) - 1)][2]
        return f"Latest · {cyc}Z" if off == 0 else f"{off:+d}h · {cyc}Z"
    except Exception:
        return "Latest" if off == 0 else f"{off:+d}h"


s_col1, s_col2, s_col3, s_col4 = st.columns([2.5, 0.65, 0.8, 0.8], vertical_alignment="bottom")
with s_col1:
    # Past hours: SFCOA analyses. +1..+3h: raw HRRR forecast.
    hour_offset = st.select_slider(
        "Analysis time",
        options=list(range(-MAX_PAST_HOURS, MAX_FWD_HOURS + 1)),
        value=0,
        format_func=_offset_label,
        key="spc_hour_slider",
        help="Past hours: SFCOA-HRRR analyses. +1 to +3h: raw HRRR forecast (built in the background)."
    )
with s_col2:
    open_gif = st.button("🎞️ Create GIF", type="primary", width='stretch')
with s_col3:
    if st.button("🔄 Check NOMADS Now", width='stretch'):
        list_available_runs.clear()
        st.rerun()
with s_col4:
    show_cwa = st.toggle("Show CWA boundaries", value=False, key="spc_show_cwa")


# --- GIF MAKER ---
GIF_SIZES = {'Full size': 1.0, '75%': 0.75, '50% (small, for chat)': 0.5}


def build_gif(png_list, frame_ms, last_pause_ms, scale=1.0):
    """Stitch map PNGs into a looping GIF. One shared 256-color palette for all frames (no flicker),
    no dithering (keeps hatching and contours clean), every frame the same size (no jitter)."""
    from PIL import Image
    frames = [Image.open(io.BytesIO(b)).convert('RGB') for b in png_list]
    W, H = frames[0].size
    same = []
    for im in frames:
        if im.size != (W, H):   # pad or trim to the first frame's size, centered
            canvas = Image.new('RGB', (W, H), 'white')
            canvas.paste(im, ((W - im.width) // 2, (H - im.height) // 2))
            im = canvas
        if scale != 1.0:
            im = im.resize((max(1, int(W * scale)), max(1, int(H * scale))), Image.LANCZOS)
        same.append(im)
    w, h = same[0].size
    # palette from a strip of every frame, so colors that only show up in later hours are included
    strip = Image.new('RGB', (w // 2, (h // 2) * len(same)))
    for i, im in enumerate(same):
        strip.paste(im.resize((w // 2, h // 2)), (0, i * (h // 2)))
    pal = strip.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    q = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in same]
    durations = [int(frame_ms)] * (len(q) - 1) + [int(frame_ms + last_pause_ms)]
    buf = io.BytesIO()
    q[0].save(buf, format='GIF', save_all=True, append_images=q[1:], duration=durations, loop=0, disposal=1)
    return buf.getvalue()


_dialog = getattr(st, 'dialog', None) or getattr(st, 'experimental_dialog', None)


def _gif_dialog_body(param, wfo, cwa):
    st.markdown(f"**{param}**  \n{wfo}")
    opts = list(range(-MAX_PAST_HOURS, MAX_FWD_HOURS + 1))
    start, end = st.select_slider("Hours in the loop", options=opts, value=(-MAX_PAST_HOURS, 0),
                                  format_func=_offset_label, key="gif_range")
    c1, c2, c3 = st.columns(3)
    frame_ms = c1.number_input("Time per frame (ms)", 150, 3000, 700, 50, key="gif_frame_ms")
    pause_ms = c2.number_input("Extra pause on last frame (ms)", 0, 5000, 1300, 100, key="gif_pause_ms")
    size_lbl = c3.selectbox("Size", list(GIF_SIZES), index=1, key="gif_size")
    hours = list(range(start, end + 1))
    st.caption(f"{len(hours)} frames. Hours already viewed are instant; others take about as long as a normal map"
               + (" (forecast frames use the HRRR forecast files)." if end > 0 else "."))
    settings = (param, wfo, cwa, start, end, frame_ms, pause_ms, size_lbl)
    if st.button("Build GIF", type="primary", width='stretch', disabled=len(hours) < 2):
        prog = st.progress(0.0, text="Starting...")
        pngs = []
        try:
            for i, off in enumerate(hours):
                prog.progress(i / len(hours), text=f"Rendering {_offset_label(off)} ({i + 1} of {len(hours)})...")
                path = download_hrrr_forecast(off)[0] if off > 0 else download_sfcoa(off)[0]
                pngs.append(render_map_png(path, param, wfo, cwa))
            prog.progress(1.0, text="Putting the frames together...")
            st.session_state['gif_result'] = (settings, build_gif(pngs, frame_ms, pause_ms, GIF_SIZES[size_lbl]))
            prog.empty()
        except Exception as e:
            prog.empty()
            st.error(f"Could not build the GIF: {e}")
    res = st.session_state.get('gif_result')
    if res and res[0] == settings:
        gif = res[1]
        b64 = base64.b64encode(gif).decode()
        st.markdown(f'<img src="data:image/gif;base64,{b64}" style="width:100%;height:auto;" alt="Map loop">',
                    unsafe_allow_html=True)
        slug = re.sub(r'[^A-Za-z0-9]+', '_', f"{param}_{wfo}").strip('_')[:60]
        name = f"mesoviewer_{slug}_{_offset_label(start).split(' ')[0]}_to_{_offset_label(end).split(' ')[0]}.gif"
        name = name.replace('+', 'p').replace('-', 'm').replace('·', '')
        kw = dict(label=f"Download GIF ({len(gif) / 1e6:.1f} MB)", data=gif, file_name=name,
                  mime='image/gif', width='stretch')
        try:
            st.download_button(**kw, on_click='ignore')   # newer Streamlit: don't rerun on download
        except TypeError:
            st.download_button(**kw)


if _dialog is not None:
    gif_dialog = _dialog("Create GIF", width="large")(_gif_dialog_body)
else:
    def gif_dialog(param, wfo, cwa):
        with st.expander("Create GIF", expanded=True):
            _gif_dialog_body(param, wfo, cwa)

if open_gif:
    gif_dialog(param_sel, wfo_sel, show_cwa)


def memory_readout():
    """Server memory now and peak since start (Linux), to see how close the app runs to its limit."""
    try:
        import resource
        peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0  # KB on Linux
        now_mb = None
        with open('/proc/self/status') as f:
            for line in f:
                if line.startswith('VmRSS:'):
                    now_mb = int(line.split()[1]) / 1024.0
                    break
        disk_mb = sum(os.path.getsize(p) for p in glob.glob("*_spc_post.t*z.sfcoa_hrrr.*.nc")) / 1e6
        txt = f"Server memory: {now_mb:,.0f} MB now · {peak_mb:,.0f} MB peak · data files on disk: {disk_mb:,.0f} MB"
        st.caption(txt)
    except Exception:
        pass


def show_map_fit_to_screen(png_bytes):
    """Fit the map to the browser window: never wider than the page, never taller than the
    visible screen below the controls, so the whole map is visible without scrolling."""
    b64 = base64.b64encode(png_bytes).decode("ascii")
    st.markdown(
        f"""
        <div style="display:flex; justify-content:center;">
          <img src="data:image/png;base64,{b64}" alt="SPC mesoanalysis map"
               style="max-width:100%; max-height:max(420px, calc(100vh - 290px));
                      width:auto; height:auto; object-fit:contain;">
        </div>
        """,
        unsafe_allow_html=True,
    )


# --- AUTO-POLL FRAGMENT + MAP DISPLAY ---
def _render_dashboard():
    try:
        if hour_offset > 0:
            _, _, checked_epoch_ms, checked_utc_str = download_sfcoa(0)
            start_forecast_prebuild()
            nc_file, fc_label, fc_path = forecast_file_if_ready(hour_offset)
            if nc_file is None:
                if fc_path is None:
                    st.warning(f"No HRRR forecast found yet for {hour_offset:+d}h (checked the last 4 runs).")
                    return
                # The build runs in a background thread. This loop touches Streamlit every second, so moving
                # the slider ends it right away instead of piling up builds (that crashed the app).
                key = request_forecast_build(hour_offset)
                ph, t0 = st.empty(), time.time()
                while nc_file is None:
                    err = _shared_state().get('fc_errors', {}).get(key)
                    if err:
                        ph.error(f"Could not build the HRRR forecast for {hour_offset:+d}h: {err}")
                        return
                    if time.time() - t0 > 600:
                        ph.warning("The HRRR forecast is still building after 10 minutes. Try again shortly.")
                        return
                    ph.info(f"Building the HRRR forecast for {hour_offset:+d}h ({fc_label}): {int(time.time() - t0)} s. "
                            "Forecast hours build one at a time, so this can take a minute or two.")
                    time.sleep(1.0)
                    nc_file, fc_label, _ = forecast_file_if_ready(hour_offset)
                ph.empty()
            render_green_status_banner(os.path.basename(nc_file), hour_offset, checked_epoch_ms, checked_utc_str)
            st.caption(f"Raw HRRR forecast ({fc_label}), not an SFCOA analysis: no surface-observation "
                       "correction, so expect differences from the analysis hours.")
            with st.spinner(f"Rendering {param_sel} ({wfo_sel})..."):
                png_bytes = render_map_png(nc_file, param_sel, wfo_sel, show_cwa)
            show_map_fit_to_screen(png_bytes)
            memory_readout()
            return

        nc_file, offset_note, checked_epoch_ms, checked_utc_str = download_sfcoa(hour_offset)
        render_green_status_banner(os.path.basename(nc_file), hour_offset, checked_epoch_ms, checked_utc_str)
        if offset_note:
            st.info(offset_note)
        start_forecast_prebuild()   # builds +1..+3h in the background as soon as a new HRRR run is posted

        with st.spinner(f"Rendering {param_sel} ({wfo_sel})..."):
            png_bytes = render_map_png(nc_file, param_sel, wfo_sel, show_cwa)
        show_map_fit_to_screen(png_bytes)

        # Now that the user has a map, get the older hours ready in the background
        start_background_prefetch(param_sel, wfo_sel, show_cwa)
        memory_readout()

    except Exception as e:
        st.error(f"Error loading or rendering map: {e}")
        st.code(traceback.format_exc())


if hasattr(st, "fragment"):
    @st.fragment(run_every=300)
    def live_polling_section():
        _render_dashboard()
    live_polling_section()
else:
    _render_dashboard()
