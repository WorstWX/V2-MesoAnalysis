# Hosting notes: Streamlit Community Cloud workarounds

The MesoViewer runs on Streamlit Community Cloud, which limits every app to roughly **2 CPU cores (shared, throttled under sustained load), 2.7 GB of memory, and 50 GB of disk**, and puts the app to sleep after 12 hours without visitors. Several settings exist only to live within those limits. On a dedicated host they can be relaxed or removed.

Every one of these is marked in `app.py` with the tag **`[STREAMLIT-LIMIT]`**. Search for that tag to find them all.

## Settings to change on a real host

| Setting / code | Current value | Why it's there | On a real host (e.g. 4+ cores, 16 GB) |
|---|---|---|---|
| `MAX_CONCURRENT_RENDERS` | 1 | Memory: two CONUS maps drawing at once could exceed 2.7 GB | 3–4, so users stop queuing behind each other |
| `@st.cache_data(max_entries=64)` on `render_map_png` | 64 maps | Memory | 300+, enough for every map of the current hours |
| `get_cached_dataset_and_grid` `max_entries` | 4 open files | Memory | 8–10 |
| `STRIP_MAX_POINTS` | 60,000 | Memory: 3D calcs (DCAPE, 0–3 km MLCAPE, p-type, effective layer...) run in strips of rows | 300,000+, or the whole grid |
| `MAX_PAST_HOURS` | 3 | Disk and memory (was 6) | 6–12 |
| SFCOA files kept on disk (`cached[7:]` in `fetch_run_file`) | 7 | Disk | As many as the slider needs + 2 |
| `_cleanup_forecast_files(keep=4)` | 4 forecast files | Disk (~300–400 MB each) | 6–8 |
| `FC_PREBUILD_EFF_CONUS` | False | CPU: CONUS effective-layer parcel lifting got the app **throttled** (Nov 29) | True: compute it in the background for every new run |
| `FC_DECODE_THREADS` | 3 | CPU throttling | 6–8 |
| `FC_PREBUILD_PAUSE_S` | 45 s | CPU throttling: spreads background builds out | 0 |
| `BACKGROUND_NICE` / `_lower_thread_priority()` | 19 (lowest priority) | Keeps user maps responsive while background work runs | Harmless to keep |
| Background prefetch skips Full CONUS (`start_background_prefetch`) | sector views only | Memory | Pre-draw CONUS too |
| `_release_freed_memory()` (malloc_trim after each render) | on | Memory stops ratcheting upward | Harmless to keep |

## Platform behaviors (not settings)

- **After uploading a new `app.py`, reboot the app** (Manage app → ⋮ → Reboot app). Streamlit applies code changes by hot-reloading inside the running app, so background threads from the old version keep running next to the new one. On Nov 30 that ran two forecast builders at once, which got the app throttled and then crashed it. Builds are now guarded by a lock file on disk (`_DiskLock`) that every code version shares, but a reboot is still the clean way to deploy. *On a real host:* restart the service on deploy, as usual.
- **Fast reruns:** moving a widget starts a new script run while the old one keeps going until its next Streamlit call. Long work therefore never runs inside the page script; it's handed to background threads, and the page waits in a loop that checks every second.

- **Background work only runs while someone has the page open.** Streamlit has no scheduler: forecast pre-builds and the 5-minute NOMADS check are triggered by page refreshes. After 12 idle hours the app sleeps, and the first visitor waits for it to wake up and build. *On a real host:* run a separate worker (cron or systemd timer) that downloads each new SFCOA hour and HRRR run and pre-draws every CONUS/region map and the most-used WFO views. Users then only load finished images (under 1 s).
- **The app must stay public** to be embedded in a Google Site (Community Cloud does not support embedding private apps). *On a real host:* it can sit behind NOAA sign-in.
- **`eccodes`** (GRIB reader for the HRRR forecast hours) is installed from `requirements.txt`. If a host's pip wheel doesn't include the library, install the system package (`libeccodes-dev` on Debian/Ubuntu).
- **Storage format of forecast files** (3D fields as 16-bit integers with gzip): keeps each file ~300–400 MB. Fine to keep anywhere.

## Ideas that were held back by the limits

- **Pre-drawing all maps every hour** (Full CONUS first, then regions and popular WFOs): tried on Nov 24, with view counts to decide what's popular. Removed with the base-map change (below). Worth redoing on a real host. The `[timing]` and view-count logs show what to pre-draw.
- **Cached base-map image** (counties/states/CWAs drawn once per area): the first attempt (Nov 24) misplaced the map layers in Lambert projection and was reverted. Worth a careful second try, since the base map is redrawn for every map.
- **Raising `RENDER_DPI` or using sharper GIFs/MP4 loops**: possible with more CPU.

## Useful log lines (Manage app → logs)

- `[timing] <map> | <area> | sfcoa/hrrr-fcst | data | base map | fields | save | total | user/background`: one per map drawn
- `[hrrr] downloaded N fields in M requests ... in Ns`, `[hrrr] derived fields ... in Ns`, `[hrrr] effective-layer fields ... in Ns`: forecast build steps

## Static version (GitHub Pages + S3), added Nov 30

`render_hourly.py` draws every map with `meso_core.py` on GitHub Actions and uploads them to S3; `docs/index.html`
shows them. None of the `[STREAMLIT-LIMIT]` settings above affect it: it calls the drawing code directly in
4 processes per machine, so the background-build throttling, render slots and yield-to-user logic are not used.

- **Split across machines.** All ~116 CONUS offices + CONUS + 7 regions is ~8,700 maps an hour, too many for one
  GitHub machine (~2 h). The workflow plans, draws on `SHARDS` (12) machines at once, then merges (`render_hourly.py`).
- **CloudFront in front of S3** (SETUP.md step 10): 1 TB/month of downloads free instead of S3's 100 GB. The page only
  preloads the hour on each side of the current map and stops checking for new hours while its tab is hidden.
- **Bundles, not single files.** Each area's maps for one hour are one S3 file; the viewer reads one map out of
  it with an HTTP range request. ~20 uploads per hour instead of ~1,200, so S3 stays well under $1/month.
- **CWA toggle = overlay.** Maps are drawn without CWA outlines; one transparent outline image per area is
  laid over the map frame (its position is recorded per map). Outlines therefore sit on top of the colors,
  where the Streamlit app draws them underneath.
- **HRRR forecast hours** (+1 to +3 h): `render_hourly.py --forecast`, in its own workflow (`render-forecast.yml`) on
  8 machines beside the analysis maps' 12 (20 jobs at once is the free limit), so analyses never wait. Each machine
  builds the forecast files with `meso_core.hrrr_forecast_file(run, fhr)`. Published in `forecasts.json`, which only
  the forecast steps write, so the two workflows never overwrite each other's lists.
- **Not in the static version yet:** value sampling.
- **GIFs** are built in the browser from the maps already downloaded (one shared palette, no dithering, same
  settings as the Streamlit dialog).

