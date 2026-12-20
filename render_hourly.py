"""Hourly static renderer for the CWA-Based MesoViewer.

Runs on GitHub Actions (see .github/workflows/render.yml). For every new SPC SFCOA-HRRR analysis hour it
draws every map for Full CONUS, the 7 regions and every CONUS forecast office with the same code as the
Streamlit app (meso_core.py), then uploads them to S3 for the static viewer in docs/.

The work is split across several GitHub machines running at once:
    plan    decide which hours need drawing (light: no map code)              -> 1 machine
    shard   draw every map for its share of the areas, upload them           -> SHARDS machines
    finish  merge the shards' pieces into each hour's index + manifest.json  -> 1 machine

HRRR forecast hours (--forecast) go through the same three steps in their own workflow (render-forecast.yml) on
FC_SHARDS machines, so they never hold up an analysis hour; the analysis plan starts that workflow when a new HRRR
run is posted. They are published in forecasts.json, which only the forecast steps write.

Storage layout (one bundle file per area per hour; the viewer reads single maps out of a bundle with HTTP
range requests, so uploads stay ~1,000x fewer than one file per map):

    manifest.json                               hours, menus, areas, overlay files   (no-cache)
    maps/<YYYYMMDDHH>/<ver>/index.json          byte offsets + map-frame box of every map
    maps/<YYYYMMDDHH>/<ver>/<area>.bin          PNG maps of one area, back to back
    maps/<YYYYMMDDHH>/<ver>/parts/<n>.json      one shard's piece of index.json
    overlays/<area>-<hash>.png                  transparent CWA outlines for the "Show CWA boundaries" toggle
    forecasts.json                              HRRR forecast hours drawn (sets), newest runs   (no-cache)
    fc/<run YYYYMMDDHH>/f<HH>-<ver>/...         one forecast hour: index.json, <area>.bin, parts/ as above

Usage:
    python render_hourly.py plan [--force]           # GitHub: writes plan/shards/of to $GITHUB_OUTPUT
    python render_hourly.py shard --shard 3 --of 12  # GitHub: plan JSON in $PLAN
    python render_hourly.py finish --of 12           # GitHub: plan JSON in $PLAN
    python render_hourly.py --out ./site_data        # everything on this machine, written to a folder
    python render_hourly.py --out ./t --hours 1 --areas SLC --params "Surface-based CAPE & CIN"
    python render_hourly.py plan --forecast          # the same steps for the HRRR forecast hours
    python render_hourly.py --forecast --out ./t --areas SLC,CONUS    # forecast hours, on this machine
"""
import argparse
import hashlib
import io
import json
import logging
import multiprocessing as mp
import os
import re
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone

os.environ.setdefault('MPLBACKEND', 'Agg')
# Outside `streamlit run`, Streamlit's cache decorators still work but log a warning on every call
logging.getLogger('streamlit').setLevel(logging.ERROR)

# ------------------------------------------------------------------------------------------
# SETTINGS
# ------------------------------------------------------------------------------------------
WFOS = 'ALL'              # 'ALL' = every CONUS office, or a list such as ['SLC', 'GJT', 'PIH']
SHARDS = 12               # GitHub machines drawing at once (free public repos allow 20 jobs at a time)
KEEP_HOURS = 7            # Latest + 6 past
MAX_HOURS_PER_RUN = 2     # hours drawn per run (the first run fills the rest over the next runs)
TIME_BUDGET_MIN = 60      # a shard stops starting new hours after this long (job timeout is 80 min)
REDRAW_FINAL = True       # redraw an hour once SPC posts its 'final' analysis (~40 min after the first guess)
PNG_COLORS = 256          # palette size for PNG compression (maps use few colors; 256 is visually lossless)
ANA_RANK = {'firstguess': 0, 'prel': 1, 'final': 2}
SKIP = {('Hodographs', 'Full CONUS')}   # viewer shows a note instead
NOMADS_BASE = "https://nomads.ncep.noaa.gov/pub/data/nccf/com/spc_post/prod"
# Data check: SPC's surface analysis has come out several degrees off for a whole hour (17Z Dec 11 2026: 2-m
# temperature ~7.5 C too cold everywhere, oceans included, while the HRRR it starts from was fine). Each hour
# keeps a coarse copy of its 2-m temperature and dewpoint (sfc.json); an hour that jumps away from the hours
# around it gets a warning on the viewer.
DQ_STEP = 25                                      # every 25th grid point (~75 km)
DQ_WATER_BOXES = ((24.0, 28.5, -95.0, -84.0),     # open Gulf of Mexico
                  (28.0, 38.0, -74.0, -66.0),     # open Atlantic
                  (30.0, 40.0, -129.0, -125.0))   # open Pacific
DQ_WATER_K = 3.0          # mean 2-m T or dewpoint change over open water that flags an hour (normal: < 2)
DQ_BIG_K = 5.0            # ...or a change this big ...
DQ_BIG_SHARE = 0.25       # ...over this share of the whole grid
DQ_MAX_GAP_H = 3          # only hours this close together are compared
# Over 2-3 hours, real changes are bigger: both limits grow with the gap (Dec 19: they were the same for 1-3 h, so a
# missing hour in the morning could flag a normal warm-up)
DQ_WATER_K_PER_EXTRA_H = 1.5
DQ_BIG_K_PER_EXTRA_H = 3.0


def dq_limits(gap_h):
    """(open-water limit, big-change limit) in K for two analyses gap_h hours apart."""
    extra = max(float(gap_h) - 1.0, 0.0)
    return DQ_WATER_K + DQ_WATER_K_PER_EXTRA_H * extra, DQ_BIG_K + DQ_BIG_K_PER_EXTRA_H * extra
# Radar: MRMS composite reflectivity (strongest echo in each column, 0.01 deg, every 2 min) from NOAA's open
# data on AWS, the file closest to each analysis hour. Drawn per area as a transparent layer that the viewer stacks
# between the map and the map's line work (its "lines layer") when "Show radar" is on.
RADAR = True
MRMS_URL = 'https://noaa-mrms-pds.s3.amazonaws.com/'
MRMS_PRODUCT = 'CONUS/MergedReflectivityQCComposite_00.50'
RADAR_MAX_OFFSET_MIN = 6                  # use no file further than this from the analysis hour
RADAR_MIN_DBZ = 15                        # weaker echoes left out
RADAR_ALPHA = 0.6                         # see-through, so the fields underneath still show
RADAR_LEVELS = list(range(15, 75, 5)) + [100]   # NWS reflectivity colors: 15-20 ... 65-70, 70+ dBZ
RADAR_COLORS = ['#0300f4', '#02fd02', '#01c501', '#008e00', '#fdf802', '#e5bc00', '#fd9500',
                '#fd0000', '#d40000', '#bc0000', '#f800fd', '#9854c6']
# HRRR forecast hours: the viewer shows the 3 hours after the latest analysis. An HRRR run is posted ~50 min after
# it starts and its maps take ~30 min to draw, so by the time they're up the next analysis is about out too: each
# run's 2-4 h forecasts are then that analysis's +1 to +3 h. Until then the previous run's maps cover those hours,
# so 2 runs are kept. No radar or lines layer for forecast hours.
FORECAST = True
FC_HOURS = (2, 3, 4)       # forecast hours drawn from each new HRRR run
FC_SHARDS = 8              # + SHARDS (12) = the 20 jobs a free account runs at once, so analyses never wait
FC_KEEP_RUNS = 2
HRRR_AWS = 'https://noaa-hrrr-bdp-pds.s3.amazonaws.com/'


def log(msg):
    print(f"[render {datetime.now(timezone.utc):%H:%M:%S}] {msg}", flush=True)


# ------------------------------------------------------------------------------------------
# STORAGE: S3 or a local folder, same layout
# ------------------------------------------------------------------------------------------
CACHE_IMMUTABLE = 'public, max-age=31536000, immutable'
CACHE_NONE = 'no-cache, max-age=0'


class S3Store:
    def __init__(self, bucket, prefix=''):
        import boto3
        from botocore.config import Config
        self.s3 = boto3.client('s3', config=Config(retries={'max_attempts': 8, 'mode': 'standard'}))
        self.bucket, self.prefix = bucket, prefix.strip('/') + '/' if prefix.strip('/') else ''

    def get_json(self, key):
        try:
            obj = self.s3.get_object(Bucket=self.bucket, Key=self.prefix + key)
            return json.loads(obj['Body'].read())
        except self.s3.exceptions.NoSuchKey:
            return None

    def put(self, key, data, content_type, cache):
        self.s3.put_object(Bucket=self.bucket, Key=self.prefix + key, Body=data,
                           ContentType=content_type, CacheControl=cache)

    def list(self, prefix):
        keys, token = [], None
        while True:
            kw = dict(Bucket=self.bucket, Prefix=self.prefix + prefix)
            if token:
                kw['ContinuationToken'] = token
            r = self.s3.list_objects_v2(**kw)
            keys += [o['Key'][len(self.prefix):] for o in r.get('Contents', [])]
            if not r.get('IsTruncated'):
                return keys
            token = r['NextContinuationToken']

    def delete(self, keys):
        for i in range(0, len(keys), 1000):
            self.s3.delete_objects(Bucket=self.bucket, Delete={
                'Objects': [{'Key': self.prefix + k} for k in keys[i:i + 1000]], 'Quiet': True})


class LocalStore:
    def __init__(self, root):
        self.root = os.path.abspath(root)

    def _p(self, key):
        return os.path.join(self.root, *key.split('/'))

    def get_json(self, key):
        try:
            with open(self._p(key)) as f:
                return json.load(f)
        except FileNotFoundError:
            return None

    def put(self, key, data, content_type, cache):
        p = self._p(key)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p + '.tmp', 'wb') as f:
            f.write(data if isinstance(data, bytes) else data.encode())
        os.replace(p + '.tmp', p)

    def list(self, prefix):
        out = []
        for d, _, files in os.walk(self.root):
            for f in files:
                k = os.path.relpath(os.path.join(d, f), self.root).replace(os.sep, '/')
                if k.startswith(prefix):
                    out.append(k)
        return out

    def delete(self, keys):
        for k in keys:
            try:
                os.remove(self._p(k))
            except FileNotFoundError:
                pass


def open_store(args):
    if args.out:
        return LocalStore(args.out)
    bucket = os.environ.get('S3_BUCKET')
    if not bucket:
        sys.exit('Set S3_BUCKET (or use --out DIR).')
    return S3Store(bucket, os.environ.get('S3_PREFIX', ''))


# ------------------------------------------------------------------------------------------
# PLAN: which hours need drawing (no map code needed)
# ------------------------------------------------------------------------------------------
def nomads_runs():
    """Newest-first [(date_str, fname, cyc, type)] on NOMADS, preferring 'final' (same rule as meso_core)."""
    import requests
    now = datetime.now(timezone.utc)
    runs = []
    s = requests.Session()
    s.headers.update({'User-Agent': 'Python/MesoViewer-Web', 'Cache-Control': 'no-cache'})
    for day_offset in range(2):
        date_str = (now - timedelta(days=day_offset)).strftime("%Y%m%d")
        try:
            r = s.get(f"{NOMADS_BASE}/spc_post.{date_str}/sfcoa-hrrr/?cb={time.time_ns()}", timeout=20)
            if r.status_code != 200:
                continue
        except Exception as e:
            log(f"NOMADS listing for {date_str} failed: {e}")
            continue
        by_hour = {}
        for fname, cyc, atype in re.findall(
                r'href="(spc_post\.t(\d{2})z\.sfcoa_hrrr\.(final|prel|firstguess)\.nc)"', r.text):
            if cyc not in by_hour or ANA_RANK[atype] > ANA_RANK[by_hour[cyc][1]]:
                by_hour[cyc] = (fname, atype)
        for cyc, (fname, atype) in by_hour.items():
            runs.append((date_str, fname, cyc, atype))
    runs.sort(key=lambda r: r[0] + r[2], reverse=True)
    return runs


def make_plan(store, hours=KEEP_HOURS, force=False, max_hours=MAX_HOURS_PER_RUN):
    run_id = datetime.now(timezone.utc).strftime('%H%M%S')
    wanted = [{'id': f"{d}{c}", 'date_str': d, 'fname': f, 'type': t,
               'valid': datetime.strptime(d + c, '%Y%m%d%H').strftime('%Y-%m-%d %H:00 UTC')}
              for d, f, c, t in nomads_runs()[:hours]]
    if not wanted:
        log('nothing found on NOMADS')
        return {'wanted': [], 'todo': []}
    log('on NOMADS: ' + ', '.join(f"{w['id']} {w['type']}" for w in wanted))
    have = {h['id']: h for h in (store.get_json('manifest.json') or {}).get('hours', [])}

    def needs(w):
        if force or w['id'] not in have or have[w['id']].get('partial'):
            return True
        return REDRAW_FINAL and ANA_RANK.get(w['type'], 0) > ANA_RANK.get(have[w['id']].get('type'), 0)

    todo = [dict(w, version=f"{w['type']}-{run_id}") for w in wanted if needs(w)]
    if not force:
        todo = todo[:max_hours]
    log('to draw: ' + (', '.join(f"{w['id']} {w['type']}" for w in todo) or 'nothing (up to date)'))
    return {'wanted': wanted, 'todo': todo}


def newest_hrrr_run(now=None):
    """Newest HRRR run (UTC datetime, on the hour) with all of FC_HOURS posted on AWS, or None. ~6 small requests."""
    import requests
    now = now or datetime.now(timezone.utc)
    s = requests.Session()
    for back in range(0, 5):
        run = (now - timedelta(hours=back)).replace(minute=0, second=0, microsecond=0)
        ok = True
        for f in sorted(FC_HOURS, reverse=True):       # the last hour posted is the one most often missing
            for kind in ('sfc', 'prs'):
                url = f"{HRRR_AWS}hrrr.{run:%Y%m%d}/conus/hrrr.t{run:%H}z.wrf{kind}f{f:02d}.grib2.idx"
                try:
                    ok = s.head(url, timeout=15).status_code == 200
                except Exception:
                    ok = False
                if not ok:
                    break
            if not ok:
                break
        if ok:
            return run
    return None


def make_fc_plan(store, force=False):
    """HRRR forecast hours to draw: FC_HOURS of the newest run, unless already drawn."""
    run_id = datetime.now(timezone.utc).strftime('%H%M%S')
    try:
        run = newest_hrrr_run()
    except Exception as e:
        log(f"HRRR check failed: {e}")
        run = None
    if run is None:
        log('no complete HRRR run found on AWS')
        return {'run': None, 'todo': []}
    done = {(s['run'], s['fhr']) for s in (store.get_json('forecasts.json') or {}).get('sets', [])
            if not s.get('partial')}
    todo = []
    for f in FC_HOURS:
        valid = run + timedelta(hours=f)
        if force or (run.strftime('%Y%m%d%H'), f) not in done:
            todo.append({'id': valid.strftime('%Y%m%d%H'), 'run': run.strftime('%Y%m%d%H'), 'fhr': f,
                         'valid': valid.strftime('%Y-%m-%d %H:00 UTC'), 'version': f"f{f:02d}-{run_id}"})
    log(f"HRRR {run:%Y%m%d %H}Z run: " + (', '.join(f"F{w['fhr']:02d} (valid {w['id'][-2:]}Z)" for w in todo)
                                         + ' to draw' if todo else 'already drawn'))
    return {'run': run.strftime('%Y%m%d%H'), 'todo': todo}


# ------------------------------------------------------------------------------------------
# AREAS AND MENUS
# ------------------------------------------------------------------------------------------
def _in_conus(box):
    lon_c, lat_c = 0.5 * (box[0] + box[1]), 0.5 * (box[2] + box[3])
    return -127.0 < lon_c < -65.0 and 23.0 < lat_c < 50.5


def build_areas(core, only=None):
    """[(slug, label, kind, zoom_slug)] in menu order: CONUS, regions, offices (A-Z). Same order on every
    machine, so each shard can take every SHARDS-th area."""
    areas = [('CONUS', 'Full CONUS', 'conus', None)]
    region_slug = {}
    for name in core.REGIONS:
        slug = 'R-' + re.sub(r'[^A-Za-z0-9]+', '-', name).strip('-')
        label = core.region_label(name)
        region_slug[label] = slug
        areas.append((slug, label, 'region', None))
    offices = {}
    for label, box in core.WFO_DOMAINS.items():
        if label == 'Full CONUS' or core.is_region(label):
            continue
        wfo_id = label.split(' ')[0]
        if not re.fullmatch(r'[A-Z]{3}', wfo_id) or not _in_conus(box):
            continue           # Alaska, Hawaii, Puerto Rico, Guam: outside the HRRR mesoanalysis
        offices[wfo_id] = label
    ids = sorted(offices) if WFOS == 'ALL' else [w for w in WFOS if w in offices]
    for w in ([] if WFOS == 'ALL' else [w for w in WFOS if w not in offices]):
        log(f"WARNING: office {w} not found in the CWA shapefile; skipped")
    for wfo_id in ids:
        label = offices[wfo_id]
        areas.append((wfo_id, label, 'wfo', region_slug.get(core.region_for_wfo(label))))
    if only:
        areas = [a for a in areas if a[0] in only or a[1] in only]
    return areas


def menu_tree(core, only=None):
    tree = []
    for cat, params in core.MENU_TREE.items():
        ps = [p for p in params if not only or p in only]
        if ps:
            tree.append({'name': cat, 'params': ps})
    return tree


# ------------------------------------------------------------------------------------------
# DRAWING (runs in worker processes)
# ------------------------------------------------------------------------------------------
_CORE = None


def _core():
    global _CORE
    if _CORE is None:
        import meso_core
        meso_core.LOG_TIMINGS = bool(os.environ.get('RENDER_VERBOSE'))
        _CORE = meso_core
    return _CORE


def shrink_png(png):
    """Palette PNG (~3-4x smaller). No dithering, so filled contours stay flat."""
    from PIL import Image
    im = Image.open(io.BytesIO(png)).convert('RGB')
    q = im.quantize(colors=PNG_COLORS, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
    out = io.BytesIO()
    q.save(out, format='PNG', optimize=True)
    return out.getvalue() if out.tell() < len(png) else png


def shrink_rgba(png):
    """Palette PNG that keeps transparency (for the lines layer)."""
    from PIL import Image
    im = Image.open(io.BytesIO(png)).convert('RGBA')
    q = im.quantize(colors=PNG_COLORS, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
    out = io.BytesIO()
    q.save(out, format='PNG', optimize=True)
    return out.getvalue() if out.tell() < len(png) else png


def render_one(job):
    """job = (path, slug, label, param, lines layer?) -> (slug, param, (png, lines png|None)|None, box|None,
    size|None, error|None, s)"""
    path, slug, label, param, want_lines = job
    core = _core()
    t0 = time.perf_counter()
    try:
        out = core._draw_map_png(path, param, label, show_cwa=False, return_box=True, lines_layer=want_lines)
        png, box, lines = out if len(out) == 3 else (out[0], out[1], None)
        png = shrink_png(png)
        lines = shrink_rgba(lines) if lines else None
        from PIL import Image
        size = Image.open(io.BytesIO(png)).size
        return (slug, param, (png, lines), [float(v) for v in box] if box else None, size, None,
                time.perf_counter() - t0)
    except Exception as e:
        return slug, param, None, None, None, f"{type(e).__name__}: {e}"[:300], time.perf_counter() - t0
    finally:
        try:
            core._release_freed_memory()
        except Exception:
            pass


def render_overlay(label, width_px, height_px):
    """Transparent PNG of the CWA outlines for one area, sized to that area's map frame."""
    core = _core()
    import cartopy.crs as ccrs
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    dpi = core.RENDER_DPI
    fig = Figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1], projection=core.PROJECTION)
    ax.set_extent(core.WFO_DOMAINS[label], crs=ccrs.PlateCarree())
    fig.patch.set_alpha(0)
    try:
        ax.patch.set_alpha(0)
        ax.spines['geo'].set_visible(False)
    except Exception:
        pass
    geoms = core.cwa_geometries_for(label)
    if geoms:
        ax.add_geometries(geoms, ccrs.PlateCarree(), edgecolor=core.CWA_LINE_COLOR, facecolor='none',
                          linewidth=core.CWA_LINE_WIDTH, zorder=core.CWA_ZORDER)
    canvas.draw()
    bbox = ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=dpi, transparent=True, bbox_inches=bbox, pad_inches=0)
    fig.clear()
    return buf.getvalue()


def shrink_overlay(png):
    from PIL import Image
    im = Image.open(io.BytesIO(png)).convert('RGBA')
    out = io.BytesIO()
    im.save(out, format='PNG', optimize=True)
    return out.getvalue()


def render_hour(core, path, areas, tree, workers, lines=RADAR):
    """Draw every map for one SFCOA (or HRRR forecast) file. Returns ({slug: {param: ((png, lines), box, size)}},
    {slug: {param: err}}). lines: also draw each map's lines layer (for the radar)."""
    params = [p for c in tree for p in c['params']]
    jobs = [(path, slug, label, p, lines) for slug, label, _, _ in areas for p in params
            if (p, label) not in SKIP]
    results, errors = {}, {}

    def keep(r):
        slug, param, png, box, size, err, secs = r
        if err:
            errors.setdefault(slug, {})[param] = err
            log(f"  FAILED {param} | {slug}: {err}")
        else:
            results.setdefault(slug, {})[param] = (png, box, size)

    # Profile quantities for the composite maps (SARS, MCS, microburst, p-type, ... and on forecast hours DCAPE and
    # 0-3 km CAPE): once for the whole grid, before the workers fork, so each area's maps only take their slice.
    t0 = time.perf_counter()
    if hasattr(core, 'precompute_derived'):
        try:
            core.precompute_derived(path)
            log(f"  profile quantities for the whole grid in {time.perf_counter() - t0:.0f}s")
        except Exception:
            log(f"  profile quantities failed (maps compute their own):\n{traceback.format_exc()}")

    # Warm-up in this process, one map per area: loads the data and projects the base-map outlines once,
    # so every worker (forked from here) starts with those caches already filled.
    t0 = time.perf_counter()
    first = {}
    for slug, label, _, _ in areas:
        job = next((j for j in jobs if j[1] == slug), None)
        if job:
            keep(render_one(job))
            first[slug] = job
    rest = [j for j in jobs if first.get(j[1]) != j]
    log(f"  warm-up: {len(first)} maps in {time.perf_counter() - t0:.0f}s; {len(rest)} maps left on {workers} workers")

    t1 = time.perf_counter()
    if workers <= 1:
        for j in rest:
            keep(render_one(j))
    else:
        ctx = mp.get_context('fork')
        with ctx.Pool(workers, maxtasksperchild=150) as pool:
            for i, r in enumerate(pool.imap_unordered(render_one, rest, chunksize=1), 1):
                keep(r)
                if i % 200 == 0:
                    log(f"  {i}/{len(rest)} maps ({time.perf_counter() - t1:.0f}s)")
    n = sum(len(v) for v in results.values())
    log(f"  drew {n} maps, {sum(len(v) for v in errors.values())} failed, {time.perf_counter() - t0:.0f}s total")
    return results, errors


def upload_bundles(store, base, results, errors, areas, radar=None):
    """One bundle per area; returns this machine's piece of index.json. A map's entry is
    [offset, length, frame left, top, width, height, image width, height] plus [lines offset, lines length] when it
    has a lines layer; radar = {slug: (png, 'HH:MM:SSZ')} adds the area's radar layer as 'radar': [offset, length]."""
    index, total = {}, 0
    for slug, _, _, _ in areas:
        maps = results.get(slug, {})
        if not maps and not errors.get(slug):
            continue
        blob, entry, off = io.BytesIO(), {}, 0
        for param, ((png, lines), box, size) in maps.items():
            blob.write(png)
            entry[param] = [off, len(png)] + (box or [0, 0, 1, 1]) + list(size)
            off += len(png)
            if lines:
                blob.write(lines)
                entry[param] += [off, len(lines)]
                off += len(lines)
        rad = (radar or {}).get(slug)
        if maps and rad:
            blob.write(rad[0])
            rad_entry = {'radar': [off, len(rad[0])], 'radar_time': rad[1]}
            off += len(rad[0])
        else:
            rad_entry = {}
        if maps:
            store.put(base + f"{slug}.bin", blob.getvalue(), 'application/octet-stream', CACHE_IMMUTABLE)
        total += off
        index[slug] = {'file': f"{slug}.bin", 'maps': entry, 'errors': errors.get(slug, {}), **rad_entry}
    log(f"  uploaded {total / 1e6:.1f} MB in {sum(1 for a in index.values() if a['maps'])} bundles")
    return index


def frame_px(maps):
    """(width, height) in pixels of the map frame of an area, from one of its drawn maps."""
    _, box, size = next(iter(maps.values()))
    return max(50, round(box[2] * size[0])), max(50, round(box[3] * size[1]))


def fetch_mrms(hour_id):
    """MRMS composite reflectivity closest to the analysis hour: (dBZ grid north->south, lats, lons, 'HH:MM:SSZ'),
    or None if there is no file within RADAR_MAX_OFFSET_MIN. lats/lons are 1-D (regular 0.01 deg grid)."""
    import gzip
    import urllib.request
    import numpy as np
    when = datetime.strptime(hour_id, '%Y%m%d%H').replace(tzinfo=timezone.utc)
    keys = []
    for t in (when - timedelta(hours=1), when):
        prefix = f"{MRMS_PRODUCT}/{t:%Y%m%d}/MRMS_MergedReflectivityQCComposite_00.50_{t:%Y%m%d-%H}"
        xml = urllib.request.urlopen(f"{MRMS_URL}?list-type=2&prefix={prefix}", timeout=30).read().decode()
        keys += re.findall(r'<Key>([^<]+)</Key>', xml)

    def stamp(k):
        return datetime.strptime(re.search(r'_(\d{8}-\d{6})\.grib2', k).group(1), '%Y%m%d-%H%M%S').replace(tzinfo=timezone.utc)
    keys = [k for k in keys if abs((stamp(k) - when).total_seconds()) <= RADAR_MAX_OFFSET_MIN * 60]
    if not keys:
        return None
    key = min(keys, key=lambda k: abs((stamp(k) - when).total_seconds()))
    raw = gzip.decompress(urllib.request.urlopen(MRMS_URL + key, timeout=60).read())
    import eccodes
    gid = eccodes.codes_new_from_message(raw)
    try:
        ni, nj = eccodes.codes_get(gid, 'Ni'), eccodes.codes_get(gid, 'Nj')
        la0, la1 = eccodes.codes_get(gid, 'latitudeOfFirstGridPointInDegrees'), eccodes.codes_get(gid, 'latitudeOfLastGridPointInDegrees')
        lo0, lo1 = eccodes.codes_get(gid, 'longitudeOfFirstGridPointInDegrees'), eccodes.codes_get(gid, 'longitudeOfLastGridPointInDegrees')
        vals = eccodes.codes_get_values(gid).astype(np.float32).reshape(nj, ni)
    finally:
        eccodes.codes_release(gid)
    vals[vals < RADAR_MIN_DBZ] = np.nan                     # also MRMS's -999 / -99 'no coverage' values
    lons = np.linspace(lo0, lo1, ni)
    lons = np.where(lons > 180, lons - 360, lons)
    return vals, np.linspace(la0, la1, nj), lons, stamp(key).strftime('%H:%M:%SZ')


def render_radar(label, width_px, height_px, mrms):
    """Transparent PNG of the radar for one area, sized to that area's map frame (like the CWA overlay)."""
    core = _core()
    import numpy as np
    import cartopy.crs as ccrs
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    vals, lats, lons, _ = mrms
    dpi = core.RENDER_DPI
    fig = Figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi)
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1], projection=core.PROJECTION)
    ext = core.WFO_DOMAINS.get(label, [-126.0, -66.0, 23.0, 50.0])
    ax.set_extent(ext, crs=ccrs.PlateCarree())
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)
    ax.spines['geo'].set_visible(False)
    rows = np.nonzero((lats >= ext[2] - 2) & (lats <= ext[3] + 2))[0]
    cols = np.nonzero((lons >= ext[0] - 3) & (lons <= ext[1] + 3))[0]
    if len(rows) > 1 and len(cols) > 1:
        # about one radar cell per map pixel: every cell for an office, every 2nd-3rd for regions and CONUS
        step = max(1, int(min(len(cols) / width_px, len(rows) / height_px)))
        sub = vals[rows[0]:rows[-1] + 1:step, cols[0]:cols[-1] + 1:step]
        if np.isfinite(sub).any():
            ax.pcolormesh(lons[cols[0]:cols[-1] + 1:step], lats[rows[0]:rows[-1] + 1:step], sub,
                          cmap=ListedColormap(RADAR_COLORS), norm=BoundaryNorm(RADAR_LEVELS, len(RADAR_COLORS)),
                          alpha=RADAR_ALPHA, shading='nearest', transform=ccrs.PlateCarree(), rasterized=True)
    fig.canvas.draw()
    bbox = ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=dpi, transparent=True, bbox_inches=bbox, pad_inches=0)
    fig.clear()
    return shrink_rgba(buf.getvalue())


def make_radar(w, areas, results):
    """{slug: (radar png, 'HH:MM:SSZ')} for this machine's areas, or {} when there is no radar for the hour."""
    if not RADAR:
        return {}
    t0 = time.perf_counter()
    try:
        mrms = fetch_mrms(w['id'])
    except Exception as e:
        log(f"  radar: couldn't get MRMS ({type(e).__name__}: {e}); maps without radar")
        return {}
    if mrms is None:
        log(f"  radar: no MRMS file within {RADAR_MAX_OFFSET_MIN} min of {w['id'][-2:]}Z; maps without radar")
        return {}
    out = {}
    for slug, label, _, _ in areas:
        maps = results.get(slug)
        if not maps:
            continue
        try:
            out[slug] = (render_radar(label, *frame_px(maps), mrms), mrms[3])
        except Exception as e:
            log(f"  radar {slug} failed: {type(e).__name__}: {e}")
    log(f"  radar {mrms[3]}: {len(out)} areas, {sum(len(v[0]) for v in out.values()) / 1e6:.1f} MB, "
        f"{time.perf_counter() - t0:.0f}s")
    return out


def make_overlays(store, areas, results):
    """CWA outline overlay per area, sized from that area's maps. Uploaded only when it changed."""
    existing = set(store.list('overlays/'))
    out = {}
    for slug, label, _, _ in areas:
        maps = results.get(slug)
        if not maps:
            continue
        w, h = frame_px(maps)
        try:
            png = shrink_overlay(render_overlay(label, w, h))
        except Exception as e:
            log(f"  overlay {slug} failed: {e}")
            continue
        key = f"overlays/{slug}-{hashlib.sha1(png).hexdigest()[:10]}.png"
        if key not in existing:
            store.put(key, png, 'image/png', CACHE_IMMUTABLE)
        out[slug] = key
    return out


# ------------------------------------------------------------------------------------------
# DATA CHECK: flag an hour whose surface analysis jumps away from the hours around it
# ------------------------------------------------------------------------------------------
def surface_fingerprint(core, path):
    """Coarse copy of one hour's 2-m temperature and dewpoint (K), plus which points are open water."""
    import numpy as np
    ds, lons, lats, _, _ = core.get_cached_dataset_and_grid(path)
    s = (slice(None, None, DQ_STEP), slice(None, None, DQ_STEP))
    lat, lon = np.asarray(lats)[s], np.asarray(lons)[s]
    water = np.zeros(lat.shape, bool)
    for a, b, c, d in DQ_WATER_BOXES:
        water |= (lat >= a) & (lat <= b) & (lon >= c) & (lon <= d)

    def grid(name):
        a = np.asarray(ds[name].values, dtype=np.float64)[s]
        return [[round(float(v), 1) if np.isfinite(v) else None for v in row] for row in a]
    return {'step': DQ_STEP, 'shape': list(lat.shape), 't': grid('tmpk_2m'), 'td': grid('dwpk_2m'),
            'water': water.astype(int).tolist()}


def dq_stats(a, b, big_k=DQ_BIG_K):
    """(open-water mean 2-m T change, same for dewpoint, share of the grid whose 2-m T changed > big_k), a - b."""
    import numpy as np
    ta, tb = np.array(a['t'], dtype=np.float64), np.array(b['t'], dtype=np.float64)
    da, db = np.array(a['td'], dtype=np.float64), np.array(b['td'], dtype=np.float64)
    w = np.array(a['water'], dtype=bool)
    both = np.isfinite(ta) & np.isfinite(tb)
    return (float(np.nanmean((ta - tb)[w])), float(np.nanmean((da - db)[w])),
            float(np.mean(np.abs(ta - tb)[both] > big_k)))


def dq_jump(a, b, gap_h=1):
    """dq_stats(a, b) if hour a looks off against hour b (gap_h hours apart), else None."""
    if a.get('shape') != b.get('shape'):
        return None
    water_k, big_k = dq_limits(gap_h)
    st = dq_stats(a, b, big_k)
    return st if (abs(st[0]) > water_k or abs(st[1]) > water_k or st[2] > DQ_BIG_SHARE) else None


def dq_flags(fps):
    """{hour id: (other hour id, stats)} for the hours that look off. Each hour is compared with the latest earlier
    hour that isn't flagged; if the next hour agrees with this one but not with that earlier hour, the earlier
    hour is the odd one out (so the hour that comes back to normal is never the one flagged)."""
    ids = sorted(fps)
    when = lambda i: datetime.strptime(i, '%Y%m%d%H')
    gap = lambda x, y: abs((when(x) - when(y)).total_seconds()) / 3600.0
    near = lambda x, y: gap(x, y) <= DQ_MAX_GAP_H
    flags = {}
    for k, h in enumerate(ids):
        ref = next((r for r in reversed(ids[:k]) if r not in flags and near(r, h)), None)
        if ref is None:
            continue
        jump = dq_jump(fps[h], fps[ref], gap(h, ref))
        if not jump:
            continue
        nxt = ids[k + 1] if k + 1 < len(ids) and near(h, ids[k + 1]) else None
        if nxt and not dq_jump(fps[nxt], fps[h], gap(nxt, h)) and dq_jump(fps[nxt], fps[ref], gap(nxt, ref)):
            flags[ref] = (h, dq_stats(fps[ref], fps[h], dq_limits(gap(ref, h))[1]))
        else:
            flags[h] = (ref, jump)
    return flags


def dq_note(other, st, gap_h=1):
    dt, dtd, share = st
    when = f"{other[-2:]}Z"
    water_k, big_k = dq_limits(gap_h)
    bits = []
    if max(abs(dt), abs(dtd)) > water_k:
        name, d = ('temperatures', dt) if abs(dt) >= abs(dtd) else ('dewpoints', dtd)
        bits.append(f"2-m {name} over the open ocean are {abs(d):.1f}°C {'lower' if d < 0 else 'higher'} than at {when} "
                    f"(over open water they normally change by less than 2°C in an hour)")
    if share > DQ_BIG_SHARE:
        bits.append(f"{share:.0%} of the map's 2-m temperatures differ by more than {big_k:.0f}°C from {when}")
    return ("SPC's surface analysis for this hour looks off: " + "; ".join(bits) +
            ". Maps built from surface temperature, dewpoint or wind may be wrong for this hour.")


def run_data_check(store, hours):
    """Sets or clears each hour's 'dq' warning in place."""
    fps = {}
    for i, h in hours.items():
        fp = store.get_json(h['path'] + 'sfc.json')
        if fp:
            fps[i] = fp
    flags = dq_flags(fps)
    for i, h in hours.items():
        h.pop('dq', None)
        if i in flags:
            other, st = flags[i]
            gap_h = abs((datetime.strptime(i, '%Y%m%d%H') - datetime.strptime(other, '%Y%m%d%H')).total_seconds()) / 3600
            h['dq'] = {'note': dq_note(other, st, gap_h), 'vs': other, 'dt_water': round(st[0], 1),
                       'dtd_water': round(st[1], 1), 'share': round(st[2], 3)}
            log(f"{i}: DATA WARNING vs {other}: open-water 2-m T {st[0]:+.1f} K, dewpoint {st[1]:+.1f} K, "
                f"{st[2]:.0%} of the grid changed > {dq_limits(gap_h)[1]:.0f} K")


# ------------------------------------------------------------------------------------------
# SHARD: draw this machine's share of the areas for every hour in the plan
# ------------------------------------------------------------------------------------------
def run_shard(store, plan, shard, of, workers, only_areas=None, only_params=None):
    started = time.perf_counter()
    if not plan['todo']:
        log('nothing to draw')
        return
    log('loading map code')
    core = _core()
    if getattr(core, '_CWA_GEOMETRY_CACHE', None) is None:
        # Without the CWA shapefile the office list falls back to a short default, so this machine's share of
        # the areas would not match the other machines'. Better to fail and let the next run try again.
        sys.exit('CWA shapefile could not be loaded (weather.gov download failed); not drawing.')
    all_areas = build_areas(core, only_areas)
    order = {a[0]: i for i, a in enumerate(all_areas)}
    mine = all_areas[shard::of]
    tree = menu_tree(core, only_params)
    log(f"shard {shard + 1} of {of}: {len(mine)} of {len(all_areas)} areas "
        f"({', '.join(a[0] for a in mine[:8])}{'…' if len(mine) > 8 else ''})")
    overlays = None
    for w in plan['todo']:     # newest first
        if time.perf_counter() - started > TIME_BUDGET_MIN * 60:
            log(f"time budget reached; {w['id']} left for the next run")
            break
        log(f"hour {w['id']} ({w['type']})")
        try:
            path = core.fetch_run_file(w['date_str'], w['fname'])
            core.file_hours_before(path, 2)          # download it here, not in every worker
            core.get_cached_dataset_and_grid(path)    # load once; workers inherit it
            base = f"maps/{w['id']}/{w['version']}/"
            if shard == 0:
                try:
                    store.put(base + 'sfc.json', json.dumps(surface_fingerprint(core, path), separators=(',', ':')),
                              'application/json', CACHE_IMMUTABLE)
                except Exception as e:
                    log(f"  data-check copy failed (maps still drawn): {e}")
            results, errors = render_hour(core, path, mine, tree, workers)
            radar = make_radar(w, mine, results)
            index = upload_bundles(store, base, results, errors, mine, radar)
            if overlays is None:
                overlays = make_overlays(store, mine, results)
            part = {'shard': shard, 'of': of, 'categories': tree, 'overlays': overlays, 'index': index,
                    'areas': [{'slug': s, 'label': l, 'kind': k, 'zoom': z, 'order': order[s]}
                              for s, l, k, z in mine]}
            store.put(base + f"parts/{shard}.json", json.dumps(part, separators=(',', ':')),
                      'application/json', CACHE_IMMUTABLE)
            log(f"  saved piece {shard + 1}/{of} of {w['id']}")
        except Exception:
            log(f"  hour {w['id']} failed:\n{traceback.format_exc()}")
    log(f"done in {time.perf_counter() - started:.0f}s")


def run_fc_shard(store, plan, shard, of, workers, only_areas=None, only_params=None):
    """Like run_shard, for HRRR forecast hours: build each forecast file here, draw this machine's areas, no radar."""
    started = time.perf_counter()
    if not plan['todo']:
        log('nothing to draw')
        return
    log('loading map code')
    core = _core()
    if getattr(core, '_CWA_GEOMETRY_CACHE', None) is None:
        sys.exit('CWA shapefile could not be loaded (weather.gov download failed); not drawing.')
    all_areas = build_areas(core, only_areas)
    order = {a[0]: i for i, a in enumerate(all_areas)}
    mine = all_areas[shard::of]
    tree = menu_tree(core, only_params)
    log(f"forecast shard {shard + 1} of {of}: {len(mine)} of {len(all_areas)} areas "
        f"({', '.join(a[0] for a in mine[:8])}{'…' if len(mine) > 8 else ''})")
    for w in plan['todo']:
        if time.perf_counter() - started > TIME_BUDGET_MIN * 60:
            log(f"time budget reached; F{w['fhr']:02d} left for the next run")
            break
        run = datetime.strptime(w['run'], '%Y%m%d%H')
        log(f"HRRR {run:%H}Z F{w['fhr']:02d} (valid {w['id'][-2:]}Z)")
        try:
            t0 = time.perf_counter()
            path, label = core.hrrr_forecast_file(run, w['fhr'])
            if any(core._fc_needs_eff(p) for c in tree for p in c['params']):
                core.build_fc_eff_file(path)            # effective-layer fields for the whole grid, once
            core.get_cached_dataset_and_grid(path)
            log(f"  {label}: file ready in {time.perf_counter() - t0:.0f}s")
            base = f"fc/{w['run']}/{w['version']}/"
            results, errors = render_hour(core, path, mine, tree, workers, lines=False)
            index = upload_bundles(store, base, results, errors, mine)
            part = {'shard': shard, 'of': of, 'index': index,
                    'areas': [{'slug': s, 'label': l, 'kind': k, 'zoom': z, 'order': order[s]} for s, l, k, z in mine]}
            store.put(base + f"parts/{shard}.json", json.dumps(part, separators=(',', ':')),
                      'application/json', CACHE_IMMUTABLE)
            log(f"  saved piece {shard + 1}/{of} of F{w['fhr']:02d}")
        except Exception:
            log(f"  F{w['fhr']:02d} failed:\n{traceback.format_exc()}")
    log(f"done in {time.perf_counter() - started:.0f}s")


def run_fc_finish(store, plan, of):
    """Merge each forecast hour's pieces, publish forecasts.json, remove forecast hours no longer needed."""
    old = store.get_json('forecasts.json') or {}
    sets = {(s['run'], s['fhr']): s for s in old.get('sets', [])}
    for w in plan['todo']:
        base = f"fc/{w['run']}/{w['version']}/"
        parts = [p for p in (store.get_json(k) for k in sorted(store.list(base + 'parts/'))) if p]
        if not parts:
            log(f"F{w['fhr']:02d}: no pieces were drawn; not published")
            continue
        if len(parts) < of and (w['run'], w['fhr']) in sets:
            log(f"F{w['fhr']:02d}: pieces missing; keeping the version already online")
            continue
        index = {'areas': {}}
        for p in parts:
            index['areas'].update(p['index'])
        store.put(base + 'index.json', json.dumps(index, separators=(',', ':')), 'application/json', CACHE_IMMUTABLE)
        sets[(w['run'], w['fhr'])] = {'id': w['id'], 'valid': w['valid'], 'run': w['run'], 'fhr': w['fhr'],
                                      'type': 'forecast', 'path': base,
                                      'rendered': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}
        if len(parts) < of:
            sets[(w['run'], w['fhr'])]['partial'] = True     # the next forecast run draws it again
        n = sum(len(a['maps']) for a in index['areas'].values())
        log(f"HRRR {w['run'][-2:]}Z F{w['fhr']:02d} (valid {w['id'][-2:]}Z): published {n} maps for "
            f"{len(index['areas'])} areas")
    # keep the newest FC_KEEP_RUNS runs, and only hours after the latest analysis
    latest = (((store.get_json('manifest.json') or {}).get('hours') or [{}])[0]).get('id', '')
    runs = sorted({s['run'] for s in sets.values()}, reverse=True)[:FC_KEEP_RUNS]
    kept = sorted((s for s in sets.values() if s['run'] in runs and s['id'] > latest),
                  key=lambda s: (s['id'], s['run']))
    store.put('forecasts.json', json.dumps({'version': 1, 'updated': datetime.now(timezone.utc).strftime(
        '%Y-%m-%dT%H:%M:%SZ'), 'sets': kept}, indent=1), 'application/json', CACHE_NONE)
    log('forecast hours online: ' + (', '.join(f"{s['id'][-2:]}Z (HRRR {s['run'][-2:]}Z F{s['fhr']:02d})"
                                               for s in kept) or 'none'))
    keep = [s['path'] for s in kept]
    stale = [k for k in store.list('fc/') if not any(k.startswith(p) for p in keep)]
    if stale:
        store.delete(stale)
        log(f"removed {len(stale)} old forecast files")


# ------------------------------------------------------------------------------------------
# FINISH: merge the pieces, publish, clean up
# ------------------------------------------------------------------------------------------
def run_finish(store, plan, of):
    old = store.get_json('manifest.json') or {}
    have = {h['id']: h for h in old.get('hours', [])}
    wanted_ids = {w['id'] for w in plan['wanted']}
    hours = {i: h for i, h in have.items() if i in wanted_ids}
    areas = {a['slug']: a for a in old.get('areas', [])}
    overlays = dict(old.get('overlays', {}))
    categories = old.get('categories')

    for w in plan['todo']:
        base = f"maps/{w['id']}/{w['version']}/"
        parts = [store.get_json(k) for k in sorted(store.list(base + 'parts/'))]
        parts = [p for p in parts if p]
        if not parts:
            log(f"{w['id']}: no pieces were drawn; not published")
            continue
        if len(parts) < of:
            missing = sorted(set(range(of)) - {p['shard'] for p in parts})
            if w['id'] in hours:
                log(f"{w['id']}: pieces {', '.join(str(m + 1) for m in missing)} missing; keeping the version "
                    f"already online ({hours[w['id']]['type']})")
                continue
            log(f"{w['id']}: pieces {', '.join(str(m + 1) for m in missing)} missing; publishing the rest")
        index = {'areas': {}}
        for p in parts:
            index['areas'].update(p['index'])
            overlays.update(p.get('overlays') or {})
            categories = p.get('categories') or categories
            for a in p['areas']:
                areas[a['slug']] = a
        store.put(base + 'index.json', json.dumps(index, separators=(',', ':')), 'application/json',
                  CACHE_IMMUTABLE)
        n = sum(len(a['maps']) for a in index['areas'].values())
        hours[w['id']] = {'id': w['id'], 'valid': w['valid'], 'type': w['type'], 'path': base,
                          'rendered': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}
        if len(parts) < of:
            hours[w['id']]['partial'] = True      # the next run draws this hour again
        log(f"{w['id']}: published {n} maps for {len(index['areas'])} areas")

    if not categories:
        log('nothing published yet')
        return
    try:
        run_data_check(store, hours)
    except Exception:
        log(f"data check failed (publishing anyway):\n{traceback.format_exc()}")
    manifest = {
        'version': 2,
        'updated': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'categories': categories,
        'areas': sorted(areas.values(), key=lambda a: a.get('order', 10_000)),
        'overlays': {s: k for s, k in overlays.items() if s in areas},
        'skip_notes': {'Hodographs|CONUS': 'Hodographs are only available in Regional and CWA views.'},
        'hours': sorted(hours.values(), key=lambda h: h['id'], reverse=True),
    }
    store.put('manifest.json', json.dumps(manifest, indent=1), 'application/json', CACHE_NONE)
    prune(store, manifest)


def prune(store, manifest):
    keep_prefixes = [h['path'] for h in manifest['hours']]
    keep_overlays = set(manifest.get('overlays', {}).values())
    stale = [k for k in store.list('maps/') if not any(k.startswith(p) for p in keep_prefixes)]
    stale += [k for k in store.list('overlays/') if k not in keep_overlays]
    if stale:
        store.delete(stale)
        log(f"removed {len(stale)} old files")


# ------------------------------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', nargs='?', default='all', choices=['all', 'plan', 'shard', 'finish'])
    ap.add_argument('--out', help='write to this folder instead of S3')
    ap.add_argument('--hours', type=int, default=KEEP_HOURS, help='analysis hours to keep (default 7)')
    ap.add_argument('--areas', help='comma list of area slugs/labels to draw (testing)')
    ap.add_argument('--params', help='comma list of parameter names to draw (testing)')
    ap.add_argument('--workers', type=int, default=os.cpu_count() or 2)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--of', type=int, default=SHARDS)
    ap.add_argument('--force', action='store_true', help='redraw every hour, even if up to date')
    ap.add_argument('--forecast', action='store_true', help='HRRR forecast hours instead of analysis hours')
    args = ap.parse_args()
    store = open_store(args)
    only_areas = set(args.areas.split(',')) if args.areas else None
    only_params = set(p.strip() for p in args.params.split(',')) if args.params else None

    if args.step == 'plan':
        if args.forecast:
            plan = make_fc_plan(store, args.force)
            lines = [f"plan={json.dumps(plan, separators=(',', ':'))}",
                     f"has_work={'true' if plan['todo'] else 'false'}",
                     f"shards={json.dumps(list(range(FC_SHARDS)))}", f"of={FC_SHARDS}"]
        else:
            plan = make_plan(store, args.hours, args.force)
            fc_due = False
            if FORECAST:       # a new HRRR run to draw? (render.yml then starts render-forecast.yml)
                try:
                    fc_due = bool(make_fc_plan(store)['todo'])
                except Exception as e:
                    log(f"forecast check failed: {e}")
            lines = [f"plan={json.dumps(plan, separators=(',', ':'))}",
                     f"has_work={'true' if plan['todo'] else 'false'}",
                     f"shards={json.dumps(list(range(SHARDS)))}", f"of={SHARDS}",
                     f"fc_due={'true' if fc_due else 'false'}"]
        out = os.environ.get('GITHUB_OUTPUT')
        if out:
            with open(out, 'a') as f:
                f.write('\n'.join(lines) + '\n')
        else:
            print('\n'.join(lines))
        return
    if args.step in ('shard', 'finish'):
        plan = json.loads(os.environ['PLAN'])
        if args.step == 'shard':
            (run_fc_shard if args.forecast else run_shard)(store, plan, args.shard, args.of, args.workers,
                                                           only_areas, only_params)
        else:
            (run_fc_finish if args.forecast else run_finish)(store, plan, args.of)
        return
    # 'all': every step on this machine (local testing)
    if args.forecast:
        plan = make_fc_plan(store, args.force)
        run_fc_shard(store, plan, 0, 1, args.workers, only_areas, only_params)
        run_fc_finish(store, plan, 1)
        return
    plan = make_plan(store, args.hours, args.force, max_hours=args.hours)
    run_shard(store, plan, 0, 1, args.workers, only_areas, only_params)
    run_finish(store, plan, 1)


if __name__ == '__main__':
    main()
