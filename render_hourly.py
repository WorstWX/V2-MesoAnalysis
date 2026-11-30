"""Hourly static renderer for the CWA-Based MesoViewer.

Runs on GitHub Actions (see .github/workflows/render.yml). For every new SPC SFCOA-HRRR analysis hour it
draws every map for Full CONUS, the 7 regions and the offices in WFOS with the same code as the Streamlit
app (meso_core.py), then uploads them to S3 for the static viewer in docs/.

Storage layout (one bundle file per area per hour keeps S3 upload requests ~1,200x lower than one file
per map; the viewer reads single maps out of a bundle with HTTP range requests):

    manifest.json                          hours, menus, areas, overlay files   (no-cache)
    maps/<YYYYMMDDHH>/<ver>/index.json     byte offsets + map-frame box of every map in each bundle
    maps/<YYYYMMDDHH>/<ver>/<area>.bin     PNG maps of one area, back to back
    overlays/<area>-<hash>.png             transparent CWA outlines for the "Show CWA boundaries" toggle

Usage:
    python render_hourly.py                    # S3 (needs S3_BUCKET + AWS credentials in the environment)
    python render_hourly.py --out ./site_data  # write the same files to a folder instead (testing)
    python render_hourly.py --out ./t --hours 1 --areas SLC --params "Surface-based CAPE & CIN"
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
from datetime import datetime, timezone

os.environ.setdefault('MPLBACKEND', 'Agg')
# Outside `streamlit run`, Streamlit's cache decorators still work but log a warning on every call
logging.getLogger('streamlit').setLevel(logging.ERROR)

# ------------------------------------------------------------------------------------------
# SETTINGS
# ------------------------------------------------------------------------------------------
WFOS = ['SLC', 'GJT', 'PIH', 'BOI', 'LKN', 'VEF', 'FGZ', 'RIW']   # office views to pre-draw
KEEP_HOURS = 4            # Latest + 3 past (matches the Streamlit slider)
TIME_BUDGET_MIN = 45      # stop starting new hours after this long (workflow timeout is 58 min)
PNG_COLORS = 256          # palette size for PNG compression (maps use few colors; 256 is visually lossless)
ANA_RANK = {'firstguess': 0, 'prel': 1, 'final': 2}   # a 'final' analysis replaces an earlier one
SKIP = {('Hodographs', 'Full CONUS')}   # viewer shows a note instead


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


# ------------------------------------------------------------------------------------------
# AREAS AND MENUS
# ------------------------------------------------------------------------------------------
def build_areas(core, only=None):
    """[(slug, label, kind, zoom_slug)] in menu order: CONUS, regions, offices."""
    areas = [('CONUS', 'Full CONUS', 'conus', None)]
    region_slug = {}
    for name in core.REGIONS:
        slug = 'R-' + re.sub(r'[^A-Za-z0-9]+', '-', name).strip('-')
        label = core.region_label(name)
        region_slug[label] = slug
        areas.append((slug, label, 'region', None))
    for wfo_id in WFOS:
        label = next((k for k in core.WFO_DOMAINS if k.split(' ')[0] == wfo_id), None)
        if label is None:
            log(f"WARNING: office {wfo_id} not found in the CWA shapefile; skipped")
            continue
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


def render_one(job):
    """job = (path, slug, label, param) -> (slug, param, png|None, box|None, size|None, error|None, seconds)"""
    path, slug, label, param = job
    core = _core()
    t0 = time.perf_counter()
    try:
        png, box = core._draw_map_png(path, param, label, show_cwa=False, return_box=True)
        png = shrink_png(png)
        from PIL import Image
        size = Image.open(io.BytesIO(png)).size
        return slug, param, png, [float(v) for v in box] if box else None, size, None, time.perf_counter() - t0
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


# ------------------------------------------------------------------------------------------
# ONE ANALYSIS HOUR
# ------------------------------------------------------------------------------------------
def render_hour(core, path, areas, tree, workers):
    """Draw every map for one SFCOA file. Returns {slug: {param: (png, box, size)}}, errors, first_sizes."""
    params = [p for c in tree for p in c['params']]
    jobs = [(path, slug, label, p) for slug, label, _, _ in areas for p in params
            if (p, label) not in SKIP]
    results, errors = {}, {}

    def keep(r):
        slug, param, png, box, size, err, secs = r
        if err:
            errors.setdefault(slug, {})[param] = err
            log(f"  FAILED {param} | {slug}: {err}")
        else:
            results.setdefault(slug, {})[param] = (png, box, size)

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
        # CONUS maps are the slowest, so they go first; maxtasksperchild re-forks from the warm parent
        ctx = mp.get_context('fork')
        with ctx.Pool(workers, maxtasksperchild=150) as pool:
            for i, r in enumerate(pool.imap_unordered(render_one, rest, chunksize=1), 1):
                keep(r)
                if i % 200 == 0:
                    log(f"  {i}/{len(rest)} maps ({time.perf_counter() - t1:.0f}s)")
    n = sum(len(v) for v in results.values())
    log(f"  drew {n} maps, {sum(len(v) for v in errors.values())} failed, {time.perf_counter() - t0:.0f}s total")
    return results, errors


def upload_hour(store, hour_id, version, results, errors, areas):
    base = f"maps/{hour_id}/{version}/"
    index = {'areas': {}}
    total = 0
    for slug, _, _, _ in areas:
        maps = results.get(slug, {})
        if not maps and not errors.get(slug):
            continue
        blob, entry, off = io.BytesIO(), {}, 0
        for param, (png, box, size) in maps.items():
            blob.write(png)
            entry[param] = [off, len(png)] + (box or [0, 0, 1, 1]) + list(size)
            off += len(png)
        if maps:
            store.put(base + f"{slug}.bin", blob.getvalue(), 'application/octet-stream', CACHE_IMMUTABLE)
        total += off
        index['areas'][slug] = {'file': f"{slug}.bin", 'maps': entry, 'errors': errors.get(slug, {})}
    store.put(base + 'index.json', json.dumps(index, separators=(',', ':')), 'application/json', CACHE_IMMUTABLE)
    log(f"  uploaded {total / 1e6:.1f} MB in {sum(1 for a in index['areas'].values() if a['maps'])} bundles")
    return base


def make_overlays(store, areas, results, existing):
    """CWA outline overlay per area, sized from that area's maps. Uploaded only when it changed."""
    out = {}
    for slug, label, _, _ in areas:
        maps = results.get(slug)
        if not maps:
            if slug in existing:
                out[slug] = existing[slug]
            continue
        _, box, size = next(iter(maps.values()))
        w, h = max(50, round(box[2] * size[0])), max(50, round(box[3] * size[1]))
        try:
            png = shrink_overlay(render_overlay(label, w, h))
        except Exception as e:
            log(f"  overlay {slug} failed: {e}")
            if slug in existing:
                out[slug] = existing[slug]
            continue
        key = f"overlays/{slug}-{hashlib.sha1(png).hexdigest()[:10]}.png"
        if existing.get(slug) != key:
            store.put(key, png, 'image/png', CACHE_IMMUTABLE)
        out[slug] = key
    return out


def shrink_overlay(png):
    from PIL import Image
    im = Image.open(io.BytesIO(png)).convert('RGBA')
    out = io.BytesIO()
    im.save(out, format='PNG', optimize=True)
    return out.getvalue()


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
    ap.add_argument('--out', help='write to this folder instead of S3')
    ap.add_argument('--hours', type=int, default=KEEP_HOURS, help='analysis hours to keep (default 4)')
    ap.add_argument('--areas', help='comma list of area slugs/labels to draw (testing)')
    ap.add_argument('--params', help='comma list of parameter names to draw (testing)')
    ap.add_argument('--workers', type=int, default=os.cpu_count() or 2)
    ap.add_argument('--force', action='store_true', help='redraw hours that are already up to date')
    args = ap.parse_args()

    started = time.perf_counter()
    if args.out:
        store = LocalStore(args.out)
    else:
        bucket = os.environ.get('S3_BUCKET')
        if not bucket:
            sys.exit('Set S3_BUCKET (or use --out DIR).')
        store = S3Store(bucket, os.environ.get('S3_PREFIX', ''))

    log('loading map code')
    core = _core()
    areas = build_areas(core, set(args.areas.split(',')) if args.areas else None)
    tree = menu_tree(core, set(p.strip() for p in args.params.split(',')) if args.params else None)
    if not areas or not tree:
        sys.exit('Nothing to draw (check --areas / --params).')

    runs, _, _ = core.list_available_runs()
    wanted = []
    for date_str, fname, cyc, atype in runs[:args.hours]:
        wanted.append({'id': f"{date_str}{cyc}", 'date_str': date_str, 'fname': fname, 'type': atype,
                       'valid': datetime.strptime(date_str + cyc, '%Y%m%d%H').strftime('%Y-%m-%d %H:00 UTC')})
    log('on NOMADS: ' + ', '.join(f"{w['id']} {w['type']}" for w in wanted))

    old = store.get_json('manifest.json') or {}
    have = {h['id']: h for h in old.get('hours', [])}
    hours = {w['id']: have[w['id']] for w in wanted if w['id'] in have}
    overlays = dict(old.get('overlays', {}))

    def write_manifest():
        m = {
            'version': 1,
            'updated': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
            'categories': tree,
            'areas': [{'slug': s, 'label': l, 'kind': k, 'zoom': z} for s, l, k, z in areas],
            'overlays': overlays,
            'skip_notes': {'Hodographs|CONUS': 'Hodographs are only available in Regional and CWA views.'},
            'hours': sorted(hours.values(), key=lambda h: h['id'], reverse=True),
        }
        store.put('manifest.json', json.dumps(m, indent=1), 'application/json', CACHE_NONE)
        return m

    todo = [w for w in wanted if args.force or w['id'] not in have
            or ANA_RANK.get(w['type'], 0) > ANA_RANK.get(have[w['id']].get('type'), 0)]
    if not todo:
        log('everything is up to date')
    for w in todo:   # newest first, so the latest hour is online as soon as possible
        if time.perf_counter() - started > TIME_BUDGET_MIN * 60:
            log(f"time budget reached; {w['id']} left for the next run")
            break
        log(f"hour {w['id']} ({w['type']})")
        try:
            path = core.fetch_run_file(w['date_str'], w['fname'])
            core.file_hours_before(path, 2)          # download it here, not in every worker
            core.get_cached_dataset_and_grid(path)    # load once; workers inherit it
            results, errors = render_hour(core, path, areas, tree, args.workers)
            if not results:
                log('  no maps drawn; not published')
                continue
            version = f"{w['type']}-{datetime.now(timezone.utc):%H%M%S}"
            base = upload_hour(store, w['id'], version, results, errors, areas)
            overlays = make_overlays(store, areas, results, overlays)
            hours[w['id']] = {'id': w['id'], 'valid': w['valid'], 'type': w['type'], 'path': base,
                              'rendered': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}
            write_manifest()
            log(f"  published {w['id']}")
        except Exception:
            log(f"  hour {w['id']} failed:\n{traceback.format_exc()}")

    manifest = write_manifest()
    prune(store, manifest)
    log(f"done in {time.perf_counter() - started:.0f}s")


if __name__ == '__main__':
    main()
