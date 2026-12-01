# Option B: draw the maps in the browser

Status: planned (Nov 30, 2026). Option A (`render_hourly.py` + `.github/workflows/render.yml`, pictures drawn on
GitHub) keeps running and serving the site until B matches it map for map. Nothing in this plan touches A.

## Why

Option A pre-draws ~8,700 matplotlib pictures per hour (64 maps x 124 areas). Even split over 12 GitHub machines,
new hours land 15-25 min after SPC posts them. Other mesoanalysis sites are current within minutes because GitHub
only computes numbers and the browser draws. Goal for B: **a new hour online ~3-5 min after SPC posts it.**

## Requirements from the user (Joseph Worster, NWS SLC)

- **Same fixed views as today** (Full CONUS, 7 regions, every CONUS office); **no panning**. Each image must stay over
  the same area. Same menus, slider, Loop, Create GIF, CWA toggle, link-to-view as `docs/index.html`.
- **Same look as today's maps**: SPC colors, contour levels, barbs, smoothing. The science in `meso_core.py`
  (derived fields, effective layer, composites, the km-based smoothing we tuned) must be reused, not rewritten.
- All maps eventually ("I need all the maps we can get"). Analysis hours only (Latest + 3 past) for now.
- **Test areas first: SLC and its neighbors** SLC, GJT, PIH, BOI, LKN, VEF, FGZ, RIW.
- Free GitHub (public repo, org `WorstWX`), existing S3 bucket `worstwx-mesoanalysis` (us-east-2) with secrets
  `AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY` and variables `S3_BUCKET`/`AWS_REGION` already set.
  CloudFront may be in front of the bucket (see `docs/config.js` `DATA_URL`).
- The user uploads through GitHub's web UI and is new to AWS: explain any setup step click by click.

## Approach: record the drawing, replay it in the browser

Instead of rewriting 21 drawing types in JavaScript, keep `_draw_map_png` as the single source of truth:

1. **Record (GitHub, `export_hourly.py`)**: run `meso_core._draw_map_png(path, param, area, show_cwa=False)` with the
   real cartopy axes, but with the drawing methods replaced by recorders (`ax.contourf`, `ax.contour`, `ax.clabel`,
   `ax.barbs`, `ax.quiver`, `ax.scatter`, `ax.text`, `ax.plot`, `ax.fill*`, `ax.pcolormesh`, `ax.add_geometries`,
   `fig.colorbar`, `ax.set_title`, and `fig.savefig` -> no-op). Each recorded op keeps its arrays and style
   (levels, colors, linewidths, hatches, zorder, alpha, transform). Matplotlib's contour computation and PNG
   rendering - the slow part - never run. Base-map layers (ocean, counties, states, coast, lakes, CWA) are drawn once
   per area as transparent PNGs (as `render_overlay` already does for CWA) and placed by zorder.
2. **Data**: the grids are on the HRRR Lambert grid already in projected meters, so the browser maps them to pixels
   linearly (no map projection code in JS). Store per op: grid origin/spacing + values as float16 or scaled uint16,
   gzip-compressed (browser: `DecompressionStream('gzip')`). Bundle per area per hour + index with byte offsets,
   same layout and range-request trick as A (`maps/<hour>/<ver>/...`), under a separate prefix `b/` in the bucket.
3. **Replay (browser, `docs/b/index.html`)**: canvas at the map-frame size; draw ops in zorder order with a small
   set of primitives: filled contours (vendored `d3-contour`, no CDN), contour lines + labels, wind barbs (port of
   matplotlib's barb glyph), hatching (canvas patterns), text, markers; colorbar and title in HTML/canvas.
4. **Check**: for each map, compare the B rendering with A's picture for the same hour/area side by side
   (headless Chromium screenshot vs A's PNG); iterate with the user until they match.

Open question to measure first: cost per recorded map (data + field math + smoothing, no rendering). If 124 areas x
64 maps is still too slow on one machine, record once per *view kind* (CONUS / region / office smoothing differ via
`_sigma_pts`) on the full grid and let the browser crop, or keep A's shard split for the export.

## Stages

1. **Spike** (branch `option-b`): `export_hourly.py` + `.github/workflows/export-b.yml` (workflow_dispatch only)
   for the 8 test areas and ~6 maps covering the commonest drawing types (`composite_index`: STP, SCP; `shear`:
   effective bulk shear; `cape_cin`: SBCAPE; `upper_air`: 500 mb; `sfc_composite`: surface map). Measure timing.
   The workflow also commits a small sample to branch `b-samples` so the dev session can test the viewer offline.
2. Remaining common types (`composite_index` 23 maps, `shear` 8, `upper_air` 4, `esrh_composite` 4 = 38 of 64), then
   all areas.
3. One-off types (`winter_ptype`, `les1/2`, `dgz_composite`, `pres_change`, `level_diag`, ...) and `hodograph`.
   Until each is done, the B page falls back to A's picture for that map.
4. Switch: cron-job.org triggers `export-b.yml`; turn A's drawing off; B page becomes `docs/index.html`.

Drawing types in use (from `PARAMETERS[*]['plot_type']`): composite_index 23, shear 8, upper_air 4,
esrh_composite 4, cape_cin 3, custom_contour 3, moisture_field 3, level_diag 3, and one each of contour,
sfc_composite, composite, filled, theta_e_composite, moisture_convergence, vort_mlcape3, winter_ptype, les1, les2,
dgz_composite, pres_change, hodograph.

## Stage 1 results (spike, Dec 1, 2026; branch `option-b`)

Built: `export_hourly.py` (recorder + exporter), `.github/workflows/export-b.yml`, `docs/b/` (viewer `index.html`,
`replay.js`, DejaVu Sans subsets), `tools/` (local self-test, A/B comparison, viewer smoke test). Option A's files
and `main` are unchanged. No AWS or GitHub setup was needed: the existing keys, bucket policy and CORS cover `b/`.

How the recording works: `_draw_map_png` runs unchanged with a recording `Figure`; contour/contourf/clabel/barbs/
add_feature are stubbed on the map axes only. For each call a tiny real matplotlib object (2x2 data) resolves
colors, line widths, dashes, hatches and z-order exactly as A gets them. Title and color bars are real
matplotlib objects; their final positions (and every text glyph's position) are measured without rendering.
The browser draws: fills and hatches per pixel with contourpy's cell geometry (incl. corner masking), contour
lines traced exactly like contourpy mpl2014 (same vertices, direction, start points, order -- checked
vertex for vertex), matplotlib's label placement ported (in the screen space matplotlib had at `clabel()` time),
barbs ported from `quiver.Barbs`, dashes restarted at the picture edge like Agg. Base map and CWA outlines are
transparent PNG layers drawn once per area and frame size (`b/layers/`, reused every hour).

Measured on GitHub (4-core runner), 6 maps (STP eff, SCP, eff. bulk shear, SBCAPE, 500 mb, sfc composite):

| run | B record per map (median / max) | B data per map (median) | A draw per map (median / max) |
|---|---|---|---|
| 8 offices, meso_core as is | 0.73 s / 3.2 s | 1,219 KB | 2.5 s / 13.9 s |
| 8 offices, `--fix-lon` (see below) | 0.28 s / 1.2 s | 108 KB | 0.86 s / 7.2 s |
| CONUS + Southwest region, `--fix-lon` | 0.41 s / 1.9 s | 100 KB | 1.4 s / 9.5 s |

48 office maps: B 9 s wall clock (with the fix) vs A 19 s; CONUS's base layer took 53 s once (cached after).
Every B page has exactly A's pixel size (66 of 66). Pixels differing by more than 100/255 from A's picture:
median 0.6-1.0%, max 1.8%. Browser draw time 5-530 ms per map (up to 2.2 s with full-grid records).

**Pre-existing issue found in meso_core (affects A and the Streamlit app):** the SFCOA file's longitudes are
0..360 (225.9 to 299.1), so `_domain_slices` and the crop in `_draw_map_png` (written for -180..180) never find
the area. Every office and region map is computed and contoured on the whole CONUS grid; barbs are spaced for
the whole grid (e.g. one barb on SLC's effective-shear map); "H" maximum labels never appear. A one-line fix in
`get_cached_dataset_and_grid` (after reading `lons`: `lons = np.where(lons > 180, lons - 360, lons)`) restores
the intended crop; the spike's `--fix-lon` switch applied exactly that inside the exporter's own process. B needs
it to be practical (records ~10x smaller, ~3x faster), and it makes A ~3x faster too. **Applied on main
Nov 30, 2026 (commit 4669660)** with the owner's OK, along with `docs/b/` (the B preview at /b/).

Known differences B vs A (stage 2 work): a contour label sometimes sits at another spot on the same line
(matplotlib picks the straightest stretch; near-ties flip on tiny numeric differences); CIN fills next to
missing data come out ~1 px smaller around their rim (grid geometry matches contourpy exactly; cause not
found yet); CWA outlines are drawn at their matplotlib z-order (under the fields, like the Streamlit app)
instead of on top. Unsupported calls (quiver, streamplot, plot, patches, legends -> hodographs, streamline
maps) mark the record and the B page shows A's picture for that map.

Answer to the open question: recording is ~3x cheaper than drawing, but 124 areas x 64 maps (~8,000 maps,
~40 min of CPU at 0.3 s) is still too much for one machine within 3-5 min: keep A's shard split for the export.
Data: ~100 KB per map (A's PNG ~45 KB); fields shared between maps can be stored once per bundle (stage 2).
