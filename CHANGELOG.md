# Changelog

Notable changes to the SPC Mesoanalysis viewer (the page in `docs/`) and the maps it shows (`meso_core.py`, `render_hourly.py`), newest first. Dates are Mountain Time. The short codes in parentheses are the commits; `git show <code>` gives the details.

When you change something, add a line under today's date: **Added** for new maps or features, **Changed** for things that work differently, **Fixed** for bugs.

## 2026-12-19

### Fixed (code review: 12d098c, 05d1722, 53fd13c, 43425bf)
A review found that many composite maps didn't use SPC's formulas. Where SPC's analysis file doesn't carry a value (and on HRRR forecast hours, for all of them), the code had stand-in formulas that were rough guesses. Each is now SPC's or SHARPpy's definition (SHARPpy is the sounding code behind SPC's own), checked against SPC's values in the analysis file where it has them.
- **Unit guesses.** Units came from each view's values, so the same field could come out in different units in different areas: precipitable water over northern New England showed 22–24 "inches", and on some views the conditional tornado probability and the SARS percentages were 100x too big. Units now come from the file's units only. SPC's file calls SHIP `shp` and the 100 mb mean mixing ratio `mixr_mean_100hPa`; the code was looking for other names, so it used its stand-ins on every analysis hour. It now reads both.
- **Composites now computed to their published definitions:** derecho composite (the shear and mean-wind terms are in knots, so it was about 3x too low); EHI (from MLCAPE); supercell composite (effective shear term at most 1); SHIP (SHARPpy's, with SPC's correction); LHP; conditional sigtor probability (Togstad et al. 2011; equation 2 uses 0–1 km shear, not SRH, and the title now says so); non-supercell tornado parameter; violent tornado parameter; ESP; BRN; MCS maintenance probability; microburst composite; snow squall parameter; 0–3 km MLCAPE (it counted warm air below the LCL); DCAPE. The SARS maps now use the actual SARS analog method with SHARPpy's sounding database (`data/sars_hail.txt`, BSD license). Where SPC's file has the value, the formulas reproduce it: SCP, STP, SHIP, DCP and EHI exactly, snow squall to within 1%.
- **SARS Sig. Hail Percentage** shows only the significant-hail percentage, as lines and shading. SARS has no "base hail percentage", so those lines were made up.
- **Precipitation type** now uses the Bourgouin energy method (NCEP's version). The old rule had a gap between 0 and 0.5 °C and only gave rain, snow, sleet or freezing rain.
- **HRRR forecast hours** no longer use HRRR's own CAPE, CIN, storm motion and SRH, which ran well below SPC's at the same time (SB and MU CAPE about 0.6x, effective SRH about 0.2x). They are now computed from the HRRR soundings the way SPC does it: SB, 100 mb mixed-layer and most-unstable CAPE and CIN; the effective inflow layer, with its top and bottom found between pressure levels; Bunkers storm motion from the 0–6 km wind, as in SPC's file; SRH with that motion; DCAPE. Effective SRH is taken over at least the lowest 500 m of the inflow layer, which is how SPC's own values behave when the layer is shallow. The mixed-layer CAPE map's "[HRRR 90mb mixed layer]" note is gone.

### Changed (code review)
- **Smoothing.** On the CAPE & CIN maps the CAPE and CIN are smoothed before the CONUS and region views are thinned. The smoothing width is the same as before, but small CAPE maxima no longer come and go between hours. The lapse-rate and LCL maps are smoothed by distance (6 km for an office, 18 km for CONUS), not by a fixed 6 km. On the 850mb Moisture Transport map, the height lines are smoothed 18–54 km and theta-e 12–36 km; both were 30–60 km, which blurred out fronts.
- **Wind barbs** on the surface and pressure-level maps are smoothed over a quarter of the barb spacing, so each barb shows the wind around it rather than a single 3-km point.
- **Data warnings** allow more change when the hours being compared are 2–3 hours apart.
- The renderer computes the profile quantities once per hour for the whole grid, and each area uses its slice.

### Fixed
- **CIN on the CAPE & CIN maps.** Areas with no CAPE counted as 0 J/kg of CIN when the map was smoothed, so the cap along the edge of the CAPE read too low, over the widest strip on Full CONUS. Those areas now count as missing. (0647241)

## 2026-12-17

### Changed
- Footer credit: "Created by Joe Worster" (no office name), and the contact address is now jworster17@gmail.com. Example bucket names in SETUP.md and config.js no longer start with "nws-slc".

## 2026-12-15

### Added
- **Phone layout.** On screens up to 640 px wide (phones held upright) the page puts the map first: a short header with a dark-mode button; a sector button and a map button; a one-line status; the map edge to edge right under them; the hour with back and forward buttons; Loop, GIF, Copy, Save and Draw as one row of big buttons; and the CWA and radar switches. The map button opens a list of every map by category, with a search box that also knows the usual short names (STP, SCP, SHIP, PWAT, MLCAPE, EBWD, DGZ, fgen and so on). Swiping the map left or right changes the hour (not while drawing or zoomed in). Tapping the status bar shows all of a long note. Wider screens, and phones turned sideways, keep the desktop layout. (80fcbcb, 5a582eb)

### Fixed
- When an hour has no map for the chosen area or parameter, the page now shows only the note; before, the last map stayed on screen beside it. (80fcbcb)

### Changed
- **Bigger maps on screen.** On a desktop window the map is about 30% wider and taller (CONUS at 1500×950: 957×529 px, up from 742×410). The header, tabs, status bar and toolbar are slimmer, and the title printed at the top of each image is hidden on screen, with the same title shown as one line of page text above the map. Downloads, copies and GIFs keep the full image with its title.
- **The map no longer moves between hours.** The forecast note and the data warning now appear in the status bar, which turns blue on a forecast hour and yellow on an hour with a data warning, instead of adding a row above the map.
- **Copy map and Download are buttons** in the toolbar next to Create GIF (they were links at the bottom of the page). Copy link to this view stays at the bottom. (4c61a20)

### Added
- **HRRR forecast hours.** The time slider now runs three hours past the latest analysis into a shaded, blue forecast section (+1h, +2h, +3h), with HRRR forecast maps of every parameter for every area. On a forecast hour the slider turns blue, the readout names the HRRR run and forecast hour, a note says it's a forecast and not an analysis, and the radar switch is off. Loop and GIFs run from the analysis hours into the forecast hours. Each new HRRR run's 2–4 h forecasts are drawn by a second workflow (`render-forecast.yml`, started by the analysis plan) on 8 machines alongside the analysis maps, so analysis hours aren't delayed. About $1.50 a month more on AWS; GitHub stays free. (c7d0886)

### Changed
- On phones, the slider's tick labels show just the hour ("20Z").
- When a new hour arrives while you're looking at an older one, the page stays on the hour you were looking at.

### Fixed
- Tornadic 0–1km EHI, Tornadic Tilting & Stretching and Prob EF0+/EF2+/EF4+ now work on HRRR forecast data (they compute 0–3 km MLCAPE and effective-layer STP when the file doesn't include them).

## 2026-12-14

### Added
- **Show radar** switch: MRMS composite reflectivity at each map's analysis hour (the file closest to the top of the hour), under the map's contours, barbs and state/county lines, as on SPC's page. Off by default; the link remembers it; Copy map, Download and GIFs include it; a color key shows the radar time. Hours drawn before today have no radar and say so.

### Changed
- **Fixed map layout and short titles.** Every map of an area is now the same size, with the map in the same place, so switching parameters no longer moves or resizes the map (before, long titles and legends widened some images and shrank the map by up to a quarter). The title is the map's menu name, with the area and hour under it. What the lines, shading, hatching and barbs show is now one short key line under the map. Color keys sit in a fixed band under the map. Text that doesn't fit gets smaller, then wraps, instead of widening the image. A small "SPC SFCOA-HRRR · V2 MesoAnalysis" credit sits in the bottom-right corner. The sizes are set in `meso_core.py` (`TITLE_BAND_IN`, `LEGEND_BAND_IN` and nearby); the key lines are `MAP_KEYS`. Hours drawn before this change keep the old layout until they age out. (14b7378)
- **Sfc-1km SRH & Inflow Base** now draws the effective inflow base, as its name says, and **Sfc-3km SRH** shows it too: hatched in reds by height (m AGL), the same as on the Effective and Sfc-500m SRH maps. (26ed688)
- **Sfc-3km SRH** is renamed **Sfc-3km SRH & Inflow Base**, like the other SRH maps. Hours drawn before the rename still show under the new name (`PARAM_RENAMES` in `docs/index.html`). (4f9ba1d)
- The radar color key sits under the map, so switching radar on or off no longer changes the map's size.
- Each map now also gets a transparent "lines layer" (its line work alone), which the page stacks over the radar. It's only downloaded while radar is on. Drawing takes roughly a third longer and stored map data about doubles; set `RADAR = False` in `render_hourly.py` to turn both off.

### Fixed
- **The data warning never ran on the live site.** The publish step didn't install numpy, which the check needs, so since it was added on Dec 11 every hour was published unchecked (the error was logged and skipped). Found while confirming today's map changes. (2736863)

## 2026-12-11

### Added
- **Data warning on bad analysis hours.** Each hour's surface analysis is compared with the hours around it. If the 2-m temperature or dewpoint over the open ocean shifts more than 3°C, or a quarter of the map changes more than 5°C, the viewer shows a yellow warning above the map and marks the hour ⚠ on the slider. Prompted by SPC's 17Z analysis today, which came out about 7.5°C too cold everywhere and emptied the Snow Squall Parameter map. The thresholds are the `DQ_` settings in `render_hourly.py`. (362e442)
- **850–700mb and 700–500mb EPVg** (Winter Weather): geostrophic equivalent potential vorticity of the layer (color fill), frontogenesis at the layer's base (red), and layer RH ≥ 80% (hatched). SPC's versions use 800–750 and 650–500 mb; our data has 925/850/700/500/250 mb only. Gray where the layer's base is below the ground. (6bfb617)
- **Layer frontogenesis** (Upper Air): Sfc–925, 925–850, 850–700 and 700–500 mb. Sfc–925 stands in for SPC's 1000–925 mb, since our data has no 1000 mb level. (6cee9d2)

### Changed
- The EPVg maps use SPC's color steps and colors (−3/−2/−1/0/+1 PVU), so a color means the same value on both sites. Checked against SPC's own layers computed from the same HRRR analysis: correlation 0.93–0.97, values within about 10%. (bed9e16)

## 2026-12-10

### Added
- **Click-to-open parameter tabs** in SPC's order, replacing the SPC Menu and Parameter dropdowns. Long lists open in columns, the tab holding the map on screen is underlined, and that map is highlighted in its list. The Beta menu moved to the end, as on SPC's page. (20b9f67)
- **Change Sector panel**: Full CONUS, the 7 regional views, and a map of the 116 forecast offices colored by NWS region. Hover over an office to see its name, click to open it. The header shows the sector with the office's city. (20b9f67)
- Footer credit and contact lines. (2f4436f)

### Changed
- Removed the Check Now button; the page checks for new hours on its own. (a1425e8)
- Removed the footer link to the old Streamlit page. (2f4436f)

### Fixed
- **Dendritic Growth Layer Depth & RH**: the lines no longer break into pieces over the West. Each profile now starts at the ground, the mean RH is averaged through the whole layer, and ground colder than −17°C gives a depth of 0. (13fa3d2)
- The storm-relative wind layer fallback no longer picks a below-ground (blank) level. (13fa3d2)
- LWX now lights up with the Northeast regional view on the sector map. Reported by Scott Thomas. (b152706)

## 2026-12-09

### Added
- **Beta menu**: SHERBE, Tornadic 0–1km EHI, Tornadic Tilting & Stretching, and Prob EF0+/EF2+/EF4+ (given a right-moving supercell), from SPC's published formulas. (3b74b22)
- The hour slider keeps 7 hours (−6h to Latest). (a9734d9)

### Changed
- The winter maps (Lake Effect Snow 1 and 2, Dendritic Growth Layer) use the same distance-based smoothing as the other maps. (67b885f)
- The page preloads only the hours next to the one shown, and checks for new hours only while its tab is visible. (a9734d9)

### Fixed
- SHERBE contours close: blank effective shear and CIN count as 0, as on SPC's maps. (dc9cfaa)

## 2026-11-30

### Added
- **Drawing and annotation tools** (Draw button or D): pen, fronts and boundaries, H/L, area outlines and text boxes. Drawings are saved in the browser and included in downloads and GIFs. (2cb409a)
- "Copy map" link and Ctrl+C: copies the map with its drawings. (1fb79bb)
- Dark mode toggle; the maps stay as drawn. (f8d0a47)
- 850mb Moisture Transport map (Heavy Rainfall), SPC style. (f23f6cf)
- Each hour is drawn again when SPC posts its final analysis (`REDRAW_FINAL` in `render_hourly.py`). (e9e1a44)
- Option B preview page at `/b/`, with maps drawn in the browser (experimental). (fff0bdd)

### Changed
- Smoother Precipitable Water map. (f23f6cf)
- Removed the combined "Precipitable Water & 850mb Moisture Transport" map; the separate maps replace it. (acc6b68)

### Fixed
- Office and region maps were being computed on the whole CONUS grid (the data's 0–360° longitudes never matched the areas' −180–180°), so barb spacing, "H" labels and hodograph points were wrong on sector maps. (4669660)

### Start
- Repository created from the existing app. (edfbdb3)
