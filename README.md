# CWA-Based MesoViewer

A Streamlit web app that plots SPC SFCOA-HRRR mesoanalysis fields for any NWS CWA or the full CONUS.
Data is pulled live from NOMADS (`spc_post/prod/.../sfcoa-hrrr/`) and refreshed every 5 minutes.

## Files

| File | What it is |
|---|---|
| `meso_core.py` | All data access, calculations and map drawing (shared by both versions) |
| `app.py` | The Streamlit page: menus, slider, GIF dialog. Imports `meso_core.py` |
| `render_hourly.py` | Static version: draws every map each hour on GitHub Actions and uploads to S3 |
| `docs/` | Static version: the viewer page served by GitHub Pages (`config.js` holds its settings) |
| `.github/workflows/render.yml` | Static version: the GitHub Actions job |
| `.github/workflows/render-forecast.yml` | Static version: the HRRR forecast hours (started by `render.yml`) |
| `requirements.txt` | Python packages the host installs |
| `SETUP.md` | How to set up the static version (S3, GitHub Pages, cron-job.org) |
| `HOSTING_NOTES.md` | Streamlit Community Cloud workarounds and what to undo on a real host |
| `CHANGELOG.md` | What changed and when (newest first) |

## Deploy on Streamlit Community Cloud (free)

1. Create a new GitHub repository and upload these three files to it (README optional).
2. Sign in to Streamlit Community Cloud with your GitHub account.
3. Create a new app and point it at the repository, branch `main`, main file `app.py`.
4. In the advanced settings, choose Python 3.12 (or the newest version offered).
5. Deploy. The first build takes several minutes while cartopy, MetPy and the rest install.

The app gets an address like `your-app-name.streamlit.app`.

## Embedding in a Google Site

In Google Sites, use **Insert → Embed → By URL** with the app address plus `?embed=true`,
for example `https://your-app-name.streamlit.app/?embed=true`. The app itself stays public.

## Watching memory

Under the map, the app shows its current memory, its peak memory since startup, and the size of
the data files on disk. If the peak gets close to the host's limit, the easiest settings to lower
are near the top of `app.py`:

- `MAX_PAST_HOURS` (currently 3): how many past analyses the slider offers
- `RENDER_DPI` (currently 150): image sharpness; lower means smaller images
- `STRIP_MAX_POINTS` (currently 60,000): size of the row strips used for 3D calculations
