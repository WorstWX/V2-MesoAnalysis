# Setting up the static MesoViewer (GitHub Pages + AWS S3 + CloudFront)

Every hour, GitHub Actions draws every map with the same code as the Streamlit app. The maps go into an
AWS S3 bucket, and a static page on GitHub Pages shows them. Pages load at file-download speed, there
is no server to throttle, and any number of people can use it at once. The Streamlit app keeps
working alongside it.

```
cron-job.org ──every 10 min──▶ GitHub Actions: plan → 12 machines drawing → finish ──upload──▶ S3 bucket
                                      │ new HRRR run?                                              ▲
                                      └──▶ forecast maps: plan → 8 machines drawing → finish ──────┤
                                                                                                   │
              GitHub Pages: docs/index.html ◀── maps and manifest ── CloudFront (free 1 TB/month) ◀─┘
```

**What gets drawn:**
- Every parameter for Full CONUS, the 7 regions, and every CONUS forecast office (about 116). Alaska, Hawaii and Puerto Rico are left out because the HRRR mesoanalysis doesn't cover them.
- The Latest hour plus 6 past hours.
- The next 3 hours as HRRR forecasts (+1 to +3 h after the latest analysis), shaded blue at the right end of the time slider.
- The drawing is split across 12 GitHub machines working at the same time, each taking about 11 areas.

**When it's ready:**
- A new hour shows up roughly 20–30 minutes after SPC posts it.
- Each hour is drawn as soon as SPC posts it (the first guess, about 15–20 minutes after the hour), then drawn again when SPC posts the final version (about 50–60 minutes after the hour). Set `REDRAW_FINAL = False` to draw each hour only once.
- Forecast hours come from each new HRRR run (posted about 50 minutes after it starts). The plan step that runs every few minutes notices the new run and starts a second workflow, `render-forecast.yml`, which draws that run's 2-, 3- and 4-hour forecasts on 8 more machines in about 30 minutes, alongside the analysis maps, so an analysis hour never waits for them. By the time they're done, the next analysis is about out, and those three forecasts are its +1 to +3 h; until then the previous run's maps fill those hours. Forecast hours have no radar and no data check.
- Each hour is also checked against the hours around it. If SPC's surface analysis jumps away from them (2-m temperature or dewpoint over the open ocean shifting more than 3°C, or a quarter of the map changing more than 5°C in an hour), the viewer shows a yellow data warning on that hour and marks it on the slider. The thresholds are the `DQ_` settings in `render_hourly.py`; the run log says `DATA WARNING` when one is set.

**To change what's drawn:** edit the settings at the top of `render_hourly.py`:
- `WFOS`: `'ALL'`, or a list of offices such as `['SLC', 'GJT']`
- `SHARDS`: how many machines draw at once (up to 19)
- `KEEP_HOURS`: how many hours are kept
- `REDRAW_FINAL`: set to `False` to skip the second drawing of each hour (the final version), which halves the GitHub machine time
- `FORECAST`: set to `False` to stop drawing the HRRR forecast hours (`FC_HOURS`, `FC_SHARDS` and `FC_KEEP_RUNS` are next to it)
- `RADAR`: set to `False` to stop drawing the radar layer (MRMS composite reflectivity, for the viewer's "Show radar" switch) and the line-work layer each map gets so its lines can sit on top of the radar. Together they add roughly a third to drawing time and about double the stored map data (still cents a month).

**Expected cost:**
- AWS: about $3 a month that doesn't depend on use: about $2.50 of upload requests (analysis and forecast maps) and about 30 cents of storage (about 13 GB). Downloads depend on use: while the viewer reads straight from the S3 bucket (`DATA_URL` in `docs/config.js`), the first 100 GB a month are free and then it's $0.09 per GB, about $3 per 100,000 map views. Step 10 (CloudFront) raises the free amount to 1 TB, or with a flat-rate plan removes download charges altogether. A $5 budget alert is the safety net, but it only emails you; it doesn't stop charges.
- GitHub Actions: free, because the repository is public.

Steps 1–10 take about an hour. Placeholders used below:

| Placeholder | Replace with |
|---|---|
| `BUCKET` | your bucket name |
| `REGION` | the bucket's region, e.g. `us-east-1` |
| `REPO` | `V2-MesoAnalysis`, owned by the `WorstWX` organization |

---

## 1. Put the files in the GitHub repository

The upload adds these files:

| File | What it is |
|---|---|
| `meso_core.py` | **new**: all data and drawing code (moved out of app.py) |
| `app.py` | **replaced**: now only the Streamlit page; it imports meso_core.py |
| `render_hourly.py` | **new**: the hourly renderer |
| `docs/index.html`, `docs/config.js` | **new**: the static viewer |
| `docs/draw.js`, `docs/draw.css` | drawing and text-box tools on the viewer (saved in each browser) |
| `docs/offices.json`, `make_office_map.py` | the office outlines (colored by NWS region) on the viewer's **Change Sector** map. Built once from the NWS office-boundary file; rebuild only if the NWS changes the boundaries: `npm i -g mapshaper && pip install shapely && python make_office_map.py > docs/offices.json` |
| `.github/workflows/render.yml` | **new**: the GitHub Actions job |
| `SETUP.md`, `HOSTING_NOTES.md` | notes |

`requirements.txt` is unchanged.

1. Clear old copies out of Downloads, then unzip the package. This avoids renames like `app (1).py`.
2. In the repo, choose **Add file → Upload files**.
3. Drag in `meso_core.py`, `app.py`, `render_hourly.py`, `SETUP.md`, `HOSTING_NOTES.md`, `README.md` and the whole `docs` folder. Commit.
4. Create the workflow file by hand. The `.github` folder is hidden on most computers, so it's easier than uploading it.
   1. Choose **Add file → Create new file**.
   2. Type the name `.github/workflows/render.yml` (typing the slashes creates the folders).
   3. Paste in the contents of `render.yml` (top level of the package) and commit. Don't upload `render.yml` itself; it only works inside that folder.
5. **Reboot the Streamlit app** (Manage app → ⋮ → Reboot). Check that it still loads a map.
6. Make the repository public, if it isn't already. This is what makes Actions free.
   1. Go to **Settings → General**.
   2. In **Danger Zone**, choose **Change visibility → Public**.

## 2. Create the S3 bucket

1. Sign in to the AWS console and open **S3 → Create bucket**.
2. Fill in the basics:
   - **Bucket name:** something unique, e.g. `nws-slc-mesoviewer`. This is your `BUCKET`.
   - **Region:** `us-east-1` is fine. This is your `REGION`.
3. Set public access:
   1. **Uncheck** "Block all public access".
   2. Tick the box acknowledging the maps will be public.
4. Leave everything else as is and choose **Create bucket**.

## 3. Bucket settings

Open the bucket, then go to the **Permissions** tab.

**Bucket policy.** Choose **Edit**, paste this, change `BUCKET`, and save. Anyone can read the maps; only your renderer can write.

```json
{
  "Version": "2012-10-17",
  "Statement": [{
    "Sid": "PublicReadMaps",
    "Effect": "Allow",
    "Principal": "*",
    "Action": "s3:GetObject",
    "Resource": "arn:aws:s3:::BUCKET/*"
  }]
}
```

**Cross-origin resource sharing (CORS).** Choose **Edit**, paste this, and save. It lets the GitHub Pages site read the maps.

```json
[{
  "AllowedOrigins": ["https://worstwx.github.io"],
  "AllowedMethods": ["GET", "HEAD"],
  "AllowedHeaders": ["*"],
  "ExposeHeaders": ["Content-Range", "Content-Length", "ETag"],
  "MaxAgeSeconds": 3600
}]
```

**Lifecycle rule.** This is a safety net: the renderer already deletes old hours itself.
1. Go to the **Management** tab and choose **Create lifecycle rule**.
2. Set these values:
   - **Name:** `expire-old-maps`
   - **Scope:** "Limit the scope… using filters", prefix `maps/`
   - **Actions:** tick "Expire current versions of objects", with 3 days
3. Create the rule.

## 4. A login just for the renderer

1. Open **IAM → Users → Create user**.
   - **Name:** `mesoviewer-renderer`
   - Don't give it console access.
   - On the permissions page, choose **Attach policies directly**, attach nothing, and finish.
2. Open the new user and choose **Add permissions → Create inline policy → JSON**.
3. Paste this, change `BUCKET` in both places, and save it as `mesoviewer-bucket-only`:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {"Effect": "Allow", "Action": "s3:ListBucket", "Resource": "arn:aws:s3:::BUCKET"},
    {"Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject", "s3:DeleteObject"],
     "Resource": "arn:aws:s3:::BUCKET/*"}
  ]
}
```

4. Go to the **Security credentials** tab and choose **Create access key**.
   1. For the use case, choose "Application running outside AWS".
   2. Copy the **Access key ID** and the **Secret access key**. The secret is shown only once.
   3. Never put these keys in a file in the repo. They go only into GitHub's secret store in step 5.

5. Optional but recommended: set a budget alert.
   1. Go to **Billing → Budgets → Create budget**.
   2. Choose the template "Monthly cost budget" with $5 and your email.

## 5. Give GitHub the keys

In the repo, open **Settings → Secrets and variables → Actions**.

| Tab | Name | Value |
|---|---|---|
| Secrets → New repository secret | `AWS_ACCESS_KEY_ID` | the access key ID |
| Secrets → New repository secret | `AWS_SECRET_ACCESS_KEY` | the secret access key |
| Variables → New repository variable | `S3_BUCKET` | `BUCKET` |
| Variables → New repository variable | `AWS_REGION` | `REGION` |

## 6. Point the viewer at the bucket

1. In the repo, open `docs/config.js` and choose the pencil icon to edit it.
2. Change the `DATA_URL` line to the following, then commit:

```js
DATA_URL: "https://BUCKET.s3.REGION.amazonaws.com/",
```

`DEFAULT_AREA` sets what opens first. `"CONUS"` is the default; change it to `"SLC"` to open on SLC.

## 7. First run

1. Open **Actions → Render maps → Run workflow → Run workflow**.
2. Open the run to watch the log:
   - In each **draw** job, lines like `warm-up: 11 maps…` and `drew 737 maps` mean it's working. The finish job then shows `published … maps for 131 areas`.
   - The first run draws the 2 newest hours, which takes about 30 minutes. The next run fills in the other 2.
   - Later runs only draw new hours.
   - A run with nothing new stops after the **plan** job, in under a minute.
3. If it fails with `AccessDenied`, recheck steps 4 and 5.

## 8. Turn on GitHub Pages

1. Open **Settings → Pages**.
2. Set **Source** to "Deploy from a branch", **Branch** to `main`, and **Folder** to `/docs`. Save.
3. After a minute the page is live at:
   **https://worstwx.github.io/V2-MesoAnalysis/**

If the page shows a red "Can't reach the map data" banner:
- Check `DATA_URL` (step 6). It must end in `/`.
- Check the CORS setting (step 3).

## 9. Run it every 10 minutes with cron-job.org

GitHub's own schedule often runs 10–30 minutes late, so an outside timer starts the job instead.

**Make a token that can only start this workflow:**
1. In GitHub, open your profile picture → **Settings → Developer settings → Personal access tokens → Fine-grained tokens → Generate new token**.
2. Fill in the token form:
   - **Name:** `cron-job.org mesoviewer`
   - **Expiration:** the longest offered. Set a reminder to renew it.
   - **Resource owner:** `WorstWX`
   - **Repository access:** "Only select repositories" → `REPO`
   - **Permissions → Repository permissions → Actions:** Read and write. Nothing else is needed.
3. Generate it and copy the token.

**Create the job:**
1. On cron-job.org (free account), choose **Create cronjob**.
2. Set the main fields:
   - **URL:** `https://api.github.com/repos/worstwx/v2-mesoanalysis/actions/workflows/render.yml/dispatches`
   - **Schedule:** every 10 minutes
3. In the **Advanced** tab, set:
   - **Request method:** `POST`
   - **Headers:**
     - `Authorization`: `Bearer <your token>`
     - `Accept`: `application/vnd.github+json`
     - `X-GitHub-Api-Version`: `2022-11-28`
     - `Content-Type`: `application/json`
   - **Request body:** `{"ref":"main"}`
4. Save, then choose **Test run**.

A good test run:
- Answers `204 No Content`.
- Shows a new run on the repo's Actions tab.

A failed test run:
- `401` means the token is wrong.
- `403` or `404` means the token lacks Actions write access or points at the wrong repo.

---

## 10. Put CloudFront in front of the bucket

CloudFront is Amazon's content-delivery service. Its always-free allowance covers 1 TB of downloads and
10 million requests a month, against S3's 100 GB. Moving data from S3 to CloudFront is free, so
for this site the downloads cost nothing in practice.

**Create the distribution:**
1. In the AWS console search bar, type **CloudFront** and choose **Create distribution**.
2. **If it asks you to choose a plan,** pick **Pay as you go**. That's the option with the 1 TB free allowance.
   - The $0 "Free" flat-rate plan is capped at 1 million requests a month, which a busy office could run past.
3. **Origin:** choose **Amazon S3**, then pick the `worstwx-mesoanalysis` bucket.
   - If it offers to make the bucket private and use "origin access control," either answer works. The bucket is already public.
   - Use the recommended origin and cache settings for S3.
4. **Security (Web Application Firewall):** choose **Do not enable security protections**. The firewall is a paid add-on.
5. Create the distribution.

**Let the viewer page read through it:**
1. Open the distribution, go to the **Behaviors** tab, select the one behavior, and choose **Edit**.
2. Set these:
   - **Allowed HTTP methods:** `GET, HEAD, OPTIONS`
   - **Cache policy:** `CachingOptimized`
   - **Origin request policy:** `CORS-S3Origin`
   - **Response headers policy:** `CORS-With-Preflight`
3. Save.

**Point the viewer at CloudFront:**
1. Copy the distribution's **domain name** from its **General** tab. It looks like `d1abc2def3ghij.cloudfront.net`.
2. Wait until **Last modified** stops saying "Deploying", which takes about 5 minutes.
3. Edit `docs/config.js` so line 5 reads:

```js
  DATA_URL: "https://d1abc2def3ghij.cloudfront.net/",
```

Use your own domain name, and keep the `/` at the end.

If the page shows the red banner afterward, recheck the four behavior settings above. To go back to the old way, put the S3 address back in `DATA_URL`.

---

## Embedding in the SLC Google Site

1. In Google Sites, choose **Insert → Embed → By URL**.
2. Paste the Pages address from step 8.

Because this is a plain static page, it embeds more reliably than the Streamlit app.

## Day-to-day

**Checking that it's running:**
- The green banner shows the latest hour and how long ago it was drawn.
- The Actions tab lists every run, with logs. Each run has a **plan** job, which is all most runs need, then 12 **draw** jobs and a **finish** job when there's a new hour.
- If one drawing machine fails, the hour already online stays up. A brand-new hour goes up without that machine's areas, and the next run draws it again.

**Changing a map's look:**
1. Edit `meso_core.py`. The Streamlit app and the static site both use it.
2. Upload the file.
3. Reboot the Streamlit app.
4. The static site picks up the change on its next new hour. To redraw every hour right away, use **Actions → Render maps → Run workflow** and tick **Redraw all hours now**. That takes about an hour.

**If it stops:**
- Check the cron-job.org job history. The token may have expired.
- Check the Actions tab for a failed run.
