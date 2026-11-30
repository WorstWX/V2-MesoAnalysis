# Setting up the static MesoViewer (GitHub Pages + AWS S3)

Every hour, GitHub Actions draws every map with the same code as the Streamlit app. The maps go into an
AWS S3 bucket, and a static page on GitHub Pages shows them. Pages load at file-download speed, there
is no server to throttle, and any number of people can use it at once. The Streamlit app keeps
working alongside it.

```
cron-job.org ──every 10 min──▶ GitHub Actions: render_hourly.py ──upload──▶ S3 bucket
                                                                              │
                         GitHub Pages: docs/index.html ◀── maps and manifest ─┘
```

**What gets drawn:**
- Every parameter for Full CONUS, the 7 regions, and SLC, GJT, PIH, BOI, LKN, VEF, FGZ and RIW.
- The Latest hour plus 3 past hours.

**When it's ready:**
- A new hour shows up roughly 10–15 minutes after SPC posts it.
- It's redrawn once more when SPC posts the "final" version of that hour.

**To change what's drawn:** edit `WFOS` and `KEEP_HOURS` at the top of `render_hourly.py`.

**Expected cost:**
- AWS: well under $1 a month, plus a $5 budget alert as a safety net.
- GitHub Actions: free, because the repository is public.

Steps 1–9 take about 45 minutes. Placeholders used below:

| Placeholder | Replace with |
|---|---|
| `BUCKET` | your bucket name |
| `REGION` | the bucket's region, e.g. `us-east-1` |
| `REPO` | `SPC-MesoAnalysis---HRRR-SFCOA` |

---

## 1. Put the files in the GitHub repository

The upload adds these files:

| File | What it is |
|---|---|
| `meso_core.py` | **new**: all data and drawing code (moved out of app.py) |
| `app.py` | **replaced**: now only the Streamlit page; it imports meso_core.py |
| `render_hourly.py` | **new**: the hourly renderer |
| `docs/index.html`, `docs/config.js` | **new**: the static viewer |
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
  "AllowedOrigins": ["https://joemama217.github.io"],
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
   - Lines like `warm-up: 16 maps…` and `drew 1199 maps` mean it's working.
   - The first run draws all 4 hours and can take 30–45 minutes.
   - Later runs only draw new hours.
   - A run with nothing new finishes in about 2 minutes, mostly package installs.
3. If it fails with `AccessDenied`, recheck steps 4 and 5.

## 8. Turn on GitHub Pages

1. Open **Settings → Pages**.
2. Set **Source** to "Deploy from a branch", **Branch** to `main`, and **Folder** to `/docs`. Save.
3. After a minute the page is live at:
   **https://joemama217.github.io/SPC-MesoAnalysis---HRRR-SFCOA/**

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
   - **Repository access:** "Only select repositories" → `REPO`
   - **Permissions → Repository permissions → Actions:** Read and write. Nothing else is needed.
3. Generate it and copy the token.

**Create the job:**
1. On cron-job.org (free account), choose **Create cronjob**.
2. Set the main fields:
   - **URL:** `https://api.github.com/repos/joemama217/SPC-MesoAnalysis---HRRR-SFCOA/actions/workflows/render.yml/dispatches`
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

## Embedding in the SLC Google Site

1. In Google Sites, choose **Insert → Embed → By URL**.
2. Paste the Pages address from step 8.

Because this is a plain static page, it embeds more reliably than the Streamlit app.

## Day-to-day

**Checking that it's running:**
- The green banner shows the latest hour and how long ago it was drawn.
- The Actions tab lists every run, with logs.

**Changing a map's look:**
1. Edit `meso_core.py`. The Streamlit app and the static site both use it.
2. Upload the file.
3. Reboot the Streamlit app.
4. The static site picks up the change on its next new hour. To redraw every hour right away, use **Actions → Render maps → Run workflow** and tick **Redraw all hours now**.

**If it stops:**
- Check the cron-job.org job history. The token may have expired.
- Check the Actions tab for a failed run.
