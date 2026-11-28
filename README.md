# Reality Search Engine

## Demo Video (Youtube link)

[Watch the RSE demo on YouTube](https://youtu.be/tTG-mj7iS7k)

For lab 5, all others materials (deliverables) stay the same as that we submitted in previous labs submissions. Please check the other folders on this Github repo to find them, most of them are in `lab3` folder and `lab4` folder.

## General Info

Search recent camera observations. In plain language.

RSE captures camera images, detects objects and weather, and stores the evidence locally. A search selects a time window, interprets the query, and ranks cameras on a map.

## Get started

Python 3.10 or later is required. Use a virtual environment. Run the commands below from `rse_src` on macOS or Linux. Model downloads and live camera sources require internet access.

Clone your repository, then enter the source folder. Replace the placeholders with your repository URL and directory name:

```bash
git clone https://github.com/softwarelab3/2006-SCS2-Q1
cd https://github.com/softwarelab3/2006-SCS2-Q1/rse_src
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

If you downloaded the repository as a ZIP, extract it and open its `rse_src` folder instead. The ML dependencies are not version-locked; compatibility with your original model environment must be verified locally.

## Run

Enter your OneMap email and password in `rse_src/config/onemap_credentials.txt`.

Initialize the databases and create your first administrator:

```bash
python -m rse.db.migrate
python run_web.py init-admin
```

Start capture in one terminal:

```bash
source .venv/bin/activate
python run_capture.py --device mps
```

Use `--device cpu` for CPU or `--device 0` for a compatible CUDA installation. Weather inference selects its device separately; add `--weather-device cpu` when needed. YouTube sources use yt-dlp and OpenCV; install FFmpeg if your stream setup requires it. The built-in URLs may need replacing in the admin interface.

Start the website in another terminal, also inside `rse_src`:

```bash
source .venv/bin/activate
python run_web.py
```

Open **http://127.0.0.1:8000**. Wait for capture to store images before searching. Use `Control+C` to stop each process. Keep one web process: model instances and search locks are process-local. The map also uses online Leaflet assets and OpenStreetMap tiles.

## Choose capture behavior

The supplied configuration preserves the original demo behavior: `fast_capture` defaults to `true`. It fills 60 minute slots with repeated images and synthetic timestamps before normal capture resumes. These slots do not represent 60 minutes of observed history.

For real observation history, add `"fast_capture": false` inside `capture` in `config/settings.json`, or launch capture with:

```bash
RSE_CAPTURE__FAST_CAPTURE=false python run_capture.py --device mps
```

Use a fresh runtime database for a clean real-history run, or wait for synthetic samples to age out. Existing demo rows are not removed by changing the setting.

Other settings live in `config/settings.json`. Environment variables override JSON, for example `RSE_WEB__PORT=8001`. Resource paths resolve relative to `rse_src`, independent of the parent repository name. Runtime resource overrides must remain inside this folder.

## Optional local files

| File | When it is needed |
| --- | --- |
| `config/onemap_credentials.txt` | OneMap token renewal and authenticated address lookup. Create it with two lines: `email=YOUR_EMAIL` and `password=YOUR_PASSWORD`. |
| `config/AT.txt` and `config/AT.txt.meta.json` | Created when OneMap obtains a token. An existing valid token can also be restored locally. |
| `config/youtube_cookies.txt` | Only for streams that need cookies. Supply a Netscape-format file with `--youtube-cookies config/youtube_cookies.txt`. |
| `data/training/temporal/` | Only if retraining. Supply CSV or JSONL datasets with `query`, `start`, and `end`; require `0 <= start <= end <= 59`. |

## Project layout

| Path | Purpose |
| --- | --- |
| `rse/capture/` | Camera workers, bounded queues, inference and sample storage. |
| `rse/temporal/` | Time-window prediction and training. |
| `rse/scoring/` | Query interpretation, object/quantity matching and scoring. |
| `rse/ranking/` | Time-filtered retrieval and camera ranking. |
| `rse/web/` | FastAPI routes, search, source administration and geocoding. |
| `rse/security/` | Admin authentication, password hashing and record encryption. |
| `rse/db/` | SQLite connections, schema and Alembic migrations. |
| `web/` | Browser interface and static assets. |
| `data/reference/` | Required class, quantity, relation and camera reference data. |
| `tests/` | Offline regression tests and fixtures. |
