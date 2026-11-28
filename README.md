# Video Dataset Agent

![Video Dataset Agent](instruction/banner.jpeg)

Turn a search query into an image dataset. You type what you want in the videos; the agent searches video platforms, checks what may be downloaded, downloads it, cuts it into frames, cleans and de-duplicates the frames, evaluates the result and packages it as a zip.

It started as a data-acquisition tool for a weapon-detection computer-vision project and now also accepts **any free-text topic**.

> The output is a **raw, provenance-preserving image dataset**. It is **not labeled**. Folder names are search intentions; a frame is positive or negative only after a person reviews it.

**Jump to:** [Installation](#installation) · [How to use](#how-to-use) · [Command line](#command-line) · [Permission rules](#permission-rules)

## Documentation

| Document | For | Content |
|---|---|---|
| [Dataset sample](dataset_sample/README.md) | Anyone wanting to see the output | Example images, predicted boxes and the records of a real run |
| [User instructions](instruction/user_instruction.md) | People using the web page | Step-by-step guide with screenshots |
| [Architecture](docs/architecture.md) | Developers | Components, data flow, database, security |
| [Platform and permission matrix](docs/platform_matrix.md) | Anyone asking "may this be downloaded?" | Licence table and per-platform rules |
| [Data schema](docs/data_schema.md) | Dataset consumers | Folder tree, tables and export formats |
| [Test and acceptance plan](docs/test_and_acceptance_plan.md) | Maintainers | What is tested and what still needs a live check |
| [Run history](docs/run_history.md) | Anyone judging results | Measured results of real runs |

## Features

- **Two search modes.** Your own dataset query (any subject), or five ready-made weapon-detection categories.
- **Several sources.** YouTube, Vimeo, Bilibili, Internet Archive, Wikimedia Commons, Pixabay, PeerTube, manual link lists and local files.
- **Permission gate.** A video is downloaded only when both the right to use the content and the right to use the download method are recorded as evidence.
- **Frame pipeline.** ffmpeg extraction (fixed interval, scene change or motion), image-quality filters, four levels of duplicate removal.
- **Optional detection.** A YOLO gun and person detector with predicted boxes, a second-detector cross-check and a CLIP camera-footage check, for the weapon categories.
- **Provenance.** Every frame traces back to its video, search query, permission evidence and decision.
- **Resumable.** Stable IDs and checkpoints make every stage safe to run again.
- **Local web app.** Query, progress, results, frame gallery and zip download. Standard library only.
- **Command line** for every stage.

## How it works

```mermaid
flowchart LR
    Q[Your query] --> D[Search platforms]
    D --> R[Rank]
    R --> G{Permission gate}
    G -- eligible --> A[Download and validate]
    G -- pending / rejected --> S[Stored, not downloaded]
    A --> E[Extract frames]
    E --> F[Quality filters]
    F --> X[Detector stages<br/>weapon mode only]
    X --> U[Remove duplicates]
    U --> O[Dataset, reports, zip]
```

## Requirements

| Item | Detail |
|---|---|
| Operating system | Developed and tested on Windows 11. Other systems are untested. |
| Python | 3.10 (the project's target; `pyproject.toml` allows 3.10 or newer) |
| ffmpeg and ffprobe | Required |
| Disk | Several GB free. By default a run needs 5 GB to remain free. |
| GPU | Optional. Used by the YOLO detector and CLIP stages. |

## Installation

```powershell
git clone <repository-url> video_agent
cd video_agent

py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
winget install --id Gyan.FFmpeg -e
```

### Optional extras

| Extra | Adds | Install |
|---|---|---|
| `ytdlp` | Fetching YouTube or Bilibili after you authorize it | `.\.venv\Scripts\python.exe -m pip install -e ".[ytdlp]"` |
| `screening` | YOLO detection (Ultralytics, **AGPL-3.0**) | see below |
| `embedding` | CLIP, for embedding dedup and the camera-footage check | see below |

GPU build (about 2.5 GB):

```powershell
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
.\.venv\Scripts\python.exe -m pip install -e ".[screening,embedding]"
```

### API keys

Copy `.env.example` to `.env` and fill in the keys you have.

| Variable | Used for | Without it |
|---|---|---|
| `YOUTUBE_API_KEY` | YouTube Data API v3 search | YouTube reports `not_configured` |
| `VIMEO_ACCESS_TOKEN` | Vimeo search | Vimeo reports `not_configured` |
| `PIXABAY_API_KEY` | Pixabay stock footage | Pixabay reports `not_configured` |

The Internet Archive and PeerTube need no key. `.env` is ignored by git and its values are redacted from logs. **Never commit it.**

### Set the paths for your computer

[config/default.yaml](config/default.yaml) contains paths from the development workstation. Change them before the first run:

| Setting | Meaning |
|---|---|
| `storage.root` | Where datasets are written. The default is on drive `D:`. The web app creates one folder per dataset in the **parent** of this path. |
| `screening.model_path` | Gun and person detector weights (weapon mode only) |
| `screening.second_opinion_model_path`, `screening.veto_model_path` | A second, broad detector (weapon mode only) |
| `screening.benchmark_report`, `screening.benchmark_images_root` | Detector benchmark files (weapon mode only) |

Model weights, the YouTube-GDD data and datasets are **not** in this repository. Free-text topics do not need any of them.

Check the setup:

```powershell
.\.venv\Scripts\video-agent.exe validate-config
```

## How to use

These are the everyday steps in the web page. The [full user instructions](instruction/user_instruction.md) cover every field in more detail.

### Step 1: Start the application

Open PowerShell in the project folder:

```powershell
python run.py                          # opens http://localhost:8000
python run.py --port 8010 --no-browser # another port, without opening the browser
```

`run.py` works from any Python: it restarts itself with the `.venv` interpreter. Press **Ctrl+C** to stop. After updating the code, stop it and start it again.

### Step 2: Write your dataset query

![The dataset query box](instruction/Screenshot%202026-11-28%20133954.png)

Keep the **Your own dataset query** tab selected.

| Field | What to enter | Default |
|---|---|---|
| **Your dataset query** | What should be **in the videos**, one search per line | empty |
| **Topic name** | Optional. Becomes the folder name | the first query |
| **Videos to process** | Videos to start with for this topic (1 to 50) | 5 |

```text
forklift accident warehouse
forklift crash cctv
```

- Use short phrases of 2 to 4 words, the way a video title would say it.
- Put different wordings of one subject on separate lines in the same box.
- For a different subject, click **Add another topic** (up to 20).

### Step 3: Check the settings

![Settings, platforms and options](instruction/Screenshot%202026-11-28%20134015.png)

| Setting | Meaning | Default |
|---|---|---|
| **Dataset name** | Folder for this dataset; filled in from your query | from the query |
| **Usable frames wanted per topic or category** | The goal; more videos are fetched if it is not reached | 50 |
| **Seconds between frames** | 2 means one frame every 2 seconds | 2 |
| **Results per query** | Search results asked from each platform (1 to 50) | 50 |
| **Most videos per topic or category** | Upper limit, even if the goal is not reached | 20 |
| **Largest video (MB)** | Bigger videos are skipped | 80 |

Videos must be between 5 seconds and 15 minutes long, at most 2 are taken from one uploader, and a dataset is limited to 10 GB.

### Step 4: Choose platforms and options

Tick the platforms marked **ready**. A platform marked **not configured** needs a key or setting.

| Option | Effect |
|---|---|
| **Allow videos whose title only partly fits** | More videos, with more unrelated ones |
| **Vimeo: only Creative Commons results** | Narrows the Vimeo search |
| **Fetch YouTube videos with yt-dlp** | Required for any YouTube download |
| **Fetch Bilibili videos with yt-dlp** | The same for Bilibili links |
| **Keep the fetched videos** | Off: only the frames are kept |

**YouTube:** without the yt-dlp option, YouTube results stay in *pending review* and nothing is downloaded from YouTube. If you tick it, read the warning, enter your name and accept the risk. This is your decision, not YouTube's permission: its terms do not allow it, and the frames are for **private research only**.

You can also paste your own YouTube links or video IDs, one per line, and choose the topic they belong to.

### Step 5: Run it

Click **Search, download and build**. The **2. Progress** section shows the current step and a live log. The system searches, checks permissions, downloads, extracts frames, removes low-quality and duplicate frames, fetches more videos if a topic is short, and writes the reports. One run happens at a time. A stopped run can be started again with the same dataset name; finished work is not repeated.

### Step 6: Check the results

Under **3. Dataset**, choose your dataset.

- **Counts** and **results per topic** show how many videos and frames you got, and why a goal was missed.
- **Frames** shows kept and removed images; each removed one shows its reason.
- **Candidates found** lists every video with its licence, state and the reason.

> For your own queries **no detector checks the picture**. Look through the frames and expect some unrelated images.

### Step 7: Download the dataset

Click **Download dataset (.zip)**. The kept images are also on your computer in:

```text
D:\video_agent_data\<dataset name>\final_dataset\<topic>\images\
```

### Use a video file you already have

Open **Add a video file you already have**, choose the topic, enter the full file path, your name and why you may use the file (at least 10 characters), then click **Add and process this file**. Your original file is not changed.

### Common problems

| Problem | What to do |
|---|---|
| Candidates found, but 0 videos | Tick the yt-dlp option, or use Internet Archive, PeerTube and Pixabay |
| No candidates | Use a shorter, more common query |
| Too few frames | Raise the video count or lower the seconds between frames |
| "already holds the other kind of search" | Use a new dataset name |
| Platform shows *not configured* | Add its key to `.env` and restart |
| "ffmpeg was not found" | `winget install --id Gyan.FFmpeg -e` |
| Port 8000 is busy | `python run.py --port 8010` |

## Search modes

### Your own dataset query

| Topic | Behaviour |
|---|---|
| Folder | Each topic is its own category, `topic_<name>`, under `frames/topic/<name>/` |
| Choosing videos | Title, tags and start of the description must mention at least 60% of the query's words (rounded up) |
| Excluded | Games and animation unless the query asks for them; adult content always |
| Detector | **None.** No visual check is made against your topic |
| Permissions | The same gate as every other search |
| Dataset | Cannot be shared with the weapon categories |

### Weapon detection categories

| Category | Content |
|---|---|
| `cctv_weapon_positive` | Security-camera footage that names a weapon |
| `ordinary_weapon_positive` | Other footage that names a weapon |
| `cctv_hard_negative` | Security-camera footage with no weapon named |
| `auxiliary_movie` | Movie scenes with weapons |
| `ordinary_hard_negative` | Everyday objects that can resemble weapons |
| `ambiguous_toy_weapon` | Toy, airsoft and replica guns, kept apart for review |

Queries are split into concepts (camera type, weapon, carried object, movie) with synonyms, and each result's metadata is checked against its category. Default queries are in [config/queries.yaml](config/queries.yaml).

## Command line

Every stage can be run alone. `--config` selects the settings (default `config/default.yaml`).

```powershell
$va = ".\.venv\Scripts\video-agent.exe"
& $va --config config/sample.yaml run --dry-run        # discover, rank, decide; write nothing to the dataset
& $va --config config/sample.yaml run --max-videos 5   # run the pipeline
& $va --config config/sample.yaml status               # candidate states and what would download next
```

A dataset made in the web app has its own settings file, so the command line can work on it:

```powershell
& $va --config D:\video_agent_data\<name>\run_config.yaml status
```

| Command | Purpose |
|---|---|
| `validate-config` | Validate settings and report tools |
| `discover`, `rank`, `eligibility` | Search, score, apply the permission gate |
| `acquire`, `extract`, `filter` | Download, cut frames, check quality |
| `screen`, `dedup` | Detector (optional), duplicate removal |
| `organize [--purpose redistribution]` | Write manifests, selections and splits |
| `evaluate` | Write reports |
| `run`, `status` | Whole pipeline, current state |
| `import-urls FILE --category C` | Add candidates from a link list |
| `import-local FILE --category C --evidence own_content --reviewer NAME --declaration "..."` | Register your own file |
| `import-scan` | Register files in the dataset's `import/` folder that have a `<file>.json` description |
| `import-frames FOLDER --category C --license-file FILE --reviewer NAME` | Import an existing frame set |
| `authorize --platform youtube --reviewer NAME --statement "..."` | Record your acceptance of a platform's terms risk |
| `evidence add / list / revoke` | Permission records (append-only) |
| `review export / import` | Human review as CSV |
| `draft-requests --top 10` | Draft permission requests. Nothing is sent. |
| `check-key` | One live call to test the YouTube key |
| `bench-dedup` | Benchmark the duplicate search |

Notes:

- `run` on the command line does not include the camera-footage check, the second-detector check or the extra top-up rounds; the web app does.
- The `--category` option accepts the built-in categories only, not free-text topics.

## Output

```text
<data folder>/<dataset>/
  frames/          all extracted frames
  final_dataset/   kept frames per category, with predictions and a manifest
  videos/          source videos (kept only if you ask)
  annotations/     frame and video manifests, predicted boxes, review queue, evidence
  selections/      selection lists and source-level split recommendations
  reports/         summary.md, dataset_evaluation.json and others
  exports/         downloadable zip
  database/        SQLite manifest (the source of truth)
  logs/            JSON logs
  run_config.yaml  settings of the last web run
```

## Permission rules

A video is downloaded only when **both** are established by recorded evidence:

1. **Content permission:** the footage may be used (a licence in the table, or rights-holder evidence).
2. **Method permission:** the download method is permitted by that platform's terms.

Enabling a setting never makes anything eligible, a reviewer's approval is not evidence, and anything uncertain stays in `pending_review`. Login, cookie, DRM, private, age-restricted and region-locked videos are always refused.

**The one exception is explicit.** An operator can record that they accept a platform's terms risk and fetch from YouTube or Bilibili with yt-dlp. This is **not** the platform's permission, it **breaks YouTube's terms of service**, and the frames are restricted to private research and excluded from redistribution exports.

A licence covers copyright only. It does not cover the **privacy** of people in the footage.

| Source | Search | Download |
|---|---|---|
| YouTube | API, key needed | Only with operator authorization, or local import |
| Vimeo | API, token needed | None: no download links for the tested token |
| Bilibili | No official API | Link list plus operator authorization |
| Internet Archive | Open | Official file link |
| Wikimedia Commons | Needs a contact string | Original file link |
| Pixabay | API, key needed | Official link, private research only |
| PeerTube | Open (SepiaSearch) | Instance link, when downloads are enabled |

An adapter's status stays `unverified` until the whole live checklist in the test plan passes. See the [platform matrix](docs/platform_matrix.md) for what was actually observed.

## Detector accuracy (weapon mode)

The detector is fine-tuned on YouTube-GDD. On that data's held-out test split it finds about **64% of guns at 88% precision** (small guns 6%, medium 34%, large 79%). It will miss small and distant guns, which is the usual CCTV case. This figure describes the benchmark footage, not the frames in your dataset, which have no ground truth.

Training and benchmarking scripts are in [tools/](tools/).

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest                 # default suite, no network
.\.venv\Scripts\python.exe -m pytest -m benchmark    # slow duplicate-search benchmark
```

Last run on the development workstation (2026-11-28, Python 3.10): **425 passed, 1 deselected**.

- No test contacts a platform. Adapters are tested against mocked responses, and video tests use clips generated by ffmpeg. Tests that need ffmpeg are skipped without it.
- Some web app tests expect the detector files named in `config/default.yaml`, so they are likely to fail on a computer that does not have them.

## Project layout

```text
run.py                 start the web app
config/                settings and default queries
src/video_agent/
  discovery/           platform adapters and query planning
  ranking/             metadata scoring
  eligibility/         licence table, method registry, permission policy
  acquisition/         download backends, retries, validation
  frames/              extraction and quality filters
  dedup/               duplicate search
  screening/           optional vision models
  dataset/             folders, exports, splits, zip
  evaluation/          metrics and reports
  review/              review queue and permission drafts
  db/                  SQLite schema and repository
  pipeline.py          stage orchestration
  webapp.py, .html     local web app
  cli.py               command line
tests/                 test suite
tools/                 detector training and benchmark
docs/                  design documents
instruction/           user guide and screenshots
```

## Limitations

- **No visual relevance check for free-text topics.** Videos are chosen by their text; review the frames.
- **The metadata check can be wrong** in both directions.
- **The downloadable pool is small** without the operator authorization.
- **Detector recall is low** for small and distant weapons.
- **Duplicate thresholds are not validated** against a reviewed sample.
- **Live checks are incomplete** for every platform adapter, and free-text topic search has been tested offline only.
- **Privacy is not assessed.** That is the operator's responsibility.
- **The web app has no login.** It listens on 127.0.0.1 only; do not expose it.

## Licences and third-party material

No licence file has been added to this repository, so no reuse rights are granted by default. The optional `screening` extra uses Ultralytics (AGPL-3.0), accepted here for private research; distributing or hosting the code would reopen that question. Downloaded footage and datasets belong to their rights holders and are not included.
