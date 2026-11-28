# User Instructions: Video Dataset Agent

This guide explains how to use the web page to build an image dataset from videos. You type what you want, the system searches for videos, downloads the ones it is allowed to download, cuts them into frames, cleans the frames, and gives you a zip file.

For installation, see the [README](../README.md). For how the system works inside, see the [architecture document](../docs/architecture.md).

---

## Contents

1. [Before you start](#1-before-you-start)
2. [Start the application](#2-start-the-application)
3. [The page at a glance](#3-the-page-at-a-glance)
4. [Write your dataset query](#4-write-your-dataset-query)
5. [Run settings](#5-run-settings)
6. [Choose platforms](#6-choose-platforms)
7. [Options](#7-options)
8. [Your own list of videos](#8-your-own-list-of-videos-optional)
9. [Start the run and follow progress](#9-start-the-run-and-follow-progress)
10. [Read the results](#10-read-the-results)
11. [Download the dataset](#11-download-the-dataset)
12. [Add a video file you already have](#12-add-a-video-file-you-already-have)
13. [Weapon detection categories](#13-weapon-detection-categories)
14. [Review frames](#14-review-frames-command-line)
15. [Problems and solutions](#15-problems-and-solutions)
16. [Rules you must follow](#16-rules-you-must-follow)
17. [Glossary](#17-glossary)

---

## 1. Before you start

| You need | Why | Required? |
|---|---|---|
| The application installed (see the README) | To run anything | Yes |
| ffmpeg and ffprobe | To check videos and cut frames | Yes |
| Internet connection | To search and download | Yes |
| A YouTube API key in `.env` | To search YouTube | Only for YouTube |
| yt-dlp installed | To fetch YouTube or Bilibili videos | Only if you authorize it |
| A Vimeo token in `.env` | To search Vimeo | Only for Vimeo |
| A Pixabay API key in `.env` | To search Pixabay stock footage | Only for Pixabay |

Without any key you can still search the **Internet Archive** and **PeerTube**.

---

## 2. Start the application

Open PowerShell in the project folder and run:

```powershell
python run.py
```

Your browser opens at **http://localhost:8000**.

| Command | Use |
|---|---|
| `python run.py` | Start and open the browser |
| `python run.py --no-browser` | Start without opening the browser |
| `python run.py --port 8010` | Use another port if 8000 is busy |

To stop the application, press **Ctrl+C** in the PowerShell window.

The application runs only on your computer. It has no login, so do not expose the port to a network.

> After you update the code, stop the application and start it again.

---

## 3. The page at a glance

| Section | What it does |
|---|---|
| **1. New run** | Enter your query and settings, then start |
| **Add a video file you already have** | Process a file from your computer |
| **2. Progress** | Shows the current step (appears when a run starts) |
| **3. Dataset** | Results, frames, evaluation and download |

A **Detector training** panel appears at the top only if a detector training run exists on this computer. You can ignore it for normal use.

---

## 4. Write your dataset query

![New run: the dataset query box](Screenshot%202026-11-28%20133954.png)

At the top of **1. New run** there are two tabs:

- **Your own dataset query** (selected when the page opens): any subject you want.
- **Weapon detection categories**: the ready-made weapon workflow, described in [section 13](#13-weapon-detection-categories).

### 4.1 The fields in a topic box

| Field | What to enter | Default |
|---|---|---|
| **Your dataset query** | What should be **in the videos**. One search per line. | empty |
| **Topic name** | Optional. A name for this subject. It becomes the folder name. | the first query |
| **Videos to process** | How many videos to start with for this topic (1 to 50) | 5 |

Example:

```text
forklift accident warehouse
forklift crash cctv
```

Both lines belong to the same topic, so their frames go into the same folder. Several ways of saying the same thing usually find more videos.

### 4.2 More than one subject

Click **Add another topic**. Each box is a separate subject with its own folder and its own video count. A **Remove** button appears when there are two or more boxes. One run can have up to 20 topics.

| Put them in | When |
|---|---|
| One box, several lines | Different wordings of the **same** subject |
| Several boxes | **Different** subjects you want kept apart |

### 4.3 How to write a good query

| Do | Avoid |
|---|---|
| Short phrases of 2 to 4 words: `kitchen fire` | Long sentences |
| Words a video title would use: `flood street` | Research wording: `hydrological event imagery` |
| Several lines with different wordings | One very specific line |
| Add a setting: `dog running beach` | Single broad words: `dog` |

- You may type "I want a dataset of forklift accidents". The words "I want a dataset of" are removed before searching.
- Queries in other languages work. Words are matched as you type them. Plural and "-ing" forms are matched only for English.
- Each line may have at most 300 characters.

### 4.4 How the system decides that a video fits

The system reads each video's **title, tags and the start of its description**. It does not look at the picture.

| Words of your query found | Result | Downloaded? |
|---|---|---|
| At least 60% (rounded up) | **match** | Yes, if permitted |
| Some, but fewer | **partial** | Only if you tick "Allow videos whose title only partly fits" |
| None | **mismatch** | No |

Examples for `forklift accident warehouse` (2 of 3 words needed):

| Video title | Result |
|---|---|
| Forklift accidents caught on camera in a warehouse | match |
| Warehouse forklift training | match |
| Forklift for sale | partial |
| Cute puppies | mismatch |

Two kinds of results are excluded: games and animation (unless your query asks for them, for example `forklift simulator gameplay`), and adult content (always).

---

## 5. Run settings

![Run settings, platforms and options](Screenshot%202026-11-28%20134015.png)

| Setting | Meaning | Default |
|---|---|---|
| **Dataset name** | Folder name for this dataset. Letters, digits, dot, dash and underscore only. It is filled in from your first query until you type your own. | from the query |
| **Usable frames wanted per topic or category** | The goal. If a topic has fewer, the system fetches more videos for it. | 50 |
| **Seconds between frames** | 2 means one frame every 2 seconds. Smaller gives more, and more similar, frames. | 2 |
| **Results per query** | How many search results to ask each platform for (1 to 50) | 50 |
| **Most videos per topic or category** | Upper limit, even if the frame goal is not reached | 20 |
| **Largest video (MB)** | Bigger videos are not downloaded | 80 |

### Videos to process, the frame goal and the maximum

These three work together:

1. The run first downloads up to **Videos to process** videos for each topic.
2. If a topic still has fewer usable frames than the **goal**, extra rounds add 3 videos at a time (up to 8 rounds).
3. It stops when the goal is reached, when no suitable video is left, or at **Most videos per topic**.

### Limits that apply to every run from the web page

| Limit | Value |
|---|---|
| Video length | 5 seconds to 15 minutes |
| Videos from the same uploader | at most 2 |
| Frames from one video | at most 300 |
| Dataset size on disk | 10 GB |
| Free disk space that must remain | 5 GB |
| YouTube clip length (with yt-dlp) | one 4-minute section, at most 480p |

---

## 6. Choose platforms

A platform marked **ready** can be selected. **not configured** means a key or setting is missing.

| Platform | What you get | Can it download? | Needs |
|---|---|---|---|
| **YouTube** | The largest search | Only with your yt-dlp authorization (section 7) | `YOUTUBE_API_KEY` |
| **Vimeo** | Search results | No. Results wait in *pending review*. Off by default. | `VIMEO_ACCESS_TOKEN` |
| **Bilibili** | Search is refused by the site | Paste links into the video list instead | not available |
| **Internet Archive** | Openly licensed videos | Yes, official download | nothing |
| **Wikimedia Commons** | Openly licensed videos | Off until a contact string is configured | `search.contact` |
| **Pixabay** | Stock footage | Yes, official download. Private research only. | `PIXABAY_API_KEY` |
| **PeerTube** | Federated video sites | Yes, when the uploader allows downloads and gives a licence | nothing |

**Important:** if you search YouTube without the authorization, you will see many candidates and **no YouTube downloads**. This is expected.

YouTube searches use a daily quota: each new search costs 100 units, and the system allows itself 9,000 units a day (about 90 searches). Repeating a search within 30 days uses saved results and costs nothing.

---

## 7. Options

| Option | Effect |
|---|---|
| **Allow videos whose title only partly fits** | Also download *partial* matches. Finds more videos, with more unrelated ones. |
| **Vimeo: only Creative Commons results** | Narrows the Vimeo search |
| **Fetch YouTube videos with yt-dlp, to cut frames** | Allows YouTube downloads. Requires your authorization (below). |
| **Fetch Bilibili videos with yt-dlp, to cut frames** | The same, for Bilibili links |
| **Keep the fetched videos** | Off: the video is deleted after its frames are extracted. On: the video is kept. |

### The yt-dlp authorization

When you tick a yt-dlp option, a warning box appears. Read it. Then:

1. Enter **your name**.
2. Tick **I accept the terms-of-service risk and will not redistribute these frames**.

What this means:

- **This is your decision, not the platform's permission.** YouTube's terms of service do not allow downloading this way.
- Your statement is stored permanently under your name.
- Frames from these videos are for **private research only** and are left out of any redistribution export.
- No login, cookies or bypass options are ever used.
- Private, age-restricted, DRM-protected and region-locked videos are still refused.

The statement stays on record in that dataset. A later run still downloads with yt-dlp only if you tick the option again.

---

## 8. Your own list of videos (optional)

If you already know which videos you want, paste YouTube links or video IDs (one per line) into **Your own list of YouTube links or video IDs**:

```text
https://www.youtube.com/watch?v=VIDEO_ID_11
dQw4w9WgXcQ
```

Then choose the topic in **These videos belong to**.

- The topic must have a name or a query.
- To process **only your list** without searching: give the topic a **name**, leave its query box empty, and untick the platforms.
- Listed videos skip the title check, because you say they belong to the topic.
- They still pass the permission check, so YouTube links need the yt-dlp authorization.
- At most 200 videos in a list.

---

## 9. Start the run and follow progress

Click **Search, download and build**. If something is missing, a message starting with *Not started* explains what.

Only one run can happen at a time.

The **2. Progress** section shows an overall bar, a bar for the current step, the item being worked on, and a live log.

| Step | What happens | For your own query |
|---|---|---|
| 1. Searching platforms | All selected platforms are searched at the same time | runs |
| 2. Ranking candidates | Results are scored from their title and details | runs |
| 3. Checking permissions | Each video is marked eligible, pending review or rejected | runs |
| 4. Downloading permitted videos | Only eligible, fitting videos | runs |
| 5. Extracting frames | One frame every N seconds | runs |
| 6. Checking image quality | Blurry, blank, tiny or title-card frames are set aside | runs |
| 7. YOLO object detection | Gun and person detector | **skipped** |
| 8. Camera-footage check (CCTV) | CCTV categories only | **skipped** |
| 9. Keeping usable frames | Keeps frames with a person or weapon | **skipped** |
| 10. Removing duplicate frames | Repeated and near-identical frames are set aside | runs |
| 11. Second detector check | Cross-check of detector boxes | **skipped** |
| 12. Fetching more videos for short categories | Extra rounds for topics below the goal | runs |
| 13. Building the dataset | Writes the lists and the final folder | runs |
| 14. Evaluating | Writes the reports | runs |

With your own video list, one extra step, *Registering your video list*, appears after the search.

A run can take from a few minutes to much longer, depending on the number of videos.

If a run is interrupted, start it again with the same dataset name. Finished work is not repeated.

---

## 10. Read the results

In **3. Dataset**, choose a dataset from the list. Click **Refresh** if it is not listed.

### 10.1 Counts

| Count | Meaning |
|---|---|
| candidates found | Videos the searches returned |
| videos downloaded | Videos fetched and verified |
| frames extracted | All frames cut from those videos |
| usable frames kept | Frames in your dataset |
| removed: quality | Failed the image checks |
| removed: nothing detected | Weapon mode only |
| removed: duplicate | Repeats of a kept frame |
| verified by a person | Frames someone reviewed |

### 10.2 Results per topic

For each topic: videos found, downloadable, downloaded, frames, usable frames and whether the goal was met. When a goal is missed, the reason is written under the table. **Detector-confirmed** says *not evaluated* for your own topics, because no detector checks them.

### 10.3 Frames

- Use **Kept** and **Removed from the selection** to switch views.
- Filter by topic with the list beside the buttons.
- Each removed frame shows why it was removed.
- Click a frame to enlarge it.
- **Show more** loads the next frames.

Removed frames stay on your disk. They are only left out of the selection and the download.

> **Look through your frames.** For your own queries nothing checks the picture. Expect some title screens, presenters or unrelated scenes.

### 10.4 Candidates found

A table of every video: platform, title (with link), state, licence, metadata check, score and the reason.

| State | Meaning |
|---|---|
| **eligible** | Allowed to download, not downloaded yet |
| **downloaded** / **processed** | Downloaded / frames extracted |
| **pending review** | Permission is not established. Not downloaded. |
| **rejected** | A restriction forbids it (private, age-restricted, region-locked and so on) |
| **failed** | The download did not work. It is retried on later runs, up to 3 attempts. |

### 10.5 Ask for permission

For good videos that are pending, click **Write permission-request drafts for the top 10**. The system writes text files for you to edit and send yourself. **It sends nothing.** If the owner gives you the file and written permission, add it as in [section 12](#12-add-a-video-file-you-already-have).

### 10.6 Evaluate

The **Evaluate** button re-opens every kept frame, checks that the file is unchanged and still passes the quality checks, rebuilds the final folder and reports, and creates a new zip.

---

## 11. Download the dataset

Click **Download dataset (.zip)**.

| In the zip | Content |
|---|---|
| `DATASET_README.txt` | What the dataset is and is not |
| `frames/` | The kept frames. Your topics are under `frames/topic/<name>/` |
| `annotated/` | Frames with predicted boxes drawn (only when a detector ran) |
| `annotations/` | Frame and video lists with source, time and licence; review queue |
| `selections/` | Selection lists and suggested train/validation/test splits |
| `eval/` | Quality reports. Start with `README_EVAL.txt` |
| `reports/` | The same reports as stored in the dataset |

Source videos are not in the zip.

### Where files are stored on your computer

By default each dataset is a folder under `D:\video_agent_data\`:

```text
D:\video_agent_data\<dataset name>\
  frames\            all frames, including removed ones
  final_dataset\     the kept frames, one folder per topic (easiest to use)
  videos\            source videos (empty unless you keep them)
  annotations\       lists and review queue
  reports\           summary.md is the readable report
  exports\           the zip files
  database\          the dataset's record (do not edit)
  run_config.yaml    the settings of the last run
  topics.json        your topic names
```

---

## 12. Add a video file you already have

Open **Add a video file you already have**. Use it only for a file you recorded yourself, or that the rights holder gave you.

| Field | What to enter |
|---|---|
| **Topic or category** | One of the topics in the form above, or a weapon category |
| **Full path to the video file** | For example `C:\videos\clip.mp4` |
| **Your name** | Stored with the permission record |
| **Why you may use this file** | At least 10 characters, for example "I recorded this myself" |

Then click **Add and process this file**.

- It uses the **Dataset name** and **Seconds between frames** from the form above. Check them first.
- Supported types include mp4, m4v, mov, mkv, webm, ogv, avi, mpg and mpeg.
- Your original file is copied, never changed.
- Frames from your own files are marked private research only.
- Topics need frames at least 240 pixels on the shorter side. Smaller videos are removed by the quality check.

---

## 13. Weapon detection categories

Click the **Weapon detection categories** tab for the original weapon-detection workflow.

| Category | What it collects |
|---|---|
| A. CCTV weapon-positive | Security-camera footage that mentions a weapon |
| B. Ordinary-camera weapon-positive | Other footage that mentions a weapon |
| C. Hard negatives (CCTV) | Security-camera footage with no weapon mentioned |
| D. Auxiliary movie footage | Movie scenes with weapons |
| E. Hard negatives (ordinary and stock) | Everyday objects that can look like weapons |

Tick the categories you want, edit their queries and set the videos per category.

Extra options in this mode:

| Option | Effect |
|---|---|
| Run YOLO object detection | Draws predicted person and gun boxes |
| Keep only frames where a person or weapon object is detected | Removes other frames |
| Weapon categories keep only frames with a detected gun box | Stricter; also removes real weapon frames the detector misses |

The detector misses many small and distant guns. On the YouTube-GDD test split it found about 64% of guns at 88% precision (small guns 6%, medium 34%, large 79%). **Detected boxes are predictions, not labels.**

Toy, airsoft and replica guns are put in a separate folder for a person to check.

> Topics and weapon categories use different checks, so **they cannot share a dataset**. Use a new dataset name when you switch.

---

## 14. Review frames (command line)

Frames are **unlabeled**. Only a person's review can mark a frame as verified.

```powershell
$va  = ".\.venv\Scripts\video-agent.exe"
$cfg = "D:\video_agent_data\<dataset name>\run_config.yaml"

& $va --config $cfg review export          # writes annotations\review_queue.csv
# open the CSV, fill the columns below, save it
& $va --config $cfg review import "D:\video_agent_data\<dataset name>\annotations\review_queue.csv"
```

| Column | Enter |
|---|---|
| `decision` | `verified_positive`, `verified_negative`, `ambiguous` or `rejected` |
| `reviewer` | Your name (required) |
| `target_absent_attested` | Must be `yes` for `verified_negative` |
| `person_holding_weapon` | `yes` or `no`, weapon datasets only |
| `notes` | Optional |

Rows with an empty `decision` are ignored. Reviews cannot be edited or deleted afterwards.

To export only frames that may be shared:

```powershell
& $va --config $cfg organize --purpose redistribution
```

---

## 15. Problems and solutions

| Problem | Likely reason | What to do |
|---|---|---|
| Many candidates, 0 videos | YouTube results are pending review | Authorize yt-dlp, or add Internet Archive, PeerTube and Pixabay |
| Candidates marked *partial* | Titles mention only some of your words | Shorten the query, add wordings, or allow partial matches |
| 0 candidates | The query is too specific | Use 2 or 3 common words |
| Few frames | Few or short videos | Raise the video count, or lower seconds between frames |
| Frames show unrelated things | No visual check for topics | Use a more specific query; review the frames |
| "enter a query, or choose at least one category" | The query box is empty | Type a query |
| "dataset ... already holds the other kind of search" | Mixing topics and weapon categories | Enter a new dataset name |
| "two topics are both called ..." | Duplicate topic names | Rename one |
| "a run is already in progress" | One run at a time | Wait for it to finish |
| "enter your name" / "tick the box" | yt-dlp authorization incomplete | Fill the warning box |
| Platform shows *not configured* | Missing key | Add it to `.env` and restart |
| YouTube fetch fails | yt-dlp missing or outdated | `.\.venv\Scripts\python.exe -m pip install -U yt-dlp` |
| "ffmpeg was not found" | ffmpeg not installed | `winget install --id Gyan.FFmpeg -e` |
| Cannot start on port 8000 | Port is busy | `python run.py --port 8010` |
| Quota message from YouTube | Daily quota used up | Wait until the next day |

The **Run self-tests** button checks that the program itself works. It does not contact any platform.

---

## 16. Rules you must follow

1. Download only what you are allowed to use.
2. A licence covers copyright only. It does **not** cover the privacy of people in the footage. That is your responsibility.
3. Frames marked *private research only* must not be shared or published.
4. Platform labels and licences are claims made by uploaders. They can be wrong.
5. Do not use unverified frames or predicted boxes as training labels.

---

## 17. Glossary

| Term | Meaning |
|---|---|
| **Candidate** | A video found by a search |
| **Topic** | Your own subject, kept in its own folder |
| **Frame** | One picture cut from a video |
| **Eligible** | Permitted to download |
| **Pending review** | Permission not established |
| **Usable / kept frame** | A frame that passed all checks |
| **Provenance** | The record of where each frame came from |
| **Predicted box** | A rectangle drawn by a detector, not checked by a person |
| **Hard negative** | A picture that looks similar to the target but does not contain it |
