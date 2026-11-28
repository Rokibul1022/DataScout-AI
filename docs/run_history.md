# Measured run history

Records of real runs made while the project was being built, moved here from the README. They describe the code **as it was on the dates shown**; the detector, search rules and platform list have changed since. Dataset paths refer to the development workstation, and the datasets are not part of this repository.

## Duplicate-search benchmark

`video-agent bench-dedup`, run on 2026-10-13 on an i7-10750H (12 threads), 15.8 GB RAM, Python 3.10.11, numpy 2.2.6, at the default distance `k = 6`.

| Hashes | Data | Build | All pairs | 1,000 new hashes | Peak memory | Pairs found | Missed |
|---|---|---|---|---|---|---|---|
| 10,000 | random + planted | 0.004 s | 0.43 s | 0.27 s | 2 MB | 389 | 0 |
| 10,000 | clustered | 0.004 s | 0.91 s | 0.30 s | 8 MB | 245,000 | 0 |
| 100,000 | random + planted | 0.07 s | 1.5 s | 0.26 s | 17 MB | 1,555 | 0 |
| 100,000 | clustered | 0.04 s | 3.1 s | 0.32 s | 21 MB | 2,450,000 | 0 |
| 1,000,000 | random + planted | 1.0 s | 86 s | 0.74 s | 198 MB | 1,584 | 0 |
| 1,000,000 | clustered | 0.9 s | 87 s | 0.40 s | 201 MB | 24,500,000 | 0 |

- Correctness: at 10,000 the result equals a full brute-force comparison. At 100,000 and 1,000,000 every planted pair was found, a 200-hash sample matched brute force exactly, the incremental query missed nothing, and no pair above `k` was reported.
- Times were measured with Python's memory tracing switched on, which adds some overhead.
- The all-pairs pass at one million hashes did about 1.2 × 10^10 comparisons. An incremental run for a new video avoids that pass.

## Sample run (2026-10-13)

`video-agent --config config/sample.yaml run --max-videos 5`, using the short queries in [config/queries_sample.yaml](../config/queries_sample.yaml). The long descriptive queries of that time returned only 2 Internet Archive candidates across 6 queries, because that search requires every term to match.

| Stage | Result |
|---|---|
| Discovery | 9 queries on the Internet Archive, 48 candidates. YouTube, Vimeo and Wikimedia `not_configured`; Bilibili `unsupported`. |
| Eligibility | 20 eligible, 28 pending review, 0 rejected |
| Why pending | 13 with a no-derivatives license; 15 with a usable license but no public video file under the 60 MB cap |
| Acquisition | 5 attempted, 5 downloaded and verified against the archive's size and sha1; 2 retries |
| Extraction | 485 frames at 1 per second, 0 errors, about 76 frames per second |
| Quality filters | 470 accepted, 15 rejected, 0 quarantined; 29 dark frames flagged and kept |
| Deduplication | 105 kept of 470: 208 temporally redundant, 157 near-duplicate, 0 exact |
| Screening (YOLO11n, COCO) | 470 frames screened; a person detected in 260; 0 knife detections |
| Verification | 0 verified, 485 unverified |
| Provenance | 485 of 485 frames trace back through video, candidate, query, decision and evidence |
| Storage | 44 MB of video, 35 MB of frames |

### What the frames showed

Contact sheets of the selected frames from all five videos were reviewed. The sample proved the pipeline works; it was **not useful weapon data**.

| Video | Category assigned from metadata | What it is |
|---|---|---|
| Bank robbery surveillance clip (public domain, 25 s) | cctv_weapon_positive | Real CCTV: a teller counter and a car park. No weapon visible in the frames reviewed. |
| Home-invasion doorway clip (CC BY, 93 s) | cctv_weapon_positive | Real night-time infrared security footage of people at a door. No weapon clearly visible at review size. |
| "Ghost in hotel" clip (public domain, 209 s) | cctv_weapon_positive | CCTV-style footage with captions and title cards; looks staged or edited. |
| ProPublica FBI image-analysis explainer (CC BY, 117 s) | cctv_hard_negative | Mostly graphics and text around a few security-camera stills. |
| "416 Overnight" (CC BY, 40 s) | ordinary_weapon_positive | An animated map of incident markers. Not camera footage. |

- Metadata ranking alone picked three of five videos that are not operational footage.
- The screening model reported "umbrella" on all 41 frames of the map animation, a false positive and the reason detections are stored as evidence and never as labels.
- Title cards, captions and a loading spinner passed the quality filters of that time.

## Category run `cat-5_v4` (2026-10-13)

Four weapon categories, 26 queries, 5 videos per category, a goal of 50 usable frames per category, YouTube + Vimeo + Internet Archive, `yolov8s-oiv7.pt`. **No category reached its goal.**

| Category | Candidates found | Full metadata matches | Downloadable | Videos | Usable frames | Goal 50 |
|---|---|---|---|---|---|---|
| A. CCTV weapon-positive | 229 | 46 | 1 | 0 | 0 | not met |
| B. Ordinary weapon-positive | 237 | 155 | 3 | 2 | 46 | not met |
| C. Hard negatives | 240 | 55 | 1 | 0 | 0 | not met |
| D. Auxiliary movie | 170 | 80 | 4 | 0 | 0 | not met |

Of 876 candidates, 792 were on Vimeo and YouTube, where the rules allowed search only at that time, and 10 were downloadable at all. Category B's 46 frames came from two public-domain clips (a 1930s newsreel and an 1894 film); the detector confirmed none of them as containing a weapon-class object.

## How the search was corrected

The first three runs reported goals as met while the frames were wrong. Looking at the frames found a police K9 bodycam clip and a video game filed as CCTV weapon-positive; cybersecurity tutorials filed as CCTV hard negatives; a Hiroshima documentary matched through the tag "Nuclear weapons"; a school-shooting video filed as a hard negative; and an adult film in the movie category. Each was fixed in `discovery/query_planner.py` and is covered by a test:

- a concept must be in the title, tags or first 200 characters of the description to count as the subject;
- games, templates, cartoons and adult content are excluded;
- bare "surveillance", body cameras and dash cameras are not CCTV;
- nuclear, chemical and mass-destruction "weapons" are not hand-held weapons;
- Vimeo needs short concept queries.

## Pretrained detector calibration (`yolov8s-oiv7.pt`, confidence 0.25)

Measured on frames that visibly contain weapons:

| Video | Frames | Frames with a weapon-class box |
|---|---|---|
| Man holding an AR-15 | 293 | 83 (all "Rifle") |
| Navy pistol qualification, pistols held | 60 | 0 |
| 1940s rifle-firing film | 290 | 0 |
| Feature film with handguns | 223 | 0 |

It found a large, close, held rifle and missed pistols and small or distant weapons. It was later replaced for weapon runs by a detector fine-tuned on YouTube-GDD.

## Run `yt-1_sample` (2026-10-13)

YouTube and the Internet Archive, category `ordinary_weapon_positive`, keeping only frames with a person detected.

| Stage | Result |
|---|---|
| YouTube search | 6 queries, 46 candidates, all pending review |
| Internet Archive search | 6 queries, 28 candidates: 13 eligible, 14 pending, 1 rejected |
| Download | 6 of 6 verified; 2 skipped for length; 1 retry |
| Frames | 477 extracted, 208 accepted by quality |
| Person filter | 5 kept, 203 set aside |
| Final selection | 1 frame, a false positive |

Five of the six videos were the same animated incident map from one uploader, and the sixth was below the resolution minimum. A cap of 2 videos per uploader was added afterwards.
