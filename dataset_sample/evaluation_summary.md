# Dataset summary

Generated 2026-10-15T06:55:25Z.

These are operational metrics computed from the manifest and the files on disk. They are not model-performance metrics. Folder names are intended categories; a frame is positive or negative only after human review.

## Results per category

| Category | Found | Downloadable | Videos | Frames | Usable | Goal | Detector-confirmed | With person | With weapon object |
|---|---|---|---|---|---|---|---|---|---|
| cctv weapon positive | 1406 | 1232 | 18 | 617 | 60 | 50 (met) | 60 | 37 | 60 |
| ordinary weapon positive | 643 | 324 | 7 | 390 | 94 | 50 (met) | 94 | 92 | 94 |
| cctv hard negative | 1719 | 1457 | 24 | 853 | 26 | 50 (NOT met) | 26 | 26 | 0 |
| auxiliary movie | 562 | 277 | 6 | 493 | 143 | 50 (met) | 143 | 106 | 143 |
| ordinary hard negative | 657 | 621 | 9 | 99 | 31 | 50 (NOT met) | 31 | 31 | 0 |

- **cctv hard negative**: 1500 candidates only partly or not at all matched the category in their metadata; 196 candidates are pending review; 853 frames extracted, 14 failed quality, 804 had no detected person or object, 9 were duplicates.
- **ordinary hard negative**: 435 candidates only partly or not at all matched the category in their metadata; 32 candidates are pending review; 99 frames extracted, 1 failed quality, 29 had no detected person or object, 38 were duplicates.

Usable frames passed the quality filters, were kept by the person/object step, and survived deduplication. The person and weapon-object counts are detector evidence, not labels.

## Detector accuracy (measured on YouTube-GDD's human-verified labels)

Model `best.pt` on the test split (491 images, 2026-10-14T04:49:52Z).

| Class | Boxes | AP50 | AP50-95 | Precision | Recall | at confidence |
|---|---|---|---|---|---|---|
| gun | 868 | 0.729 | 0.507 | 0.883 | 0.637 | 0.5 |
| person | 386 | 0.917 | 0.806 | 0.941 | 0.860 | 0.5 |

Gun recall by box size: small 0.06 (67 boxes), medium 0.34 (187 boxes), large 0.79 (614 boxes).

Scored against YouTube-GDD's human-verified labels (classes person and gun). It measures the detector on that data's mostly outdoor shooting footage; CCTV-style frames are not represented in it, so performance there can differ.

## Second-detector agreement on the kept frames

Second detector: `ultralytics-yolo`. Agreement raises confidence in a box; a box the second detector lacks proves little, because that detector has low gun recall (see detector_benchmark).

| Category | Frames | Gun boxes corroborated | Person boxes corroborated |
|---|---|---|---|
| ambiguous toy weapon | 131 | 0.3731 (75 / 201) | 0.2839 (44 / 155) |
| auxiliary movie | 143 | 0.0792 (16 / 202) | 0.8079 (122 / 151) |
| cctv hard negative | 26 | not_evaluated (0 / 0) | 0.6667 (18 / 27) |
| cctv weapon positive | 46 | 0.0 (0 / 51) | 0.7812 (25 / 32) |
| ordinary hard negative | 31 | not_evaluated (0 / 0) | 0.9189 (34 / 37) |
| ordinary weapon positive | 94 | 0.4851 (49 / 101) | 0.8316 (79 / 95) |

## Acquisition

| Metric | Value |
|---|---|
| Candidates discovered | 5018 |
| Rejected | 241 |
| Pending review | 834 |
| Ever judged eligible | 3943 |
| Successful downloads | 67 |
| Failed downloads | 3 |
| Acquisition success rate | 0.9054 (67 / 74) |
| By platform | {'internet_archive': 144, 'peertube': 256, 'pixabay': 619, 'vimeo': 651, 'youtube': 3348} |
| Licenses | {'cc0': 178, 'cc_by': 202, 'cc_by_nc': 95, 'cc_by_nc_nd': 243, 'cc_by_nc_sa': 71, 'cc_by_nd': 108, 'cc_by_sa': 65, 'pixabay_license': 619, 'platform_standard': 3318, 'public_domain': 89, 'unknown': 30} |

## Extraction

| Metric | Value |
|---|---|
| Videos processed | 67 |
| Videos failed | 0 |
| Frames extracted | 2607 |
| Average frames per video | 38.9104 (2607 / 67) |
| Frames per category | {'ambiguous_toy_weapon': 155, 'auxiliary_movie': 493, 'cctv_hard_negative': 853, 'cctv_weapon_positive': 617, 'ordinary_hard_negative': 99, 'ordinary_weapon_positive': 390} |
| Throughput (frames per second) | 65.3318 (2607 / 39.904) |
| Extraction error rate | 0.0299 (2 / 67) |

## Frame quality

| Metric | Value |
|---|---|
| Frames evaluated | 2607 |
| By outcome | {'accepted': 2493, 'quarantine': 2, 'rejected': 112} |
| Corrupt or unreadable | 0 |
| Rejected, by filter | {'blur': 90, 'contrast': 0, 'exposure': 4, 'graphic': 23, 'integrity': 0, 'resolution': 0} |
| Flagged dark (kept) | 16 |
| Quarantined for manual review | 2 |
| Rejection rate | 0.043 (112 / 2607) |

## Deduplication

| Metric | Value |
|---|---|
| Frames evaluated | 680 |
| Exact duplicates | 1 |
| Near duplicates | 184 |
| Temporally redundant | 10 |
| Frames retained | 485 |
| Redundancy rate | 0.2868 (195 / 680) |
| Threshold evaluation against a reviewed sample | not_evaluated |

## Screening (evidence only)

| Metric | Value |
|---|---|
| Frames screened | 2493 |
| Frames with a person detected | 1447 |
| Frames by detected class | {'person': 1447, 'gun': 856} |

## Scene relevance (selection aid, not a label)

| Metric | Value |
|---|---|
| Kept: a person was detected | 680 |
| Set aside: no person detected | 1813 |
| Set-aside rate | 0.7272 (1813 / 2493) |

## Diversity

| Metric | Value |
|---|---|
| Source videos | 67 |
| Uploaders | 65 |
| Frames by platform | {'peertube': 34, 'pixabay': 65, 'youtube': 2508} |
| Selected frames by category | {'ambiguous_toy_weapon': 131, 'auxiliary_movie': 143, 'cctv_hard_negative': 26, 'cctv_weapon_positive': 60, 'ordinary_hard_negative': 31, 'ordinary_weapon_positive': 94} |

Mean pairwise perceptual-hash distance among selected frames: 31.111 of 64 (unrelated images average about 32).

## Provenance and verification

| Metric | Value |
|---|---|
| Frames | 2607 |
| Complete provenance | 1.0 (2607 / 2607) |
| Missing links | {} |
| Verified frames | 0 |
| Unverified frames | 2607 |
| Usage restrictions | {'none': 34, 'private_research_only': 2573} |

## Storage

| Item | Size |
|---|---|
| Videos | 0.037 GB |
| Frames | 0.116 GB |
| Database | 0.032 GB |
| Reports | 0.000 GB |
| Total | 0.274 GB |
| Disk free | 629.626 GB |

## Reliability

| Metric | Value |
|---|---|
| Jobs by status | {'completed': 26} |
| Retries | 447 |
| Failures | 15 |
| Failure categories | {'corrupt': 13, 'extraction': 2} |
| Skipped items | 35 |
| Interrupted jobs | 0 |
| Successfully resumed jobs | 0 |

## Model performance

Not evaluated. No verified bounding-box annotations exist, so no detection accuracy is reported.
