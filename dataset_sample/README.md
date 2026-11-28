# Dataset sample: frames-8

A sample of what the agent produces, taken from one real run.

- **Images:** 11 of the run's 485 frames, the ones whose licence allows sharing (CC BY).
- **Records:** the frame list, predicted boxes and evaluation report for **all 485 frames**.
  The other 474 images are not included: their videos may be used for private research only.

## Files

| Path | Content |
|---|---|
| `images/<category>/` | The 11 shareable frames |
| `annotated/<category>/` | The same frames with the detector's predicted boxes drawn on |
| `images.csv` | Source, creator, licence and time of each included image |
| `frames.csv` | All frames: category, source video link, time, size, licence and usage |
| `predicted_boxes.jsonl` | Predicted boxes for all frames, in pixels |
| `evaluation_summary.md` | Results per category, detector accuracy, quality and duplicates |

## Image credit

"Excessive mobile addiction is not good." by Jamal70, [source](https://blurt.media/videos/watch/5652701c-ae94-4767-96af-6a0c50571a8e), listed as **CC BY**. Changes:
still frames were extracted from the video; the copies in `annotated/` also have boxes drawn on them.

All 11 images come from this one video and show one person speaking to the camera. The search filed it
under `ordinary_hard_negative` (an everyday scene with no weapon). That is a search intention, **not a label**, and
the images do not show the variety of a full run.

## The whole run

- Frames in the run's selection: **485**
- Verified by a person: **0**
- Frames with predicted boxes listed: **485**

| Intended category | Frames |
|---|---|
| `auxiliary_movie` | 143 |
| `ambiguous_toy_weapon` | 131 |
| `ordinary_weapon_positive` | 94 |
| `cctv_weapon_positive` | 60 |
| `ordinary_hard_negative` | 31 |
| `cctv_hard_negative` | 26 |

| Platform | Frames |
|---|---|
| `youtube` | 454 |
| `pixabay` | 20 |
| `peertube` | 11 |

| Usage restriction | Frames |
|---|---|
| `private_research_only` | 474 |
| `none` | 11 |

## Layout of a full dataset

```text
frames/<category>/<video id>/<frame id>.jpg
annotated/            the same frames with predicted boxes drawn
annotations/          frame and video lists, predicted boxes, review queue
selections/           selection lists and suggested splits
eval/ and reports/    quality and evaluation reports
```

Boxes are model predictions that nobody has checked, and they contain mistakes. A source link is not permission
to download or reuse a video; each video keeps its owner's terms.
