# Dataset sample

What the agent produces, in two parts.

1. **Example images:** 10 frames from 2 Internet Archive videos listed there as public
   domain. They come from an earlier run of the project.
2. **Records of a full run (frames-8):** the frame list, predicted boxes and evaluation report, **without
   images**, because most of that run's videos may be used for private research only.

## Example images

| Path | Content |
|---|---|
| `images/<category>/` | The frames |
| `annotated/<category>/` | The same frames with the detector's predicted boxes drawn on |
| `images.csv` | Source, creator, licence and time of every image |
| `images_predicted_boxes.jsonl` | Predicted boxes in pixels |

| Source | Creator | Frames |
|---|---|---|
| [Bombing of Times Square Armed Forces Recruitment Office](https://archive.org/details/TimesSquareRecruitmentOfficeBombing) | Federal Bureau of Investigation | 9 |
| [Cowboy Shoots At Audience](https://archive.org/details/CEP146) | Thomas Edison | 1 |

The licence shown is the one the archive lists; check the source page before reusing an image. A category is
what the search was looking for, **not a label**: a folder named `weapon_positive` does not mean a weapon is
visible. Boxes are model predictions that nobody has checked, and they contain mistakes.

**The boxes in these examples are poor.** In the 9 street-camera frames every `gun` box is a false detection: it
lies on shop signs or vehicles, and the video shows a bombing, with no gun to be seen. In the 1 film frame the
box covers the whole man rather than the pistol. They are kept to show the detector's real output, and they show
why predicted boxes must be reviewed before any use.

## Records of the frames-8 run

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

| File | Content |
|---|---|
| `frames-8_records/frames.csv` | One row per frame: category, source video link, time, size, licence and usage |
| `frames-8_records/predicted_boxes.jsonl` | Predicted boxes per frame |
| `frames-8_records/evaluation_summary.md` | Results per category, detector accuracy, quality and duplicates |

## Layout of a full dataset

```text
frames/<category>/<video id>/<frame id>.jpg
annotated/            the same frames with predicted boxes drawn
annotations/          frame and video lists, predicted boxes, review queue
selections/           selection lists and suggested splits
eval/ and reports/    quality and evaluation reports
```

A source link is not permission to download or reuse a video; each video keeps its owner's terms.
