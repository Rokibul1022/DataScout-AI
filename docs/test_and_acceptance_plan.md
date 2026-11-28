# Test and Acceptance Plan

Status: **implemented.** This document is the plan; the actual results of running it are in the README. The synthetic corpus as built differs slightly from the table below: there is no separate `blurry.mp4` (blur thresholds are tested on constructed images), and the damaged-file and damaged-frame cases are generated inside the tests.

Related documents: [architecture.md](architecture.md), [platform_matrix.md](platform_matrix.md), [data_schema.md](data_schema.md).

## 1. Test levels

| Level | Runs by default | Network | Purpose |
|---|---|---|---|
| Unit | Yes | No | Pure functions and single modules |
| Integration | Yes | No | Several stages together on the synthetic corpus |
| End-to-end | Yes | No | Whole pipeline through local import, including kill and resume |
| Benchmark (`pytest -m benchmark`) | No; run on request | No | Measured speed and correctness of the perceptual-hash search |
| Live (`pytest -m live`) | No; needs your go-ahead each time | Yes | Real platform behaviour for adapter verification |

No default test performs a live search or download.

## 2. Test corpus

All default tests use clips generated on this machine with ffmpeg's built-in sources, so the corpus is fully authorized and contains no real footage.

| Clip | Content | Exercises |
|---|---|---|
| `moving.mp4` | Shapes moving over a test pattern, 30 s | Fixed sampling, timestamps, motion sampling |
| `static.mp4` | A still image for 30 s | Temporal redundancy, perceptual dedup |
| `scenes.mp4` | Four distinct segments | Scene-change sampling |
| `dark.mp4` | Very low brightness | Exposure flagging without rejection |
| `blurry.mp4` | Heavy blur | Blur thresholds per category |
| `lowres.mp4` | 176×144 | Resolution policy, no upscaling |
| `vfr.mp4` | Variable frame rate | Timestamp handling |
| `truncated.mp4` | Valid file cut mid-stream | Partial readability, quarantine |
| `not_video.mp4` | Random bytes | Integrity rejection |
| `reencoded.mp4` | `moving.mp4` at a different bitrate | Perceptual duplicates across encodings |

Platform adapters are tested against recorded JSON fixtures written by hand to match the documented response shapes, with all text fields treated as untrusted (including fixtures that contain markup, control characters and path-like strings).

## 3. Unit and integration tests

### Discovery and normalization

- Each platform payload maps to the candidate schema; missing optional fields stay null.
- URL variants of one video produce one `candidate_id`.
- One video found by several queries yields one candidate and several `candidate_queries` rows.
- A video found under two categories is flagged for conflict review.
- Untrusted titles and descriptions cannot alter file paths, log structure or SQL.

### Adapter failures

- Missing credentials → `not_configured`, run continues.
- Unsupported operation → `unsupported`, run continues.
- HTTP 400, 401, 403, 404, 500, 503 → structured error with a category.
- Quota exhausted → adapter stops cleanly and records the point to resume from.
- Timeout, connection reset, empty body, malformed JSON, unexpected schema → structured error, no crash.
- yt-dlp search fallback is not invoked when its flag is false.

### Rate limiting and retry

- HTTP 429 with `Retry-After` waits at least that long.
- HTTP 429 without it uses backoff.
- Backoff delays grow exponentially, stay under the cap, and include jitter (seeded for determinism).
- Attempts stop at the configured maximum and the failure is recorded.
- The limiter never exceeds the configured rate under concurrent workers.
- Non-retryable errors (policy rejection, 404) are not retried.

### Permission gate

- Every combination of `content_permission` × `method_permission` × hard restriction gives the documented result.
- Eligibility is identical with the yt-dlp backend enabled and disabled.
- A YouTube candidate with a Creative Commons license and nothing else is `pending_review`.
- A reviewer approval with no typed evidence changes nothing.
- Free-text notes claiming permission change nothing.
- `rights_holder_supplied_file` and `own_content` do not unlock `ytdlp` or `official_direct`.
- `platform_official_download` cannot be created through the reviewer interface.
- `platform_written_permission` that is expired, out of scope, for a different method, missing its artifact or failing its hash check gives `pending_review`.
- Each hard restriction rejects even when valid `platform_written_permission` exists.
- Updates and deletes on evidence and decision rows are refused by the database.
- Revoking evidence returns an eligible candidate to `pending_review`.
- The pre-download re-check blocks a candidate whose evidence was revoked after it was queued.
- Every downloaded video row references a decision, and every decision references existing evidence.
- Configuration cannot mark a registry entry `permitted`; an attempt fails config validation.
- The yt-dlp backend refuses any option set containing cookies, credentials, or bypass options.

### License handling

- Each row of the license table maps to its documented `content_permission`, `usage_restriction` and `share_alike` values: `cc0`, `cc_by`, `cc_by_sa`, `cc_by_nc`, `cc_by_nc_sa`, `cc_by_nd`, `cc_by_nc_nd`, `platform_standard`, `unknown`.
- A license with both NC and ND terms resolves to `unknown`.
- Any ND license leaves the candidate in `pending_review`.
- A license string that is missing, misspelled or unrecognised resolves to `unknown`.
- A license claimed only in a title or description has no effect.
- A granted license with `method_permission` not permitted is still not `eligible`.
- `usage_restriction` and `license_normalized` appear on every line of the frame and video manifests.
- A `redistribution` export contains no `private_research_only` frame and no frame without granted content permission, and logs each exclusion with its reason.
- A `redistribution` export lists every `share_alike` frame in the attribution file.
- A `private_research` export includes non-commercial frames and keeps their restriction field.
- Reviewer content evidence with no recorded restriction defaults to `private_research_only`.

### Candidate state transitions

- Every legal transition succeeds; every illegal one raises.
- A license change detected before acquisition returns the candidate to `pending_review`.

### Acquisition and interruption

- A valid existing file with matching checksum is not downloaded again.
- Storage cap reached → no download starts, candidate stays `eligible`, event recorded.
- Free-space floor reached → same behaviour.
- A download interrupted mid-transfer leaves only a `.part` file and never a final-named file.
- Process killed during a download: on restart the row leaves `acquisition_in_progress`, the interruption and resume are logged, and the download completes once.
- Timeout produces a retryable failure.
- Checksum mismatch after transfer → quarantine.

### Video validation

- Valid clip: duration, resolution, frame rate and codec recorded.
- `truncated.mp4` and `not_video.mp4` are quarantined with a reason.
- Zero-byte and undersized files are rejected.
- The source file's checksum is unchanged after all processing.

### Frame extraction

- Fixed sampling at 1 fps on a 30 s clip gives the expected count and timestamps within tolerance.
- Frame IDs and filenames are identical across two independent runs.
- `vfr.mp4` timestamps match presentation times.
- Scene sampling finds the cuts in `scenes.mp4`.
- Motion sampling extracts fewer frames from `static.mp4` than from `moving.mp4`.
- Output is never larger than the source resolution.
- Per-video and per-job limits are respected.
- A partially readable video yields the readable frames and a recorded failure reason.
- Extraction killed midway resumes from the checkpoint with no duplicate frame rows or files.

### Quality filters

- Corrupt, truncated and zero-dimension images are caught by the integrity filter.
- Blur, brightness, contrast and resolution metrics fall on the expected side of each threshold for constructed images.
- Per-category thresholds are applied.
- Dark frames are flagged and kept.
- Low-resolution CCTV frames are kept.
- Every evaluated frame has a row per filter with a decision and a reason.
- Uncertain frames land in quarantine and the file still exists.

### Deduplication

- Level 1 finds byte-identical files.
- Level 2 finds the same image saved at different quality.
- **Level 2 guarantee:** a property test generates random hash sets with planted pairs at distances 0 to `k + 2`, for several `k`, and compares the multi-index result to brute force. Required: zero missed pairs at distance ≤ `k` and zero pairs reported above `k`. Repeated on hashes of real frames from `moving.mp4` and `reencoded.mp4`.
- The index refuses a query with a larger `k` than it was built for.
- The incremental pass (new hashes against an existing index) finds exactly the pairs the all-pairs pass finds for the same data.
- A pair sharing several segments is reported once.
- Block size does not change the result: the same input with a small and a large memory limit gives identical pairs.
- Level 3 blocked search equals an unblocked brute-force result on a small set.
- Level 4 thins `static.mp4` to the expected number of representatives.
- Every removed frame has a record naming the level, the representative and the distance.
- No file is deleted by any dedup level.
- Threshold evaluation against a reviewed sample reports precision and missed-duplicate rate, or `not_evaluated` when there is no sample.

### Deduplication speed benchmark

The Level 2 search runs in memory with numpy. Its speed is measured, not assumed.

- **How to run:** `video-agent bench-dedup`, or `pytest -m benchmark`. Not part of the default suite.
- **Data:** synthetic 64-bit hashes from a seeded generator, with planted pairs at known distances from 0 to `k + 2`. Purely random hashes would contain almost no near-duplicates, so a second data set clusters hashes the way consecutive video frames do, to exercise large buckets.
- **Sizes:** 10,000, 100,000 and 1,000,000 hashes, at the configured default `k`.
- **Measured at each size:** index build time, all-pairs time, incremental time for a batch of 1,000 new hashes, peak memory, and number of candidate comparisons performed.
- **Correctness in the same run:** at 10k, the full result equals brute force. At 100k and 1M, every planted pair at distance ≤ `k` is found, no pair above `k` is reported, and a random sample of hashes is checked against brute force over the whole set. Zero misses required.
- **Recorded with the result:** CPU, RAM, Python and numpy versions, and the date.
- **Reporting:** the real numbers are written to `reports/dedup_benchmark.json` and copied into the README. A run that fails or is skipped is reported as such.

No timing appears in these documents because the benchmark has not been run. A time budget for 1M hashes will be proposed after the first measurement on the chosen machine.

### Review states and verified separation

- New frames are `unreviewed`.
- Setting `verified_positive` or `verified_negative` without a review row is refused by the database.
- A `verified_negative` review without the absence attestation is refused.
- Screening can write only `candidate_*`.
- A frame with no detections in a weapon-positive category does not become `candidate_negative`.
- Screening never writes `person_holding_weapon`; only a review does.
- The unverified selection has no label-named field.
- Verified selection files contain only frames with review rows.
- The exporter raises when asked to label an unverified frame.
- A second review supersedes the first without altering the first row.
- Review import rejects rows with a missing reviewer or an unknown frame ID.

### Manifest consistency and resume

- Running every stage twice yields identical row counts and identical exports.
- Every frame row points to an existing video row; every video row to a candidate.
- Every `image_path` in the manifest exists on disk, or the frame is recorded as missing.
- Provenance completeness is computed correctly for a constructed case with one broken link.
- A migration applied to a populated database preserves all rows and IDs.

### Evaluation and reports

- Each metric is checked against a hand-computed value on a small constructed database.
- Each rate in the report includes its formula and denominator.
- A zero denominator reports `not_evaluated`, not zero and not an error.
- A stage that has not run reports `not_evaluated`.
- Reports contain no model-performance metrics when no verified labels exist.
- All five report files plus the summary are written and parse correctly.
- Split recommendations never place frames from one video, or videos from one uploader, in two splits.
- Auxiliary movie footage does not appear in operational evaluation splits.

### Configuration and dry run

- Invalid configuration fails before any work starts, with the offending key named.
- Secrets never appear in logs or reports.
- Dry run leaves the dataset directory and database byte-identical.

## 4. End-to-end run

1. Generate the synthetic corpus.
2. Place the clips in `import/` with `own_content` evidence.
3. Run the full pipeline.
4. Kill the process during extraction, then run again.
5. Inspect the database, both manifests, the frame folders, the selections and all reports.

Expected: valid clips processed, `truncated.mp4` and `not_video.mp4` quarantined, no duplicate rows after the resume, all frames `unreviewed`, verified selections empty, reports populated for stages that ran.

## 5. Adapter verification checklist (live, opt-in)

An adapter moves from `unverified` to `operational` only when every applicable item passes on a recorded date. Each live run needs your go-ahead.

| # | Check | YouTube | Vimeo | Bilibili |
|---|---|---|---|---|
| 1 | Credentials accepted; a bad key gives a clean `not_configured` or auth error | required | required | n/a |
| 2 | A real search returns records that normalize without loss | required | required | n/a unless an official interface is found |
| 3 | License field values match the documented set | required | required | n/a |
| 4 | Duration and resolution fields parse correctly | required | required | n/a |
| 5 | Quota or rate-limit response is handled and the run resumes | required | required | n/a |
| 6 | Manual URL intake resolves metadata through a permitted interface | required | required | required |
| 7 | Current platform terms re-read and cited with a date in `platform_matrix.md` | required | required | required |
| 8 | Official download link issued for an uploader-enabled video whose license gives `content_permission = granted` | n/a (no permitted method) | required before any Vimeo download | n/a |
| 9 | One authorized acquisition completes, validates, and survives an interrupt and restart | n/a | required | n/a |
| 10 | Real license strings map to the license table; any unmapped string is recorded and treated as `unknown` | required | required | n/a |

Live acquisition tests are limited to at most two videos that pass the full permission gate. If no such video exists, check 9 stays open and acquisition for that platform stays `unverified`. Search can be `operational` while acquisition is not; the two are tracked separately.

## 6. Acceptance criteria

The build is accepted when all of these hold:

1. The full default test suite passes, and the actual pass, fail and skip counts are reported as run.
2. The end-to-end run completes, including the kill and resume, with no duplicate records.
3. No code path downloads a candidate that the policy function does not return as `eligible`.
4. With the yt-dlp backend enabled and no evidence recorded, zero candidates are eligible on YouTube and Bilibili.
5. The Level 2 property test reports zero missed pairs.
6. Verified selections are empty until a review is imported, and contain exactly the reviewed frames afterwards.
7. Source video checksums are unchanged after processing, and no raw frame has been deleted.
8. Every reported rate carries its formula and denominator; unrun stages read `not_evaluated`.
9. Every adapter's status in the documentation matches the recorded checklist outcome.
10. The README lists setup, commands, configuration, limitations and the real test output.
11. The dedup benchmark has run at 10k, 100k and 1M hashes with zero missed pairs, and its measured times and memory are reported with the machine details.
12. Every license-table row behaves as documented, and a redistribution export contains no non-commercial or unknown-license frame.

## 7. What will not be claimed

- That a platform integration works, before its live checklist passes.
- That any frame is positive or negative, before a reviewer says so.
- That the dataset is labeled, annotated with boxes, or ready for training.
- Any detection accuracy figure.
- That a large frame count means a diverse or representative dataset.
