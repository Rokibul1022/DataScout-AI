# Platform Capability and Permission Matrix

Status: **implemented.** YouTube, Vimeo and Bilibili capabilities below still come from prior knowledge and have not been tested live (no credentials yet). The Internet Archive was exercised live on 2026-10-13; Wikimedia Commons refused an unidentified client. Every adapter stays `unverified` until the full live checklist in [test_and_acceptance_plan.md](test_and_acceptance_plan.md) passes.

Two sources were added during implementation because none of the three named platforms can pass the permission gate without a reviewer: the **Internet Archive** and **Wikimedia Commons**. Both publish per-item licenses and offer official downloads.

Related documents: [architecture.md](architecture.md), [data_schema.md](data_schema.md).

## 1. The permission gate

A candidate is eligible for acquisition only when two independent facts are both established by recorded evidence.

| Fact | Question it answers | Values |
|---|---|---|
| `content_permission` | May this footage be used for this purpose? | `granted`, `denied`, `unknown` |
| `method_permission` | Is this acquisition method permitted by the platform's applicable terms for this video? | `permitted`, `not_permitted`, `unknown` |

Decision rule, implemented as one pure function:

| content_permission | method_permission | Hard restriction present | Result |
|---|---|---|---|
| granted | permitted | no | `eligible` |
| any | any | yes | `rejected` |
| denied | any | no | `rejected` |
| granted or unknown | not_permitted, and no other method available | no | `pending_review` (awaiting local import or platform permission) |
| anything else | anything else | no | `pending_review` |

A license answers the first question only. It says nothing about the download method.

Enabling a backend in configuration is not an input to this function. The acquisition manager calls the function again immediately before every download.

### License handling

"Creative Commons" is not one license. The platform-reported license is normalized to one of the values below, and each maps to a fixed `content_permission` and `usage_restriction`.

| `license_normalized` | License | `content_permission` | `usage_restriction` | Notes |
|---|---|---|---|---|
| `cc0` | CC0 | `granted` | `none` | |
| `public_domain` | Public Domain Mark or dedication | `granted` | `none` | Added during implementation; treated like CC0. The claim is the uploader's and is not checked. |
| `cc_by` | CC BY | `granted` | `none` | Attribution fields (uploader, title, URL, license) are kept in the manifest |
| `cc_by_sa` | CC BY-SA | `granted` | `share_alike` | Flagged: anything shared must use the same license |
| `cc_by_nc` | CC BY-NC | `granted` | `private_research_only` | Never exported for redistribution |
| `cc_by_nc_sa` | CC BY-NC-SA | `granted` | `private_research_only` | Never exported for redistribution; the share-alike term is also recorded |
| `cc_by_nd` | CC BY-ND | `unknown` | n/a | Extracted frames may count as derivatives |
| `cc_by_nc_nd` | CC BY-NC-ND | `unknown` | n/a | The no-derivatives term decides the outcome |
| `pixabay_license` | Pixabay Content License | `granted` | `private_research_only` | Added 2026-10-15. Free to use, but the content may not be redistributed stand-alone; entered as private research only. Its terms on machine-learning use have not been checked. |
| `platform_standard` | The platform's default license | `unknown` | n/a | |
| `unknown` | Missing or unrecognised | `unknown` | n/a | |

Rules:

- `unknown` means `pending_review`. A reviewer can then record content evidence, such as written permission from the rights holder.
- A redistribution export refuses every frame marked `private_research_only` and every frame whose license is `unknown`. It lists `share_alike` frames with their license.
- The mapping is a table in code. A license string that does not match exactly is `unknown`; nothing is guessed from a title or description.

**What a license does not cover.** A license concerns copyright only.

- It does not cover the privacy of people who appear in the footage. That is a separate responsibility of the operator and is not assessed by this software.
- It does not cover the platform's download rules. A CC0 video on a platform that forbids automated downloading still has `method_permission = not_permitted`.

## 2. Hard restrictions

These reject a candidate, and no evidence of any type overrides them:

- Login or cookies required
- DRM-protected stream
- Private, unlisted-with-password or age-gated video
- Geo-restricted from this location
- Download explicitly disabled by the uploader, when the method in question is the platform's own download feature
- `license_implausible`: the platform shows a license that is not credible for the content. Added after a commercial film rip ("Flash Point [2007] (DVDrip)") appeared on the Internet Archive tagged CC BY. An item whose title carries rip markers (dvdrip, bdrip, brrip, bluray, webrip, hdrip, hdtv, camrip, x264, x265, xvid) is rejected whatever license it shows. This only tightens the gate; a rights holder can still supply the file through local import.

No backend is ever given cookies, a browser session, credentials for another person's account, a DRM workaround or a geo-bypass option. The yt-dlp backend is invoked with a fixed, audited option set and rejects any configuration that tries to add one.

## 3. Method-permission evidence

A reviewer's approval is not evidence. `method_permission` becomes `permitted` only through a record of one of these four types.

| Evidence type | Created by | Unlocks | Required fields |
|---|---|---|---|
| `platform_official_download` | The platform adapter, from an API response. A reviewer cannot create it. | The platform's official download link for that one video | API endpoint, response field name, sha256 of the response, retrieval time |
| `platform_written_permission` | Reviewer, with an artifact | The named method on the named platform, within the stated scope | Issuing platform, document stored in `annotations/evidence/` with sha256, issue date, scope (video IDs or channel IDs), permitted method, expiry date |
| `rights_holder_supplied_file` | Reviewer, with an artifact | `local_import` only | Rights-holder identity, correspondence file with sha256, date, sha256 of the supplied video file |
| `own_content` | Reviewer | `local_import` only | Declaration text, reviewer identity, date |

Rules:

1. **Rights-holder permission never unlocks a platform backend.** It counts toward `content_permission`, and it can authorize a file the rights holder hands over directly. It cannot authorize fetching from YouTube, Vimeo or Bilibili.
2. **Only the platform can waive the platform's terms.** Where the method registry marks a (platform, method) pair `not_permitted`, the single evidence type that changes the outcome is `platform_written_permission`, and only if its scope covers that exact candidate and method and it has not expired.
3. **Validation is mechanical.** Missing field, missing artifact, hash mismatch, scope mismatch or expiry all evaluate to `unknown`, which means `pending_review`.
4. **Free text is ignored.** Notes are stored for context. The policy function does not read them.
5. **Evidence is append-only.** Database triggers block updates and deletes. A revocation is a new record that references the old one.
6. **Decisions are traceable.** Each eligibility decision stores the evidence IDs it relied on, the policy version and the time. Every downloaded file links to its decision.
7. **`own_content` cannot reach a platform.** It applies only to a file already in the operator's hands, so a false declaration cannot bypass any platform restriction. It is still recorded with the reviewer's identity.

## 4. Method registry

Kept in code, not configuration. Configuration cannot set an entry to `permitted`.

| Platform | Method | Registry value | Basis |
|---|---|---|---|
| YouTube | `ytdlp` | `not_permitted` | Terms of Service prohibit downloading except through features the service provides or with prior written permission |
| YouTube | `official_direct` | does not exist | The Data API has no download endpoint for other users' videos |
| Vimeo | `official_direct` | `unknown` | The API can return download links where the uploader enabled downloading; the exact conditions and the API terms need verification |
| Vimeo | `ytdlp` | `not_permitted` | Not a platform-provided download feature |
| Bilibili | `ytdlp` | `not_permitted` | No platform-provided download mechanism for third parties is known |
| Bilibili | `official_direct` | does not exist | No official third-party download API is known |
| Internet Archive | `official_direct` | `permitted` when `platform_official_download` evidence exists | The archive issues a download link for each public file; reuse is governed by the item's license |
| Wikimedia Commons | `official_direct` | `permitted` when `platform_official_download` evidence exists | Commons serves original files for download and reuse under each file's license |
| Pixabay | `official_direct` | `permitted` when `platform_official_download` evidence exists | The API returns a download address per video; reuse is governed by the Pixabay Content License. Added 2026-10-15, not yet exercised live. |
| PeerTube | `official_direct` | `permitted` when `platform_official_download` evidence exists | An instance's API returns file addresses for videos whose uploader left downloads enabled; reuse is governed by each video's licence (ids 1-7 map to CC BY ... CC0). Added 2026-10-15, not yet exercised live. |
| any | `local_import` | `permitted` when `rights_holder_supplied_file` or `own_content` evidence exists | The file does not come from the platform |

## 5. Platform detail

### YouTube

| Aspect | Design | Status |
|---|---|---|
| Search | Data API v3, `search.list` then `videos.list` for duration, definition and license. Needs an API key. | worked live on 2026-10-13: 6 queries returned 48 results that normalized cleanly. Quota and rate-limit responses were not observed. |
| Quota | Default 10,000 units per day; a search costs 100 units, so about 100 searches per day. The adapter tracks units and stops cleanly at the limit. | unverified |
| License evidence | `status.license`: `creativeCommon` or `youtube`. The API does not name a variant; my understanding is that YouTube's Creative Commons option is CC BY, so it would normalize to `cc_by`. Until that is confirmed it normalizes to `unknown`. | unverified |
| Search fallback | yt-dlp `ytsearch`, an unofficial scrape of search results. **Decided: off.** | off |
| Acquisition | No permitted automated method. Local import, or `platform_written_permission`. | by design |
| Default outcome | `pending_review`, including Creative Commons videos | by design |

### Vimeo

| Aspect | Design | Status |
|---|---|---|
| Search | API `GET /videos` with a query. Needs an access token. | unverified |
| License evidence | `license` field, which names the specific variant (to be mapped to the license table), and `privacy.download` | unverified |
| Search fallback | None known. Without a token the adapter reports `not_configured`. | by design |
| Acquisition | Official download link from the API when the uploader enabled downloading. Whether the API exposes such links for other users' videos, and under which account tier and terms, must be verified. | unverified |
| Default outcome | `pending_review` until the official method is verified. After verification: `eligible` when the license table gives `granted` and an official link is issued. | by design |

### Bilibili

| Aspect | Design | Status |
|---|---|---|
| Search | No official third-party search API is known. The adapter returns `unsupported`. | unverified |
| License evidence | An original-or-repost flag only. No Creative Commons field. | unverified |
| Search fallback | yt-dlp `bilisearch` (unofficial; **decided: off**). Manual URL lists are the supported route. | off |
| Acquisition | No permitted automated method known. Local import only. | by design |
| Default outcome | Always `pending_review` | by design |

### Operator authorization (added 2026-10-14)

The user chose to allow fetching any YouTube video with yt-dlp for private research, keeping frames only, after being told that this breaks YouTube's terms of service and their own earlier specification. This is **not** the platform's permission and is recorded as what it is:

| Aspect | Behaviour |
|---|---|
| Evidence | `operator_authorization`: platform-wide, append-only, created by a named person with a statement of at least 20 characters, `purpose = private_research`, an explicit method (`ytdlp`) |
| Gate result | `method_permission = permitted_by_operator` (a distinct value, never `permitted`); content permission is granted for private research only |
| Usage | Forced to `private_research_only`, so such frames are excluded from every `redistribution` export automatically |
| Still rejected | Login, cookie, DRM, private, age-restricted, geo-restricted and `license_implausible` items; the registry entry for YouTube/yt-dlp stays `not_permitted` |
| Not covered | Other platforms and other methods; a candidate whose content is explicitly denied; anything after the evidence is revoked |
| Options | Video-only streams at most 720p, `max_filesize`, no cookies, no credentials, no bypass options. The source video is removed after frame extraction unless retention is turned on |

### Vimeo: observed on 2026-10-13

With a free-account token (scope `private public`): `GET /videos?query=` works and returns `license` (`by`, `by-nc`, `by-nd`, `by-nc-nd`, `cc0`, all mapped by the license table), `privacy.download`, `tags`, `duration`, `height`. The `filter=CC` and `filter=CC-BY` parameters work and narrow results sharply (577 results for one query without a filter, 6 with `CC-BY`). **No result carried a `download` or `files` list**, so there is no official link to record as `platform_official_download` evidence, and the registry entry for Vimeo `official_direct` stays `unknown`. `privacy.download: true` is the uploader's setting on the site; it is stored but is not a link. The API allows 50 requests per window (`X-RateLimit-*` headers); the adapter spaces requests and waits for the reset on a 429. Getting file links would need an API scope this token does not have; that is a decision for the account holder and for Vimeo's API terms, and is not worked around.

### Internet Archive (added)

| Aspect | Design | Status |
|---|---|---|
| Search | `advancedsearch.php`, restricted to `mediatype:movies` and items with a Creative Commons `licenseurl`. No credentials needed. Every query term must match, so short queries work and long descriptive ones return little. | worked live on 2026-10-13 |
| Item detail | `metadata/{identifier}` lists files with size, duration, height and sha1 | worked live |
| License evidence | `licenseurl`, mapped by exact URL pattern to the license table | worked live; 8 distinct license values seen and mapped |
| Acquisition | `download/{identifier}/{file}`, recorded as `platform_official_download` evidence. Size and sha1 from the metadata are verified after download. | worked live: 5 of 5 files downloaded and verified |
| Restrictions | `is_dark` or `access-restricted-item` → `login_required`, a hard reject | by design, not seen live |
| Default outcome | `eligible` when the license table gives `granted` and a public file fits the size cap | observed |
| Not yet exercised live | A rate-limit or quota response, and an interrupted download followed by a restart | open |

Uploads to the archive are made by third parties. A license shown there is the uploader's claim; an item mirrored from another platform (several sampled items were) may not have been the uploader's to license. This is recorded, not resolved, by the software.

### Wikimedia Commons (added)

| Aspect | Design | Status |
|---|---|---|
| Search | MediaWiki API `generator=search` with `filetype:video` | **refused live**: HTTP 403 citing the robot policy when the client sent no contact details |
| Requirement | The robot policy asks for contact details in the User-Agent. The adapter reports `not_configured` until `search.contact` is set. It never invents a contact and never imitates a browser. | by design |
| License evidence | `extmetadata.License` machine code | unverified |
| Acquisition | Original file URL from `imageinfo` | unverified |

### Local import

| Aspect | Design |
|---|---|
| Intake | Files placed in `raw_dataset/import/` with a sidecar entry naming the candidate or source |
| Evidence | `rights_holder_supplied_file` or `own_content`, plus content-permission evidence |
| Acquisition | File copy with checksum; the original in `import/` is left untouched |
| Default outcome | `eligible` once evidence validates |

## 6. Summary matrix

| Platform | Official search | Keyless fallback | License field | Permitted automated download | Default outcome |
|---|---|---|---|---|---|
| YouTube | Yes, with key | yt-dlp, off | Yes | None | `pending_review` |
| Vimeo | Yes, with token | None | Yes | Possibly, via official link; to verify | `pending_review` |
| Bilibili | None known | yt-dlp, off | No | None known | `pending_review` |
| Internet Archive | Yes, no key | n/a | Yes, per item | Yes, official download link | `eligible` when licensed and a file fits |
| Wikimedia Commons | Yes, needs contact string | n/a | Yes, per file | Yes, original file URL (unverified) | `not_configured` |
| Local import | n/a | n/a | Reviewer-entered | File copy | `eligible` with evidence |

Practical consequence: for YouTube, Vimeo and Bilibili, **local import is the only route that produces eligible videos** until Vimeo's official download path is verified. The Internet Archive is the one source where discovery through to download runs without a reviewer.

## 7. Adapter operational status

Each adapter has a recorded status, shown in reports and documentation.

| Status | Meaning |
|---|---|
| `unverified` | Built and fixture-tested only. Default. |
| `not_configured` | Credentials missing |
| `unsupported` | The platform offers no permitted mechanism for this operation |
| `operational` | The live authorized checklist passed on a recorded date |
| `degraded` | A previously passing check now fails |

An adapter is never described as working while it is `unverified`.

## 8. Search fallback decision

**Decided: the global yt-dlp search fallback stays off.** One exception, decided by the operator on 2026-10-15: `search.bilibili_ytdlp_search` searches Bilibili (which has no official search API) through yt-dlp. It is separate from the global flag and does not touch YouTube. Searching is not fetching: Bilibili frames need their own recorded `operator_authorization` (the form's second checkbox), exactly as YouTube's.

**The global fallback itself stays off.** It scrapes platform search pages, is not an official API and may be outside platform terms. Consequences:

- YouTube and Vimeo search work once you add the API key and access token. Until then both adapters report `not_configured`.
- Bilibili accepts manual URL lists only.
- All three accept manual URL lists at any time.

## 9. Risks

| Risk | Handling |
|---|---|
| Platform terms change | The registry is versioned; each decision records the policy version; a registry change re-evaluates open candidates |
| Creative Commons license misreported by an uploader | The license is recorded as platform-reported evidence, not as a guarantee; noted in the manifest |
| License changed after discovery | License is re-fetched before acquisition; a change returns the candidate to `pending_review` |
| Footage shows identifiable people | Data stays local; the agent redistributes nothing; privacy review is the operator's responsibility and is flagged in the README |
| API quota exhausted | Adapter stops cleanly, records the event and resumes on the next run |
| Evidence artifact forged or misfiled | Hash and scope checks catch misfiling. Forgery is outside what software can detect; reviewer identity is recorded for accountability. |

## 10. To verify in Stage 2

1. YouTube Data API: field names, quota costs, license values, and which Creative Commons variant `creativeCommon` denotes.
2. Vimeo API: search access with a basic token, the exact license strings it returns, presence of download links for other users' videos, API terms on downloading.
3. Bilibili: whether any official third-party search or download interface exists.
4. Each platform's current terms on automated access, re-read at implementation time and cited with a date in this file.
