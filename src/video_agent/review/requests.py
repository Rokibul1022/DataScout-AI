"""Draft permission-request messages for videos that cannot be downloaded automatically.

This module only writes text files for a person to read, edit and send
themselves. It contacts nobody.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..dataset.organizer import DatasetLayout
from ..db.repository import Repository

TEMPLATE = """\
DRAFT - not sent. Review, edit and send it yourself.
To: the uploader of the video below (find their contact details on their channel page)
Subject: Request to use your video for computer-vision research

Hello {uploader},

I am writing about your video:

  {title}
  {url}

{purpose}

I would like to ask for two things:

  1. A copy of the original video file, sent to me directly (a download link
     or file transfer is fine).
  2. Your written permission to use it for this purpose.

How it would be used:

  - Only still frames taken from the video would be used, not the video itself.
  - The frames would be used for research, to train and test image-recognition
     software.
  - {sharing}
  - You can withdraw your permission at any time and I will remove the frames.

If you did not make this video or do not own the rights to it, please tell me
and I will not use it. If you agree, a short reply saying so is enough, and I
will keep your reply as the record of permission.

Thank you for your time.

{sender}

---
Reference for my records (not part of the message): candidate {candidate_id}, platform {platform}.
When the file and the reply arrive, register them with:
  video-agent import-local FILE --category {category} --evidence rights_holder_supplied_file \\
      --reviewer "YOUR NAME" --issuer "{uploader}" --artifact REPLY_FILE
"""


def write_request_drafts(
    repo: Repository,
    layout: DatasetLayout,
    *,
    top: int = 10,
    purpose: str | None = None,
    sender: str | None = None,
    share_publicly: bool = False,
    platforms: tuple[str, ...] = ("youtube", "vimeo", "bilibili"),
) -> dict[str, Any]:
    """Write one draft per pending candidate, best-ranked first. Existing drafts are left alone."""
    marks = ",".join("?" * len(platforms))
    rows = repo.fetchall(
        f"""SELECT candidate_id, platform, title, url, uploader, primary_category FROM candidates
            WHERE state = 'pending_review' AND platform IN ({marks})
            ORDER BY (category_match = 'match') DESC, metadata_score DESC, candidate_id LIMIT ?""",
        (*platforms, int(top)),
    )
    out_dir = layout.annotations / "permission_requests"
    out_dir.mkdir(parents=True, exist_ok=True)
    written, kept = [], 0
    for r in rows:
        path: Path = out_dir / f"{r['candidate_id']}.txt"
        if path.exists():
            kept += 1
            continue
        text = TEMPLATE.format(
            uploader=r["uploader"] or "there",
            title=r["title"] or "(untitled)",
            url=r["url"],
            purpose=purpose or "I am building a private research dataset for software that detects "
                               "weapons in camera footage, with the aim of improving public safety.",
            sharing="The frames would be shared publicly as part of a research dataset." if share_publicly
            else "The frames would stay private and would not be redistributed.",
            sender=sender or "[your name and contact details]",
            candidate_id=r["candidate_id"],
            platform=r["platform"],
            category=r["primary_category"],
        )
        path.write_text(text, encoding="utf-8")
        written.append(path.name)
    return {"written": len(written), "already_existed": kept, "folder": str(out_dir), "sent": 0,
            "note": "Drafts only. Nothing was sent."}
