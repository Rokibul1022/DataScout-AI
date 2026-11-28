"""Command-line entry point: one command per stage, plus `run`."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click

from . import pipeline
from .config import ConfigError, find_tool, load_config
from .eligibility.policy import REVIEWER_EVIDENCE_TYPES, USAGE_RESTRICTIONS
from .models import CATEGORIES, utcnow

DEFAULT_CONFIG = "config/default.yaml"


def _echo(data) -> None:
    click.echo(json.dumps(data, indent=2, default=str, ensure_ascii=False))


class _Group(click.Group):
    def invoke(self, ctx):
        try:
            return super().invoke(ctx)
        except (ConfigError, pipeline.PipelineError) as exc:
            click.echo(f"error: {exc}", err=True)
            sys.exit(2)


@click.group(cls=_Group)
@click.option("--config", "config_path", default=DEFAULT_CONFIG, show_default=True, help="Config file.")
@click.option("--root", default=None, help="Override storage.root.")
@click.option("--verbose", is_flag=True)
@click.pass_context
def main(ctx: click.Context, config_path: str, root: str | None, verbose: bool) -> None:
    """Video-to-frame dataset acquisition agent."""
    ctx.obj = {"config": config_path, "root": root, "verbose": verbose}


def _open(ctx: click.Context, dry_run: bool = False) -> pipeline.Context:
    o = ctx.obj
    return pipeline.open_context(o["config"], dry_run=dry_run, root=o["root"], verbose=o["verbose"])


@main.command("validate-config")
@click.pass_context
def validate_config(ctx: click.Context) -> None:
    """Validate the configuration and report tool availability."""
    cfg = load_config(ctx.obj["config"], {"storage": {"root": ctx.obj["root"]}} if ctx.obj["root"] else None)
    _echo({
        "config": "valid",
        "storage_root": str(cfg.storage.root),
        "platforms_enabled": [p for p in cfg.platforms if cfg.platform_enabled(p)],
        "queries": {k: len(v) for k, v in cfg.queries.items()},
        "ffmpeg": find_tool("ffmpeg", cfg.tools.ffmpeg) or "NOT FOUND",
        "ffprobe": find_tool("ffprobe", cfg.tools.ffprobe) or "NOT FOUND",
        "ytdlp_search_fallback": cfg.search.ytdlp_search_fallback,
        "backends": cfg.acquisition.backends,
    })


@main.command()
@click.option("--dry-run", is_flag=True, help="Plan in memory; write nothing to the dataset.")
@click.option("--platform", "platforms", multiple=True)
@click.option("--category", "categories", multiple=True, type=click.Choice(sorted(CATEGORIES)))
@click.option("--max-queries", type=int, default=None, help="Queries per platform.")
@click.pass_context
def discover(ctx, dry_run, platforms, categories, max_queries) -> None:
    """Search the enabled platforms and store normalized candidates."""
    c = _open(ctx, dry_run)
    try:
        stats = pipeline.discover(c, platforms=list(platforms) or None, categories=list(categories) or None,
                                  max_queries=max_queries)
        if dry_run:
            pipeline.rank(c)
            pipeline.eligibility(c)
            stats["plan"] = pipeline.plan(c)
        _echo(stats)
    finally:
        c.close()


@main.command("import-urls")
@click.argument("url_file", type=click.Path(exists=True, dir_okay=False))
@click.option("--category", required=True, type=click.Choice(sorted(CATEGORIES)))
@click.pass_context
def import_urls(ctx, url_file, category) -> None:
    """Add candidates from a manual URL list."""
    c = _open(ctx)
    try:
        _echo(pipeline.import_urls(c, url_file, category))
    finally:
        c.close()


@main.command("import-local")
@click.argument("video_file", type=click.Path(exists=True, dir_okay=False))
@click.option("--category", required=True, type=click.Choice(sorted(CATEGORIES)))
@click.option("--evidence", "evidence_type", required=True,
              type=click.Choice(["own_content", "rights_holder_supplied_file"]))
@click.option("--reviewer", required=True, help="Who is recording this evidence.")
@click.option("--declaration", default=None, help="Required for own_content.")
@click.option("--issuer", default=None, help="Rights-holder identity.")
@click.option("--artifact", default=None, type=click.Path(exists=True, dir_okay=False),
              help="Correspondence file proving permission.")
@click.option("--usage", "usage_restriction", default="private_research_only",
              type=click.Choice(list(USAGE_RESTRICTIONS)))
@click.pass_context
def import_local(ctx, video_file, category, evidence_type, reviewer, declaration, issuer, artifact,
                 usage_restriction) -> None:
    """Register a user-supplied video with its permission evidence."""
    c = _open(ctx)
    try:
        cid = pipeline.import_local(c, video_file, category=category, evidence_type=evidence_type,
                                    reviewer=reviewer, declaration=declaration, issuer=issuer,
                                    artifact=artifact, usage_restriction=usage_restriction)
        _echo({"candidate_id": cid})
    finally:
        c.close()


@main.command("import-scan")
@click.pass_context
def import_scan(ctx) -> None:
    """Register every video in the dataset's import/ folder that has a sidecar JSON file."""
    c = _open(ctx)
    try:
        _echo(pipeline.import_scan(c))
    finally:
        c.close()


@main.command("import-frames")
@click.argument("folder", type=click.Path(exists=True, file_okay=False))
@click.option("--category", required=True, type=click.Choice(sorted(CATEGORIES)))
@click.option("--license-file", required=True, type=click.Path(exists=True, dir_okay=False),
              help="The license text that came with the frames. Stored as evidence.")
@click.option("--reviewer", required=True)
@click.option("--source", default=None, help="Who published the frame set.")
@click.pass_context
def import_frames(ctx, folder, category, license_file, reviewer, source) -> None:
    """Import an existing frame set. Its license text is checked against the license table."""
    c = _open(ctx)
    try:
        _echo(pipeline.import_frame_set(c, folder, category=category, license_file=license_file,
                                        reviewer=reviewer, source=source))
    finally:
        c.close()


@main.command("draft-requests")
@click.option("--top", type=int, default=10, show_default=True, help="How many of the best-ranked candidates.")
@click.option("--purpose", default=None, help="One paragraph describing your research purpose.")
@click.option("--sender", default=None, help="Your name and contact details for the signature.")
@click.option("--share-publicly", is_flag=True, help="Say the frames would be shared publicly.")
@click.pass_context
def draft_requests(ctx, top, purpose, sender, share_publicly) -> None:
    """Write draft permission requests to uploaders. Nothing is ever sent."""
    c = _open(ctx)
    try:
        _echo(pipeline.draft_requests(c, top=top, purpose=purpose, sender=sender, share_publicly=share_publicly))
    finally:
        c.close()


@main.command("authorize")
@click.option("--platform", required=True, type=click.Choice(["youtube", "vimeo", "bilibili"]))
@click.option("--method", default="ytdlp", type=click.Choice(["ytdlp"]), show_default=True)
@click.option("--reviewer", required=True, help="Your name; recorded with the statement.")
@click.option("--statement", required=True,
              help="What you authorize and why, in your own words. Stored as evidence.")
@click.pass_context
def authorize(ctx, platform, method, reviewer, statement) -> None:
    """Record that you accept a platform's terms risk for private research (not the platform's permission)."""
    c = _open(ctx)
    try:
        eid = pipeline.record_operator_authorization(c, platform=platform, method=method, reviewer=reviewer,
                                                     statement=statement)
        _echo({"evidence_id": eid, "scope": f"{platform} / {method} / private research only, never redistributed",
               "note": "run `eligibility` to re-evaluate candidates; enable acquisition.backends.ytdlp to fetch"})
    finally:
        c.close()


@main.command("check-key")
@click.pass_context
def check_key(ctx) -> None:
    """One live call (1 quota unit) to confirm the YouTube API key works."""
    c = _open(ctx)
    try:
        _echo(pipeline.check_youtube_key(c))
    finally:
        c.close()


def _stage(name: str, fn, help_text: str):
    @main.command(name, help=help_text)
    @click.pass_context
    def command(ctx) -> None:
        c = _open(ctx)
        try:
            _echo(fn(c))
        finally:
            c.close()

    return command


_stage("rank", lambda c: {"ranked": pipeline.rank(c)}, "Score candidates from metadata.")
_stage("eligibility", pipeline.eligibility, "Evaluate the permission gate for every candidate.")
_stage("extract", pipeline.extract, "Extract frames from validated videos.")
_stage("dedup", pipeline.dedup, "Mark duplicate and redundant frames.")
_stage("status", pipeline.plan, "Show candidate states and what would be downloaded next.")


@main.command()
@click.option("--max-videos", type=int, default=None)
@click.pass_context
def acquire(ctx, max_videos) -> None:
    """Download eligible candidates. The gate is re-checked before each download."""
    c = _open(ctx)
    try:
        _echo(pipeline.acquire(c, max_videos=max_videos))
    finally:
        c.close()


@main.command("filter")
@click.option("--redo", is_flag=True, help="Re-evaluate frames that already have an outcome.")
@click.pass_context
def filter_cmd(ctx, redo) -> None:
    """Run the image-quality filters."""
    c = _open(ctx)
    try:
        _echo(pipeline.filter_frames(c, redo=redo))
    finally:
        c.close()


@main.command()
@click.option("--force", is_flag=True, help="Run even if screening.enabled is false.")
@click.pass_context
def screen(ctx, force) -> None:
    """Optional model screening (evidence only)."""
    c = _open(ctx)
    try:
        if force:
            c.cfg.screening.enabled = True
        _echo(pipeline.screen(c))
    finally:
        c.close()


@main.group()
def review() -> None:
    """Human review queue."""


@review.command("export")
@click.pass_context
def review_export(ctx) -> None:
    c = _open(ctx)
    try:
        n = pipeline.review_export(c)
        _echo({"rows": n, "file": str(c.layout.annotations / "review_queue.csv")})
    finally:
        c.close()


@review.command("import")
@click.argument("csv_file", type=click.Path(exists=True, dir_okay=False))
@click.pass_context
def review_import(ctx, csv_file) -> None:
    c = _open(ctx)
    try:
        _echo(pipeline.review_import(c, csv_file))
    finally:
        c.close()


@main.group()
def evidence() -> None:
    """Permission evidence. Records are append-only."""


@evidence.command("list")
@click.argument("candidate_id")
@click.pass_context
def evidence_list(ctx, candidate_id) -> None:
    c = _open(ctx)
    try:
        cand = c.repo.get_candidate(candidate_id)
        if cand is None:
            raise pipeline.PipelineError(f"unknown candidate {candidate_id}")
        _echo(c.repo.evidence_for(dict(cand)))
    finally:
        c.close()


@evidence.command("add")
@click.argument("candidate_id")
@click.option("--type", "evidence_type", required=True, type=click.Choice(list(REVIEWER_EVIDENCE_TYPES)))
@click.option("--reviewer", required=True)
@click.option("--issuer", default=None)
@click.option("--method", default=None, type=click.Choice(["official_direct", "local_import", "ytdlp"]))
@click.option("--artifact", default=None, type=click.Path(exists=True, dir_okay=False))
@click.option("--issued-at", default=None, help="ISO date.")
@click.option("--expires-at", default=None, help="ISO date.")
@click.option("--scope-video-id", "scope_videos", multiple=True)
@click.option("--scope-channel-id", "scope_channels", multiple=True)
@click.option("--usage", "usage_restriction", default=None, type=click.Choice(list(USAGE_RESTRICTIONS)))
@click.option("--declaration", default=None)
@click.option("--notes", default=None, help="Stored for context; never read by the policy.")
@click.pass_context
def evidence_add(ctx, candidate_id, evidence_type, reviewer, issuer, method, artifact, issued_at, expires_at,
                 scope_videos, scope_channels, usage_restriction, declaration, notes) -> None:
    """Record reviewer evidence. Approval alone is not evidence: each type has required fields."""
    import shutil

    from .acquisition.validator import sha256_file

    c = _open(ctx)
    try:
        cand = c.repo.get_candidate(candidate_id)
        if cand is None:
            raise pipeline.PipelineError(f"unknown candidate {candidate_id}")
        ev = {
            "candidate_id": candidate_id, "evidence_type": evidence_type, "platform": cand["platform"],
            "kind": "method" if evidence_type == "platform_written_permission" else "content",
            "method": method, "issuer": issuer, "issued_at": issued_at or utcnow(), "expires_at": expires_at,
            "created_by": reviewer, "usage_restriction": usage_restriction, "notes": notes,
            "detail": {"declaration": declaration} if declaration else None,
        }
        if scope_videos or scope_channels:
            ev["scope"] = {"video_ids": list(scope_videos), "channel_ids": list(scope_channels)}
        if artifact:
            digest = sha256_file(Path(artifact))
            dest = c.layout.evidence / f"{digest[:16]}_{Path(artifact).name}"
            if not dest.exists():
                shutil.copyfile(artifact, dest)
            ev["artifact_path"], ev["artifact_sha256"] = dest.name, digest
        eid = c.repo.add_evidence(ev)
        _echo({"evidence_id": eid, "note": "run `eligibility` to re-evaluate the candidate"})
    finally:
        c.close()


@evidence.command("revoke")
@click.argument("evidence_id")
@click.option("--reviewer", required=True)
@click.option("--notes", default=None)
@click.pass_context
def evidence_revoke(ctx, evidence_id, reviewer, notes) -> None:
    c = _open(ctx)
    try:
        _echo({"revocation_id": c.repo.revoke_evidence(evidence_id, reviewer, notes)})
    finally:
        c.close()


@main.command()
@click.option("--purpose", default="private_research", type=click.Choice(["private_research", "redistribution"]))
@click.pass_context
def organize(ctx, purpose) -> None:
    """Export manifests, selections, the review queue and split recommendations."""
    c = _open(ctx)
    try:
        _echo(pipeline.organize(c, purpose=purpose))
    finally:
        c.close()


@main.command()
@click.pass_context
def evaluate(ctx) -> None:
    """Compute metrics from the manifest and files, and write the reports."""
    c = _open(ctx)
    try:
        pipeline.evaluate(c)
        click.echo((c.layout.reports / "summary.md").read_text(encoding="utf-8"))
    finally:
        c.close()


@main.command()
@click.option("--dry-run", is_flag=True, help="Discovery and planning only; no downloads, no dataset writes.")
@click.option("--max-queries", type=int, default=None)
@click.option("--max-videos", type=int, default=None)
@click.option("--skip-discovery", is_flag=True)
@click.pass_context
def run(ctx, dry_run, max_queries, max_videos, skip_discovery) -> None:
    """Run the whole pipeline."""
    c = _open(ctx, dry_run)
    try:
        _echo(pipeline.run(c, max_queries=max_queries, max_videos=max_videos, skip_discovery=skip_discovery))
    finally:
        c.close()


@main.command("bench-dedup")
@click.option("--sizes", default="10000,100000,1000000", show_default=True)
@click.option("--k", type=int, default=None, help="Defaults to dedup.phash_max_distance.")
@click.option("--out", default=None, type=click.Path(), help="Where to write the JSON result.")
@click.pass_context
def bench_dedup(ctx, sizes, k, out) -> None:
    """Measure the perceptual-hash search and check it against brute force."""
    from .dedup.benchmark import run_benchmark

    cfg = load_config(ctx.obj["config"], {"storage": {"root": ctx.obj["root"]}} if ctx.obj["root"] else None)
    result = run_benchmark([int(s) for s in sizes.split(",")], k if k is not None else cfg.dedup.phash_max_distance)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    _echo(result)


if __name__ == "__main__":
    main()
