"""Pipeline entry point.

    python -m pipeline.run                      # every RSS source
    python -m pipeline.run --source netgazeti   # just one
    python -m pipeline.run --dry-run            # fetch + parse, print, write nothing

Failure is ALWAYS per-source (CLAUDE.md): one broken feed must never stop the others.
Every run ends with a plain-language summary the user can paste into a chat.
"""

import argparse
import sys
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from pipeline import db, scrape
from pipeline.fetch import fetch
from pipeline.rss import parse_feed

# How long a source may go without a single new headline before a failed or empty
# fetch turns the run red. Sites block us or fall over for an hour now and then
# (Imedi 403/502, On.ge 500); the next run almost always works, so a one-off blip
# is reported in the summary but does not email us. Every outlet we follow publishes
# daily, so two days of silence means something is really broken.
QUIET_LIMIT = timedelta(hours=48)


def _force_utf8_output() -> None:
    """Print Georgian text safely on any console.

    Windows terminals still default to a legacy codepage that cannot represent
    Georgian script, which turns any headline into a UnicodeEncodeError. Linux/CI
    is already UTF-8, so this is a no-op there.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure:
            reconfigure(encoding="utf-8", errors="replace")


@dataclass
class SourceResult:
    name: str
    found: int = 0
    added: int = 0
    error: str | None = None
    dry_run: bool = False
    # When we last stored a new headline from this source; looked up only when this
    # run had a problem. None means never (or the lookup itself failed).
    last_new: datetime | None = None

    @property
    def had_problem(self) -> bool:
        return bool(self.error) or self.found == 0

    def needs_alert(self, now: datetime) -> bool:
        """True if this problem is worth a red run: it's not just a one-off blip.

        A dry run has no database to check against, so any problem counts.
        """
        if not self.had_problem:
            return False
        if self.dry_run or self.last_new is None:
            return True
        return now - self.last_new > QUIET_LIMIT

    def _quiet_note(self) -> str:
        if self.dry_run:
            return ""
        if self.last_new is None:
            return " (nothing new on record from this source)"
        hours = int((datetime.now(UTC) - self.last_new).total_seconds() // 3600)
        return f" (last new headline {hours}h ago)"

    def line(self) -> str:
        if self.error:
            return f"  {self.name}: FAILED — {self.error}{self._quiet_note()}"
        if self.found == 0:
            return (
                f"  {self.name}: 0 headlines found — feed is probably broken, needs a look"
                f"{self._quiet_note()}"
            )
        if self.dry_run:
            # Nothing was written, so we genuinely don't know what is new.
            return f"  {self.name}: {self.found} headlines found (nothing written)"
        already = self.found - self.added
        return (
            f"  {self.name}: {self.found} headlines found, {self.added} new, {already} already had"
        )


def _is_ingestable(source: dict) -> bool:
    """True if we know how to fetch this source — an RSS feed or a registered scraper."""
    return bool(source.get("feed_url")) or source["slug"] in scrape.SCRAPERS


def _fetch_and_parse(source: dict) -> list:
    """Ingest one source by its right path: HTML scraper if registered, else RSS feed.

    A scraped source (Imedi, Formula) is fetched from its listing page and parsed with
    its per-site recipe; everything else is fetched from its `feed_url` as RSS. Both
    paths return the same Article objects, so everything downstream is identical.
    """
    scraper = scrape.SCRAPERS.get(source["slug"])
    if scraper:
        return scrape.collect(scraper, source["id"], fetch=fetch, known_urls=db.known_urls)
    return parse_feed(fetch(source["feed_url"]), source["id"])


def ingest_source(source: dict, *, dry_run: bool) -> SourceResult:
    """Fetch, parse and store one source. Raises nothing — errors land in the result."""
    result = SourceResult(name=source["name_en"], dry_run=dry_run)
    try:
        articles = _fetch_and_parse(source)
        result.found = len(articles)

        if dry_run:
            for article in articles:
                published = article.published_at.isoformat() if article.published_at else "no date"
                print(f"    [{published}] {article.headline}\n      {article.url}")
            return result

        before = db.count_articles(source["id"])
        db.insert_articles(articles)
        result.added = db.count_articles(source["id"]) - before
    except Exception as exc:  # noqa: BLE001 — per-source isolation is the whole point
        result.error = f"{type(exc).__name__}: {exc}"

    if result.had_problem and not dry_run:
        try:
            result.last_new = db.last_fetched_at(source["id"])
        except Exception:  # noqa: BLE001 — can't tell, so leave None and alert
            pass
    return result


def main(argv: list[str] | None = None) -> int:
    _force_utf8_output()
    parser = argparse.ArgumentParser(description="Ingest Georgian news headlines.")
    parser.add_argument("--source", help="slug of a single source, e.g. netgazeti")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="fetch and print headlines without writing to the database",
    )
    args = parser.parse_args(argv)

    sources = db.get_sources(args.source)
    if args.source and not sources:
        print(f"No source with slug '{args.source}'.", file=sys.stderr)
        return 1

    # A source is ingestable if it has an RSS feed or a registered scraper. Anything
    # else is a source we cannot fetch yet (no feed, no scraper) — reported, not run.
    ingestable = [s for s in sources if _is_ingestable(s)]
    skipped = [s["name_en"] for s in sources if not _is_ingestable(s)]
    if not ingestable:
        print("No sources to ingest (none have a feed or a scraper).", file=sys.stderr)
        return 1

    if args.dry_run:
        print("DRY RUN — nothing will be written to the database.\n")

    results = [ingest_source(s, dry_run=args.dry_run) for s in ingestable]

    print("\nRun summary")
    for result in results:
        print(result.line())
    if skipped:
        print(f"  Skipped (no feed and no scraper yet): {', '.join(skipped)}")

    failed = [r for r in results if r.error]
    print(f"\n{len(results) - len(failed)} source(s) OK, {len(failed)} failed.")

    # Non-zero exit makes GitHub Actions go red and email us — but only for a source
    # that has gone quiet for QUIET_LIMIT, not for a one-off blip (see QUIET_LIMIT).
    now = datetime.now(UTC)
    alerts = [r for r in results if r.needs_alert(now)]
    blips = [r for r in results if r.had_problem and not r.needs_alert(now)]
    if blips:
        names = ", ".join(r.name for r in blips)
        print(f"Not alerting for {names}: one-off problem, will retry next run.")
    if alerts:
        names = ", ".join(r.name for r in alerts)
        print(f"ALERT — needs a look: {names}")
    return 1 if alerts else 0


if __name__ == "__main__":
    raise SystemExit(main())
