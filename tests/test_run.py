"""When a run turns red: only for a source that has gone quiet, not a one-off blip."""

from datetime import UTC, datetime, timedelta

import pytest

from pipeline import run
from pipeline.run import QUIET_LIMIT, SourceResult

NOW = datetime(2026, 12, 12, 12, 0, tzinfo=UTC)


def test_a_healthy_source_never_alerts():
    assert not SourceResult("Civil.ge", found=10).needs_alert(NOW)


def test_a_one_off_block_does_not_alert():
    """Imedi answering 403 once, with news from it a few hours ago, is just a blip."""
    result = SourceResult("Imedi", error="FetchError: HTTP 403", last_new=NOW - timedelta(hours=3))
    assert not result.needs_alert(NOW)


def test_an_empty_feed_once_does_not_alert():
    result = SourceResult("Netgazeti", found=0, last_new=NOW - timedelta(hours=5))
    assert not result.needs_alert(NOW)


def test_a_source_quiet_past_the_limit_alerts():
    result = SourceResult(
        "Imedi", error="FetchError: HTTP 403", last_new=NOW - QUIET_LIMIT - timedelta(hours=1)
    )
    assert result.needs_alert(NOW)


def test_a_source_with_nothing_on_record_alerts():
    """A brand-new source that fails, or a lookup that itself failed: we can't tell, so alert."""
    assert SourceResult("New outlet", error="FetchError: HTTP 500").needs_alert(NOW)


def test_dry_run_alerts_on_any_problem():
    """A dry run never checks the database, so it must not hide a broken scraper."""
    result = SourceResult("Imedi", found=0, dry_run=True, last_new=NOW)
    assert result.needs_alert(NOW)


@pytest.fixture
def fake_db(monkeypatch):
    last = {"value": NOW - timedelta(hours=2)}
    monkeypatch.setattr(run.db, "last_fetched_at", lambda source_id: last["value"])
    monkeypatch.setattr(run.db, "count_articles", lambda source_id: 0)
    monkeypatch.setattr(run.db, "insert_articles", lambda articles: None)
    return last


def _failing_fetch(url):
    raise RuntimeError("HTTP 502")


def test_ingest_looks_up_last_news_only_after_a_problem(monkeypatch, fake_db):
    monkeypatch.setattr(run, "fetch", _failing_fetch)
    source = {"id": 1, "slug": "netgazeti", "name_en": "Netgazeti", "feed_url": "x"}
    result = run.ingest_source(source, dry_run=False)
    assert result.error and result.last_new == fake_db["value"]


def test_a_failed_lookup_leaves_the_alert_on(monkeypatch, fake_db):
    def broken_lookup(source_id):
        raise RuntimeError("database down")

    monkeypatch.setattr(run, "fetch", _failing_fetch)
    monkeypatch.setattr(run.db, "last_fetched_at", broken_lookup)
    source = {"id": 1, "slug": "netgazeti", "name_en": "Netgazeti", "feed_url": "x"}
    result = run.ingest_source(source, dry_run=False)
    assert result.last_new is None and result.needs_alert(NOW)


def test_main_stays_green_on_a_blip(monkeypatch, fake_db, capsys):
    monkeypatch.setattr(run, "fetch", _failing_fetch)
    monkeypatch.setattr(
        run.db,
        "get_sources",
        lambda slug=None: [{"id": 1, "slug": "netgazeti", "name_en": "Netgazeti", "feed_url": "x"}],
    )
    fake_db["value"] = datetime.now(UTC) - timedelta(hours=2)
    assert run.main([]) == 0
    assert "Not alerting for Netgazeti" in capsys.readouterr().out

    fake_db["value"] = datetime.now(UTC) - QUIET_LIMIT - timedelta(hours=1)
    assert run.main([]) == 1
    assert "ALERT — needs a look: Netgazeti" in capsys.readouterr().out
