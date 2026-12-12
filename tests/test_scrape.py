"""Tests for the HTML scrapers (Imedi, Formula).

Run entirely offline against trimmed page snapshots (fixtures/imedi_archive.html,
fixtures/formula_list.html) — fast, deterministic, no secrets, no network. Each fixture
holds the first 4 real cards from the live listing; article lead text is stripped from
the Imedi snapshot so no article prose is committed (copyright, PLAN.md §9). Regenerate
by re-fetching the listing pages and keeping the first few cards.
"""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from pipeline import scrape
from pipeline.rss import Article
from pipeline.scrape import SCRAPERS, Scraper, collect, parse_formula, parse_imedi

FIXTURES = Path(__file__).parent / "fixtures"
IMEDI_ID = 5
FORMULA_ID = 6


# --- Imedi ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def imedi():
    return parse_imedi((FIXTURES / "imedi_archive.html").read_bytes(), IMEDI_ID)


def test_imedi_finds_every_card(imedi):
    assert len(imedi) == 4


def test_imedi_georgian_headlines_survive_intact(imedi):
    """Encoding check: Georgian script must round-trip, not turn into mojibake."""
    assert imedi[0].headline == (
        "ვატიკანში, წმინდა აგათას ტაძარში, ბათუმის სახელმწიფო "
        "მუსიკალური ცენტრის კაპელას სოლო კონცერტი გაიმართა"
    )
    assert all(a.headline.strip() == a.headline and a.headline for a in imedi)


def test_imedi_urls_are_absolute_and_unique(imedi):
    urls = [a.url for a in imedi]
    assert all(u.startswith("https://imedi.ge/ge/") for u in urls)
    assert len(set(urls)) == len(urls)


def test_imedi_local_time_is_converted_to_utc(imedi):
    """Imedi prints Tbilisi time (UTC+4); we store UTC. 11:30 local → 07:30 UTC."""
    assert imedi[0].published_at == datetime(2026, 10, 17, 7, 30, tzinfo=UTC)
    assert all(a.published_at.tzinfo is UTC for a in imedi)


def test_imedi_source_id_is_attached(imedi):
    assert all(a.source_id == IMEDI_ID for a in imedi)


def test_imedi_row_shape_matches_articles_table(imedi):
    row = imedi[0].to_row()
    assert set(row) == {"source_id", "headline", "url", "published_at"}
    assert row["published_at"] == "2026-10-17T07:30:00+00:00"


def test_imedi_skips_a_card_with_no_title():
    """A card missing its headline cannot be stored — dropped, not inserted half-formed."""
    html = b'<a href="/ge/politika/1/x" class="group"><div class="flex"></div></a>'
    assert parse_imedi(html, IMEDI_ID) == []


def test_imedi_unreadable_date_keeps_the_article():
    """A headline is worth storing even when the date is missing or unparseable."""
    html = (
        '<a href="/ge/politika/1/x" class="group"><p>not a date</p><h3>სათაური</h3></a>'
    ).encode()
    (article,) = parse_imedi(html, IMEDI_ID)
    assert article.published_at is None
    assert article.headline == "სათაური"


def test_imedi_empty_page_returns_nothing():
    """0 articles is the signal the scraper broke — it must not crash."""
    assert parse_imedi(b"<html><body></body></html>", IMEDI_ID) == []


# --- Formula --------------------------------------------------------------------


@pytest.fixture(scope="module")
def formula():
    return parse_formula((FIXTURES / "formula_list.html").read_bytes(), FORMULA_ID)


def test_formula_finds_every_card(formula):
    """4 cards, not 8: each card links twice (thumbnail + headline) and we dedupe."""
    assert len(formula) == 4


def test_formula_georgian_headlines_survive_intact(formula):
    assert formula[0].headline == (
        "სააგენტო: 21 ივლისის დილამდე თბილისში და შემოგარენში მოსალოდნელია წვიმა"
    )
    assert all(a.headline.strip() == a.headline and a.headline for a in formula)


def test_formula_urls_are_absolute_and_unique(formula):
    urls = [a.url for a in formula]
    assert all(u.startswith("https://formulanews.ge/News/") for u in urls)
    assert len(set(urls)) == len(urls)


def test_formula_has_no_publish_time(formula):
    """The listing shows only relative times, so published_at is intentionally None."""
    assert all(a.published_at is None for a in formula)


def test_formula_source_id_is_attached(formula):
    assert all(a.source_id == FORMULA_ID for a in formula)


def test_formula_ignores_the_image_only_link():
    """The thumbnail anchor carries no text and must not become a headline-less row."""
    html = (
        '<div class="card"><a href="/News/1"><img src="x.png"/></a>'
        '<a href="/News/1">რეალური სათაური</a></div>'
    ).encode()
    (article,) = parse_formula(html, FORMULA_ID)
    assert article.headline == "რეალური სათაური"
    assert article.url == "https://formulanews.ge/News/1"


def test_formula_empty_page_returns_nothing():
    assert parse_formula(b"<html><body></body></html>", FORMULA_ID) == []


# --- Paging (Imedi's archive shows only ~2 hours of news per page) ----------------


def _paged_site(pages: dict[int, list[str]], fail_on: set[int] = frozenset()):
    """A fake listing: page N holds the given URLs. Records which pages were fetched."""
    fetched: list[int] = []

    def page_url(n: int) -> str:
        return f"page-{n}"

    def fetch(url: str, **kwargs) -> bytes:
        n = 1 if url == "page-1" else int(url.split("-")[1])
        fetched.append(n)
        if n in fail_on:
            raise RuntimeError("HTTP 403")
        return "\n".join(pages.get(n, [])).encode()

    def parse(body: bytes, source_id: int) -> list[Article]:
        urls = body.decode().split("\n") if body else []
        return [Article(source_id=source_id, headline=u, url=u, published_at=None) for u in urls]

    scraper = Scraper("page-1", parse, page_url=page_url, max_pages=5)
    return scraper, fetch, fetched


@pytest.fixture(autouse=True)
def _no_pause(monkeypatch):
    monkeypatch.setattr(scrape, "PAGE_PAUSE_SECONDS", 0)


def _known(*urls):
    return lambda batch: {u for u in batch if u in urls}


def test_paging_stops_at_the_first_page_with_news_we_already_have():
    scraper, fetch, fetched = _paged_site({1: ["a", "b"], 2: ["c", "d"], 3: ["e"], 4: ["f"]})
    got = collect(scraper, IMEDI_ID, fetch=fetch, known_urls=_known("d", "e", "f"))
    assert [a.url for a in got] == ["a", "b", "c", "d"]
    assert fetched == [1, 2]


def test_no_extra_pages_when_page_one_already_overlaps():
    """The usual case on a frequent schedule: one fetch, no extra load on the site."""
    scraper, fetch, fetched = _paged_site({1: ["a", "b"], 2: ["c"]})
    collect(scraper, IMEDI_ID, fetch=fetch, known_urls=_known("b"))
    assert fetched == [1]


def test_paging_never_goes_past_the_cap():
    pages = {n: [f"u{n}"] for n in range(1, 20)}
    scraper, fetch, fetched = _paged_site(pages)
    got = collect(scraper, IMEDI_ID, fetch=fetch, known_urls=_known())
    assert fetched == [1, 2, 3, 4, 5] and len(got) == 5


def test_a_blocked_later_page_keeps_what_we_already_read():
    scraper, fetch, fetched = _paged_site({1: ["a"], 2: ["b"], 3: ["c"]}, fail_on={3})
    got = collect(scraper, IMEDI_ID, fetch=fetch, known_urls=_known())
    assert [a.url for a in got] == ["a", "b"]


def test_a_blocked_first_page_is_still_a_failure():
    scraper, fetch, _ = _paged_site({1: ["a"]}, fail_on={1})
    with pytest.raises(RuntimeError):
        collect(scraper, IMEDI_ID, fetch=fetch, known_urls=_known())


def test_stories_pushed_down_while_paging_are_not_counted_twice():
    """New stories shift the list, so page 2 can repeat the end of page 1."""
    scraper, fetch, _ = _paged_site({1: ["a", "b"], 2: ["b", "c"], 3: ["d"]})
    got = collect(scraper, IMEDI_ID, fetch=fetch, known_urls=_known("d"))
    assert [a.url for a in got] == ["a", "b", "c", "d"]


def test_a_page_with_nothing_new_ends_paging():
    scraper, fetch, fetched = _paged_site({1: ["a"], 2: [], 3: ["c"]})
    collect(scraper, IMEDI_ID, fetch=fetch, known_urls=_known())
    assert fetched == [1, 2]


def test_a_single_page_scraper_fetches_once():
    """Formula has no paging recipe: exactly one request, as before."""
    scraper, fetch, fetched = _paged_site({1: ["a"], 2: ["b"]})
    single = Scraper(scraper.listing_url, scraper.parse)
    collect(single, FORMULA_ID, fetch=fetch, known_urls=_known())
    assert fetched == [1]


def test_imedi_pages_the_archive():
    imedi = SCRAPERS["imedi"]
    assert imedi.page_url(2) == "https://imedi.ge/archive?page=2"
    assert imedi.max_pages > 1
