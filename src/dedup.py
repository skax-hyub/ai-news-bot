"""Article deduplication using URL matching and title similarity."""

import json
import logging
from datetime import datetime, timezone, timedelta
from difflib import SequenceMatcher
from pathlib import Path

from src.feeds import Article

logger = logging.getLogger(__name__)

SEEN_FILE = Path(__file__).parent.parent / "data" / "seen_articles.json"
SIMILARITY_THRESHOLD = 0.85
MAX_AGE_DAYS = 7


def _load_seen() -> dict[str, str]:
    """Load seen articles from JSON file."""
    if not SEEN_FILE.exists():
        return {}
    try:
        with open(SEEN_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, IOError):
        logger.warning("Could not load seen_articles.json, starting fresh")
        return {}


def _save_seen(seen: dict[str, str]) -> None:
    """Save seen articles to JSON file."""
    SEEN_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(SEEN_FILE, "w", encoding="utf-8") as f:
        json.dump(seen, f, indent=2, ensure_ascii=False)


def _prune_old(seen: dict[str, str]) -> dict[str, str]:
    """Remove entries older than MAX_AGE_DAYS."""
    cutoff = (datetime.now(timezone.utc) - timedelta(days=MAX_AGE_DAYS)).strftime("%Y-%m-%d")
    return {url: date for url, date in seen.items() if date >= cutoff}


def _is_similar_title(title: str, seen_titles: list[str]) -> bool:
    """Check if title is similar to any previously seen title."""
    title_lower = title.lower().strip()
    for seen_title in seen_titles:
        ratio = SequenceMatcher(None, title_lower, seen_title.lower().strip()).ratio()
        if ratio >= SIMILARITY_THRESHOLD:
            return True
    return False


def filter_seen(articles: list[Article]) -> list[Article]:
    """Filter out articles that have been seen before."""
    seen = _load_seen()
    seen = _prune_old(seen)

    seen_urls = set(seen.keys())
    seen_titles = list(seen.values())  # We'll store titles as values for similarity check

    # Actually, let's store URL -> "date|title" for better dedup
    # But keep backward compat - if value is just a date, that's fine
    existing_titles = []
    for value in seen.values():
        if "|" in value:
            existing_titles.append(value.split("|", 1)[1])
        # else it's just a date, skip title check for old entries

    new_articles = []
    for article in articles:
        if article.url in seen_urls:
            continue
        if existing_titles and _is_similar_title(article.title, existing_titles):
            logger.debug(f"Skipping similar title: {article.title}")
            continue
        new_articles.append(article)

    logger.info(f"Dedup: {len(articles)} → {len(new_articles)} articles ({len(articles) - len(new_articles)} duplicates)")
    return new_articles


def mark_seen(articles: list[Article]) -> None:
    """Mark articles as seen."""
    seen = _load_seen()
    seen = _prune_old(seen)

    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    for article in articles:
        seen[article.url] = f"{today}|{article.title}"

    _save_seen(seen)
    logger.info(f"Marked {len(articles)} articles as seen (total: {len(seen)})")
