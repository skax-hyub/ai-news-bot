"""RSS feed fetching and parsing."""

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from typing import Optional

import feedparser
import requests
from bs4 import BeautifulSoup

from src.config import RSS_FEEDS, FEED_TIMEOUT, FEED_MAX_AGE_HOURS, FEED_MAX_WORKERS

logger = logging.getLogger(__name__)


@dataclass
class Article:
    title: str
    url: str
    source: str
    category: str
    published: datetime
    summary: str = ""
    content: str = ""
    score: float = 0.0
    tags: list[str] = field(default_factory=list)


def _clean_html(html: str) -> str:
    """Strip HTML tags and return plain text."""
    if not html:
        return ""
    soup = BeautifulSoup(html, "html.parser")
    return soup.get_text(separator=" ", strip=True)


def _parse_date(entry) -> Optional[datetime]:
    """Extract published date from a feed entry."""
    for attr in ("published_parsed", "updated_parsed", "created_parsed"):
        parsed = getattr(entry, attr, None)
        if parsed:
            try:
                from time import mktime
                dt = datetime.fromtimestamp(mktime(parsed), tz=timezone.utc)
                return dt
            except (ValueError, OverflowError, OSError):
                continue
    return None


def _fetch_single_feed(feed_config: dict) -> list[Article]:
    """Fetch and parse a single RSS feed."""
    name = feed_config["name"]
    url = feed_config["url"]
    category = feed_config["category"]
    articles = []

    try:
        resp = requests.get(url, timeout=FEED_TIMEOUT, headers={
            "User-Agent": "AI-News-Bot/1.0 (RSS Reader)"
        })
        resp.raise_for_status()
        parsed = feedparser.parse(resp.content)

        cutoff = datetime.now(timezone.utc) - timedelta(hours=FEED_MAX_AGE_HOURS)

        for entry in parsed.entries:
            pub_date = _parse_date(entry)

            # Skip old articles if date is available
            if pub_date and pub_date < cutoff:
                continue

            # If no date available, include it (better to include than miss)
            if not pub_date:
                pub_date = datetime.now(timezone.utc)

            # Extract summary
            summary = ""
            if hasattr(entry, "summary"):
                summary = _clean_html(entry.summary)
            elif hasattr(entry, "description"):
                summary = _clean_html(entry.description)

            # Extract full content if available
            content = ""
            if hasattr(entry, "content") and entry.content:
                content = _clean_html(entry.content[0].get("value", ""))

            # Truncate long content
            if len(content) > 3000:
                content = content[:3000] + "..."
            if len(summary) > 1000:
                summary = summary[:1000] + "..."

            # Extract tags
            tags = []
            if hasattr(entry, "tags"):
                tags = [t.get("term", "") for t in entry.tags if t.get("term")]

            article = Article(
                title=entry.get("title", "Untitled").strip(),
                url=entry.get("link", ""),
                source=name,
                category=category,
                published=pub_date,
                summary=summary,
                content=content if content else summary,
                tags=tags,
            )
            articles.append(article)

        logger.info(f"[{name}] Fetched {len(articles)} articles")

    except requests.Timeout:
        logger.warning(f"[{name}] Timeout after {FEED_TIMEOUT}s")
    except requests.RequestException as e:
        logger.warning(f"[{name}] Request failed: {e}")
    except Exception as e:
        logger.error(f"[{name}] Unexpected error: {e}")

    return articles


def fetch_all_feeds() -> list[Article]:
    """Fetch articles from all RSS feeds in parallel."""
    all_articles = []

    with ThreadPoolExecutor(max_workers=FEED_MAX_WORKERS) as executor:
        future_to_feed = {
            executor.submit(_fetch_single_feed, feed): feed
            for feed in RSS_FEEDS
        }

        for future in as_completed(future_to_feed):
            feed = future_to_feed[future]
            try:
                articles = future.result()
                all_articles.extend(articles)
            except Exception as e:
                logger.error(f"[{feed['name']}] Worker error: {e}")

    # Sort by published date (newest first)
    all_articles.sort(key=lambda a: a.published, reverse=True)

    logger.info(f"Total articles fetched: {len(all_articles)}")
    return all_articles
