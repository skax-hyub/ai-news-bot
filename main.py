"""AI News Bot - Daily AI News Digest Generator.

Usage:
    python main.py              # Full pipeline (fetch → summarize → output)
    python main.py --dry-run    # Fetch + show articles, no AI summarization
    python main.py --fetch-only # Only fetch and display raw articles
"""

import argparse
import io
import logging
import sys
from datetime import datetime, timezone

# Fix Windows console encoding
if sys.stdout.encoding != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

from src.config import MAX_ARTICLES, OPENROUTER_API_KEY
from src.feeds import fetch_all_feeds
from src.dedup import filter_seen, mark_seen


def setup_logging(verbose: bool = False):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def main():
    parser = argparse.ArgumentParser(description="AI News Bot - Daily AI Digest")
    parser.add_argument("--dry-run", action="store_true",
                        help="Fetch articles and show summary, skip AI and delivery")
    parser.add_argument("--fetch-only", action="store_true",
                        help="Only fetch and display raw articles")
    parser.add_argument("--no-dedup", action="store_true",
                        help="Skip deduplication (include all articles)")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Enable debug logging")
    args = parser.parse_args()

    setup_logging(args.verbose)
    logger = logging.getLogger("main")

    # Step 1: Fetch RSS feeds
    logger.info("Step 1/5: Fetching RSS feeds...")
    articles = fetch_all_feeds()

    if not articles:
        logger.warning("No articles fetched. Check your internet connection or feed URLs.")
        sys.exit(1)

    # Step 2: Deduplicate
    if not args.no_dedup:
        logger.info("Step 2/5: Deduplicating articles...")
        articles = filter_seen(articles)
    else:
        logger.info("Step 2/5: Skipping deduplication (--no-dedup)")

    if not articles:
        logger.info("No new articles found after deduplication.")
        sys.exit(0)

    # Limit articles
    if len(articles) > MAX_ARTICLES:
        articles = articles[:MAX_ARTICLES]
        logger.info(f"Limited to {MAX_ARTICLES} most recent articles")

    # If fetch-only or dry-run, print articles and exit
    if args.fetch_only or args.dry_run:
        print(f"\n{'='*60}")
        print(f"  AI News Bot - {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
        print(f"  Found {len(articles)} new articles")
        print(f"{'='*60}\n")

        for i, article in enumerate(articles, 1):
            print(f"[{i:2d}] [{article.category:8s}] {article.source}")
            print(f"     {article.title}")
            print(f"     {article.url}")
            print(f"     Published: {article.published.strftime('%Y-%m-%d %H:%M')}")
            if article.summary:
                preview = article.summary[:150]
                if len(article.summary) > 150:
                    preview += "..."
                print(f"     {preview}")
            print()

        if args.fetch_only:
            return

        # dry-run: also mark as seen so next run won't show them
        logger.info("Dry run complete. Articles NOT marked as seen.")
        return

    # Step 3: AI Summarization
    if not OPENROUTER_API_KEY:
        logger.error("OPENROUTER_API_KEY not set in .env file. Cannot generate AI digest.")
        logger.info("Run with --dry-run to see fetched articles without AI summarization.")
        sys.exit(1)

    logger.info("Step 3/5: Generating AI digest...")
    from src.summarizer import generate_digest
    digest = generate_digest(articles)

    # Step 4: Format output
    logger.info("Step 4/5: Formatting digest...")
    from src.formatter import format_markdown
    markdown = format_markdown(digest)

    # Step 5: Deliver
    logger.info("Step 5/5: Delivering digest...")
    from src.delivery import deliver
    deliver(markdown)

    # Mark articles as seen
    mark_seen(articles)
    logger.info("Done! Digest generated successfully.")


if __name__ == "__main__":
    main()
