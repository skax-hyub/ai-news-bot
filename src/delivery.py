"""Delivery: console output, file saving, and Slack webhook."""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import requests

from src.config import SLACK_WEBHOOK_URL

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).parent.parent / "output"


def _save_to_file(markdown: str) -> Path:
    """Save digest to a dated Markdown file."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    filepath = OUTPUT_DIR / f"{today}.md"
    filepath.write_text(markdown, encoding="utf-8")
    logger.info(f"Saved digest to {filepath}")
    return filepath


def _send_to_slack(markdown: str) -> bool:
    """Send digest to Slack via Incoming Webhook."""
    if not SLACK_WEBHOOK_URL:
        logger.info("Slack webhook not configured, skipping Slack delivery")
        return False

    # Slack has a 3000 char limit per text block, split if needed
    # Use mrkdwn format for Slack
    blocks = _markdown_to_slack_blocks(markdown)

    try:
        # Slack webhooks accept max 50 blocks per message
        # Send in batches if needed
        for i in range(0, len(blocks), 50):
            batch = blocks[i:i + 50]
            payload = {"blocks": batch}
            resp = requests.post(
                SLACK_WEBHOOK_URL,
                json=payload,
                timeout=10,
            )
            resp.raise_for_status()

        logger.info("Digest sent to Slack successfully")
        return True

    except requests.RequestException as e:
        logger.error(f"Failed to send to Slack: {e}")
        return False


def _markdown_to_slack_blocks(markdown: str) -> list[dict]:
    """Convert markdown digest to Slack Block Kit blocks."""
    blocks = []
    sections = markdown.split("\n---\n")

    for section in sections:
        section = section.strip()
        if not section:
            continue

        # Split long sections into chunks (Slack 3000 char limit per block)
        if len(section) > 2900:
            chunks = _split_text(section, 2900)
        else:
            chunks = [section]

        for chunk in chunks:
            # Convert markdown headers to bold for Slack
            text = chunk
            text = text.replace("### ", "*")
            text = text.replace("## ", "*")
            text = text.replace("# ", "*")

            blocks.append({
                "type": "section",
                "text": {"type": "mrkdwn", "text": text},
            })

        blocks.append({"type": "divider"})

    return blocks


def _split_text(text: str, max_len: int) -> list[str]:
    """Split text into chunks at line boundaries."""
    chunks = []
    current = ""
    for line in text.split("\n"):
        if len(current) + len(line) + 1 > max_len:
            if current:
                chunks.append(current)
            current = line
        else:
            current = current + "\n" + line if current else line
    if current:
        chunks.append(current)
    return chunks


def deliver(markdown: str) -> None:
    """Deliver the digest via all configured channels."""
    # Always save to file
    filepath = _save_to_file(markdown)

    # Print to console
    print("\n" + markdown)

    # Send to Slack if configured
    _send_to_slack(markdown)

    logger.info(f"Delivery complete. File: {filepath}")
