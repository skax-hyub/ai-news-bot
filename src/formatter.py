"""Markdown formatting for the AI news digest."""

import logging
from pathlib import Path

from jinja2 import Environment, FileSystemLoader

from src.summarizer import Digest

logger = logging.getLogger(__name__)

TEMPLATES_DIR = Path(__file__).parent.parent / "templates"


def format_markdown(digest: Digest) -> str:
    """Render digest to Markdown using Jinja2 template."""
    env = Environment(
        loader=FileSystemLoader(str(TEMPLATES_DIR)),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    template = env.get_template("digest.md.j2")

    markdown = template.render(
        date=digest.date,
        headline_title=digest.headline_title,
        headline_analysis=digest.headline_analysis,
        headline_url=digest.headline_url,
        stories=digest.stories,
        research=digest.research,
        quick_bites=digest.quick_bites,
        expert_take=digest.expert_take,
    )

    logger.info(f"Formatted digest: {len(markdown)} characters")
    return markdown
