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
        # Tier 1: 핵심 브리핑
        today_summary=digest.today_summary,
        headline_title=digest.headline_title,
        headline_simple=digest.headline_simple,
        headline_url=digest.headline_url,
        briefs=digest.briefs,
        # Tier 2: 심층 분석
        stories=digest.stories,
        research=digest.research,
        quick_bites=digest.quick_bites,
        expert_take=digest.expert_take,
        # 용어 사전
        glossary=digest.glossary,
    )

    logger.info(f"Formatted digest: {len(markdown)} characters")
    return markdown
