"""AI-powered article ranking and digest generation."""

import json
import logging
from dataclasses import dataclass, field
from typing import Optional

from src.feeds import Article
from src.llm import call_llm, call_llm_json

logger = logging.getLogger(__name__)


@dataclass
class DigestStory:
    title_ko: str
    title_en: str
    summary: str
    expert_comment: str
    source: str
    url: str
    category: str
    score: float = 0.0


@dataclass
class ResearchPaper:
    title: str
    summary: str
    key_contribution: str
    limitations: str
    url: str


@dataclass
class Digest:
    date: str
    headline_title: str
    headline_analysis: str
    headline_url: str
    stories: list[DigestStory] = field(default_factory=list)
    research: list[ResearchPaper] = field(default_factory=list)
    quick_bites: list[dict] = field(default_factory=list)
    expert_take: str = ""


# --- Prompts ---

RANKING_SYSTEM_PROMPT = """You are a world-class AI researcher and industry analyst.
Your task is to evaluate and rank AI news articles by importance.

Score each article 1-10 based on:
- Genuine breakthroughs (new models, benchmarks, architectures): highest priority
- Significant industry moves (acquisitions, major funding >$100M, product launches): high priority
- Policy/regulation changes affecting AI: high priority
- Emerging trends a senior AI professional should know: medium priority

Deprioritize:
- Rehashed coverage of the same story from multiple outlets
- Minor product updates or feature additions
- Pure opinion pieces without new information
- arXiv papers that are incremental improvements without novel ideas

You MUST respond in valid JSON format."""

RANKING_USER_TEMPLATE = """Evaluate these {count} articles and return JSON with the top 15 most important ones.

Articles:
{articles_text}

Return this exact JSON structure:
{{
  "headline_index": <index of the single most important story>,
  "selected": [
    {{
      "index": <article index>,
      "score": <1-10>,
      "category": "breakthrough|industry|policy|trend|research",
      "reason": "<one sentence why this is important>"
    }}
  ]
}}

Select up to 15 articles. Sort by score descending."""

DIGEST_SYSTEM_PROMPT = """You are a world-class AI expert writing a daily AI news digest for Korean AI professionals.
Write in a bilingual style:
- Main text in Korean
- Technical terms, model names, company names, benchmark names stay in English
- Include both Korean and English titles for each story

Your tone should be:
- Authoritative but accessible
- Insightful with expert commentary (not just summarizing)
- Highlight WHY each story matters for AI practitioners

You MUST respond in valid JSON format."""

DIGEST_USER_TEMPLATE = """Generate a structured AI news digest from these top stories.

Headline Story:
{headline_text}

Other Top Stories:
{stories_text}

Remaining Stories (for Quick Bites):
{remaining_text}

Return this exact JSON structure:
{{
  "headline": {{
    "title_ko": "<Korean title>",
    "title_en": "<English title>",
    "analysis": "<2-3 sentence expert analysis in Korean, explaining WHY this matters>"
  }},
  "stories": [
    {{
      "title_ko": "<Korean title>",
      "title_en": "<English title>",
      "summary": "<3-4 sentence summary in Korean with key facts>",
      "expert_comment": "<1-2 sentence expert insight in Korean>"
    }}
  ],
  "quick_bites": [
    {{
      "title": "<concise Korean title>",
      "one_liner": "<one sentence summary in Korean>"
    }}
  ],
  "expert_take": "<2-3 paragraph closing analysis in Korean about today's AI trends and what they mean>"
}}"""

RESEARCH_SYSTEM_PROMPT = """You are a senior ML researcher summarizing papers for practitioners.
Focus on practical implications, not just theoretical contributions.
Write in Korean with technical terms in English.

You MUST respond in valid JSON format."""

RESEARCH_USER_TEMPLATE = """Summarize these AI research papers for practitioners:

{papers_text}

Return this exact JSON structure:
{{
  "papers": [
    {{
      "title": "<paper title>",
      "summary": "<2-3 sentence summary in Korean focusing on what's novel>",
      "key_contribution": "<1 sentence on the main contribution in Korean>",
      "limitations": "<1 sentence on limitations or caveats in Korean>"
    }}
  ]
}}"""


def _format_articles_for_ranking(articles: list[Article]) -> str:
    """Format articles for the ranking prompt."""
    lines = []
    for i, a in enumerate(articles):
        lines.append(
            f"[{i}] [{a.category}] {a.source}\n"
            f"    Title: {a.title}\n"
            f"    Summary: {a.summary[:300] if a.summary else 'N/A'}\n"
            f"    Tags: {', '.join(a.tags[:5]) if a.tags else 'N/A'}"
        )
    return "\n\n".join(lines)


def _format_article_detail(article: Article) -> str:
    """Format a single article with full detail."""
    content = article.content or article.summary
    if len(content) > 2000:
        content = content[:2000] + "..."
    return (
        f"Source: {article.source}\n"
        f"Title: {article.title}\n"
        f"URL: {article.url}\n"
        f"Category: {article.category}\n"
        f"Content: {content}"
    )


def _rank_articles(articles: list[Article]) -> dict:
    """Step 1: Rank articles using Gemini Flash."""
    logger.info(f"Ranking {len(articles)} articles...")

    articles_text = _format_articles_for_ranking(articles)
    user_prompt = RANKING_USER_TEMPLATE.format(
        count=len(articles),
        articles_text=articles_text,
    )

    result = call_llm_json(
        role="ranking",
        system_prompt=RANKING_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        max_tokens=3000,
    )

    logger.info(
        f"Ranking complete: headline={result.get('headline_index')}, "
        f"selected={len(result.get('selected', []))} articles"
    )
    return result


def _generate_digest_content(
    headline_article: Article,
    top_articles: list[Article],
    remaining_articles: list[Article],
) -> dict:
    """Step 2: Generate digest using Claude Sonnet."""
    logger.info("Generating digest content...")

    headline_text = _format_article_detail(headline_article)
    stories_text = "\n\n---\n\n".join(
        _format_article_detail(a) for a in top_articles[:7]
    )
    remaining_text = "\n".join(
        f"- [{a.source}] {a.title} ({a.url})" for a in remaining_articles[:8]
    )

    user_prompt = DIGEST_USER_TEMPLATE.format(
        headline_text=headline_text,
        stories_text=stories_text,
        remaining_text=remaining_text if remaining_text else "None",
    )

    result = call_llm_json(
        role="digest",
        system_prompt=DIGEST_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        max_tokens=4096,
    )

    logger.info(
        f"Digest generated: {len(result.get('stories', []))} stories, "
        f"{len(result.get('quick_bites', []))} quick bites"
    )
    return result


def _summarize_research(papers: list[Article]) -> dict:
    """Step 3: Summarize research papers using DeepSeek V3."""
    if not papers:
        return {"papers": []}

    logger.info(f"Summarizing {len(papers)} research papers...")

    papers_text = "\n\n---\n\n".join(
        _format_article_detail(p) for p in papers[:3]
    )

    user_prompt = RESEARCH_USER_TEMPLATE.format(papers_text=papers_text)

    result = call_llm_json(
        role="research",
        system_prompt=RESEARCH_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        max_tokens=2000,
    )

    logger.info(f"Research summary: {len(result.get('papers', []))} papers")
    return result


def generate_digest(articles: list[Article]) -> Digest:
    """Generate a complete AI news digest from articles.

    Pipeline:
    1. Rank articles (Gemini Flash)
    2. Generate digest (Claude Sonnet)
    3. Summarize research papers (DeepSeek V3)
    """
    from datetime import datetime, timezone

    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    # Step 1: Rank
    ranking = _rank_articles(articles)

    headline_idx = ranking.get("headline_index", 0)
    selected = ranking.get("selected", [])

    # Map indices back to articles
    selected_indices = {s["index"] for s in selected}
    headline_article = articles[headline_idx] if headline_idx < len(articles) else articles[0]

    top_articles = []
    remaining_articles = []
    research_articles = []

    for s in selected:
        idx = s["index"]
        if idx < len(articles) and idx != headline_idx:
            article = articles[idx]
            article.score = s.get("score", 0)
            if article.category == "papers":
                research_articles.append(article)
            else:
                top_articles.append(article)

    # Collect remaining non-selected articles for quick bites
    for i, a in enumerate(articles):
        if i not in selected_indices and i != headline_idx:
            remaining_articles.append(a)

    # Step 2: Generate digest content
    digest_data = _generate_digest_content(
        headline_article, top_articles, remaining_articles
    )

    # Step 3: Summarize research papers
    research_data = _summarize_research(research_articles)

    # Assemble final digest
    headline = digest_data.get("headline", {})
    digest = Digest(
        date=today,
        headline_title=headline.get("title_ko", headline_article.title),
        headline_analysis=headline.get("analysis", ""),
        headline_url=headline_article.url,
        expert_take=digest_data.get("expert_take", ""),
    )

    # Stories
    for i, story in enumerate(digest_data.get("stories", [])):
        source_article = top_articles[i] if i < len(top_articles) else None
        digest.stories.append(DigestStory(
            title_ko=story.get("title_ko", ""),
            title_en=story.get("title_en", ""),
            summary=story.get("summary", ""),
            expert_comment=story.get("expert_comment", ""),
            source=source_article.source if source_article else "",
            url=source_article.url if source_article else "",
            category=source_article.category if source_article else "",
        ))

    # Research
    for i, paper in enumerate(research_data.get("papers", [])):
        source_paper = research_articles[i] if i < len(research_articles) else None
        digest.research.append(ResearchPaper(
            title=paper.get("title", ""),
            summary=paper.get("summary", ""),
            key_contribution=paper.get("key_contribution", ""),
            limitations=paper.get("limitations", ""),
            url=source_paper.url if source_paper else "",
        ))

    # Quick bites
    digest.quick_bites = digest_data.get("quick_bites", [])

    return digest
