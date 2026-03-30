"""AI-powered article ranking and digest generation."""

import json
import logging
from dataclasses import dataclass, field
from typing import Optional

from src.feeds import Article
from src.llm import call_llm, call_llm_json

logger = logging.getLogger(__name__)


@dataclass
class BriefItem:
    """핵심 브리핑 아이템 - 모든 독자용 (쉬운 한국어)."""
    title: str
    why_it_matters: str
    url: str
    source: str


@dataclass
class DeepStory:
    """심층 분석 아이템 - 전문가용."""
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
    practical_impact: str
    url: str


@dataclass
class GlossaryTerm:
    """오늘의 AI 용어 - 초보자용."""
    term: str
    definition: str
    analogy: str


@dataclass
class Digest:
    date: str
    # Tier 1: 핵심 브리핑 (모든 독자)
    today_summary: str = ""  # 오늘 AI 세계에서 무슨 일이? 3줄 요약
    headline_title: str = ""
    headline_simple: str = ""  # 쉬운 설명
    headline_url: str = ""
    briefs: list[BriefItem] = field(default_factory=list)
    # Tier 2: 심층 분석 (전문가)
    stories: list[DeepStory] = field(default_factory=list)
    research: list[ResearchPaper] = field(default_factory=list)
    quick_bites: list[dict] = field(default_factory=list)
    expert_take: str = ""
    # 용어 사전 (초보자)
    glossary: list[GlossaryTerm] = field(default_factory=list)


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

DIGEST_SYSTEM_PROMPT = """You are a world-class AI expert writing a 2-tier daily AI news digest.
Your audience ranges from AI beginners to senior practitioners in Korea.

## TIER 1: 핵심 브리핑 (For EVERYONE - beginners included)
- Write as if explaining to a smart friend who doesn't work in tech
- NO jargon without immediate explanation
- Focus on "왜 중요한가?" (Why does this matter to ordinary people?)
- Use analogies and everyday language
- Korean only (except company/product names)

## TIER 2: 심층 분석 (For professionals)
- Technical depth with industry context
- Bilingual style: Korean text + English technical terms
- Expert commentary with forward-looking insights

## 오늘의 AI 용어 (Glossary for beginners)
- Pick 3-5 technical terms that appeared in today's news
- Define each with a simple analogy anyone can understand

You MUST respond in valid JSON format."""

DIGEST_USER_TEMPLATE = """Generate a 2-tier AI news digest from these stories.

Headline Story:
{headline_text}

Other Top Stories:
{stories_text}

Remaining Stories (for Quick Bites):
{remaining_text}

Return this exact JSON structure:
{{
  "tier1_briefing": {{
    "today_summary": "<오늘 AI 세계에서 무슨 일이 있었는지 3줄 요약. 초등학생도 이해할 수 있는 쉬운 한국어로. 각 줄은 한 문장.>",
    "headline": {{
      "title": "<쉬운 한국어 제목>",
      "simple_explanation": "<이 뉴스가 왜 중요한지 비유를 들어 2-3문장으로 쉽게 설명>"
    }},
    "briefs": [
      {{
        "title": "<쉬운 한국어 제목 (전문용어 없이)>",
        "why_it_matters": "<왜 중요한지 한 문장으로, 일상 비유 활용>"
      }}
    ]
  }},
  "tier2_deep": {{
    "stories": [
      {{
        "title_ko": "<Korean title>",
        "title_en": "<English title>",
        "summary": "<3-4 sentence technical summary in Korean>",
        "expert_comment": "<1-2 sentence expert insight in Korean>"
      }}
    ],
    "quick_bites": [
      {{
        "title": "<concise Korean title>",
        "one_liner": "<one sentence summary in Korean>"
      }}
    ],
    "expert_take": "<2-3 paragraph expert analysis in Korean about today's trends>"
  }},
  "glossary": [
    {{
      "term": "<기술 용어 (영문)>",
      "definition": "<한 문장 정의 in Korean>",
      "analogy": "<일상생활 비유로 쉽게 설명>"
    }}
  ]
}}"""

RESEARCH_SYSTEM_PROMPT = """You are a senior ML researcher who can explain complex papers simply.
Write two levels:
1. "이게 뭔데?" - One sentence a beginner can understand
2. Technical summary for practitioners

Write in Korean with technical terms in English.
You MUST respond in valid JSON format."""

RESEARCH_USER_TEMPLATE = """Summarize these AI research papers at two levels:

{papers_text}

Return this exact JSON structure:
{{
  "papers": [
    {{
      "title": "<paper title>",
      "simple_summary": "<이게 뭔데? 비전공자도 이해할 수 있는 한 문장 설명>",
      "summary": "<2-3 sentence technical summary in Korean for practitioners>",
      "key_contribution": "<1 sentence on the main contribution in Korean>",
      "practical_impact": "<이 연구가 실제로 어떤 변화를 가져올 수 있는지 한 문장>"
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

    tier2 = result.get("tier2_deep", {})
    logger.info(
        f"Digest generated: {len(tier2.get('stories', []))} stories, "
        f"{len(tier2.get('quick_bites', []))} quick bites, "
        f"{len(result.get('glossary', []))} glossary terms"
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
    tier1 = digest_data.get("tier1_briefing", {})
    tier2 = digest_data.get("tier2_deep", {})
    headline = tier1.get("headline", {})

    digest = Digest(
        date=today,
        # Tier 1
        today_summary=tier1.get("today_summary", ""),
        headline_title=headline.get("title", headline_article.title),
        headline_simple=headline.get("simple_explanation", ""),
        headline_url=headline_article.url,
        # Tier 2
        expert_take=tier2.get("expert_take", ""),
    )

    # Tier 1: Briefs
    for i, brief in enumerate(tier1.get("briefs", [])):
        source_article = top_articles[i] if i < len(top_articles) else None
        digest.briefs.append(BriefItem(
            title=brief.get("title", ""),
            why_it_matters=brief.get("why_it_matters", ""),
            url=source_article.url if source_article else "",
            source=source_article.source if source_article else "",
        ))

    # Tier 2: Deep stories
    for i, story in enumerate(tier2.get("stories", [])):
        source_article = top_articles[i] if i < len(top_articles) else None
        digest.stories.append(DeepStory(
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
            practical_impact=paper.get("practical_impact", ""),
            url=source_paper.url if source_paper else "",
        ))

    # Quick bites
    digest.quick_bites = tier2.get("quick_bites", [])

    # Glossary
    for term_data in digest_data.get("glossary", []):
        digest.glossary.append(GlossaryTerm(
            term=term_data.get("term", ""),
            definition=term_data.get("definition", ""),
            analogy=term_data.get("analogy", ""),
        ))

    return digest
