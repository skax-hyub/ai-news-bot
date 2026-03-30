"""Configuration and constants for AI News Bot."""

import os
from dotenv import load_dotenv

load_dotenv()

# OpenRouter API
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Model assignments by role
MODEL_RANKING = os.getenv("MODEL_RANKING", "google/gemini-2.5-flash")
MODEL_DIGEST = os.getenv("MODEL_DIGEST", "anthropic/claude-sonnet-4")
MODEL_RESEARCH = os.getenv("MODEL_RESEARCH", "deepseek/deepseek-chat-v3")
MODEL_FALLBACK = "google/gemini-2.5-flash"

# Digest settings
DIGEST_LANGUAGE = os.getenv("DIGEST_LANGUAGE", "bilingual")
MAX_ARTICLES = int(os.getenv("MAX_ARTICLES", "20"))

# Slack (Phase 6)
SLACK_WEBHOOK_URL = os.getenv("SLACK_WEBHOOK_URL", "")

# RSS Feed sources
RSS_FEEDS = [
    {
        "name": "OpenAI News",
        "url": "https://openai.com/news/rss.xml",
        "category": "industry",
    },
    {
        "name": "Hugging Face Blog",
        "url": "https://huggingface.co/blog/feed.xml",
        "category": "research",
    },
    {
        "name": "MIT Tech Review AI",
        "url": "https://www.technologyreview.com/topic/artificial-intelligence/feed/",
        "category": "analysis",
    },
    {
        "name": "Google AI Blog",
        "url": "https://blog.google/technology/ai/rss/",
        "category": "industry",
    },
    {
        "name": "MarkTechPost",
        "url": "https://www.marktechpost.com/feed/",
        "category": "research",
    },
    {
        "name": "arXiv cs.AI",
        "url": "https://rss.arxiv.org/rss/cs.AI",
        "category": "papers",
    },
    {
        "name": "The Verge AI",
        "url": "https://www.theverge.com/rss/ai-artificial-intelligence/index.xml",
        "category": "news",
    },
    {
        "name": "TechCrunch AI",
        "url": "https://techcrunch.com/category/artificial-intelligence/feed/",
        "category": "news",
    },
    {
        "name": "VentureBeat AI",
        "url": "https://venturebeat.com/category/ai/feed/",
        "category": "industry",
    },
]

# Feed fetch settings
FEED_TIMEOUT = 15  # seconds per feed
FEED_MAX_AGE_HOURS = 48  # include articles from last N hours
FEED_MAX_WORKERS = 5  # concurrent feed fetchers
