"""OpenRouter API client with multi-model support and fallback."""

import json
import logging
import time
from typing import Optional

from openai import OpenAI

from src.config import (
    OPENROUTER_API_KEY,
    OPENROUTER_BASE_URL,
    MODEL_RANKING,
    MODEL_DIGEST,
    MODEL_RESEARCH,
    MODEL_FALLBACK,
)

logger = logging.getLogger(__name__)

# Model role mapping
ROLE_MODELS = {
    "ranking": MODEL_RANKING,
    "digest": MODEL_DIGEST,
    "research": MODEL_RESEARCH,
}

# Retry settings
MAX_RETRIES = 3
RETRY_DELAYS = [2, 4, 8]  # exponential backoff


def _get_client() -> OpenAI:
    """Create OpenRouter-compatible OpenAI client."""
    return OpenAI(
        base_url=OPENROUTER_BASE_URL,
        api_key=OPENROUTER_API_KEY,
        default_headers={
            "HTTP-Referer": "https://github.com/ai-news-bot",
            "X-Title": "AI News Bot",
        },
    )


def call_llm(
    role: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.3,
    max_tokens: int = 4096,
    response_format: Optional[dict] = None,
) -> str:
    """Call OpenRouter API with role-based model selection and fallback.

    Args:
        role: One of "ranking", "digest", "research"
        system_prompt: System message
        user_prompt: User message
        temperature: Sampling temperature
        max_tokens: Max response tokens
        response_format: Optional response format (e.g., {"type": "json_object"})

    Returns:
        Response text from the LLM
    """
    model = ROLE_MODELS.get(role, MODEL_FALLBACK)
    fallback_model = MODEL_FALLBACK if model != MODEL_FALLBACK else None
    client = _get_client()

    for attempt_model in [model, fallback_model]:
        if attempt_model is None:
            continue

        for retry in range(MAX_RETRIES):
            try:
                logger.info(f"[{role}] Calling {attempt_model} (attempt {retry + 1})")

                kwargs = {
                    "model": attempt_model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                }
                if response_format:
                    kwargs["response_format"] = response_format

                response = client.chat.completions.create(**kwargs)

                content = response.choices[0].message.content
                if content:
                    usage = response.usage
                    if usage:
                        logger.info(
                            f"[{role}] {attempt_model} - "
                            f"tokens: {usage.prompt_tokens}in/{usage.completion_tokens}out"
                        )
                    return content.strip()

                logger.warning(f"[{role}] Empty response from {attempt_model}")

            except Exception as e:
                logger.warning(f"[{role}] {attempt_model} error (attempt {retry + 1}): {e}")
                if retry < MAX_RETRIES - 1:
                    delay = RETRY_DELAYS[retry]
                    logger.info(f"[{role}] Retrying in {delay}s...")
                    time.sleep(delay)

        if attempt_model == model and fallback_model:
            logger.warning(f"[{role}] Primary model failed, trying fallback: {fallback_model}")

    raise RuntimeError(f"[{role}] All models failed after retries")


def call_llm_json(
    role: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.1,
    max_tokens: int = 4096,
) -> dict:
    """Call LLM and parse JSON response.

    Falls back to extracting JSON from markdown code blocks if needed.
    """
    response = call_llm(
        role=role,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=temperature,
        max_tokens=max_tokens,
        response_format={"type": "json_object"},
    )

    try:
        return json.loads(response)
    except json.JSONDecodeError:
        # Try to extract JSON from markdown code block
        if "```json" in response:
            json_str = response.split("```json")[1].split("```")[0].strip()
            return json.loads(json_str)
        elif "```" in response:
            json_str = response.split("```")[1].split("```")[0].strip()
            return json.loads(json_str)
        raise
