"""
Two-layer keyword extraction for news text.
Same logic as in api_call/generate_training_data.py — keep in sync.
"""
from __future__ import annotations

import re

# Layer 1 — macro / political / market backdrop
_MACRO_KEYWORDS = {
    "gdp", "inflation", "interest rate", "federal reserve", "fed", "cpi",
    "unemployment", "recession", "monetary policy", "fiscal", "yield",
    "trade deficit", "tariff", "supply chain", "geopolit", "sanction",
    "election", "congress", "senate", "administration", "regulation",
    "white house", "executive order", "legislation", "government", "policy",
    "s&p", "nasdaq", "market cap", "rally", "selloff", "volatility",
    "analyst", "price target", "rating", "sector", "index", "investor",
    "risk-on", "risk-off", "rate hike", "rate cut", "bond", "treasury",
}

# Layer 2 — immediate company-level catalysts
_CATALYST_KEYWORDS = {
    "lawsuit", "litigation", "recall", "delivery", "production", "earnings",
    "revenue", "beat", "miss", "guidance", "outlook", "upgrade", "downgrade",
    "investigation", "fine", "penalty", "settlement", "approval", "launch",
    "partnership", "acquisition", "layoff", "ceo", "executive",
}

_ALL_KEYWORDS = _MACRO_KEYWORDS | _CATALYST_KEYWORDS


def extract_news(text: str, max_sentences: int = 4) -> str | None:
    """
    Split *text* into sentences, score each by keyword hits, return the top
    *max_sentences* as a single string. Returns None if nothing scores > 0.
    """
    if not text or not text.strip():
        return None

    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    scored: list[tuple[int, str]] = []
    for sent in sentences:
        score = sum(1 for kw in _ALL_KEYWORDS if kw in sent.lower())
        if score > 0:
            scored.append((score, sent))

    if not scored:
        return None

    scored.sort(key=lambda x: x[0], reverse=True)
    return " ".join(s for _, s in scored[:max_sentences])


def extract_news_items(items: list[str], max_sentences: int = 4) -> str | None:
    """
    Apply extraction to a list of news strings (joined as one document).
    Mirrors how parquet news is handled in the training pipeline.
    """
    if not items:
        return None
    return extract_news(" ".join(items), max_sentences=max_sentences)
