"""
Builds the prediction prompt — matches the training template in
api_call/generate_training_data.py exactly.
"""
from __future__ import annotations

_TEMPLATE = """\
You are a quantitative financial analyst. Analyze the following market data and predict whether the asset price will be higher or lower at the next day's close.

## Market Data — {date}
**Asset:** {asset}

**News (last 24h):**
{news}
**Sentiment score:** {sentiment}
**Price momentum:** {trend}
{technical}
## Instructions
1. Weigh the evidence: news catalysts > sentiment > momentum
2. If signals conflict, side with the stronger catalyst
3. State your conclusion, then end your response with the JSON answer as the very last line — no text after it

## Required output format
{{"recommended_action": "BUY"}}   if you expect the price to rise
{{"recommended_action": "SELL"}}  if you expect the price to fall
"""


def _fmt_sentiment(score: float) -> str:
    score = float(score)
    direction = "bullish" if score >= 50 else "bearish"
    return f"{score:.0f}/100 — {direction} signal ({'≥' if score >= 50 else '<'} 50)"


def _fmt_news(news: list[str]) -> str:
    if not news:
        return "No recent news available.\n"
    return "".join(f"- {item}\n" for item in news)


def _fmt_technical(technical_data: dict | None) -> str:
    if not technical_data:
        return ""
    lines = ["**Technical indicators:**"]

    prices = technical_data.get("prices", {})
    last_day  = prices.get("price return over last day")
    last_week = prices.get("price return over last month")
    if last_day is not None:
        lines.append(f"- Price change (1d): {last_day:+.2f}%")
    if last_week is not None:
        lines.append(f"- Price change (5d): {last_week:+.2f}%")

    smas = technical_data.get("smas", {})
    if smas.get("sma50") is not None:
        lines.append(f"- SMA50: {smas['sma50']}")
    if smas.get("sma200") is not None:
        lines.append(f"- SMA200: {smas['sma200']}")

    sr = technical_data.get("support_resistances", {})
    if sr.get("support") is not None:
        lines.append(f"- Support: {sr['support']}")
    if sr.get("resistance") is not None:
        lines.append(f"- Resistance: {sr['resistance']}")

    patterns = technical_data.get("active_patterns", [])
    if patterns:
        lines.append("- Active patterns:")
        for p in patterns:
            lines.append(
                f"  - {p['event']} ({p['event class']}, {p['trend']}, activated {p['active_date']})"
            )

    return "\n".join(lines) + "\n"


def build_prompt(
    momentum: str,
    asset: str,
    sentiment_score: float,
    news: list[str],
    date_: str,
    technical_data: dict | None = None,
) -> str:
    return _TEMPLATE.format(
        asset=asset,
        date=date_,
        sentiment=_fmt_sentiment(sentiment_score),
        news=_fmt_news(news),
        trend=momentum,
        technical=_fmt_technical(technical_data) if technical_data else "",
    )
