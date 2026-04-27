"""
Direct TradingCentral API calls for the three data points the predictor needs:
news summaries, sentiment score, and active technical patterns.

Uses tc_common_py.internal_api.APIConnection directly (same calls as
api_call/src/global_apis.py) to avoid package-import conflicts.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

from tc_common_py.internal_api import APIConnection

logger = logging.getLogger(__name__)

_DATE_FMT = "%Y-%m-%d"
_ISO_FMT = "%Y-%m-%dT%H:%M:%SZ"

# TC API URL templates (same as api_call/src/constants.py)
_SUMMARIES_URL = "/latest-articles/v4/summaries/enhanced"
_SENTIMENT_URL = "/article-sentiments/v5/entities/{}/timeseries"
_INSTRUMENTEVENTS_URL = "/instrumentevents/v3/{}"


class TCClient:
    """Stateless helper – one instance per app lifetime."""

    def __init__(self, token: str, api: APIConnection) -> None:
        self.token = token
        self._api = api

    # ------------------------------------------------------------------
    # News
    # ------------------------------------------------------------------

    def get_news(self, entity_id: str, date: str) -> list[str]:
        """
        Return up to 5 news summaries published in the 24 h before *date*.
        Falls back to [] on any error.
        """
        try:
            date_end = datetime.strptime(date, _DATE_FMT).replace(
                hour=0, minute=1, second=1, tzinfo=timezone.utc
            )
            date_start = date_end - timedelta(hours=24)

            response = self._api.get(
                _SUMMARIES_URL,
                id=[entity_id],
                lang="en",
                content="original",
                start=date_start.strftime(_ISO_FMT),
                end=date_end.strftime(_ISO_FMT),
                token=self.token,
            )
            if not response:
                return []

            items: list[dict] = []
            seen_contents: set[str] = set()
            blocks = response if isinstance(response, list) else [response]
            for block in blocks:
                for info in block.get("summaries", []):
                    content = info.get("content", "").strip()
                    if content and info.get("published") and content not in seen_contents:
                        seen_contents.add(content)
                        items.append(info)

            items.sort(key=lambda x: x["published"], reverse=True)
            return [
                f"Date {s['published'].split('T')[0]}: {s['content']}"
                for s in items
            ]
        except Exception as exc:
            logger.warning("News fetch failed for entity %s: %s", entity_id, exc)
            return []

    # ------------------------------------------------------------------
    # Sentiment
    # ------------------------------------------------------------------

    def get_sentiment(self, entity_id: str, date: str) -> float:
        """
        Return the sentiment score (0–100) for the given date.
        Falls back to 50 (neutral) if unavailable.
        """
        try:
            response = self._api.get(
                _SENTIMENT_URL,
                entity_id,
                token=self.token,
                lookbackDays=190,
            )
            if not response:
                return 50.0

            data = response if isinstance(response, dict) else response[0]
            dates: list[str] = data.get("dates", [])
            values: list[Any] = data.get("sentiment", [])
            by_date = dict(zip(dates, values))

            if date in by_date:
                return float(by_date[date])

            past = sorted(k for k in by_date if k <= date)
            if past:
                return float(by_date[past[-1]])
        except Exception as exc:
            logger.warning("Sentiment fetch failed for entity %s: %s", entity_id, exc)

        return 50.0

    # ------------------------------------------------------------------
    # Technical patterns
    # ------------------------------------------------------------------

    def get_active_patterns(self, instrument_id: str) -> list[dict]:
        """
        Return currently active technical patterns for the instrument.
        Same structure as used in the training-data prompt builder.
        """
        try:
            response = self._api.get(
                _INSTRUMENTEVENTS_URL,
                instrument_id,
                token=self.token,
            )
            if not response:
                return []

            data = response if isinstance(response, dict) else response[0]
            seen: list[str] = []
            patterns: list[dict] = []
            for event in sorted(
                data.get("events", []),
                key=lambda e: e["dates"]["eventEnd"],
                reverse=True,
            ):
                label = event.get("eventLabel")
                if label and label not in seen:
                    seen.append(label)
                    trade_type = event.get("eventType", {}).get("tradeType", "")
                    patterns.append(
                        {
                            "event": event["eventType"]["name"],
                            "event class": event["eventType"].get("eventClass", ""),
                            "active_date": event["dates"]["eventEnd"],
                            "trend": "bullish" if trade_type == "long" else "bearish",
                        }
                    )
            return patterns
        except Exception as exc:
            logger.warning(
                "Active patterns fetch failed for instrument %s: %s",
                instrument_id,
                exc,
            )
            return []
