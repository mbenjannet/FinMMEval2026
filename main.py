"""
Daily prediction endpoint.

POST /predict  — accepts one daily batch request and returns a BUY/SELL
recommendation per symbol.

Expected to be called once per day at midnight by an external scheduler.

Usage:
    uvicorn main:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from tc_common_py import config as tc_config, internal_api
from tc_common_py.config_plugins import api, cache, logs

from src.config import MODEL_PATH, SYMBOL_MAP
from src.news_utils import extract_news_items
from src.predictor import Predictor
from src.prompt_builder import build_prompt
from src.tc_client import TCClient

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Request schema
# ---------------------------------------------------------------------------

class HistoryEntry(BaseModel):
    date: str
    price: float


class PredictRequest(BaseModel):
    date: str
    price: dict[str, float]
    news: dict[str, list[str]]
    symbol: list[str]
    momentum: dict[str, str]
    ten_k: dict[str, list[str]] = Field(default_factory=dict, alias="10k")
    ten_q: dict[str, list[str]] = Field(default_factory=dict, alias="10q")
    history_price: dict[str, list[HistoryEntry]]

    model_config = {"populate_by_name": True}


# ---------------------------------------------------------------------------
# App lifecycle — model and API client loaded once at startup
# ---------------------------------------------------------------------------

_predictor: Predictor | None = None
_tc: TCClient | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _predictor, _tc

    conf = tc_config.load()
    conf.plug(api, logs, cache)

    token = os.environ.get("api_token", "")
    if not token:
        logger.warning("api_token env var not set – TC API calls will fail")

    _api_conn = internal_api.APIConnection()
    _tc = TCClient(token=token, api=_api_conn)
    logger.info("TC API client initialised")

    _predictor = Predictor(MODEL_PATH)
    yield

    _predictor = None
    _tc = None


app = FastAPI(title="Daily Trade Predictor", lifespan=lifespan)


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _compute_price_returns(history: list[HistoryEntry]) -> dict[str, float]:
    if len(history) < 2:
        return {}
    prices = [h.price for h in sorted(history, key=lambda x: x.date)]
    returns: dict[str, float] = {}
    returns["price return over last day"] = 100 * (prices[-1] - prices[-2]) / prices[-2]
    if len(prices) >= 5:
        returns["price return over last month"] = 100 * (prices[-1] - prices[-5]) / prices[-5]
    return returns


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------

@app.post("/predict")
def predict(req: PredictRequest) -> dict[str, Any]:
    if _predictor is None or _tc is None:
        raise HTTPException(status_code=503, detail="Service not ready")

    results: dict[str, Any] = {}

    for symbol in req.symbol:
        if symbol not in SYMBOL_MAP:
            logger.warning("Unknown symbol %s – skipping", symbol)
            results[symbol] = {"error": f"unknown symbol '{symbol}'"}
            continue

        info = SYMBOL_MAP[symbol]
        entity_id = info["entity_id"]
        instrument_id = info["instrument_id"]
        asset_name = info["name"]

        # --- fetch from TC API ---
        tc_news = _tc.get_news(entity_id, req.date)

        # Extract relevant sentences from request news (same keyword filter
        # applied to parquet data in the training pipeline)
        extracted_request_news = extract_news_items(req.news.get(symbol, []))

        # Combine: TC news (short, direct) + extracted request news
        news = tc_news + ([extracted_request_news] if extracted_request_news else [])

        sentiment = _tc.get_sentiment(entity_id, req.date)
        active_patterns = _tc.get_active_patterns(instrument_id)

        # --- compute price returns from provided history ---
        price_returns = _compute_price_returns(req.history_price.get(symbol, []))

        technical_data = {
            "prices": price_returns,
            "active_patterns": active_patterns,
        }

        prompt = build_prompt(
            momentum=req.momentum.get(symbol, ""),
            asset=asset_name,
            sentiment_score=sentiment,
            news=news,
            date_=req.date,
            technical_data=technical_data,
        )

        logger.info("Running inference for %s on %s …", symbol, req.date)
        results[symbol] = _predictor.predict(prompt)

    return results
