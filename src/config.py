"""
Symbol → TC entity/instrument ID mapping and global settings.

Entity IDs  are used for news and sentiment API calls.
Instrument IDs are used for technical indicator (instrumentevents) calls.
"""
from pathlib import Path

# Absolute path to the gpt-oss-20b model directory
MODEL_PATH: str = str(Path(__file__).parent.parent.parent / "train_predictor" / "models" / "gpt-oss-20b")

# Map ticker symbol → TradingCentral identifiers + display name
# Add new symbols here as needed.
SYMBOL_MAP: dict = {
    "TSLA": {
        "entity_id": "EQ-0C00004EP4",
        "instrument_id": "US-303648",
        "name": "Tesla Inc",
    },
    "BMRN": {
        "entity_id": "EQ-0C000006X4",
        "instrument_id": "US-123892",
        "name": "BioMarin Pharmaceutical",
    },
    "BTC": {
        "entity_id": "CRY-WSS63SKTT",
        "instrument_id": "XX-5589655",
        "name": "Bitcoin",
    },
    "ETH": {
        "entity_id": "CRY-0C9KRCL1T",
        "instrument_id": "XX-5589703",
        "name": "Ethereum",
    },
}
