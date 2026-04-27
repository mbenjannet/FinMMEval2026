# Trade Predictor Endpoint

FastAPI endpoint that returns a daily BUY/SELL recommendation for TSLA, BMRN, BTC and ETH.  
Model: **DeepSeek-R1-Distill-Llama-70B** (~140 GB, bf16).

---

## Prerequisites

- Python 3.12
- NVIDIA GPU(s) with CUDA 12.2 driver (driver 535+), at least 140 GB VRAM total
- Access to the TradingCentral private PyPI registry
- A valid `api_token` for the TC API

---

## Step 1 — Create and activate the virtual environment

```bash
cd endpoint/

make install
```

This will:
1. Create `.venv/` with Python 3.12
2. Install all dependencies from `requirements.txt` (including `tc-common-py` from the TC registry)
3. Force-install `torch==2.5.1+cu121` (compatible with CUDA 12.2 driver)

Then activate the venv:

```bash
source .venv/bin/activate
```

> To deactivate later: `deactivate`

---

## Step 2 — Download the DeepSeek model

The model (~140 GB) must be downloaded once before starting the server.

**Option A — via the train_predictor download script:**

```bash
cd train_predictor/
source .venv/bin/activate
make download-deepseek
```

The model will be saved at `train_predictor/models/DeepSeek-R1-Distill-Llama-70B/`.

**Option B — directly from HuggingFace:**

```bash
pip install huggingface_hub
huggingface-cli download deepseek-ai/DeepSeek-R1-Distill-Llama-70B \
    --local-dir /path/to/models/DeepSeek-R1-Distill-Llama-70B
```

---

## Step 3 — Point the endpoint to the model

Edit `src/config.py` and set `MODEL_PATH` to the absolute path of the downloaded model:

```python
MODEL_PATH: str = "/path/to/models/DeepSeek-R1-Distill-Llama-70B"
```

---

## Step 4 — Set environment variables

Create a `.env` file in the endpoint directory:

```bash
echo "api_token=YOUR_TC_API_TOKEN" > .env
```

---

## Step 5 — Launch the endpoint

```bash
cd endpoint/
source .venv/bin/activate

make run
```

To use a custom host/port:

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

---

## Testing the endpoint

```bash
curl -X POST http://<host>:<port>/predict \
  -H "Content-Type: application/json" \
  -d '{
    "date": "2026-04-27",
    "symbol": ["TSLA", "BTC"],
    "price": {"TSLA": 250.0, "BTC": 85000.0},
    "news": {
      "TSLA": ["Tesla Q1 deliveries beat expectations"],
      "BTC": ["Fed signals rate cut, Bitcoin ETF inflows surge"]
    },
    "momentum": {"TSLA": "bullish", "BTC": "bullish"},
    "history_price": {
      "TSLA": [
        {"date": "2026-04-25", "price": 245.0},
        {"date": "2026-04-26", "price": 248.0},
        {"date": "2026-04-27", "price": 250.0}
      ],
      "BTC": [
        {"date": "2026-04-26", "price": 83000.0},
        {"date": "2026-04-27", "price": 85000.0}
      ]
    },
    "10k": {},
    "10q": {}
  }'
```

Expected response:
```json
{
  "TSLA": {"recommended_action": "BUY"},
  "BTC":  {"recommended_action": "BUY"}
}
```

Interactive API docs: `http://<host>:<port>/docs`

---

## Supported symbols

| Symbol | Asset                   |
|--------|-------------------------|
| TSLA   | Tesla Inc               |
| BMRN   | BioMarin Pharmaceutical |
| BTC    | Bitcoin                 |
| ETH    | Ethereum                |
