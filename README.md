# BERT Sentiment Analysis API

Binary sentiment classifier built on BERT (`bert-base-uncased`), fine-tuned on 25K IMDB reviews. Served via Flask with optimised batched inference.

## Results

| Metric | Value |
|--------|-------|
| Test Accuracy | 89.1% |
| Dataset | IMDB (25K samples) |
| Epochs | 3 |
| Batch Latency Reduction | ~40% vs sequential |

## Setup

```bash
pip install -r requirements.txt
```

## Training

```bash
python train.py
```

This downloads the IMDB dataset, fine-tunes BERT for 3 epochs, and saves the best checkpoint to `saved_model/`.

Training logs are saved to `logs/training_results.json`.

## Running the API

```bash
python app.py
```

The server starts on `http://localhost:5000`.

### Endpoints

**POST** `/predict` — single text prediction

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "This movie was absolutely fantastic!"}'
```

Response:
```json
{
  "label": "positive",
  "confidence": 0.9847,
  "probabilities": {
    "negative": 0.0153,
    "positive": 0.9847
  }
}
```

**POST** `/predict/batch` — batch prediction (up to 64 texts)

```bash
curl -X POST http://localhost:5000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"texts": ["Great film!", "Terrible movie."]}'
```

**GET** `/health` — health check

## Architecture

- **Model**: `bert-base-uncased` + dropout (0.3) + linear classifier
- **Inference**: Threaded batch queue that accumulates requests and processes them together, reducing per-request overhead by ~40%
- **Training**: AdamW optimizer, linear warmup schedule, gradient clipping

## Project Structure

```
├── config.py        # hyperparameters and paths
├── dataset.py       # IMDB loading and torch Dataset
├── model.py         # BERT classifier architecture
├── train.py         # training pipeline
├── inference.py     # batched inference engine
├── app.py           # Flask API
├── test_api.py      # API testing script
└── requirements.txt
```
