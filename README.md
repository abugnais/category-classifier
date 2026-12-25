# Category Classifier API

A FastAPI-based microservice that classifies text queries (e.g., user search terms) into high-level categories — clothes, electronics, books, furniture, food — using local sentence embeddings (`all-MiniLM-L6-v2`). The query is embedded and compared (cosine similarity) against a short description embedding for each category.

## Run Locally

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m uvicorn app.main:app --reload
```

The embedding model is loaded once at startup (downloaded on first run), not at import time.

## Run with Docker

```bash
docker build -t category-classifier .
docker run -p 8000:8000 category-classifier
```

The image pre-downloads the embedding model at build time and runs as a non-root user.

## API Endpoints

- `GET /health` — `{"status": "ok", "model_loaded": true}` once the model is ready
- `GET /categories` — list of category names
- `POST /classify` — single query
- `POST /classify/batch` — multiple queries (max 100)

### Example

```bash
curl -X POST http://localhost:8000/classify -H "Content-Type: application/json" -d '{"query": "red hoodie", "top_n": 2}'
# [{"category": "clothes", "score": 0.41}, {"category": "furniture", "score": 0.12}]

curl -X POST http://localhost:8000/classify/batch -H "Content-Type: application/json" -d '{"queries": ["laptop", "banana bread"]}'
```

Scores are cosine similarities in `[-1, 1]`, sorted descending. `top_n` must be between 1 and the number of categories (5); blank queries are rejected with `422`.

## Tests

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
```

The tests use a fake encoder and dependency overrides, so they run without downloading the model or installing torch.

## Powered by

- [FastAPI](https://fastapi.tiangolo.com/)
- [SentenceTransformers](https://www.sbert.net/)
