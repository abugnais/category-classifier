from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request

from app.categories import CATEGORIES
from app.classifier import CategoryClassifier
from app.models import BatchRequest, MatchResponse, QueryRequest


def get_classifier(request: Request) -> CategoryClassifier:
    return request.app.state.classifier


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Loaded once at startup (downloads/preloads the embedding model here,
    # not at import time) and shared by all requests.
    app.state.classifier = CategoryClassifier(CATEGORIES)
    yield


app = FastAPI(title="Category Classifier API", lifespan=lifespan)


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "model_loaded": hasattr(request.app.state, "classifier")}


@app.get("/categories")
def list_categories():
    return list(CATEGORIES.keys())


@app.post("/classify", response_model=list[MatchResponse])
def classify_query(payload: QueryRequest, classifier: CategoryClassifier = Depends(get_classifier)):
    matches = classifier.classify(payload.query, payload.top_n)
    return [{"category": cat, "score": score} for cat, score in matches]


@app.post("/classify/batch", response_model=list[list[MatchResponse]])
def classify_batch(payload: BatchRequest, classifier: CategoryClassifier = Depends(get_classifier)):
    batch_results = classifier.classify_batch(payload.queries, payload.top_n)
    return [
        [{"category": cat, "score": score} for cat, score in result]
        for result in batch_results
    ]
