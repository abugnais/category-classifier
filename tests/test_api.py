import pytest
from fastapi.testclient import TestClient

import app.main as main_module
from app.main import app, get_classifier


class FakeClassifier:
    def classify(self, query, top_n=1):
        return [("clothes", 0.91), ("food", 0.42)][:top_n]

    def classify_batch(self, queries, top_n=1):
        return [[("electronics", 0.88)][:top_n] for _ in queries]


@pytest.fixture(autouse=True)
def override_classifier():
    fake = FakeClassifier()
    app.dependency_overrides[get_classifier] = lambda: fake
    yield
    app.dependency_overrides.pop(get_classifier, None)


@pytest.fixture
def client():
    return TestClient(app)


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": False}


def test_categories_listing(client):
    response = client.get("/categories")
    assert response.status_code == 200
    categories = response.json()
    assert categories == list(main_module.CATEGORIES.keys())
    assert "food" in categories
    assert all(name == name.lower() for name in categories)


def test_classify_endpoint(client):
    response = client.post("/classify", json={"query": "red hoodie", "top_n": 2})
    assert response.status_code == 200
    assert response.json() == [
        {"category": "clothes", "score": 0.91},
        {"category": "food", "score": 0.42},
    ]


def test_classify_batch_endpoint(client):
    response = client.post("/classify/batch", json={"queries": ["laptop", "tv"]})
    assert response.status_code == 200
    assert response.json() == [[{"category": "electronics", "score": 0.88}]] * 2


@pytest.mark.parametrize("payload", [
    {"query": "red hoodie", "top_n": 0},
    {"query": "red hoodie", "top_n": 99},
    {"query": "   "},
    {"query": ""},
    {},
])
def test_classify_validation(client, payload):
    response = client.post("/classify", json=payload)
    assert response.status_code == 422


@pytest.mark.parametrize("payload", [
    {"queries": []},
    {"queries": ["laptop", "  "]},
    {"queries": ["laptop"], "top_n": 0},
    {},
])
def test_batch_validation(client, payload):
    response = client.post("/classify/batch", json=payload)
    assert response.status_code == 422
