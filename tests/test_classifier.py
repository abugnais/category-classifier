import numpy as np
import pytest

from app.classifier import CategoryClassifier


class FakeEncoder:
    """Deterministic encoder: returns fixed vectors per exact text."""

    def __init__(self, vectors: dict[str, list[float]]):
        self.vectors = vectors

    def encode(self, texts, **kwargs):
        return np.array([self.vectors[t] for t in texts], dtype=float)


CATEGORIES = {
    "clothes": "clothes desc",
    "electronics": "electronics desc",
    "books": "books desc",
}

VECTORS = {
    "clothes desc": [1.0, 0.0],
    "electronics desc": [0.0, 1.0],
    "books desc": [0.7, 0.7],
    "red hoodie": [0.9, 0.1],
    "laptop": [0.1, 0.9],
    "diagonal": [1.0, 1.0],
}


@pytest.fixture
def classifier():
    return CategoryClassifier(CATEGORIES, model=FakeEncoder(VECTORS))


def test_classify_returns_closest_category_first(classifier):
    results = classifier.classify("red hoodie", top_n=2)
    assert results[0][0] == "clothes"
    assert results[0][1] > results[1][1]


def test_classify_batch_preserves_order(classifier):
    results = classifier.classify_batch(["red hoodie", "laptop"], top_n=1)
    assert [r[0][0] for r in results] == ["clothes", "electronics"]


def test_ties_keep_category_order(classifier):
    # "diagonal" is equidistant from clothes [1,0] and electronics [0,1];
    # books [0.7,0.7] is more similar, so check the clothes/electronics order in full ranking.
    names = [name for name, _ in classifier.classify("diagonal", top_n=3)]
    assert names.index("clothes") < names.index("electronics")


@pytest.mark.parametrize("top_n", [0, -1, 4])
def test_classify_rejects_out_of_range_top_n(classifier, top_n):
    with pytest.raises(ValueError):
        classifier.classify("red hoodie", top_n=top_n)


@pytest.mark.parametrize("query", ["", "   "])
def test_classify_rejects_blank_query(classifier, query):
    with pytest.raises(ValueError):
        classifier.classify(query)


def test_empty_categories_rejected():
    with pytest.raises(ValueError):
        CategoryClassifier({}, model=FakeEncoder(VECTORS))
