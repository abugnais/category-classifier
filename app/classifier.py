from typing import Protocol

import numpy as np


class Encoder(Protocol):
    def encode(self, texts: list[str], **kwargs) -> np.ndarray:
        ...


def _load_sentence_transformer(model_name: str) -> Encoder:
    # Imported lazily so tests (and lightweight deployments) can inject a fake
    # encoder without pulling in sentence-transformers/torch.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


class CategoryClassifier:
    def __init__(
        self,
        categories: dict[str, str],
        model: Encoder | None = None,
        model_name: str = "all-MiniLM-L6-v2",
    ):
        if not categories:
            raise ValueError("at least one category is required")
        self.model_name = model_name
        self.model = model if model is not None else _load_sentence_transformer(model_name)
        self.category_names = list(categories.keys())
        embeddings = np.asarray(self.model.encode(list(categories.values())), dtype=float)
        if embeddings.ndim != 2 or embeddings.shape[0] != len(self.category_names):
            raise ValueError("encoder returned embeddings with an unexpected shape")
        self.category_embeddings = self._normalize(embeddings)

    def classify(self, query: str, top_n: int = 1) -> list[tuple[str, float]]:
        self._validate_query(query)
        self._validate_top_n(top_n)
        return self.classify_batch([query], top_n=top_n)[0]

    def classify_batch(self, queries: list[str], top_n: int = 1) -> list[list[tuple[str, float]]]:
        for query in queries:
            self._validate_query(query)
        self._validate_top_n(top_n)
        if not queries:
            return []

        query_embeddings = self._normalize(
            np.asarray(self.model.encode(list(queries)), dtype=float)
        )
        similarities = query_embeddings @ self.category_embeddings.T
        # Stable argsort so tied scores keep the configured category order.
        top_indices = np.argsort(-similarities, axis=1, kind="stable")[:, :top_n]
        return [
            [
                (self.category_names[i], float(max(-1.0, min(1.0, similarities[row, i]))))
                for i in top_indices[row]
            ]
            for row in range(len(queries))
        ]

    def _validate_query(self, query: str) -> None:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must not be blank")

    def _validate_top_n(self, top_n: int) -> None:
        if not isinstance(top_n, int) or isinstance(top_n, bool) or not 1 <= top_n <= len(self.category_names):
            raise ValueError(f"top_n must be between 1 and {len(self.category_names)}")

    @staticmethod
    def _normalize(embeddings: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return embeddings / norms
