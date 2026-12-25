from pydantic import BaseModel, Field, field_validator

from app.categories import CATEGORIES

MAX_TOP_N = len(CATEGORIES)
MAX_BATCH_SIZE = 100


def _validate_top_n(value: int) -> int:
    if value > MAX_TOP_N:
        raise ValueError(f"top_n must be at most {MAX_TOP_N}")
    return value


def _clean_query(value: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError("query must not be blank")
    return stripped


class QueryRequest(BaseModel):
    query: str = Field(min_length=1)
    top_n: int = Field(default=1, ge=1)

    @field_validator("query", mode="after")
    @classmethod
    def check_query(cls, value: str) -> str:
        return _clean_query(value)

    @field_validator("top_n", mode="after")
    @classmethod
    def check_top_n(cls, value: int) -> int:
        return _validate_top_n(value)


class BatchRequest(BaseModel):
    queries: list[str] = Field(min_length=1, max_length=MAX_BATCH_SIZE)
    top_n: int = Field(default=1, ge=1)

    @field_validator("queries", mode="after")
    @classmethod
    def check_queries(cls, value: list[str]) -> list[str]:
        return [_clean_query(query) for query in value]

    @field_validator("top_n", mode="after")
    @classmethod
    def check_top_n(cls, value: int) -> int:
        return _validate_top_n(value)


class MatchResponse(BaseModel):
    category: str
    score: float
