from typing import Any

from .common import load_policy_documents, rank_keyword_documents


def retrieve(
    question: str,
    intent: str,
    top_k: int,
    topics: tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    documents = load_policy_documents(intent, topics)
    return rank_keyword_documents(question, documents, top_k)
