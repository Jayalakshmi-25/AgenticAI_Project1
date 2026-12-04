from typing import Any

from ..chroma import query_intent
from .common import load_policy_documents, rank_keyword_documents


def retrieve(
    question: str,
    intent: str,
    top_k: int,
    topics: tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    results = query_intent(question, intent, top_k)
    if results:
        return results

    # Keep policy retrieval available when the optional PDF vector index is absent.
    documents = load_policy_documents(intent, topics)
    return rank_keyword_documents(question, documents, top_k)
