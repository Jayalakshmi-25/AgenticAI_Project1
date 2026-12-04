from typing import Any

from .keyword_rag import retrieve as retrieve_keyword
from .semantic_rag import retrieve as retrieve_semantic

RRF_CONSTANT = 60


def retrieve(
    question: str,
    intent: str,
    top_k: int,
    topics: tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    semantic_results = retrieve_semantic(question, intent, top_k, topics)
    keyword_results = retrieve_keyword(question, intent, top_k, topics)
    if not semantic_results and not keyword_results:
        return []

    documents: dict[str, dict[str, Any]] = {}
    fused_scores: dict[str, float] = {}
    for results in (semantic_results, keyword_results):
        for rank, document in enumerate(results, start=1):
            identifier = str(document["id"])
            documents.setdefault(identifier, document)
            fused_scores[identifier] = fused_scores.get(identifier, 0.0) + (
                1.0 / (RRF_CONSTANT + rank)
            )

    max_score = max(fused_scores.values())
    ranked = sorted(
        fused_scores,
        key=lambda identifier: fused_scores[identifier],
        reverse=True,
    )
    return [
        {
            **documents[identifier],
            "score": round(fused_scores[identifier] / max_score, 4),
        }
        for identifier in ranked[:top_k]
    ]
