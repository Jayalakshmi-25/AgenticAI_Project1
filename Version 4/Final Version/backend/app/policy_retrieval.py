import os

from .rag import hybrid_rag, keyword_rag, semantic_rag

RAG_MODELS = {
    "semantic": semantic_rag.retrieve,
    "keyword": keyword_rag.retrieve,
    "hybrid": hybrid_rag.retrieve,
}


def retrieve_policies(
    question: str,
    topics: tuple[str, ...] | None = None,
    top_k: int = 3,
) -> list[dict]:
    intent = "returns" if topics and set(topics) <= {"returns", "refunds"} else "policy"
    model = os.getenv("POLICY_RAG_MODEL", "hybrid").strip().lower()
    if model not in RAG_MODELS:
        choices = ", ".join(sorted(RAG_MODELS))
        raise ValueError(
            f"Unsupported POLICY_RAG_MODEL {model!r}. Choose one of: {choices}."
        )
    return RAG_MODELS[model](question, intent, top_k, topics)
