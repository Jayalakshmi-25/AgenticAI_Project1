from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ..chroma import get_intent_documents
from ..database import connect


def load_policy_documents(
    intent: str,
    topics: tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    indexed_documents = get_intent_documents(intent)
    if indexed_documents:
        return indexed_documents

    with connect() as connection:
        if topics:
            placeholders = ",".join("?" for _ in topics)
            rows = connection.execute(
                f"SELECT id, topic, details FROM support_policies "
                f"WHERE topic IN ({placeholders})",
                topics,
            ).fetchall()
        else:
            rows = connection.execute(
                "SELECT id, topic, details FROM support_policies"
            ).fetchall()

    return [
        {
            "id": row["id"],
            "topic": row["topic"],
            "details": row["details"],
            "score": 0.0,
        }
        for row in rows
    ]


def rank_keyword_documents(
    question: str,
    documents: list[dict[str, Any]],
    top_k: int,
) -> list[dict[str, Any]]:
    if not documents or top_k <= 0:
        return []

    texts = [
        f"{document['topic']}. {document['details']}"
        for document in documents
    ]
    vectors = TfidfVectorizer(
        analyzer="char_wb",
        lowercase=True,
        ngram_range=(3, 5),
    ).fit_transform([question, *texts])
    scores = cosine_similarity(vectors[0:1], vectors[1:]).ravel()
    ranked = sorted(
        zip(documents, scores),
        key=lambda item: float(item[1]),
        reverse=True,
    )
    return [
        {**document, "score": round(float(score), 4)}
        for document, score in ranked[:top_k]
        if score > 0
    ]
