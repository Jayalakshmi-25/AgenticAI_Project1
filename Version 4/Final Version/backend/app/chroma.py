import os
from functools import lru_cache
from pathlib import Path
from typing import Any

try:
    import chromadb
except (ImportError, OSError):
    chromadb = None

from .embedding import embed_texts, embedding_model_name

INTENTS = ("order", "product", "returns", "loyalty", "policy")
BACKEND_DIR = Path(__file__).resolve().parents[1]


def persist_directory() -> Path:
    return Path(
        os.getenv(
            "CHROMA_PERSIST_DIRECTORY",
            str(BACKEND_DIR / "data" / "chroma"),
        )
    )


@lru_cache(maxsize=2)
def _client(directory: str):
    if chromadb is None:
        return None
    return chromadb.PersistentClient(path=directory)


def _collection_name(intent: str) -> str:
    if intent not in INTENTS:
        raise ValueError(f"Unknown intent collection: {intent}")
    return f"policy_{intent}"


def _existing_collection_names(client) -> set[str]:
    if client is None:
        return set()
    collections = client.list_collections()
    return {
        item if isinstance(item, str) else item.name
        for item in collections
    }


def has_index(intents: tuple[str, ...] = INTENTS) -> bool:
    client = _client(str(persist_directory()))
    names = _existing_collection_names(client)
    return any(_collection_name(intent) in names for intent in intents)


def _get_collection(intent: str):
    client = _client(str(persist_directory()))
    name = _collection_name(intent)
    if name not in _existing_collection_names(client):
        return None

    collection = client.get_collection(name=name, embedding_function=None)
    stored_model = (collection.metadata or {}).get("embedding_model")
    current_model = embedding_model_name()
    if stored_model != current_model:
        raise RuntimeError(
            f"Chroma collection {name} uses embedding model {stored_model!r}, "
            f"but EMBEDDING_MODEL is {current_model!r}. Rebuild the index."
        )
    return collection


def replace_intent_documents(
    intent: str,
    ids: list[str],
    documents: list[str],
    metadatas: list[dict[str, Any]],
    embeddings,
) -> None:
    if chromadb is None:
        raise RuntimeError("ChromaDB is unavailable; PDF vector indexing cannot run.")
    if not (len(ids) == len(documents) == len(metadatas) == len(embeddings)):
        raise ValueError("Chroma document fields must have matching lengths.")
    client = _client(str(persist_directory()))
    name = _collection_name(intent)
    if name in _existing_collection_names(client):
        client.delete_collection(name=name)
    collection = client.create_collection(
        name=name,
        metadata={
            "hnsw:space": "cosine",
            "embedding_model": embedding_model_name(),
        },
        embedding_function=None,
    )
    if ids:
        collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings.tolist(),
        )


def query_intent(question: str, intent: str, top_k: int) -> list[dict[str, Any]]:
    collection = _get_collection(intent)
    if collection is None or collection.count() == 0:
        return []

    result = collection.query(
        query_embeddings=embed_texts([question]).tolist(),
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )
    documents = result["documents"][0]
    metadatas = result["metadatas"][0]
    distances = result["distances"][0]
    ids = result["ids"][0]
    return [
        {
            "id": metadata.get("document_id", identifier),
            "topic": metadata.get("topic", intent),
            "details": document,
            "score": round(max(0.0, 1.0 - float(distance)), 4),
        }
        for identifier, document, metadata, distance in zip(
            ids, documents, metadatas, distances
        )
        if distance < 1.0
    ]


def get_intent_documents(intent: str) -> list[dict[str, Any]]:
    collection = _get_collection(intent)
    if collection is None or collection.count() == 0:
        return []

    result = collection.get(include=["documents", "metadatas"])
    documents = result["documents"] or []
    metadatas = result["metadatas"] or []
    ids = result["ids"]
    return [
        {
            "id": metadata.get("document_id", identifier),
            "topic": metadata.get("topic", intent),
            "details": document,
            "score": 0.0,
        }
        for identifier, document, metadata in zip(ids, documents, metadatas)
    ]
