import hashlib
import re
from pathlib import Path
from typing import Any

from .chroma import INTENTS, replace_intent_documents
from .embedding import embed_texts

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > overlap >= 0.")
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start:
                end = boundary
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks


def _read_pdf_pages(path: Path) -> list[str]:
    from pypdf import PdfReader

    return [
        page.extract_text() or ""
        for page in PdfReader(str(path)).pages
    ]


def _build_intent_documents(
    intent: str,
    pdf_paths: list[Path],
) -> tuple[list[str], list[str], list[dict[str, Any]]]:
    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict[str, Any]] = []
    for path in pdf_paths:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        for page_number, page_text in enumerate(_read_pdf_pages(path), start=1):
            for chunk_number, chunk in enumerate(chunk_text(page_text)):
                document_id = f"{digest[:16]}-{page_number}-{chunk_number}"
                ids.append(document_id)
                documents.append(chunk)
                metadatas.append(
                    {
                        "document_id": document_id,
                        "intent": intent,
                        "topic": path.stem.replace("_", " "),
                        "source": path.name,
                        "page": page_number,
                    }
                )
    return ids, documents, metadatas


def ingest_policy_pdfs(root: Path) -> tuple[int, int]:
    if not root.is_dir():
        raise FileNotFoundError(f"Policy PDF directory does not exist: {root}")

    intent_pdfs = {
        intent: sorted((root / intent).glob("*.pdf"))
        if (root / intent).is_dir()
        else []
        for intent in INTENTS
    }
    total_pdfs = sum(len(paths) for paths in intent_pdfs.values())
    if total_pdfs == 0:
        raise ValueError(
            f"No PDFs found. Add files under {root}/<intent>/, where <intent> is "
            f"one of: {', '.join(INTENTS)}."
        )

    total_chunks = 0
    all_embeddings = []
    for intent in INTENTS:
        ids, documents, metadatas = _build_intent_documents(
            intent, intent_pdfs[intent]
        )
        embeddings = embed_texts(documents)
        replace_intent_documents(intent, ids, documents, metadatas, embeddings)
        if len(embeddings):
            all_embeddings.append(embeddings)
        total_chunks += len(documents)

    import numpy as np

    embedding_path = root.parent / "embedding.npy"
    np.save(embedding_path, np.concatenate(all_embeddings, axis=0))
    return total_pdfs, total_chunks
