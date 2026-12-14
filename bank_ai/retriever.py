"""Knowledge-base construction (policies, past tickets, QA pairs) and FAISS similarity search."""
import json
import re
from functools import lru_cache

import faiss
import numpy as np
import pandas as pd

from bank_ai.config import (EMBEDDING_MODEL_NAME, FAISS_INDEX_PATH, INTENT_LABEL_MAP,
                            KNOWLEDGE_META_PATH, POLICY_FILES, QA_PAIRS_JSON, TICKETS_CSV)

SECTION_HEADER = re.compile(r"^(\d+)\.\s+(.+)$", re.MULTILINE)


@lru_cache(maxsize=1)
def get_encoder():
    """Load the sentence-transformer once per process."""
    from sentence_transformers import SentenceTransformer
    try:  # cached copy avoids a slow network round-trip to the HF Hub
        return SentenceTransformer(EMBEDDING_MODEL_NAME, local_files_only=True)
    except OSError:
        return SentenceTransformer(EMBEDDING_MODEL_NAME)


def embed_texts(texts: list[str]) -> np.ndarray:
    """L2-normalised embeddings, so inner product == cosine similarity."""
    vectors = get_encoder().encode(texts, batch_size=64, normalize_embeddings=True,
                                   show_progress_bar=False)
    return np.asarray(vectors, dtype="float32")


def chunk_policy(path) -> list[dict]:
    """Split a policy document into one chunk per numbered top-level section."""
    text = path.read_text(encoding="utf-8")
    doc_title = text.splitlines()[0].strip()
    matches = list(SECTION_HEADER.finditer(text))
    chunks = []
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        chunks.append({
            "source": "policy",
            "doc_id": path.stem,
            "title": f"{doc_title} §{match.group(1)} {match.group(2).strip()}",
            "section": match.group(1),
            "text": text[match.start():end].strip(),
        })
    return chunks


def build_knowledge_documents() -> list[dict]:
    """Combine all unstructured + semi-structured sources into retrievable documents."""
    documents = [chunk for path in POLICY_FILES for chunk in chunk_policy(path)]

    tickets = pd.read_csv(TICKETS_CSV)
    for row in tickets.itertuples():
        documents.append({
            "source": "ticket",
            "doc_id": row.ticket_id,
            "title": f"Past case {row.ticket_id} ({row.category}, {row.risk_level} risk)",
            "category": INTENT_LABEL_MAP.get(row.category, row.category),
            "risk_level": row.risk_level,
            "text": f"Customer: {row.query_text}\nResolution: {row.resolution_text}",
            "resolution": row.resolution_text,
            "escalated": row.escalated,
        })

    for qa in json.loads(QA_PAIRS_JSON.read_text(encoding="utf-8")):
        documents.append({
            "source": "qa",
            "doc_id": qa["id"],
            "title": f"FAQ {qa['id']} ({qa['category']})",
            "category": qa["category"],
            "risk_level": qa["risk_level"],
            "text": f"Q: {qa['question']}\nA: {qa['answer']}",
            "answer": qa["answer"],
            "policy_ref": qa["policy_ref"],
            "suggested_action": qa["suggested_action"],
        })
    return documents


def build_faiss_index() -> int:
    """Embed every document, write the FAISS index and metadata; return document count."""
    documents = build_knowledge_documents()
    vectors = embed_texts([d["text"] for d in documents])
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    faiss.write_index(index, str(FAISS_INDEX_PATH))
    KNOWLEDGE_META_PATH.write_text(json.dumps(documents, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
    return len(documents)


class KnowledgeRetriever:
    """Thin wrapper over the FAISS index with per-source filtering."""

    def __init__(self):
        if not FAISS_INDEX_PATH.exists():
            raise FileNotFoundError("FAISS index missing - run `python build_artifacts.py`.")
        self.index = faiss.read_index(str(FAISS_INDEX_PATH))
        self.documents = json.loads(KNOWLEDGE_META_PATH.read_text(encoding="utf-8"))

    def search(self, query: str, top_k: int = 3, source: str | None = None,
               exclude_ids: set | None = None) -> list[dict]:
        """Return the top_k most similar documents (optionally of one source type)."""
        query_vector = embed_texts([query])
        # Small corpus (~290 docs): search everything, then filter.
        scores, ids = self.index.search(query_vector, len(self.documents))
        results = []
        for score, idx in zip(scores[0], ids[0]):
            doc = self.documents[idx]
            if source and doc["source"] != source:
                continue
            if exclude_ids and doc["doc_id"] in exclude_ids:
                continue
            results.append({**doc, "score": round(float(score), 4)})
            if len(results) == top_k:
                break
        return results

    def retrieve_context(self, query: str, exclude_ids: set | None = None) -> dict:
        """Policies, similar past tickets and FAQ answers for one customer query."""
        return {
            "policies": self.search(query, 3, "policy", exclude_ids),
            "tickets": self.search(query, 3, "ticket", exclude_ids),
            "faqs": self.search(query, 2, "qa", exclude_ids),
        }
