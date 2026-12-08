"""Vector RAG retriever and SQLite-backed Semantic Cache using TF-IDF embeddings."""

from __future__ import annotations

import json
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from neuroroute.config import DATA_DIR, DB_PATH


@dataclass
class RetrievedChunk:
    """A knowledge base passage retrieved via vector similarity."""

    doc_id: str
    title: str
    category: str
    content: str
    similarity: float


@dataclass
class CacheHit:
    """Result returned when a prompt matches the semantic vector cache."""

    matched_prompt: str
    response: str
    original_tier: str
    similarity: float
    confidence: float
    latency_ms: float


class KnowledgeRAG:
    """In-memory TF-IDF Vector Index over the curated enterprise knowledge base."""

    def __init__(self, kb_path: Path = DATA_DIR / "knowledge_base.json") -> None:
        self.kb_path = kb_path
        self.documents: List[dict] = []
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.matrix = None
        self._load_and_index()

    def _load_and_index(self) -> None:
        if not self.kb_path.exists():
            self.documents = []
            return
        self.documents = json.loads(self.kb_path.read_text(encoding="utf-8"))
        corpus = [f"{d['title']}. {d['category']}. {d['content']}" for d in self.documents]
        if corpus:
            self.matrix = self.vectorizer.fit_transform(corpus)

    def max_relevance(self, query: str) -> float:
        """Return highest cosine similarity between query and any KB passage."""
        if self.matrix is None or not query.strip():
            return 0.0
        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.matrix).flatten()
        return float(np.max(sims)) if sims.size else 0.0

    def retrieve(self, query: str, top_k: int = 2, min_score: float = 0.08) -> List[RetrievedChunk]:
        """Return top-k relevant passages above min_score."""
        if self.matrix is None or not query.strip():
            return []
        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.matrix).flatten()
        top_indices = np.argsort(sims)[::-1][:top_k]
        results: List[RetrievedChunk] = []
        for idx in top_indices:
            score = float(sims[idx])
            if score >= min_score:
                doc = self.documents[int(idx)]
                results.append(
                    RetrievedChunk(
                        doc_id=doc["id"],
                        title=doc["title"],
                        category=doc["category"],
                        content=doc["content"],
                        similarity=round(score, 4),
                    )
                )
        return results


_CACHE_SYNONYMS = {
    "explain": "define",
    "meaning": "define",
    "mean": "define",
    "does": "",
    "words": "terms",
    "concise": "short",
    "brief": "short",
    "briefly": "short",
    "easy": "simple",
}


def _canonicalize_for_cache(text: str) -> str:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    mapped = [_CACHE_SYNONYMS.get(tok, tok) for tok in tokens]
    return " ".join(tok for tok in mapped if tok)


class SemanticCache:
    """SQLite-persisted semantic cache with character+word TF-IDF cosine matching."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = db_path
        self._init_db()

    def _init_db(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS semantic_cache (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prompt TEXT NOT NULL,
                    response TEXT NOT NULL,
                    original_tier TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    has_image INTEGER NOT NULL DEFAULT 0,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.commit()

    def _load_entries(self, has_image: bool) -> List[Tuple[str, str, str, float]]:
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT prompt, response, original_tier, confidence
                FROM semantic_cache
                WHERE has_image = ?
                ORDER BY id DESC
                LIMIT 250
                """,
                (1 if has_image else 0,),
            ).fetchall()
        return [(r[0], r[1], r[2], float(r[3])) for r in rows]

    def lookup(self, prompt: str, threshold: float, has_image: bool = False) -> Optional[CacheHit]:
        """Return a CacheHit if semantic similarity >= threshold."""
        if has_image or not prompt.strip():
            return None
        start = time.perf_counter()
        entries = self._load_entries(has_image=False)
        if not entries:
            return None

        prompts = [_canonicalize_for_cache(e[0]) for e in entries]
        norm_query = _canonicalize_for_cache(prompt)
        # Disable IDF so shared words aren't penalized in small caches; blend word + char n-grams
        word_vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), use_idf=False)
        char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), use_idf=False)

        w_mat = word_vec.fit_transform(prompts + [norm_query])
        c_mat = char_vec.fit_transform(prompts + [norm_query])

        w_sims = cosine_similarity(w_mat[-1], w_mat[:-1]).flatten()
        c_sims = cosine_similarity(c_mat[-1], c_mat[:-1]).flatten()
        combined = 0.55 * w_sims + 0.45 * c_sims

        best_idx = int(np.argmax(combined))
        best_score = float(combined[best_idx])
        if best_score >= threshold:
            matched_prompt, response, tier, conf = entries[best_idx]
            return CacheHit(
                matched_prompt=matched_prompt,
                response=response,
                original_tier=tier,
                similarity=round(best_score, 4),
                confidence=conf,
                latency_ms=round((time.perf_counter() - start) * 1000, 2),
            )
        return None

    def store(
        self,
        prompt: str,
        response: str,
        original_tier: str,
        confidence: float,
        has_image: bool = False,
    ) -> None:
        """Persist a verified high-confidence answer for future cache hits."""
        if has_image or confidence < 0.72 or not prompt.strip():
            return
        with sqlite3.connect(self.db_path) as conn:
            existing = conn.execute(
                "SELECT id FROM semantic_cache WHERE prompt = ? AND has_image = ?",
                (prompt.strip(), 1 if has_image else 0),
            ).fetchone()
            if existing:
                conn.execute(
                    "UPDATE semantic_cache SET response = ?, original_tier = ?, confidence = ? WHERE id = ?",
                    (response, original_tier, confidence, existing[0]),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO semantic_cache (prompt, response, original_tier, confidence, has_image)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (prompt.strip(), response, original_tier, confidence, 1 if has_image else 0),
                )
            conn.commit()

    def count(self) -> int:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute("SELECT COUNT(*) FROM semantic_cache").fetchone()
        return int(row[0]) if row else 0

    def clear(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM semantic_cache")
            conn.commit()
