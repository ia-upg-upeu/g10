"""Motor de recuperación híbrida RAG (BM25 léxico + TF-IDF Coseno) 100% offline y extensible."""
from __future__ import annotations
import math
import re
import unicodedata
from typing import List, Dict, Any, Optional
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .corpus_data import load_default_corpus
from .schemas import NormativeChunk


SPANISH_STOPWORDS = {
    "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del", "al", "a", "en",
    "y", "o", "u", "que", "con", "por", "para", "como", "se", "su", "sus", "es", "son",
    "fue", "ser", "esta", "este", "estos", "estas", "entre", "sobre", "sin", "mas", "pero",
    "cuando", "donde", "cual", "cuales", "si", "no", "lo", "le", "les", "hay", "cada",
}


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKD", str(text or "")).encode("ascii", "ignore").decode("ascii")
    text = text.lower()
    text = re.sub(r"[^a-z0-9.%/-]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> List[str]:
    norm = normalize_text(text)
    return [tok for tok in norm.split() if len(tok) > 1 and tok not in SPANISH_STOPWORDS]


class HybridNormativeRetriever:
    """Combina BM25 (exactitud en códigos MTC/CE.010) y TF-IDF coseno (similitud semántica-léxica)."""

    def __init__(self, chunks: Optional[List[Dict[str, Any]]] = None):
        self.chunks: List[Dict[str, Any]] = list(chunks) if chunks is not None else load_default_corpus()
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._tfidf_matrix = None
        self._tokenized_docs: List[List[str]] = []
        self._idf: Dict[str, float] = {}
        self._avg_dl: float = 1.0
        self._build_index()

    def _chunk_searchable_text(self, c: Dict[str, Any]) -> str:
        kws = " ".join(c.get("keywords", []))
        return f"{c.get('document', '')} {c.get('chapter', '')} {c.get('section', '')} {kws} {c.get('text', '')}"

    def _build_index(self) -> None:
        if not self.chunks:
            return
        corpus_texts = [normalize_text(self._chunk_searchable_text(c)) for c in self.chunks]

        # 1. TF-IDF word + bigram index
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
        self._tfidf_matrix = self._vectorizer.fit_transform(corpus_texts)

        # 2. BM25Okapi index
        self._tokenized_docs = [tokenize(t) for t in corpus_texts]
        n_docs = len(self._tokenized_docs)
        self._avg_dl = sum(len(d) for d in self._tokenized_docs) / max(n_docs, 1)

        df: Dict[str, int] = {}
        for doc in self._tokenized_docs:
            for term in set(doc):
                df[term] = df.get(term, 0) + 1

        self._idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def add_chunks(self, new_chunks: List[Dict[str, Any]]) -> int:
        existing_ids = {c["chunk_id"] for c in self.chunks}
        added = 0
        for c in new_chunks:
            if c["chunk_id"] not in existing_ids:
                self.chunks.append(c)
                existing_ids.add(c["chunk_id"])
                added += 1
        if added > 0:
            self._build_index()
        return added

    def _bm25_scores(self, query_tokens: List[str], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        scores = np.zeros(len(self._tokenized_docs), dtype=float)
        if not query_tokens:
            return scores
        for i, doc in enumerate(self._tokenized_docs):
            dl = len(doc)
            if dl == 0:
                continue
            tf_map: Dict[str, int] = {}
            for tok in doc:
                tf_map[tok] = tf_map.get(tok, 0) + 1
            s = 0.0
            for q in query_tokens:
                if q in tf_map:
                    tf = tf_map[q]
                    idf = self._idf.get(q, 0.0)
                    s += idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / self._avg_dl))
            scores[i] = s
        max_s = float(scores.max()) if len(scores) else 0.0
        return scores / max_s if max_s > 0 else scores

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.08,
        alpha_bm25: float = 0.55,
    ) -> List[NormativeChunk]:
        """Recupera los top_k fragmentos normativos más relevantes usando fusión híbrida."""
        if not self.chunks or not query.strip():
            return []

        q_norm = normalize_text(query)
        q_tokens = tokenize(query)

        # Dense-like TF-IDF cosine score
        q_vec = self._vectorizer.transform([q_norm])
        tfidf_scores = cosine_similarity(q_vec, self._tfidf_matrix).ravel()
        max_t = float(tfidf_scores.max()) if len(tfidf_scores) else 0.0
        if max_t > 0:
            tfidf_scores = tfidf_scores / max_t

        # Lexical BM25 score
        bm25_scores = self._bm25_scores(q_tokens)

        # Hybrid score
        hybrid = alpha_bm25 * bm25_scores + (1.0 - alpha_bm25) * tfidf_scores
        ranked_indices = np.argsort(hybrid)[::-1]

        results: List[NormativeChunk] = []
        for idx in ranked_indices[:top_k]:
            sc = float(hybrid[idx])
            if sc < min_score and len(results) >= 2:
                continue
            raw = self.chunks[int(idx)]
            results.append(
                NormativeChunk(
                    chunk_id=raw["chunk_id"],
                    document=raw["document"],
                    chapter=raw["chapter"],
                    section=raw["section"],
                    page=raw["page"],
                    text=raw["text"],
                    keywords=raw.get("keywords", []),
                    score=round(sc, 4),
                )
            )
        return results
