"""
embedder.py
-----------
Embeds text chunks with sentence-transformers and stores them
in a FAISS index alongside a metadata sidecar JSON file.

Index layout
------------
  processed/
    faiss.index      – FAISS FlatIP index (inner-product / cosine)
    metadata.json    – list of chunk dicts (same order as FAISS rows)
"""

import json
import numpy as np
import faiss
from pathlib import Path
from typing import List, Dict, Any

from sentence_transformers import SentenceTransformer
from tqdm import tqdm


# ── Default model ─────────────────────────────────────────────────────────────
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# Upgrade to "BAAI/bge-base-en-v1.5" for better retrieval quality


# ── Embedder class ────────────────────────────────────────────────────────────
class ChunkEmbedder:
    """
    Wraps a sentence-transformer model and a FAISS index.

    Usage
    -----
    embedder = ChunkEmbedder()
    embedder.build(chunks)          # encode + add to index
    embedder.save("data/processed") # persist to disk
    embedder.load("data/processed") # reload later

    results = embedder.search("interest rate hike", top_k=10)
    """

    def __init__(self, model_name: str = DEFAULT_MODEL, device: str = "cpu"):
        print(f"[embedder] Loading model: {model_name}")
        self.model      = SentenceTransformer(model_name, device=device)
        self.dim        = self.model.get_sentence_embedding_dimension()
        self.index      = None   # populated by build() or load()
        self.metadata   : List[Dict[str, Any]] = []

    # ── Build ─────────────────────────────────────────────────────────────────
    def build(
        self,
        chunks     : List[Dict[str, Any]],
        batch_size : int = 64,
        show_progress: bool = True,
    ) -> None:
        """Encode all chunks and populate the FAISS index."""
        texts = [c["text"] for c in chunks]
        print(f"[embedder] Encoding {len(texts):,} chunks (batch={batch_size})…")

        embeddings = self.model.encode(
            texts,
            batch_size      = batch_size,
            show_progress_bar = show_progress,
            normalize_embeddings = True,   # cosine via inner product
            convert_to_numpy = True,
        ).astype("float32")

        # FAISS IndexFlatIP → cosine similarity when vectors are L2-normalised
        self.index = faiss.IndexFlatIP(self.dim)
        self.index.add(embeddings)
        self.metadata = chunks
        print(f"[embedder] Index built — {self.index.ntotal:,} vectors, dim={self.dim}")

    # ── Search ────────────────────────────────────────────────────────────────
    def search(
        self,
        query   : str,
        top_k   : int = 20,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve the top-k most similar chunks for a query.

        Returns list of chunk dicts, each augmented with:
            _score       : cosine similarity (0–1)
            _faiss_rank  : rank position in FAISS result
        """
        if self.index is None:
            raise RuntimeError("Index not built. Call build() or load() first.")

        q_emb = self.model.encode(
            [query],
            normalize_embeddings = True,
            convert_to_numpy     = True,
        ).astype("float32")

        scores, indices = self.index.search(q_emb, top_k)
        results = []
        for rank, (idx, score) in enumerate(zip(indices[0], scores[0])):
            if idx == -1:
                continue
            chunk = dict(self.metadata[idx])    # shallow copy
            chunk["_score"]      = float(score)
            chunk["_faiss_rank"] = rank
            results.append(chunk)

        return results

    # ── Persist ───────────────────────────────────────────────────────────────
    def save(self, directory: str) -> None:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, str(path / "faiss.index"))
        with open(path / "metadata.json", "w") as f:
            json.dump(self.metadata, f, default=str, indent=2)

        print(f"[embedder] Saved index + metadata → {directory}")

    def load(self, directory: str) -> None:
        path = Path(directory)
        self.index    = faiss.read_index(str(path / "faiss.index"))
        with open(path / "metadata.json") as f:
            self.metadata = json.load(f)
        print(f"[embedder] Loaded index ({self.index.ntotal:,} vectors) ← {directory}")


# ── Quick smoke-test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    dummy_chunks = [
        {"chunk_id": "a1_c000", "article_id": "a1", "chunk_index": 0,
         "text": "Federal Reserve raises interest rates amid inflation concerns.",
         "metadata": {"source": "Reuters", "published": "2024-03-15", "domain_tier": 1}},
        {"chunk_id": "a2_c000", "article_id": "a2", "chunk_index": 0,
         "text": "Stock markets rally after Fed signals pause in rate hikes.",
         "metadata": {"source": "BBC", "published": "2024-03-20", "domain_tier": 1}},
        {"chunk_id": "a3_c000", "article_id": "a3", "chunk_index": 0,
         "text": "Cryptocurrency prices surge as investors seek alternatives.",
         "metadata": {"source": "CryptoBlog", "published": "2024-02-10", "domain_tier": 3}},
    ]

    emb = ChunkEmbedder()
    emb.build(dummy_chunks)
    results = emb.search("Fed interest rate decision", top_k=3)
    for r in results:
        print(f"  [{r['_score']:.3f}] {r['text'][:80]}")
