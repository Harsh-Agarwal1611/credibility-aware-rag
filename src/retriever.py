"""
retriever.py
------------
Orchestrates retrieval: FAISS search → embed retrieved texts →
credibility scoring → filtering → reranking.

Returns a clean, scored context window ready for the generator.
"""

import numpy as np
from typing import List, Dict, Any, Optional

from embedder    import ChunkEmbedder
from credibility import CredibilityScorer


class Retriever:
    """
    End-to-end retrieval with credibility-aware reranking.

    Parameters
    ----------
    embedder            : built/loaded ChunkEmbedder instance
    scorer              : CredibilityScorer instance
    top_k_faiss         : how many chunks to pull from FAISS initially
    top_k_final         : how many chunks to pass to the generator
    credibility_threshold : minimum credibility to keep a chunk
    relevance_alpha     : blend weight (1.0 = pure relevance, 0.0 = pure cred)
    """

    def __init__(
        self,
        embedder                : ChunkEmbedder,
        scorer                  : CredibilityScorer,
        top_k_faiss             : int   = 20,
        top_k_final             : int   = 5,
        credibility_threshold   : float = 0.30,
        relevance_alpha         : float = 0.60,
    ):
        self.embedder               = embedder
        self.scorer                 = scorer
        self.top_k_faiss            = top_k_faiss
        self.top_k_final            = top_k_final
        self.credibility_threshold  = credibility_threshold
        self.relevance_alpha        = relevance_alpha

    def retrieve(
        self,
        query           : str,
        verbose         : bool = False,
    ) -> Dict[str, Any]:
        """
        Retrieve and score chunks for a query.

        Returns
        -------
        dict with keys:
            query           : original query string
            context_chunks  : list of final ranked chunk dicts
            max_credibility : highest credibility in context
            mean_credibility: mean credibility of context chunks
            low_confidence  : bool flag — True if max_cred < threshold
        """
        # ── Step 1: FAISS retrieval ──────────────────────────────────────────
        raw_chunks = self.embedder.search(query, top_k=self.top_k_faiss)

        if not raw_chunks:
            return self._empty_result(query)

        # ── Step 2: Re-embed retrieved texts for agreement scoring ───────────
        texts = [c["text"] for c in raw_chunks]
        embs  = self.embedder.model.encode(
            texts,
            normalize_embeddings = True,
            convert_to_numpy     = True,
            show_progress_bar    = False,
        ).astype("float32")

        # ── Step 3: Credibility scoring ──────────────────────────────────────
        scored_chunks = self.scorer.score(raw_chunks, embs)

        if verbose:
            print(f"\n[retriever] FAISS top-{self.top_k_faiss} credibility scores:")
            for c in scored_chunks:
                print(f"  [{c['_credibility']:.3f}] [{c['_score']:.3f}] "
                      f"{c['metadata'].get('source','?'):12s}  {c['text'][:60]}")

        # ── Step 4: Filter below threshold ──────────────────────────────────
        filtered = self.scorer.filter_by_credibility(
            scored_chunks, threshold=self.credibility_threshold
        )

        # ── Step 5: Rerank by blended score ─────────────────────────────────
        reranked = self.scorer.rerank(filtered, alpha=self.relevance_alpha)

        # ── Step 6: Keep top_k_final ─────────────────────────────────────────
        context = reranked[: self.top_k_final]

        cred_values     = [c["_credibility"] for c in context]
        max_credibility = max(cred_values) if cred_values else 0.0
        mean_credibility = sum(cred_values) / len(cred_values) if cred_values else 0.0

        return {
            "query"            : query,
            "context_chunks"   : context,
            "max_credibility"  : round(max_credibility,  4),
            "mean_credibility" : round(mean_credibility, 4),
            "low_confidence"   : max_credibility < self.credibility_threshold,
        }

    # ── Helpers ───────────────────────────────────────────────────────────────
    def _empty_result(self, query: str) -> Dict[str, Any]:
        return {
            "query"            : query,
            "context_chunks"   : [],
            "max_credibility"  : 0.0,
            "mean_credibility" : 0.0,
            "low_confidence"   : True,
        }

    def build_context_string(self, retrieval_result: Dict[str, Any]) -> str:
        """
        Format retrieved chunks into a prompt-ready context block.
        Includes credibility scores so the LLM can reason about them.
        """
        chunks = retrieval_result["context_chunks"]
        if not chunks:
            return "No relevant sources found."

        lines = []
        for i, c in enumerate(chunks, 1):
            src  = c["metadata"].get("source", "Unknown")
            date = c["metadata"].get("published", "Unknown date")
            cred = c["_credibility"]
            text = c["text"]
            lines.append(
                f"[Source {i}] {src} | {date} | Credibility: {cred:.2f}\n{text}"
            )

        return "\n\n".join(lines)


# ── Baseline retriever (no credibility — for comparison) ─────────────────────
class BaselineRetriever:
    """
    Vanilla RAG retriever: FAISS only, no credibility scoring.
    Used as the comparison baseline in evaluation.
    """

    def __init__(
        self,
        embedder    : ChunkEmbedder,
        top_k       : int = 5,
    ):
        self.embedder = embedder
        self.top_k    = top_k

    def retrieve(self, query: str) -> Dict[str, Any]:
        chunks = self.embedder.search(query, top_k=self.top_k)
        return {
            "query"          : query,
            "context_chunks" : chunks,
            "max_credibility": None,
            "low_confidence" : False,
        }

    def build_context_string(self, retrieval_result: Dict[str, Any]) -> str:
        chunks = retrieval_result["context_chunks"]
        if not chunks:
            return "No relevant sources found."
        lines = []
        for i, c in enumerate(chunks, 1):
            src  = c["metadata"].get("source", "Unknown")
            date = c["metadata"].get("published", "Unknown date")
            lines.append(f"[Source {i}] {src} | {date}\n{c['text']}")
        return "\n\n".join(lines)


# ── Quick smoke-test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))

    from chunker  import chunk_dataset
    import pandas as pd

    # Build a tiny in-memory index
    df = pd.DataFrame([
        {"id":"1","content":"Federal Reserve raises rates by 25bp citing inflation.",
         "source":"Reuters","published":"2024-10-01"},
        {"id":"2","content":"Fed hikes rates; markets tumble.",
         "source":"BBC","published":"2024-10-01"},
        {"id":"3","content":"Crypto unaffected by central bank decisions.",
         "source":"CryptoBlog","published":"2022-05-01"},
    ])

    chunks   = chunk_dataset(df, chunk_size=50, overlap=10)
    embedder = ChunkEmbedder()
    embedder.build(chunks)

    scorer    = CredibilityScorer()
    retriever = Retriever(embedder, scorer, top_k_faiss=3, top_k_final=2)
    result    = retriever.retrieve("Federal Reserve interest rate", verbose=True)

    print("\nContext string:")
    print(retriever.build_context_string(result))
    print(f"\nLow confidence: {result['low_confidence']}")
