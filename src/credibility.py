"""
credibility.py
--------------
Computes a credibility score ∈ [0, 1] for each retrieved chunk
across three axes:

  1. Recency        – exponential decay from publish date
  2. Domain Authority – tiered lookup table of news outlets
  3. Cross-source Agreement – cosine similarity agreement across top-k chunks

Final score = w_r * recency + w_d * domain + w_a * agreement
"""

import math
import numpy as np
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional


# ── Domain authority tier table ───────────────────────────────────────────────
# Tier 1 → score 1.0  (major international outlets)
# Tier 2 → score 0.7  (reputable regional / niche outlets)
# Tier 3 → score 0.4  (blogs, aggregators, unknown)
DOMAIN_TIER_TABLE: Dict[str, float] = {
    # Tier 1
    "reuters"           : 1.0,
    "ap"                : 1.0,
    "apnews"            : 1.0,
    "bbc"               : 1.0,
    "bloomberg"         : 1.0,
    "nytimes"           : 1.0,
    "wsj"               : 1.0,
    "theguardian"       : 1.0,
    "economist"         : 1.0,
    "npr"               : 1.0,
    "washingtonpost"    : 1.0,
    "cnn"               : 0.9,
    "foxnews"           : 0.85,
    "nbcnews"           : 0.9,
    "abcnews"           : 0.9,
    "cbsnews"           : 0.9,
    "time"              : 0.9,
    "forbes"            : 0.85,
    "fortune"           : 0.85,
    "ft"                : 1.0,     # Financial Times
    "financialtimes"    : 1.0,
    # Tier 2
    "techcrunch"        : 0.75,
    "theverge"          : 0.75,
    "wired"             : 0.75,
    "arstechnica"       : 0.75,
    "politico"          : 0.75,
    "thehill"           : 0.70,
    "axios"             : 0.75,
    "vox"               : 0.70,
    "atlantic"          : 0.75,
    "slate"             : 0.65,
    "vice"              : 0.65,
    "buzzfeed"          : 0.55,
    "huffpost"          : 0.60,
    # Default for unknowns
    "unknown"           : 0.35,
}

# How many days before a source is considered "fully decayed"
RECENCY_HALF_LIFE_DAYS = 180   # score halves every 180 days

# Weights for final score
W_RECENCY   = 0.30
W_DOMAIN    = 0.40
W_AGREEMENT = 0.30


# ── Individual scorers ────────────────────────────────────────────────────────

def recency_score(published_date: Optional[str], half_life_days: int = RECENCY_HALF_LIFE_DAYS) -> float:
    """
    Exponential decay: score = exp(-λ * age_days)
    where λ = ln(2) / half_life_days

    Returns 0.5 if date is missing (neutral penalty).
    """
    if not published_date:
        return 0.5

    try:
        if isinstance(published_date, str):
            # Try common date formats
            for fmt in ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%S", "%B %d, %Y", "%d/%m/%Y"):
                try:
                    pub = datetime.strptime(published_date[:10], fmt[:len(published_date[:10])])
                    break
                except ValueError:
                    continue
            else:
                return 0.5
        else:
            pub = published_date

        now      = datetime.now()
        age_days = max(0, (now - pub).days)
        lam      = math.log(2) / half_life_days
        return float(math.exp(-lam * age_days))

    except Exception:
        return 0.5


def domain_authority_score(source: Optional[str]) -> float:
    """
    Look up the outlet's domain tier.
    Normalises common variations (e.g. 'The New York Times' → 'nytimes').
    """
    if not source:
        return DOMAIN_TIER_TABLE["unknown"]

    key = source.lower().strip()

    # Direct match
    if key in DOMAIN_TIER_TABLE:
        return DOMAIN_TIER_TABLE[key]

    # Partial match — check if any known outlet name is substring
    for outlet, score in DOMAIN_TIER_TABLE.items():
        if outlet in key or key in outlet:
            return score

    return DOMAIN_TIER_TABLE["unknown"]


def cross_source_agreement_score(
    target_embedding  : np.ndarray,
    all_embeddings    : np.ndarray,
    all_sources       : List[str],
    target_source     : str,
) -> float:
    """
    Measures how much a chunk's content agrees with chunks from
    OTHER sources in the retrieved set.

    agreement = mean cosine similarity to chunks from different sources.
    High agreement → sources corroborate each other → higher credibility.

    Returns 0.5 if there are no other-source chunks to compare against.
    """
    other_mask = np.array([s != target_source for s in all_sources])
    if not other_mask.any():
        return 0.5

    other_embeddings = all_embeddings[other_mask]

    # Cosine similarity (vectors assumed L2-normalised)
    sims = other_embeddings @ target_embedding
    return float(np.clip(np.mean(sims), 0.0, 1.0))


# ── Main scorer ───────────────────────────────────────────────────────────────

class CredibilityScorer:
    """
    Scores a list of retrieved chunks and attaches credibility signals.

    Usage
    -----
    scorer  = CredibilityScorer()
    chunks  = scorer.score(retrieved_chunks, embeddings)
    # Each chunk now has: _credibility, _recency, _domain, _agreement
    """

    def __init__(
        self,
        w_recency   : float = W_RECENCY,
        w_domain    : float = W_DOMAIN,
        w_agreement : float = W_AGREEMENT,
        recency_threshold : float = 0.0,
        min_credibility   : float = 0.25,
    ):
        assert abs(w_recency + w_domain + w_agreement - 1.0) < 1e-6, \
            "Weights must sum to 1.0"
        self.w_recency          = w_recency
        self.w_domain           = w_domain
        self.w_agreement        = w_agreement
        self.min_credibility    = min_credibility

    def score(
        self,
        chunks     : List[Dict[str, Any]],
        embeddings : np.ndarray,           # shape (n_chunks, dim), L2-normalised
    ) -> List[Dict[str, Any]]:
        """
        Attach credibility scores to each chunk dict in-place.

        Parameters
        ----------
        chunks     : list of chunk dicts (from retriever)
        embeddings : numpy array of corresponding embeddings

        Returns
        -------
        Same list, each dict augmented with credibility fields.
        """
        sources = [c["metadata"].get("source", "unknown") for c in chunks]

        for i, chunk in enumerate(chunks):
            meta = chunk.get("metadata", {})

            r = recency_score(meta.get("published"))
            d = domain_authority_score(meta.get("source"))
            a = cross_source_agreement_score(
                target_embedding = embeddings[i],
                all_embeddings   = embeddings,
                all_sources      = sources,
                target_source    = meta.get("source", "unknown"),
            )

            final = self.w_recency * r + self.w_domain * d + self.w_agreement * a

            chunk["_recency"]     = round(r,     4)
            chunk["_domain"]      = round(d,     4)
            chunk["_agreement"]   = round(a,     4)
            chunk["_credibility"] = round(final, 4)

        return chunks

    def filter_by_credibility(
        self,
        chunks          : List[Dict[str, Any]],
        threshold       : Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """
        Remove chunks below a credibility threshold.
        Falls back to self.min_credibility if threshold is None.
        Always keeps at least 1 chunk (the best one).
        """
        thresh    = threshold if threshold is not None else self.min_credibility
        filtered  = [c for c in chunks if c.get("_credibility", 0) >= thresh]

        if not filtered:
            # Safety: keep the highest-scoring chunk no matter what
            filtered = [max(chunks, key=lambda c: c.get("_credibility", 0))]

        return filtered

    def rerank(
        self,
        chunks          : List[Dict[str, Any]],
        relevance_key   : str   = "_score",
        alpha           : float = 0.6,
    ) -> List[Dict[str, Any]]:
        """
        Rerank chunks by a blend of relevance and credibility.

        final_rank_score = alpha * relevance + (1-alpha) * credibility

        alpha=1.0 → pure relevance  (vanilla RAG)
        alpha=0.0 → pure credibility
        alpha=0.6 → balanced default
        """
        for c in chunks:
            rel  = c.get(relevance_key, 0.0)
            cred = c.get("_credibility", 0.0)
            c["_rank_score"] = alpha * rel + (1 - alpha) * cred

        return sorted(chunks, key=lambda c: c["_rank_score"], reverse=True)


# ── Quick smoke-test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    import json

    chunks = [
        {"chunk_id": "a1_c0", "text": "Fed raises rates.",
         "metadata": {"source": "Reuters",    "published": "2024-11-01"}, "_score": 0.91},
        {"chunk_id": "a2_c0", "text": "Fed raises rates amid inflation.",
         "metadata": {"source": "BBC",        "published": "2024-11-01"}, "_score": 0.88},
        {"chunk_id": "a3_c0", "text": "Crypto market unaffected by Fed move.",
         "metadata": {"source": "CryptoBlog", "published": "2023-01-10"}, "_score": 0.72},
    ]

    # Fake normalised embeddings
    rng = np.random.default_rng(42)
    embs = rng.random((3, 384)).astype("float32")
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)

    scorer  = CredibilityScorer()
    scored  = scorer.score(chunks, embs)
    reranked = scorer.rerank(scored)

    for c in reranked:
        print(f"[{c['_credibility']:.3f}] [{c['_rank_score']:.3f}] "
              f"{c['metadata']['source']:12s}  {c['text'][:60]}")
