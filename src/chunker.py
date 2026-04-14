"""
chunker.py
----------
Splits raw news articles into overlapping token-based chunks.
Each chunk retains source metadata so credibility signals
can be computed downstream.
"""

import re
import json
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any


# ── Constants ────────────────────────────────────────────────────────────────
CHUNK_SIZE   = 300   # target tokens per chunk (approx. by word count)
CHUNK_OVERLAP = 50   # overlap between consecutive chunks


# ── Helpers ──────────────────────────────────────────────────────────────────
def _word_tokenize(text: str) -> List[str]:
    """Naive whitespace tokenizer — fast, no NLTK dependency."""
    return text.split()


def _clean_text(text: str) -> str:
    """Remove boilerplate artefacts common in scraped news."""
    text = re.sub(r"\s+", " ", text)          # collapse whitespace
    text = re.sub(r"http\S+", "", text)        # strip URLs
    text = re.sub(r"[^\x00-\x7F]+", " ", text) # strip non-ASCII
    return text.strip()


# ── Core chunking logic ───────────────────────────────────────────────────────
def chunk_article(
    article_id: str,
    text: str,
    metadata: Dict[str, Any],
    chunk_size: int   = CHUNK_SIZE,
    overlap: int      = CHUNK_OVERLAP,
) -> List[Dict[str, Any]]:
    """
    Split a single article into overlapping word-window chunks.

    Returns
    -------
    list of dicts, each with keys:
        chunk_id, article_id, chunk_index, text, metadata
    """
    text   = _clean_text(text)
    words  = _word_tokenize(text)
    chunks = []
    step   = chunk_size - overlap
    idx    = 0

    for i, start in enumerate(range(0, len(words), step)):
        chunk_words = words[start : start + chunk_size]
        if len(chunk_words) < 20:          # skip very small trailing chunks
            break
        chunks.append({
            "chunk_id"    : f"{article_id}_c{i:03d}",
            "article_id"  : article_id,
            "chunk_index" : i,
            "text"        : " ".join(chunk_words),
            "metadata"    : metadata,      # source, date, domain, etc.
        })
        idx += 1

    return chunks


# ── Dataset-level entry point ─────────────────────────────────────────────────
def chunk_dataset(
    df: pd.DataFrame,
    text_col: str       = "content",
    id_col: str         = "id",
    metadata_cols: List[str] = None,
    chunk_size: int     = CHUNK_SIZE,
    overlap: int        = CHUNK_OVERLAP,
) -> List[Dict[str, Any]]:
    """
    Iterate over a DataFrame and chunk every article.

    Parameters
    ----------
    df            : DataFrame with at least `text_col` and `id_col`
    text_col      : column containing the article body
    id_col        : column used as the unique article identifier
    metadata_cols : columns to carry forward as chunk metadata
                    (defaults to all non-text, non-id columns)

    Returns
    -------
    flat list of chunk dicts
    """
    if metadata_cols is None:
        metadata_cols = [c for c in df.columns if c not in (text_col, id_col)]

    all_chunks: List[Dict[str, Any]] = []

    for _, row in df.iterrows():
        metadata = {col: row.get(col) for col in metadata_cols}
        chunks   = chunk_article(
            article_id = str(row[id_col]),
            text       = str(row.get(text_col, "")),
            metadata   = metadata,
            chunk_size = chunk_size,
            overlap    = overlap,
        )
        all_chunks.extend(chunks)

    return all_chunks


# ── Persistence helpers ───────────────────────────────────────────────────────
def save_chunks(chunks: List[Dict[str, Any]], path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(chunks, f, default=str, indent=2)
    print(f"[chunker] Saved {len(chunks):,} chunks → {path}")


def load_chunks(path: str) -> List[Dict[str, Any]]:
    with open(path) as f:
        chunks = json.load(f)
    print(f"[chunker] Loaded {len(chunks):,} chunks ← {path}")
    return chunks


# ── Quick smoke-test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    sample = pd.DataFrame([{
        "id"         : "art_001",
        "content"    : "The Federal Reserve raised interest rates by 25 basis points " * 40,
        "source"     : "Reuters",
        "published"  : "2024-03-15",
        "category"   : "finance",
    }])
    chunks = chunk_dataset(sample)
    print(f"Generated {len(chunks)} chunks from 1 article")
    for c in chunks[:2]:
        print(f"  [{c['chunk_id']}] {c['text'][:80]}...")
