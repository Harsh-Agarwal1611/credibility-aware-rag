# Hallucination-Resistant RAG with Source Credibility Scoring

> A retrieval-augmented generation pipeline that audits retrieved sources before answering — scoring each chunk on recency, domain authority, and cross-source agreement — to reduce hallucinations and flag low-quality answers.

---

## Problem

Standard RAG pipelines retrieve documents and pass them blindly to an LLM. They don't distinguish between a Reuters article from last week and an anonymous blog post from 2020. The LLM synthesises both with equal confidence, producing answers that sound authoritative but may be fabricated or outdated.

---

## Approach

```
Query
  │
  ▼
FAISS Retrieval (top-20 chunks)
  │
  ▼
Credibility Scoring (per chunk)
  ├── Recency Score       [exponential decay on publish date]
  ├── Domain Authority    [tiered outlet lookup table]
  └── Cross-source Agreement [cosine similarity across sources]
  │
  ▼
Filter + Rerank (credibility × relevance blend)
  │
  ▼
Constrained Generation
  ├── Credibility scores injected into prompt
  └── ⚠️ LOW CONFIDENCE flag if max_cred < threshold
  │
  ▼
Answer + Confidence Signal
```

### The Novel Bit: Credibility Score

Each chunk gets a score from 0 to 1:

```
credibility = 0.30 × recency + 0.40 × domain_authority + 0.30 × cross_source_agreement
```

- **Recency**: `exp(-λ × age_days)` with a 180-day half-life
- **Domain Authority**: lookup table of 30+ outlets (Reuters=1.0, unknown blog=0.35)
- **Cross-source Agreement**: how much this chunk's embedding agrees with chunks from other outlets

Chunks below the credibility threshold are filtered out. If nothing passes, the system raises a low-confidence flag instead of generating freely.

---

## Dataset

**All the News** — 200,000+ news articles from 15 major US outlets (2013–2018).

- Kaggle: `snapcrack/all-the-news`
- Articles: Reuters, Bloomberg, NYT, Breitbart, CNN, Business Insider, NPR, Vox, Atlantic, and more.
- Natural variation in source quality which is ideal for credibility analysis.

---

## Results

| Metric                | Baseline RAG | Credibility RAG |
|----------------------|-------------|----------------|
| Faithfulness (RAGAs) | –           | –              |
| Answer Relevancy     | –           | –              |
| Hallucination Rate   | –           | –              |
| Calibration F1       | N/A         | –              |

> Fill in after running notebook 05.

---

## Project Structure

```
hallucination-resistant-rag/
├── data/
│   ├── raw/            # Original CSV dataset
│   └── processed/      # FAISS index + metadata JSON
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_indexing_pipeline.ipynb
│   ├── 03_credibility_scorer.ipynb
│   ├── 04_rag_pipeline.ipynb
│   └── 05_evaluation.ipynb
├── src/
│   ├── chunker.py      # Article → overlapping chunks
│   ├── embedder.py     # sentence-transformers + FAISS
│   ├── credibility.py  # Three-axis scoring module
│   ├── retriever.py    # Credibility-aware retriever
│   ├── generator.py    # Constrained LLM generation
│   └── evaluator.py    # RAGAs + hallucination judge
├── results/            # JSON + CSV + plots (auto-generated)
├── requirements.txt
└── README.md
```

---

## How to Run (Kaggle)

### Step 1 — Set up the notebook

1. Create a new Kaggle notebook
2. Add dataset: **snapcrack/all-the-news** via *Data → Add Data*
3. Enable GPU: *Settings → Accelerator → GPU P100*
4. Upload the project files to `/kaggle/working/hallucination-resistant-rag/`

### Step 2 — Run notebooks in order

```
01_data_exploration   →  cleans + saves articles_clean.csv
02_indexing_pipeline  →  builds FAISS index
03_credibility_scorer →  tests scoring module, saves plots
04_rag_pipeline       →  runs both systems, saves outputs
05_evaluation         →  computes all metrics, saves results
```

### Step 3 — Check results

All outputs land in `results/`:
- `metric_comparison.png` — bar chart comparing both systems
- `calibration_plot.png`  — credibility vs faithfulness scatter
- `summary.json`          — complete metric summary

---

## Tech Stack

| Component        | Library                          |
|-----------------|----------------------------------|
| Embeddings       | sentence-transformers (MiniLM-L6) |
| Vector Store     | FAISS (faiss-cpu)                |
| LLM              | Mistral-7B-Instruct (4-bit)      |
| Evaluation       | RAGAs                            |
| Data             | pandas, numpy                    |
| Visualisation    | matplotlib, seaborn              |

---

## Key Files Explained

| File | What it does |
|------|-------------|
| `src/credibility.py` | The core novel component — three-axis credibility scorer |
| `src/retriever.py` | Credibility-aware retriever + baseline retriever for comparison |
| `src/generator.py` | LLM wrapper with credibility-conditioned prompting |
| `src/evaluator.py` | Full evaluation suite with RAGAs + LLM-as-judge |

---

## Future Work

- Fine-tune a small classifier to predict credibility instead of rule-based scoring
- Add citation-level faithfulness tracking (which exact sentence was hallucinated?)
- Extend to multi-hop questions requiring cross-article reasoning
- Deploy as a Gradio demo with real-time credibility visualisation

---

## Author

Built as a portfolio project demonstrating research-grade RAG engineering.
