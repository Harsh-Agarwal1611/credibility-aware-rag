"""
evaluator.py
------------
Evaluation suite comparing Baseline RAG vs Credibility-Aware RAG.

Metrics
-------
1. Faithfulness          – RAGAs: does the answer stick to the context?
2. Answer Relevance      – RAGAs: does the answer address the question?
3. Context Precision     – RAGAs: are retrieved chunks relevant?
4. Hallucination Rate    – LLM-as-judge: binary flag per answer
5. Confidence Calibration– does low_confidence flag correlate with wrong answers?

All results are saved to results/ as JSON + CSV for notebook plotting.
"""

import json
import re
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any, Optional, Callable
from datetime import datetime


# ── RAGAs evaluation ──────────────────────────────────────────────────────────
def run_ragas_evaluation(
    questions       : List[str],
    answers         : List[str],
    contexts        : List[List[str]],       # list of context lists per question
    ground_truths   : Optional[List[str]] = None,
    save_path       : Optional[str]       = None,
) -> pd.DataFrame:
    """
    Run RAGAs metrics on a set of (question, answer, context) triples.

    Returns a DataFrame with per-question scores.
    """
    try:
        from ragas import evaluate
        from ragas.metrics import (
            faithfulness,
            answer_relevancy,
            context_precision,
        )
        from datasets import Dataset

        data = {
            "question" : questions,
            "answer"   : answers,
            "contexts" : contexts,
        }
        if ground_truths:
            data["ground_truth"] = ground_truths

        dataset = Dataset.from_dict(data)
        metrics = [faithfulness, answer_relevancy]
        if ground_truths:
            metrics.append(context_precision)

        result = evaluate(dataset, metrics=metrics)
        df     = result.to_pandas()

    except ImportError:
        print("[evaluator] RAGAs not available — returning dummy scores.")
        df = pd.DataFrame({
            "question"         : questions,
            "answer"           : answers,
            "faithfulness"     : [0.0] * len(questions),
            "answer_relevancy" : [0.0] * len(questions),
        })

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path, index=False)
        print(f"[evaluator] RAGAs results saved → {save_path}")

    return df


# ── LLM-as-judge hallucination detector ──────────────────────────────────────
HALLUCINATION_JUDGE_PROMPT = """\
You are a factual accuracy judge. Given a question, a set of source passages,
and a model's answer, determine whether the answer contains hallucinated
(fabricated) information not supported by the sources.

Question: {question}
Sources:
{context}

Model Answer: {answer}

Respond with ONLY one of:
  HALLUCINATION_YES   – the answer contains fabricated facts
  HALLUCINATION_NO    – the answer is fully supported by sources
  HALLUCINATION_PARTIAL – some claims are unsupported

Your verdict:"""


def llm_hallucination_judge(
    questions       : List[str],
    answers         : List[str],
    context_strings : List[str],
    judge_fn        : Callable[[str], str],   # fn(prompt) → verdict string
) -> List[Dict[str, Any]]:
    """
    Apply an LLM judge to each (question, context, answer) triple.

    Parameters
    ----------
    judge_fn : any callable that takes a prompt string and returns a string.
               Example: lambda p: generator.pipe(p)[0]['generated_text']

    Returns
    -------
    List of dicts with keys: question, verdict, is_hallucination (bool)
    """
    results = []
    for q, a, ctx in zip(questions, answers, context_strings):
        prompt  = HALLUCINATION_JUDGE_PROMPT.format(
            question = q,
            context  = ctx[:2000],     # truncate to avoid token overflow
            answer   = a,
        )
        verdict = judge_fn(prompt).strip().upper()

        # Normalise verdict
        if "YES" in verdict:
            hall = True
        elif "PARTIAL" in verdict:
            hall = True    # count partial as hallucination
        else:
            hall = False

        results.append({
            "question"        : q,
            "verdict"         : verdict,
            "is_hallucination": hall,
        })

    return results


# ── Calibration analysis ──────────────────────────────────────────────────────
def calibration_analysis(
    low_confidence_flags : List[bool],
    is_correct           : List[bool],   # True if answer is correct / non-hallucinated
) -> Dict[str, float]:
    """
    Measures how well the low_confidence flag predicts errors.

    Returns precision, recall, and accuracy of the flag as a binary classifier
    for detecting wrong answers.
    """
    lc   = np.array(low_confidence_flags, dtype=bool)
    corr = np.array(is_correct,           dtype=bool)

    tp = int(( lc & ~corr).sum())   # flagged AND wrong  → True Positive
    tn = int((~lc &  corr).sum())   # not flagged AND correct → True Negative
    fp = int(( lc &  corr).sum())   # flagged but correct → False Positive
    fn = int((~lc & ~corr).sum())   # not flagged but wrong → False Negative

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    accuracy  = (tp + tn) / len(lc) if len(lc) > 0 else 0.0
    f1        = (2 * precision * recall) / (precision + recall) \
                if (precision + recall) > 0 else 0.0

    return {
        "precision" : round(precision, 4),
        "recall"    : round(recall,    4),
        "accuracy"  : round(accuracy,  4),
        "f1"        : round(f1,        4),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


# ── Full evaluation pipeline ──────────────────────────────────────────────────
class Evaluator:
    """
    Runs the complete evaluation comparing baseline vs credibility-aware RAG.

    Usage
    -----
    eval = Evaluator(results_dir="results/")
    eval.run(baseline_outputs, ours_outputs, test_set)
    """

    def __init__(self, results_dir: str = "results/"):
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)

    def run(
        self,
        baseline_outputs : List[Dict[str, Any]],
        ours_outputs     : List[Dict[str, Any]],
        test_questions   : List[str],
        ground_truths    : Optional[List[str]] = None,
        judge_fn         : Optional[Callable]  = None,
    ) -> Dict[str, Any]:
        """
        Parameters
        ----------
        baseline_outputs / ours_outputs : lists of dicts from the pipeline,
            each with keys: answer, context_string, low_confidence, max_credibility
        test_questions    : corresponding questions
        ground_truths     : optional reference answers for RAGAs
        judge_fn          : LLM judge callable (optional)

        Returns
        -------
        summary dict with all metric comparisons
        """
        print("[evaluator] Running evaluation…")
        summary = {
            "timestamp"  : datetime.now().isoformat(),
            "n_questions": len(test_questions),
        }

        # ── RAGAs ─────────────────────────────────────────────────────────────
        for tag, outputs in [("baseline", baseline_outputs), ("ours", ours_outputs)]:
            answers  = [o["answer"]         for o in outputs]
            contexts = [[o["context_string"]] for o in outputs]

            df = run_ragas_evaluation(
                questions     = test_questions,
                answers       = answers,
                contexts      = contexts,
                ground_truths = ground_truths,
                save_path     = str(self.results_dir / f"ragas_{tag}.csv"),
            )

            summary[f"{tag}_faithfulness"]      = round(df["faithfulness"].mean(),     4) \
                                                   if "faithfulness"      in df.columns else "N/A"
            summary[f"{tag}_answer_relevancy"]  = round(df["answer_relevancy"].mean(), 4) \
                                                   if "answer_relevancy"  in df.columns else "N/A"

        # ── Hallucination judge ───────────────────────────────────────────────
        if judge_fn:
            for tag, outputs in [("baseline", baseline_outputs), ("ours", ours_outputs)]:
                hall_results = llm_hallucination_judge(
                    questions       = test_questions,
                    answers         = [o["answer"]         for o in outputs],
                    context_strings = [o["context_string"] for o in outputs],
                    judge_fn        = judge_fn,
                )
                hall_rate = sum(r["is_hallucination"] for r in hall_results) / len(hall_results)
                summary[f"{tag}_hallucination_rate"] = round(hall_rate, 4)

                path = self.results_dir / f"hallucination_{tag}.json"
                with open(path, "w") as f:
                    json.dump(hall_results, f, indent=2)
                print(f"[evaluator] Hallucination results → {path}")

        # ── Calibration (ours only) ───────────────────────────────────────────
        if judge_fn and "ours_hallucination_rate" in summary:
            # Load saved hallucination results for ours
            hall_path = self.results_dir / "hallucination_ours.json"
            with open(hall_path) as f:
                hall_data = json.load(f)

            low_conf_flags = [o["low_confidence"] for o in ours_outputs]
            is_correct     = [not r["is_hallucination"] for r in hall_data]

            calib = calibration_analysis(low_conf_flags, is_correct)
            summary["calibration"] = calib
            print(f"[evaluator] Calibration — F1={calib['f1']:.3f}  "
                  f"Precision={calib['precision']:.3f}  Recall={calib['recall']:.3f}")

        # ── Save summary ──────────────────────────────────────────────────────
        summary_path = self.results_dir / "summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"[evaluator] Summary saved → {summary_path}")

        return summary

    def comparison_table(self, summary: Dict[str, Any]) -> pd.DataFrame:
        """Pretty-print a side-by-side metric table."""
        rows = []
        for metric in ["faithfulness", "answer_relevancy", "hallucination_rate"]:
            b = summary.get(f"baseline_{metric}", "N/A")
            o = summary.get(f"ours_{metric}",     "N/A")
            rows.append({"Metric": metric, "Baseline RAG": b, "Credibility RAG": o})
        return pd.DataFrame(rows)


# ── Quick smoke-test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    dummy_baseline = [{"answer": "The Fed raised rates.", "context_string": "...",
                        "low_confidence": False, "max_credibility": 0.9}]
    dummy_ours     = [{"answer": "⚠️ LOW CONFIDENCE. The Fed may have raised rates.",
                        "context_string": "...",
                        "low_confidence": True,  "max_credibility": 0.2}]
    questions      = ["What did the Fed do with rates?"]

    ev = Evaluator("results/")
    summary = ev.run(dummy_baseline, dummy_ours, questions)
    print(ev.comparison_table(summary).to_string(index=False))
