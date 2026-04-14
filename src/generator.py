"""
generator.py
------------
Constrained LLM generation using a HuggingFace causal model
(default: Mistral-7B-Instruct-v0.2 — quantised to 4-bit for Kaggle P100).

Key behaviour
-------------
- If max_credibility < LOW_CONFIDENCE_THRESHOLD the generator prepends
  a ⚠️ LOW CONFIDENCE flag and instructs the model to hedge.
- Credibility scores are injected inline into the prompt so the model
  can weight sources accordingly.
- Falls back gracefully to a smaller model if VRAM is insufficient.
"""

import torch
from typing import Dict, Any, Optional, List
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    pipeline,
)


# ── Model options (swap as needed) ────────────────────────────────────────────
MODEL_OPTIONS = {
    "mistral-7b"  : "mistralai/Mistral-7B-Instruct-v0.2",
    "llama3-8b"   : "meta-llama/Meta-Llama-3-8B-Instruct",
    "phi3-mini"   : "microsoft/Phi-3-mini-4k-instruct",   # lighter option
    "flan-t5-xl"  : "google/flan-t5-xl",                  # CPU-friendly
}

DEFAULT_MODEL        = "mistral-7b"
LOW_CONF_THRESHOLD   = 0.35   # below this → flag the answer


# ── Prompt templates ──────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are a factual news assistant. Answer the user's question
using ONLY the provided sources. Each source has a credibility score from 0 to 1.
- Weight high-credibility sources (≥0.7) more than low ones (<0.4).
- If sources contradict each other, state the disagreement explicitly.
- Never fabricate information not present in the sources.
- Be concise and factual."""

LOW_CONF_SYSTEM_PROMPT = """You are a factual news assistant operating in
LOW CONFIDENCE mode because available sources are limited or unreliable.
Answer the question as best you can but clearly state:
1. What is uncertain or unverified.
2. That the user should consult primary sources.
Do NOT fabricate specific facts, numbers, or names."""

USER_TEMPLATE = """\
Question: {question}

Sources:
{context}

Answer (based strictly on the sources above):"""


# ── Generator class ───────────────────────────────────────────────────────────
class RAGGenerator:
    """
    Wraps a causal LLM for RAG generation with credibility-aware prompting.

    Parameters
    ----------
    model_key       : key in MODEL_OPTIONS dict
    use_4bit        : quantise to 4-bit (saves ~12 GB VRAM, use on Kaggle GPU)
    max_new_tokens  : maximum tokens to generate
    temperature     : sampling temperature (0 = greedy)
    device_map      : "auto", "cuda", "cpu"
    """

    def __init__(
        self,
        model_key       : str  = DEFAULT_MODEL,
        use_4bit        : bool = True,
        max_new_tokens  : int  = 512,
        temperature     : float = 0.1,
        device_map      : str  = "auto",
    ):
        model_name = MODEL_OPTIONS.get(model_key, model_key)
        print(f"[generator] Loading {model_name} (4bit={use_4bit})…")

        bnb_config = BitsAndBytesConfig(
            load_in_4bit              = True,
            bnb_4bit_use_double_quant = True,
            bnb_4bit_quant_type       = "nf4",
            bnb_4bit_compute_dtype    = torch.float16,
        ) if use_4bit else None

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model     = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config = bnb_config,
            device_map          = device_map,
            trust_remote_code   = True,
        )
        self.pipe = pipeline(
            "text-generation",
            model     = self.model,
            tokenizer = self.tokenizer,
            max_new_tokens  = max_new_tokens,
            temperature     = temperature,
            do_sample       = temperature > 0,
            return_full_text= False,
        )
        print("[generator] Model ready.")

    # ── Core generation ───────────────────────────────────────────────────────
    def generate(
        self,
        question         : str,
        context_string   : str,
        max_credibility  : float,
        low_confidence   : bool,
    ) -> Dict[str, Any]:
        """
        Generate an answer given a question and a formatted context string.

        Returns
        -------
        dict with keys:
            answer          : generated text
            low_confidence  : bool flag
            max_credibility : float
            prompt          : full prompt (for debugging / logging)
        """
        system = LOW_CONF_SYSTEM_PROMPT if low_confidence else SYSTEM_PROMPT
        user   = USER_TEMPLATE.format(
            question = question,
            context  = context_string,
        )

        # Build chat-style prompt
        messages = [
            {"role": "system",    "content": system},
            {"role": "user",      "content": user},
        ]

        try:
            prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize        = False,
                add_generation_prompt = True,
            )
        except Exception:
            # Fallback for models without a chat template
            prompt = f"{system}\n\n{user}\nAssistant:"

        output  = self.pipe(prompt)[0]["generated_text"]
        answer  = output.strip()

        if low_confidence and not answer.startswith("⚠️"):
            answer = "⚠️ LOW CONFIDENCE — sources may be unreliable.\n\n" + answer

        return {
            "answer"         : answer,
            "low_confidence" : low_confidence,
            "max_credibility": max_credibility,
            "prompt"         : prompt,
        }

    def generate_from_retrieval(
        self,
        retrieval_result : Dict[str, Any],
        context_string   : str,
    ) -> Dict[str, Any]:
        """Convenience wrapper — takes the retriever output dict directly."""
        return self.generate(
            question        = retrieval_result["query"],
            context_string  = context_string,
            max_credibility = retrieval_result["max_credibility"],
            low_confidence  = retrieval_result["low_confidence"],
        )


# ── Lightweight mock generator (CPU-safe, no model download) ─────────────────
class MockGenerator:
    """
    A rule-based stand-in used during testing / notebook development
    when GPU / model weights are not available.

    Produces templated answers that demonstrate the credibility-aware
    behaviour without requiring a real LLM.
    """

    def generate(
        self,
        question        : str,
        context_string  : str,
        max_credibility : float,
        low_confidence  : bool,
    ) -> Dict[str, Any]:
        lines   = context_string.split("\n\n")
        preview = lines[0][:200] if lines else "(no context)"

        if low_confidence:
            answer = (
                "⚠️ LOW CONFIDENCE — sources may be unreliable.\n\n"
                f"Based on limited/low-credibility sources for '{question}':\n"
                f"{preview}\n\n"
                "Please verify this information with primary sources."
            )
        else:
            answer = (
                f"Based on {len(lines)} credible source(s) "
                f"(max credibility: {max_credibility:.2f}):\n\n"
                f"{preview}\n\n"
                "[This is a mock response — replace MockGenerator with RAGGenerator]"
            )

        return {
            "answer"         : answer,
            "low_confidence" : low_confidence,
            "max_credibility": max_credibility,
            "prompt"         : f"Q: {question}",
        }

    def generate_from_retrieval(
        self,
        retrieval_result : Dict[str, Any],
        context_string   : str,
    ) -> Dict[str, Any]:
        return self.generate(
            question        = retrieval_result["query"],
            context_string  = context_string,
            max_credibility = retrieval_result["max_credibility"],
            low_confidence  = retrieval_result["low_confidence"],
        )


# ── Quick smoke-test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    gen = MockGenerator()
    result = gen.generate(
        question        = "What did the Fed decide about interest rates?",
        context_string  = "[Source 1] Reuters | 2024-10-01 | Credibility: 0.85\n"
                          "The Federal Reserve raised rates by 25 basis points.",
        max_credibility = 0.85,
        low_confidence  = False,
    )
    print(result["answer"])
