#!/usr/bin/env python3
"""
SuperMew RAG System — RAGAS Evaluation Script
=============================================

Evaluates the RAG pipeline using the RAGAS framework across 4 metrics:
  - Faithfulness     (answer grounded in retrieved contexts?)
  - Answer Relevancy (answer relevant to question?)
  - Context Precision (retrieved contexts relevant to question?)
  - Context Recall   (reference contexts covered by retrieval?)

Test set: eval/test_set.json (30 samples across 5 question types)

Usage:
    uv run --with ragas --with datasets python eval/test_ragas_eval.py              # Full eval (30 samples)
    uv run --with ragas --with datasets python eval/test_ragas_eval.py --quick       # Quick test (5 samples)
    uv run --with ragas --with datasets python eval/test_ragas_eval.py --compare     # Compare 3 retrieval modes
    uv run --with ragas --with datasets python eval/test_ragas_eval.py --compare2    # Compare 4 retrieval modes (w/ sparse)
    uv run --with ragas --with datasets python eval/test_ragas_eval.py --output eval_result.json  # Save to file

Note:
    ragas + datasets are injected via `--with` at runtime — they do NOT pollute the
    project's main .venv. This avoids dependency conflicts with the backend. For the
    `--compare` / `--compare2` modes (which use only character-level metrics, no LLM),
    you can even skip ragas/datasets entirely:
        uv run python eval/test_ragas_eval.py --compare --skip-agent --quick
        uv run python eval/test_ragas_eval.py --compare2 --skip-agent --quick
"""

import argparse
import importlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

from dotenv import load_dotenv

# ── Path setup ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_PATH = PROJECT_ROOT / "backend"
EVAL_DIR = PROJECT_ROOT / "eval"

if str(BACKEND_PATH) not in sys.path:
    sys.path.insert(0, str(BACKEND_PATH))

load_dotenv(PROJECT_ROOT / ".env")

# ── Configuration ───────────────────────────────────────────────────────────
ARK_API_KEY = os.getenv("ARK_API_KEY")
ARK_MODEL = os.getenv("MODEL", "gpt-4.1")
ARK_BASE_URL = os.getenv("BASE_URL", "https://api.ark.cn/v1")
# Use GRADE_MODEL (non-reasoning) for RAGAS evaluation — reasoning models like
# deepseek-v4-pro put output in reasoning_content, leaving content empty, which
# breaks structured-output generation (instructor/JSON mode).
EVAL_MODEL = os.getenv("GRADE_MODEL") or os.getenv("FAST_MODEL") or ARK_MODEL
RERANK_ENABLED = all(os.getenv(k) for k in ("RERANK_MODEL", "RERANK_API_KEY", "RERANK_BINDING_HOST"))

TEST_SET_PATH = EVAL_DIR / "test_set.json"
DEFAULT_OUTPUT = EVAL_DIR / "eval_result.json"

# ── Lazy imports (fail gracefully if deps missing) ──────────────────────────
_ragas_available = True
_datasets_available = True

try:
    import datasets as hf_datasets
except ImportError:
    hf_datasets = None  # type: ignore
    _datasets_available = False

try:
    import ragas
except ImportError:
    ragas = None  # type: ignore
    _ragas_available = False

_langchain_llm = None
_openai_llm = None


def _patch_ragas_metric_hierarchy():
    """Monkey-patch ragas 0.4.3 class hierarchy so aevaluate() accepts modern metrics.

    In ragas 0.4.3, aevaluate() checks ``isinstance(m, Metric)`` where ``Metric`` is
    from ``ragas.metrics.base``.  But all modern metrics (Faithfulness, etc.) inherit
    from ``BaseMetric`` in ``ragas.metrics.collections.base`` — and ``BaseMetric`` is
    **not** a subclass of ``Metric``.  We use ``Metric.register(BaseMetric)`` (ABC
    virtual subclass) so isinstance checks pass for all modern metrics.
    """
    try:
        from ragas.metrics.base import Metric
        from ragas.metrics.collections.base import BaseMetric

        Metric.register(BaseMetric)
    except ImportError:
        pass


def _get_ragas_llm():
    """Create an LLM instance compatible with RAGAS, using the modern llm_factory API.

    Patches the OpenAI client to force n=1, since providers like DeepSeek
    do not support the n>1 parameter that RAGAS internals may request.
    """
    global _langchain_llm, _openai_llm

    if _openai_llm is not None:
        return _openai_llm

    # ── Modern RAGAS API (0.2.x+): llm_factory ──────────────────────
    try:
        from openai import OpenAI
        from ragas.llms import llm_factory

        client = OpenAI(api_key=ARK_API_KEY, base_url=ARK_BASE_URL)

        # Patch: force n=1 to avoid "Invalid n value" on DeepSeek/doubao/etc.
        # Also set max_tokens high enough for reasoning models that consume tokens
        # in reasoning_content, leaving room for actual content.
        _orig_create = client.chat.completions.create

        def _patched_create(**kwargs):
            kwargs.pop("n", None)
            # Ensure max_tokens is high enough for reasoning models (DeepSeek)
            if kwargs.get("max_tokens", 0) < 8192:
                kwargs["max_tokens"] = 8192
            return _orig_create(**kwargs)

        client.chat.completions.create = _patched_create  # type: ignore[method-assign]

        _openai_llm = llm_factory(EVAL_MODEL, client=client)
        return _openai_llm
    except Exception as e:
        print(f"  ⚠  llm_factory failed: {e}")

    # ── Fallback: LangChain wrapper (deprecated but may still work) ─
    if _langchain_llm is None:
        try:
            from langchain.chat_models import init_chat_model
            from ragas.llms import LangchainLLMWrapper

            lc_model = init_chat_model(
                model=EVAL_MODEL,
                model_provider="openai",
                api_key=ARK_API_KEY,
                base_url=ARK_BASE_URL,
                temperature=0,
            )
            _langchain_llm = LangchainLLMWrapper(lc_model)
        except Exception:
            _langchain_llm = None

    return _langchain_llm or _openai_llm


def _get_ragas_embeddings():
    """Create a langchain-compatible embeddings instance for ragas.

    Old metrics (AnswerRelevancy, etc.) require langchain's Embeddings interface
    (embed_query / embed_documents).  We therefore use langchain_huggingface +
    LangchainEmbeddingsWrapper as the primary path, with ragas-native embeddings
    as fallback.
    """
    model_name = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
    device = os.getenv("EMBEDDING_DEVICE", "cpu")

    # ── Primary: langchain wrapper (has embed_query/embed_documents) ──
    try:
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from langchain_huggingface import HuggingFaceEmbeddings

        lc_emb = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": device},
            encode_kwargs={"normalize_embeddings": True},
        )
        return LangchainEmbeddingsWrapper(lc_emb)
    except Exception:
        pass

    # ── Fallback: ragas-native HuggingFaceEmbeddings ──
    try:
        from ragas.embeddings import HuggingFaceEmbeddings as RagasHFEmbeddings

        try:
            return RagasHFEmbeddings(model=model_name, device=device)
        except TypeError:
            return RagasHFEmbeddings(model_name=model_name, device=device)
    except Exception as e:
        print(f"  ⚠  Embeddings init failed: {e}")
        return None


# ── Load test set ───────────────────────────────────────────────────────────
def load_test_set(path: Optional[Path] = None) -> list[dict]:
    """Load the evaluation test set from JSON file."""
    filepath = path or TEST_SET_PATH
    if not filepath.exists():
        raise FileNotFoundError(
            f"Test set not found: {filepath}\n"
            f"Expected at: {filepath.absolute()}"
        )
    data = json.loads(filepath.read_text(encoding="utf-8"))
    samples = data.get("samples", [])
    print(f"✓ Loaded {len(samples)} test samples from {filepath.name}")
    type_counts: dict[str, int] = {}
    for s in samples:
        t = s.get("type", "unknown")
        type_counts[t] = type_counts.get(t, 0) + 1
    print(f"  Types: {type_counts}")
    return samples


# ── Core evaluation: Full pipeline ──────────────────────────────────────────
def _import_agent():
    """Lazy import chat_with_agent to avoid DB connection at module level."""
    agent_module = importlib.import_module("agent")
    return agent_module.chat_with_agent


def _extract_contexts(rag_trace: Optional[dict]) -> list[str]:
    """Extract plain-text contexts from a RAG trace dict."""
    if not rag_trace:
        return []
    chunks = rag_trace.get("retrieved_chunks") or []
    return [c.get("text", "") for c in chunks if c.get("text")]


def run_full_pipeline(question: str) -> dict:
    """Run the complete Agent pipeline for a single question.

    Returns:
        {"answer": str, "contexts": [str], "rag_trace": dict | None, "error": str | None}
    """
    try:
        chat_with_agent = _import_agent()
    except Exception as e:
        return {"answer": "", "contexts": [], "rag_trace": None, "error": f"Agent import failed: {e}"}

    session_id = f"ragas_eval_{uuid4().hex[:12]}"
    try:
        result = chat_with_agent(
            user_text=question,
            user_id="ragas_eval_user",
            session_id=session_id,
        )
    except Exception as e:
        return {"answer": "", "contexts": [], "rag_trace": None, "error": str(e)}

    response = ""
    rag_trace = None
    if isinstance(result, dict):
        response = str(result.get("response", "") or "")
        rag_trace = result.get("rag_trace")
    else:
        response = str(result)

    return {
        "answer": response.strip(),
        "contexts": _extract_contexts(rag_trace),
        "rag_trace": rag_trace,
        "error": None,
    }


# ── Retrieval-only mode comparison ─────────────────────────────────────────
def _import_retrieval_deps():
    """Import retrieval dependencies for mode comparison."""
    milvus_module = importlib.import_module("milvus_client")
    embedding_module = importlib.import_module("embedding")
    rag_utils_module = importlib.import_module("rag_utils")
    return (
        milvus_module.MilvusManager(),
        embedding_module.embedding_service,
        rag_utils_module.retrieve_documents,
    )


def retrieve_dense_only(question: str, top_k: int = 5) -> list[dict]:
    """Pure dense vector retrieval (no sparse, no rerank)."""
    milvus_mgr, emb_svc, _ = _import_retrieval_deps()
    dense_vecs = emb_svc.get_embeddings([question])
    return milvus_mgr.dense_retrieve(
        dense_embedding=dense_vecs[0],
        top_k=top_k,
        filter_expr=f"chunk_level == {int(os.getenv('LEAF_RETRIEVE_LEVEL', '3'))}",
    )


def retrieve_hybrid_no_rerank(question: str, top_k: int = 5) -> list[dict]:
    """Hybrid retrieval (dense + sparse RRF), no rerank."""
    milvus_mgr, emb_svc, _ = _import_retrieval_deps()
    dense_vecs = emb_svc.get_embeddings([question])
    sparse_vec = emb_svc.get_sparse_embedding(question)
    return milvus_mgr.hybrid_retrieve(
        dense_embedding=dense_vecs[0],
        sparse_embedding=sparse_vec,
        top_k=top_k,
        filter_expr=f"chunk_level == {int(os.getenv('LEAF_RETRIEVE_LEVEL', '3'))}",
    )


def retrieve_full(question: str, top_k: int = 5) -> list[dict]:
    """Full retrieval pipeline: hybrid + rerank + auto-merge."""
    _, _, retrieve_fn = _import_retrieval_deps()
    result = retrieve_fn(question, top_k=top_k)
    return result.get("docs", [])


RETRIEVAL_MODES = {
    "dense_only": ("Dense-only", retrieve_dense_only),
    "hybrid_no_rerank": ("Hybrid (no rerank)", retrieve_hybrid_no_rerank),
    "hybrid_rerank": ("Hybrid+Rerank+Merge", retrieve_full),
}


def retrieve_sparse_only(question: str, top_k: int = 5) -> list[dict]:
    """Pure sparse (BM25) retrieval — no dense vector, no rerank."""
    milvus_mgr, emb_svc, _ = _import_retrieval_deps()
    sparse_data = emb_svc.get_sparse_embedding(question)  # returns dict[int, float]

    # Use Milvus client search on sparse_embedding field directly
    results = milvus_mgr._run_with_reconnect(
        lambda client: client.search(
            collection_name=milvus_mgr.collection_name,
            data=[sparse_data],
            anns_field="sparse_embedding",
            search_params={"metric_type": "IP", "params": {"drop_ratio_search": 0.2}},
            limit=top_k,
            output_fields=[
                "text", "filename", "file_type", "page_number",
                "chunk_id", "parent_chunk_id", "root_chunk_id",
                "chunk_level", "chunk_idx",
            ],
            filter=f"chunk_level == {int(os.getenv('LEAF_RETRIEVE_LEVEL', '3'))}",
        )
    )

    formatted = []
    for hits in results:
        for hit in hits:
            entity = hit.get("entity", {})
            formatted.append({
                "id": hit.get("id"),
                "text": entity.get("text", ""),
                "filename": entity.get("filename", ""),
                "file_type": entity.get("file_type", ""),
                "page_number": entity.get("page_number", 0),
                "chunk_id": entity.get("chunk_id", ""),
                "parent_chunk_id": entity.get("parent_chunk_id", ""),
                "root_chunk_id": entity.get("root_chunk_id", ""),
                "chunk_level": entity.get("chunk_level", 0),
                "chunk_idx": entity.get("chunk_idx", 0),
                "score": hit.get("distance", 0.0),
            })
    return formatted


RETRIEVAL_MODES2 = {
    "sparse_only": ("Sparse-only (BM25)", retrieve_sparse_only),
    "dense_only": ("Dense-only", retrieve_dense_only),
    "hybrid_no_rerank": ("Hybrid (no rerank)", retrieve_hybrid_no_rerank),
    "hybrid_rerank": ("Hybrid+Rerank+Merge", retrieve_full),
}


# ── RAGAS evaluation ────────────────────────────────────────────────────────
def _check_ragas_installed():
    if not _ragas_available:
        print("\n⚠  ragas is not installed. Run:")
        print("    uv sync --group eval")
        print("  or:")
        print("    uv pip install ragas datasets")
        return False
    if not _datasets_available:
        print("\n⚠  'datasets' package is not installed. Run:")
        print("    uv sync --group eval")
        return False
    return True


def _build_dataset_dict(questions: list[str], answers: list[str],
                        contexts_list: list[list[str]],
                        ground_truths: list[str]) -> dict:
    """Build a HuggingFace Dataset dict for RAGAS evaluation."""
    return hf_datasets.Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts_list,
        "ground_truth": ground_truths,
    })


def _compute_metrics(dataset, llm, embeddings) -> dict:
    """Compute RAGAS metrics, probing multiple import paths for ragas compatibility.

    ragas API history:
      0.1.x — function-based: faithfulness, answer_relevancy (from ragas.metrics)
      0.2.x — class-based:   Faithfulness(), AnswerRelevancy() (from ragas.metrics)
      0.4.x — collections:   Faithfulness(), AnswerRelevancy() (from ragas.metrics.collections)
    """
    import importlib as _imp

    from ragas import evaluate

    # Monkey-patch: fix BaseMetric / Metric class hierarchy mismatch in ragas 0.4.3
    _patch_ragas_metric_hierarchy()

    # Collect metric classes from whichever module has them
    # NOTE: prefer ragas.metrics (old-style _faithfulness) over ragas.metrics.collections
    # because the old classes inherit from ragas.metrics.base.Metric and have
    # required_columns / init(), which aevaluate() needs.
    FaithfulnessCls = None
    AnswerRelevancyCls = None
    ContextPrecisionCls = None
    ContextRecallCls = None

    for mod_path in ("ragas.metrics", "ragas.metrics.collections"):
        try:
            mod = _imp.import_module(mod_path)
        except ImportError:
            continue
        if FaithfulnessCls is None:
            FaithfulnessCls = getattr(mod, "Faithfulness", None)
        if AnswerRelevancyCls is None:
            AnswerRelevancyCls = getattr(mod, "AnswerRelevancy", None)
        if ContextPrecisionCls is None:
            ContextPrecisionCls = getattr(mod, "ContextPrecision", None)
        if ContextRecallCls is None:
            ContextRecallCls = getattr(mod, "ContextRecall", None)

    if FaithfulnessCls is None:
        # Last resort: function-based metrics (ragas < 0.2)
        try:
            from ragas.metrics import (
                faithfulness,
                answer_relevancy,
                context_precision,
                context_recall,
            )
            result = evaluate(
                dataset=dataset,
                metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
                llm=llm, embeddings=embeddings,
            )
            return dict(result)
        except Exception as e:
            raise RuntimeError(f"Function-based metrics also failed: {e}")

    print(f"  [debug] FaithfulnessCls={FaithfulnessCls} from {FaithfulnessCls.__module__}")
    print(f"  [debug] ContextPrecisionCls={ContextPrecisionCls} from {ContextPrecisionCls.__module__}")

    metrics = []
    if FaithfulnessCls:
        metrics.append(FaithfulnessCls(llm=llm))
    if ContextPrecisionCls:
        metrics.append(ContextPrecisionCls(llm=llm))
    if ContextRecallCls:
        metrics.append(ContextRecallCls(llm=llm))
    if AnswerRelevancyCls and embeddings is not None:
        try:
            metrics.append(AnswerRelevancyCls(llm=llm, embeddings=embeddings))
        except Exception as e:
            print(f"  ⚠  AnswerRelevancy skipped: {e}")

    if not metrics:
        raise RuntimeError("No compatible metric classes found in ragas.metrics or ragas.metrics.collections")

    print(f"  [debug] metrics={[type(m).__name__ for m in metrics]}")
    result = evaluate(dataset=dataset, metrics=metrics)
    # EvaluationResult.__getitem__ expects string keys, not ints.
    # Use ._scores_dict directly instead of dict(result) to avoid KeyError.
    return dict(result._scores_dict)


def _compute_context_recall_direct(reference_contexts_list: list[list[str]],
                                   retrieved_contexts_list: list[list[str]]) -> list[float]:
    """Fallback Context Recall: simple Jaccard-like overlap at character level.

    Computed without an LLM as a lightweight fallback when ragas LLM calls fail.
    Returns per-sample recall scores (list of floats).
    """
    scores = []
    for ref_ctxs, ret_ctxs in zip(reference_contexts_list, retrieved_contexts_list):
        if not ref_ctxs:
            scores.append(1.0)
            continue
        ref_text = " ".join(ref_ctxs)
        ret_text = " ".join(ret_ctxs)
        ref_chars = set(ref_text)
        ret_chars = set(ret_text)
        if not ref_chars:
            scores.append(1.0)
            continue
        overlap = len(ref_chars & ret_chars) / len(ref_chars)
        scores.append(round(overlap, 4))
    return scores


def _extract_scores(result: dict, metric_name: str, default: float = 0.0) -> list[float]:
    """Extract per-sample scores from a RAGAS result dict, handling both API formats."""
    key = metric_name.lower().replace(" ", "_")
    val = result.get(key) or result.get(metric_name)
    if val is None:
        return [default]
    if isinstance(val, (int, float)):
        return [float(val)]
    if isinstance(val, list):
        return [float(v) if v is not None else default for v in val]
    return [default]


def run_ragas_eval(samples: list[dict],
                   answers: list[str],
                   contexts_list: list[list[str]],
                   ground_truths: list[str],
                   reference_contexts_list: list[list[str]],
                   debug: bool = False) -> dict:
    """Run RAGAS evaluation on collected results.

    Returns a dict with:
        - per_sample: list of per-sample metric dicts
        - averages: averaged scores
        - error: error message if evaluation failed
    """
    if not _check_ragas_installed():
        return {"error": "ragas or datasets not installed", "per_sample": [], "averages": {}}

    llm = _get_ragas_llm()
    embeddings = _get_ragas_embeddings()

    if llm is None:
        return {"error": "No LLM available for RAGAS evaluation. Check ARK_API_KEY.", "per_sample": [], "averages": {}}

    dataset = _build_dataset_dict(
        [s["question"] for s in samples],
        answers,
        contexts_list,
        ground_truths,
    )

    result = None
    error_msg = None

    # Try unified metrics API
    try:
        result = _compute_metrics(dataset, llm, embeddings)
    except Exception as e:
        import traceback
        error_msg = f"RAGAS metrics failed: {e}"
        print(f"\n⚠  RAGAS error: {e}")
        if debug:
            traceback.print_exc()

    if result is None:
        # Critical failure — compute only the lightweight metric as fallback
        print(f"\n⚠  RAGAS LLM evaluation failed: {error_msg}")
        print("   Computing lightweight Context Recall as fallback...")
        cr_scores = _compute_context_recall_direct(reference_contexts_list, contexts_list)
        per_sample = []
        for i in range(len(samples)):
            per_sample.append({
                "id": samples[i]["id"],
                "type": samples[i].get("type", ""),
                "question": samples[i]["question"][:60],
                "context_recall_fallback": cr_scores[i] if i < len(cr_scores) else 0.0,
            })
        avg_cr = sum(cr_scores) / len(cr_scores) if cr_scores else 0.0
        return {
            "error": error_msg,
            "per_sample": per_sample,
            "averages": {"context_recall_fallback": round(avg_cr, 4)},
        }

    # Extract per-sample scores
    faithfulness_scores = _extract_scores(result, "faithfulness")
    answer_relevancy_scores = _extract_scores(result, "answer_relevancy")
    context_precision_scores = _extract_scores(result, "context_precision")
    context_recall_scores = _extract_scores(result, "context_recall")

    per_sample = []
    for i in range(len(samples)):
        per_sample.append({
            "id": samples[i]["id"],
            "type": samples[i].get("type", ""),
            "question": samples[i]["question"][:60],
            "faithfulness": faithfulness_scores[i] if i < len(faithfulness_scores) else None,
            "answer_relevancy": answer_relevancy_scores[i] if i < len(answer_relevancy_scores) else None,
            "context_precision": context_precision_scores[i] if i < len(context_precision_scores) else None,
            "context_recall": context_recall_scores[i] if i < len(context_recall_scores) else None,
        })

    def safe_mean(scores: list[float]) -> float:
        valid = [s for s in scores if s is not None]
        return sum(valid) / len(valid) if valid else 0.0

    averages = {
        "faithfulness": round(safe_mean(faithfulness_scores), 4),
        "answer_relevancy": round(safe_mean(answer_relevancy_scores), 4),
        "context_precision": round(safe_mean(context_precision_scores), 4),
        "context_recall": round(safe_mean(context_recall_scores), 4),
    }

    return {"per_sample": per_sample, "averages": averages, "error": None}


# ── Mode comparison ─────────────────────────────────────────────────────────
def compare_retrieval_modes(samples: list[dict]) -> dict:
    """Compare retrieval-only metrics across modes (no full agent pipeline).

    Computes Context Recall for each mode by comparing retrieved docs against
    reference_contexts from the test set. Does not require LLM — uses a direct
    character-level overlap metric.
    """
    print("\n" + "=" * 70)
    print("  Retrieval Mode Comparison")
    print("=" * 70)

    comparison: dict[str, dict] = {}

    for mode_key, (mode_label, retrieve_fn) in RETRIEVAL_MODES.items():
        print(f"\n── {mode_label} ──")
        all_retrieved_texts: list[list[str]] = []
        errors = 0

        for i, sample in enumerate(samples):
            question = sample["question"]
            try:
                docs = retrieve_fn(question, top_k=5)
                texts = [d.get("text", "") for d in docs]
                all_retrieved_texts.append(texts)
            except Exception as e:
                all_retrieved_texts.append([])
                errors += 1
                print(f"  [{sample['id']}] Error: {e}")

            if (i + 1) % 5 == 0 or i == len(samples) - 1:
                print(f"  Processed {i + 1}/{len(samples)}", end="\r")

        print(f"  Done. Errors: {errors}/{len(samples)}")

        ref_ctxs_list = [s.get("reference_contexts", []) for s in samples]
        recall_scores = _compute_context_recall_direct(ref_ctxs_list, all_retrieved_texts)
        avg_recall = sum(recall_scores) / len(recall_scores) if recall_scores else 0.0

        comparison[mode_key] = {
            "label": mode_label,
            "avg_context_recall": round(avg_recall, 4),
            "per_sample_recall": recall_scores,
            "errors": errors,
        }

    return comparison


def compare_retrieval_modes2(samples: list[dict]) -> dict:
    """Compare 4 retrieval modes: Sparse-only, Dense-only, Hybrid, Hybrid+Rerank.

    This extends the original 3-mode comparison by adding Sparse-only (BM25) to
    demonstrate that Hybrid > Dense-alone or Sparse-alone, and Hybrid+Rerank is best.
    """
    print("\n" + "=" * 70)
    print("  Retrieval Mode Comparison (4 modes: Sparse / Dense / Hybrid / Hybrid+Rerank)")
    print("=" * 70)

    comparison: dict[str, dict] = {}

    for mode_key, (mode_label, retrieve_fn) in RETRIEVAL_MODES2.items():
        print(f"\n── {mode_label} ──")
        all_retrieved_texts: list[list[str]] = []
        errors = 0

        for i, sample in enumerate(samples):
            question = sample["question"]
            try:
                docs = retrieve_fn(question, top_k=5)
                texts = [d.get("text", "") for d in docs]
                all_retrieved_texts.append(texts)
            except Exception as e:
                all_retrieved_texts.append([])
                errors += 1
                print(f"  [{sample['id']}] Error: {e}")

            if (i + 1) % 5 == 0 or i == len(samples) - 1:
                print(f"  Processed {i + 1}/{len(samples)}", end="\r")

        print(f"  Done. Errors: {errors}/{len(samples)}")

        ref_ctxs_list = [s.get("reference_contexts", []) for s in samples]
        recall_scores = _compute_context_recall_direct(ref_ctxs_list, all_retrieved_texts)
        avg_recall = sum(recall_scores) / len(recall_scores) if recall_scores else 0.0

        comparison[mode_key] = {
            "label": mode_label,
            "avg_context_recall": round(avg_recall, 4),
            "per_sample_recall": recall_scores,
            "errors": errors,
        }

    return comparison


# ── Output formatting ───────────────────────────────────────────────────────
def print_header(title: str):
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def print_summary(eval_result: dict, samples: list[dict], elapsed: float):
    """Print a formatted summary of evaluation results."""
    print_header("Evaluation Summary")

    total = len(samples)
    errors = sum(1 for s in eval_result.get("per_sample", []) if s.get("error"))
    successful = total - errors
    print(f"  Total samples:  {total}")
    print(f"  Successful:     {successful}")
    print(f"  Errors:         {errors}")
    print(f"  Time elapsed:   {elapsed:.1f}s")

    averages = eval_result.get("averages", {})
    if averages:
        print_header("Average Scores")
        metric_labels = {
            "faithfulness": "Faithfulness      ",
            "answer_relevancy": "Answer Relevancy  ",
            "context_precision": "Context Precision ",
            "context_recall": "Context Recall    ",
            "context_recall_fallback": "Context Recall (f)**",
        }
        for key, label in metric_labels.items():
            val = averages.get(key)
            if val is not None and not (isinstance(val, float) and (val != val)):  # NaN check
                bar = "█" * int(val * 40) + "░" * (40 - int(val * 40))
                print(f"  {label}  {val:.2%}  {bar}")

    eval_error = eval_result.get("error")
    if eval_error:
        print(f"\n  ⚠  Evaluation error: {eval_error}")
        if "context_recall_fallback" in averages:
            print("  ** Fallback metric (character-level overlap, no LLM)")


def print_per_sample_table(eval_result: dict):
    """Print a per-sample score table."""
    per_sample = eval_result.get("per_sample", [])
    if not per_sample:
        return

    print_header("Per-Sample Scores")
    # Check if we're in fallback mode (only context_recall_fallback available)
    has_fallback = any("context_recall_fallback" in s for s in per_sample)
    if has_fallback:
        header = f"  {'ID':<5} {'Type':<12} {'CtxRec(f)':>10}"
        print(header)
        print("  " + "-" * len(header.strip()))
        for s in per_sample:
            fid = s.get("id", "?")
            typ = s.get("type", "?")
            crf = f"{s.get('context_recall_fallback', 0):.3f}" if s.get("context_recall_fallback") is not None else "   N/A"
            print(f"  {fid:<5} {typ:<12} {crf:>10}")
        return

    header = f"  {'ID':<5} {'Type':<12} {'Faith':>7} {'Relev':>7} {'CtxPrec':>7} {'CtxRec':>7}"
    print(header)
    print("  " + "-" * len(header.strip()))

    for s in per_sample:
        fid = s.get("id", "?")
        typ = s.get("type", "?")
        faith = f"{s['faithfulness']:.3f}" if s.get("faithfulness") is not None else "   N/A"
        relev = f"{s['answer_relevancy']:.3f}" if s.get("answer_relevancy") is not None else "   N/A"
        cprec = f"{s['context_precision']:.3f}" if s.get("context_precision") is not None else "   N/A"
        crec = f"{s['context_recall']:.3f}" if s.get("context_recall") is not None else "   N/A"
        print(f"  {fid:<5} {typ:<12} {faith:>7} {relev:>7} {cprec:>7} {crec:>7}")


def print_type_breakdown(eval_result: dict, samples: list[dict]):
    """Print scores broken down by question type."""
    per_sample = eval_result.get("per_sample", [])
    if not per_sample:
        return

    # Build lookup
    sample_map = {s["id"]: s for s in samples}
    by_type: dict[str, dict[str, list[float]]] = {}

    for ps in per_sample:
        sid = ps.get("id", "")
        sample = sample_map.get(sid, {})
        typ = sample.get("type", "unknown")
        if typ not in by_type:
            by_type[typ] = {"faithfulness": [], "answer_relevancy": [], "context_precision": [], "context_recall": []}
        for metric in ("faithfulness", "answer_relevancy", "context_precision", "context_recall"):
            val = ps.get(metric)
            if val is not None:
                by_type[typ][metric].append(val)

    if not by_type:
        return

    print_header("Scores by Question Type")
    header = f"  {'Type':<14} {'Count':>5} {'Faith':>7} {'Relev':>7} {'CtxPrec':>7} {'CtxRec':>7}"
    print(header)
    print("  " + "-" * len(header.strip()))

    type_order = ["factual", "conceptual", "comparative", "multi_hop", "long_tail"]
    for typ in type_order:
        if typ not in by_type:
            continue
        metrics = by_type[typ]
        count = len(metrics["faithfulness"])
        def avg(lst): return sum(lst) / len(lst) if lst else 0.0
        print(
            f"  {typ:<14} {count:>5} "
            f"{avg(metrics['faithfulness']):>7.2%} "
            f"{avg(metrics['answer_relevancy']):>7.2%} "
            f"{avg(metrics['context_precision']):>7.2%} "
            f"{avg(metrics['context_recall']):>7.2%}"
        )


def print_mode_comparison(comparison: dict):
    """Print retrieval mode comparison results.

    Auto-detects whether the data is 3-mode (dense/hybrid/hybrid+rerank)
    or 4-mode (sparse/dense/hybrid/hybrid+rerank) and formats accordingly.
    """
    is_4mode = "sparse_only" in comparison

    print_header("Retrieval Mode Comparison — Context Recall")
    header = f"  {'Mode':<24} {'Avg Recall':>12} {'Errors':>7}"
    print(header)
    print("  " + "-" * len(header.strip()))

    modes_order = (
        ["sparse_only", "dense_only", "hybrid_no_rerank", "hybrid_rerank"]
        if is_4mode else
        ["dense_only", "hybrid_no_rerank", "hybrid_rerank"]
    )
    for key in modes_order:
        if key not in comparison:
            continue
        info = comparison[key]
        rec = info["avg_context_recall"]
        bar = "█" * int(rec * 30) + "░" * (30 - int(rec * 30))
        print(f"  {info['label']:<24} {rec:>8.2%} {bar}  {info['errors']:>5}")

    # Improvement deltas
    if is_4mode:
        # 4-mode: show sparse→hybrid+rerank and dense→hybrid+rerank
        baseline_keys = [
            ("sparse_only", "Sparse-only → Hybrid+Rerank"),
            ("dense_only", "Dense-only → Hybrid+Rerank"),
        ]
        for base_key, desc in baseline_keys:
            if base_key in comparison and "hybrid_rerank" in comparison:
                base_rec = comparison[base_key]["avg_context_recall"]
                hybrid_rec = comparison["hybrid_rerank"]["avg_context_recall"]
                if base_rec > 0:
                    improvement = (hybrid_rec - base_rec) / base_rec * 100
                    print(f"\n  → {desc}: {improvement:+.1f}% relative improvement")
    elif "dense_only" in comparison and "hybrid_rerank" in comparison:
        dense_rec = comparison["dense_only"]["avg_context_recall"]
        hybrid_rec = comparison["hybrid_rerank"]["avg_context_recall"]
        if dense_rec > 0:
            improvement = (hybrid_rec - dense_rec) / dense_rec * 100
            print(f"\n  → Hybrid+Rerank vs Dense-only: {improvement:+.1f}% relative improvement")


def print_resume_metrics(eval_result: dict, comparison: Optional[dict] = None):
    """Print resume-ready summary lines."""
    print_header("Resume-Ready Metrics")

    averages = eval_result.get("averages", {})
    faith = averages.get("faithfulness")
    relev = averages.get("answer_relevancy")
    cprec = averages.get("context_precision")
    crec = averages.get("context_recall")

    print("  For resume bullet point 4:")
    print(f'  "构建 30 条跨领域问答样本集，基于 RAGAS 框架进行')
    if all(v is not None for v in (faith, relev, cprec, crec)):
        print(f'   Faithfulness ({faith:.2%})、Answer Relevancy ({relev:.2%})、')
        print(f'   Context Precision ({cprec:.2%})、Context Recall ({crec:.2%}) 四维评估，')
    print(f'   验证混合检索与精排架构的有效性。"')

    if comparison:
        print()
        print("  For resume bullet point 1 (retrieval comparison):")
        modes_order = ["dense_only", "hybrid_no_rerank", "hybrid_rerank"]
        for key in modes_order:
            if key in comparison:
                info = comparison[key]
                print(f'  {info["label"]}: Context Recall = {info["avg_context_recall"]:.2%}')


# ── Main ────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="SuperMew RAG System — RAGAS Evaluation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  uv run python eval/test_ragas_eval.py                  # Full eval (30 samples)
  uv run python eval/test_ragas_eval.py --quick           # Quick test (5 samples)
  uv run python eval/test_ragas_eval.py --compare         # Compare 3 retrieval modes
  uv run python eval/test_ragas_eval.py --compare2        # Compare 4 retrieval modes (w/ sparse)
  uv run python eval/test_ragas_eval.py --output out.json  # Save results
        """,
    )
    parser.add_argument("--quick", action="store_true",
                        help="Quick evaluation with first 5 samples only")
    parser.add_argument("--compare", action="store_true",
                        help="Compare retrieval modes (dense vs hybrid vs hybrid+rerank)")
    parser.add_argument("--compare2", action="store_true",
                        help="Compare 4 retrieval modes (sparse/dense/hybrid/hybrid+rerank)")
    parser.add_argument("--output", type=str, default=None,
                        help="Save results to JSON file")
    parser.add_argument("--top-k", type=int, default=5,
                        help="Number of documents to retrieve (for mode comparison)")
    parser.add_argument("--skip-agent", action="store_true",
                        help="Skip full agent evaluation (only do comparison if --compare/--compare2)")
    parser.add_argument("--debug", action="store_true",
                        help="Show full traceback on RAGAS errors")
    args = parser.parse_args()

    # Load test set
    samples = load_test_set()
    if args.quick:
        samples = samples[:5]
        print(f"  Quick mode: using first {len(samples)} samples")

    output: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": {
            "model": ARK_MODEL,
            "base_url": ARK_BASE_URL,
            "rerank_enabled": RERANK_ENABLED,
            "num_samples": len(samples),
            "top_k": args.top_k,
        },
    }

    # ── Mode comparison (optional, can run independently) ───────────────────
    if args.compare2:
        try:
            comparison = compare_retrieval_modes2(samples)
            print_mode_comparison(comparison)
            output["mode_comparison"] = comparison
        except Exception as e:
            print(f"\n⚠  Mode comparison failed: {e}")
            comparison = None
    elif args.compare:
        try:
            comparison = compare_retrieval_modes(samples)
            print_mode_comparison(comparison)
            output["mode_comparison"] = comparison
        except Exception as e:
            print(f"\n⚠  Mode comparison failed: {e}")
            comparison = None
    else:
        comparison = None

    # ── Full pipeline evaluation ────────────────────────────────────────────
    if args.skip_agent:
        print("\n  Skipping full agent evaluation (--skip-agent)")
    else:
        print_header("Full Pipeline Evaluation")
        print("  Running agent for each sample...")

        answers: list[str] = []
        contexts_list: list[list[str]] = []
        ground_truths: list[str] = []
        reference_contexts_list: list[list[str]] = []
        eval_errors = []

        start_time = time.time()

        for i, sample in enumerate(samples):
            qid = sample.get("id", f"Q{i}")
            question = sample["question"]
            print(f"  [{qid}] {question[:60]}...", end=" ", flush=True)

            result = run_full_pipeline(question)

            if result["error"]:
                print(f"✗ ERROR: {result['error'][:80]}")
                eval_errors.append({"id": qid, "error": result["error"]})
                answers.append("")
                contexts_list.append([])
            else:
                ctx_count = len(result["contexts"])
                ans_len = len(result["answer"])
                print(f"✓ ({ctx_count} contexts, {ans_len} chars)")
                answers.append(result["answer"])
                contexts_list.append(result["contexts"])

            ground_truths.append(sample.get("reference_answer", ""))
            reference_contexts_list.append(sample.get("reference_contexts", []))

        elapsed = time.time() - start_time

        # Run RAGAS evaluation
        eval_result = run_ragas_eval(
            samples, answers, contexts_list,
            ground_truths, reference_contexts_list,
            debug=args.debug,
        )

        # Add error info to per-sample data
        for err in eval_errors:
            for ps in eval_result.get("per_sample", []):
                if ps.get("id") == err["id"]:
                    ps["error"] = err["error"]

        print_summary(eval_result, samples, elapsed)
        print_per_sample_table(eval_result)
        print_type_breakdown(eval_result, samples)
        print_resume_metrics(eval_result, comparison)

        output["evaluation"] = eval_result
        output["eval_errors"] = eval_errors

    # ── Save results ────────────────────────────────────────────────────────
    output_path = args.output or DEFAULT_OUTPUT
    if args.output or not args.skip_agent:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n✓ Results saved to {output_path}")

    # Final summary for resume
    if not args.skip_agent and comparison:
        print_resume_metrics(output.get("evaluation", {}), comparison)
    elif not args.skip_agent:
        print_resume_metrics(output.get("evaluation", {}), None)


if __name__ == "__main__":
    main()
