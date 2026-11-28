"""
backend/evaluate.py
Evaluation utilities: Recall@K, MRR, and a sample dataset runner.

Run standalone:
    python -m backend.evaluate
"""

import logging
from backend.pipeline import QAPipeline

logger = logging.getLogger(__name__)


# ─── Sample Evaluation Dataset ────────────────────────────────────────────────
# Format: list of dicts with:
#   url           – YouTube video URL
#   questions     – list of queries
#   ground_truth  – list of dicts: {'query': str, 'relevant_chunks': list[int]}
#                   (chunk_id values that are considered relevant)
#
# Replace with your own dataset or use YouTube videos with known content.

SAMPLE_DATASET = [
    {
        "url": "https://www.youtube.com/watch?v=aircAruvnKk",
        "qa_pairs": [
            {
                "query": "What is a neural network?",
                "keywords": ["neural", "network", "neuron", "layers"],
            },
            {
                "query": "How does backpropagation work?",
                "keywords": ["backpropagation", "gradient", "loss"],
            },
            {
                "query": "What is gradient descent?",
                "keywords": ["gradient", "descent", "minimize", "loss"],
            },
        ],
    }
]


# ─── Metrics ──────────────────────────────────────────────────────────────────

def recall_at_k(retrieved_ids: list[int], relevant_ids: set[int], k: int) -> float:
    """
    Recall@K = |{retrieved[:k]} ∩ relevant| / |relevant|
    """
    if not relevant_ids:
        return 0.0
    top_k = set(retrieved_ids[:k])
    return len(top_k & relevant_ids) / len(relevant_ids)


def mean_reciprocal_rank(retrieved_ids: list[int], relevant_ids: set[int]) -> float:
    """
    MRR = 1 / rank_of_first_relevant_result (0 if none found)
    """
    for rank, rid in enumerate(retrieved_ids, start=1):
        if rid in relevant_ids:
            return 1.0 / rank
    return 0.0


def precision_at_k(retrieved_ids: list[int], relevant_ids: set[int], k: int) -> float:
    """
    Precision@K = |{retrieved[:k]} ∩ relevant| / k
    """
    if k == 0:
        return 0.0
    top_k = retrieved_ids[:k]
    return sum(1 for r in top_k if r in relevant_ids) / k


# ─── Keyword-based Relevance Judge ───────────────────────────────────────────

def is_relevant_by_keywords(text: str, keywords: list[str]) -> bool:
    """
    Proxy relevance: chunk is 'relevant' if it contains at least one keyword.
    Replace with ground-truth labels for production evaluation.
    """
    text_lower = text.lower()
    return any(kw.lower() in text_lower for kw in keywords)


# ─── Evaluation Runner ────────────────────────────────────────────────────────

def evaluate_pipeline(
    dataset: list[dict] = SAMPLE_DATASET,
    top_k: int = 3,
    alpha: float = 0.5,
    verbose: bool = True,
) -> dict:
    """
    Run evaluation on all QA pairs in the dataset.

    Returns a summary dict with mean Recall@K and MRR.
    """
    all_recall = []
    all_mrr    = []
    all_p_at_k = []

    for entry in dataset:
        url  = entry["url"]
        print(f"\n{'='*60}")
        print(f"Video: {url}")
        print(f"{'='*60}")

        pipe = QAPipeline()
        try:
            info = pipe.load_video(url)
            print(f"Loaded: {info}")
        except Exception as e:
            print(f"  SKIP — Failed to load: {e}")
            continue

        for qa in entry["qa_pairs"]:
            query    = qa["query"]
            keywords = qa["keywords"]

            # Retrieve chunks
            chunks = pipe.retriever.retrieve(query, top_k=top_k, alpha=alpha)
            retrieved_ids = [c["chunk_id"] for c in chunks]

            # Build relevant set (keyword proxy)
            relevant_ids = {
                c["chunk_id"]
                for c in pipe.chunks
                if is_relevant_by_keywords(c["text"], keywords)
            }

            r_at_k = recall_at_k(retrieved_ids, relevant_ids, top_k)
            mrr    = mean_reciprocal_rank(retrieved_ids, relevant_ids)
            p_at_k = precision_at_k(retrieved_ids, relevant_ids, top_k)

            all_recall.append(r_at_k)
            all_mrr.append(mrr)
            all_p_at_k.append(p_at_k)

            if verbose:
                print(f"\n  Query      : {query}")
                print(f"  Keywords   : {keywords}")
                print(f"  Relevant   : {len(relevant_ids)} chunks")
                print(f"  Retrieved  : {retrieved_ids}")
                print(f"  Recall@{top_k}  : {r_at_k:.3f}")
                print(f"  P@{top_k}      : {p_at_k:.3f}")
                print(f"  MRR        : {mrr:.3f}")

    n = len(all_recall)
    summary = {
        "n_queries":     n,
        "mean_recall_k": round(sum(all_recall) / n, 4) if n else 0,
        "mean_mrr":      round(sum(all_mrr) / n, 4)    if n else 0,
        "mean_p_at_k":   round(sum(all_p_at_k) / n, 4) if n else 0,
        "top_k":         top_k,
        "alpha":         alpha,
    }

    print(f"\n{'='*60}")
    print("EVALUATION SUMMARY")
    print(f"{'='*60}")
    for k, v in summary.items():
        print(f"  {k:<18}: {v}")
    return summary


# ─── CLI Entry-point ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate the YouTube Q&A pipeline.")
    parser.add_argument("--top_k",  type=int,   default=3,   help="Top-K to retrieve")
    parser.add_argument("--alpha",  type=float, default=0.5, help="Hybrid weight alpha")
    parser.add_argument("--quiet",  action="store_true",     help="Suppress per-query output")
    args = parser.parse_args()

    evaluate_pipeline(
        top_k=args.top_k,
        alpha=args.alpha,
        verbose=not args.quiet,
    )