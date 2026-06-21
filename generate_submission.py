import pandas as pd
import pickle

from src.data_loader import *
from src.candidate_builder import *
from src.hybrid_retriever import *
from src.ranker import *
from src.explainability import *

from src.jd_query import JD_QUERY


def main():
    print("Loading candidate database from data/candidates.jsonl...")
    candidates = load_candidates("data/candidates.jsonl")

    print(f"Retrieving candidate pool using JD_QUERY...")
    pool, pool_scores = retrieve_candidates(JD_QUERY)
    print(f"Retrieved candidate pool size: {len(pool)}")

    print("Computing raw features for candidates in the retrieved pool...")
    pool_features = []
    for idx in pool:
        candidate = candidates[idx]
        text = build_candidate_text(candidate)
        
        bm25_score = pool_scores[idx]["bm25"]
        faiss_score = pool_scores[idx]["faiss"]

        raw_feats = compute_raw_features(
            candidate,
            text,
            bm25_score,
            faiss_score
        )
        # Store context
        raw_feats["candidate"] = candidate
        raw_feats["candidate_id"] = candidate["candidate_id"]
        pool_features.append(raw_feats)

    print("Running pool-wide normalization and scoring...")
    ranked_pool = rank_candidates_pool(pool_features)

    # Pick top 100
    top_100 = ranked_pool[:100]
    print(f"Selected Top {len(top_100)} candidates.")

    # Format output with rank and reasoning
    results = []
    for rank, item in enumerate(top_100, start=1):
        candidate = item["candidate"]
        score = item["final_score"]
        reason = generate_reason(candidate, score)

        results.append({
            "candidate_id": item["candidate_id"],
            "rank": rank,
            "score": score,
            "reasoning": reason
        })

    # Save to CSV
    submission = pd.DataFrame(results)
    submission = submission[["candidate_id", "rank", "score", "reasoning"]]
    submission.to_csv("submission.csv", index=False)
    print("Submission generated successfully: submission.csv")


if __name__ == "__main__":
    main()
