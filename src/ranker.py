from src.feature_engineering import *
from src.behavioral_score import *
from src.honeypot_detector import *


def compute_raw_features(candidate, text, bm25_score, faiss_score):
    # 1. Semantic keyword score
    sem = semantic_score(text, candidate)

    # 2. Production keyword score
    prod = production_score(text)

    # 3. Behavioral score
    beh = behavioral_score(candidate.get("redrob_signals", {}))

    # 4. Recruitability score
    rec = recruitability_score(candidate)

    # 5. Career consistency score (incorporating experience fit)
    exp_fit = experience_score(candidate)
    title_cons = title_consistency_score(candidate)
    cons = 0.4 * exp_fit + 0.6 * title_cons

    # 6. Honeypot penalty
    penalty = total_honeypot_penalty(candidate, text)

    return {
        "raw_semantic": sem,
        "raw_bm25": bm25_score,
        "raw_faiss": faiss_score,
        "raw_production": prod,
        "raw_behavior": beh,
        "raw_recruitability": rec,
        "raw_consistency": cons,
        "penalty": penalty
    }


def rank_candidates_pool(pool_features):
    """
    Normalizes candidate scores across the retrieved pool using Min-Max scaling,
    applies weights, and ranks the candidates.
    """
    if not pool_features:
        return []

    keys = [
        "raw_semantic", "raw_production", "raw_behavior",
        "raw_recruitability", "raw_consistency", "raw_bm25", "raw_faiss"
    ]

    # Normalize each raw metric to [0, 1] across the retrieved pool
    normalized = {}
    for key in keys:
        vals = [f[key] for f in pool_features]
        min_val = min(vals)
        max_val = max(vals)
        diff = max_val - min_val
        if diff < 1e-9:
            normalized[key] = [0.0] * len(vals)
        else:
            normalized[key] = [(v - min_val) / diff for v in vals]

    # Combine normalized BM25 and FAISS scores into retrieval_score
    ret_normalized = []
    for i in range(len(pool_features)):
        bm25_norm = normalized["raw_bm25"][i]
        faiss_norm = normalized["raw_faiss"][i]
        ret_normalized.append(0.5 * bm25_norm + 0.5 * faiss_norm)

    results = []
    for i, f in enumerate(pool_features):
        semantic_score_val = normalized["raw_semantic"][i]
        retrieval_score_val = ret_normalized[i]
        production_score_val = normalized["raw_production"][i]
        behavioral_score_val = normalized["raw_behavior"][i]
        recruitability_score_val = normalized["raw_recruitability"][i]
        career_consistency_score_val = normalized["raw_consistency"][i]
        penalty = f["penalty"]

        final_score = (
            0.42 * semantic_score_val +
            0.25 * retrieval_score_val +
            0.15 * production_score_val +
            0.10 * behavioral_score_val +
            0.03 * recruitability_score_val +
            0.05 * career_consistency_score_val
        )

        final_score -= penalty

        results.append({
            "candidate": f["candidate"],
            "candidate_id": f["candidate_id"],
            "final_score": final_score,
            "raw_features": f,
            "normalized_features": {
                "semantic": semantic_score_val,
                "retrieval": retrieval_score_val,
                "production": production_score_val,
                "behavior": behavioral_score_val,
                "recruitability": recruitability_score_val,
                "consistency": career_consistency_score_val
            }
        })

    # Sort candidates in descending order of final_score
    return sorted(results, key=lambda x: x["final_score"], reverse=True)
