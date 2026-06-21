import pandas as pd
import json
from src.data_loader import load_candidates
from src.candidate_builder import build_candidate_text
from src.hybrid_retriever import retrieve_candidates
from src.ranker import compute_raw_features, rank_candidates_pool
from src.jd_query import JD_QUERY

def main():
    # Load candidates
    print("Loading candidate database from data/candidates.jsonl...")
    candidates = load_candidates("data/candidates.jsonl")

    # Run retrieval
    print("Retrieving candidates using JD_QUERY...")
    pool, pool_scores = retrieve_candidates(JD_QUERY)
    print(f"Retrieved candidate pool size: {len(pool)}")
    
    # Compute raw features
    print("Computing features...")
    pool_features = []
    for idx in pool:
        candidate = candidates[idx]
        text = build_candidate_text(candidate)
        bm25_score = pool_scores[idx]["bm25"]
        faiss_score = pool_scores[idx]["faiss"]
        raw_feats = compute_raw_features(candidate, text, bm25_score, faiss_score)
        raw_feats["candidate"] = candidate
        raw_feats["candidate_id"] = candidate["candidate_id"]
        pool_features.append(raw_feats)
        
    # Rank pool
    print("Ranking pool...")
    ranked_pool = rank_candidates_pool(pool_features)
    
    # Take top 50
    top_50 = ranked_pool[:50]
    
    # Format and print
    print("\n" + "=" * 128)
    print(f"{'Rank':<4} | {'Candidate ID':<12} | {'Current Title':<35} | {'Sem':<5} | {'Ret':<5} | {'Prod':<5} | {'Beh':<5} | {'Rec':<5} | {'Cons':<5} | {'Final':<6}")
    print("=" * 128)
    
    for rank, item in enumerate(top_50, start=1):
        cid = item["candidate_id"]
        title = item["candidate"]["profile"].get("current_title", "N/A")
        # shorten title if too long
        if len(title) > 35:
            title = title[:32] + "..."
            
        nf = item["normalized_features"]
        sem = nf["semantic"]
        ret = nf["retrieval"]
        prod = nf["production"]
        beh = nf["behavior"]
        rec = nf["recruitability"]
        cons = nf["consistency"]
        final = item["final_score"]
        
        print(f"{rank:<4} | {cid:<12} | {title:<35} | {sem:.3f} | {ret:.3f} | {prod:.3f} | {beh:.3f} | {rec:.3f} | {cons:.3f} | {final:.4f}")
        
if __name__ == "__main__":
    main()
