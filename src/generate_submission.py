import os
import pandas as pd
import torch
from src.config import (
    CANDIDATES_PATH,
    JOB_DESCRIPTION_PATH,
    SUBMISSION_PATH
)
from src.data_loader import load_candidates, load_job_description
from src.hybrid_retriever import HybridRetriever
from src.ranker import rank_candidates
from src.explainability import generate_reasoning

def run_submission_pipeline():
    print("Starting candidate selection pipeline...")
    
    # 1. Load data
    print("Loading candidate records...")
    candidates = load_candidates(CANDIDATES_PATH)
    candidates_dict = {i: c for i, c in enumerate(candidates)}
    
    print("Loading job description...")
    job_desc = load_job_description(JOB_DESCRIPTION_PATH)
    
    # 2. Retrieve
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device for hybrid retriever: {device}")
    
    retriever = HybridRetriever(model_device=device)
    print("Running hybrid retrieval...")
    retrieved_results = retriever.retrieve(job_desc)
    print(f"Retrieved {len(retrieved_results)} candidates in union.")
    
    # 3. Rank
    print("Re-ranking candidates and detecting honeypots...")
    ranked_results = rank_candidates(candidates_dict, retrieved_results)
    
    # 4. Pick top 100
    top_100 = ranked_results[:100]
    print(f"Selected Top {len(top_100)} candidates.")
    
    # 5. Format output
    submission_data = []
    for rank, item in enumerate(top_100, 1):
        candidate = item["candidate"]
        reasoning = generate_reasoning(candidate)
        submission_data.append({
            "candidate_id": item["candidate_id"],
            "rank": rank,
            "score": round(item["final_score"], 4),
            "reasoning": reasoning
        })
        
    df = pd.DataFrame(submission_data)
    df.to_csv(SUBMISSION_PATH, index=False)
    print(f"Saved submission results to {SUBMISSION_PATH}")
    
    # Validation checks
    print("\n--- Pipeline Validation ---")
    print(f"Total entries in submission: {len(df)}")
    flagged_in_top_100 = sum(1 for item in top_100 if item["is_honeypot_flagged"])
    print(f"Honeypot-flagged candidates in Top 100: {flagged_in_top_100}")
    
    print("\nTop 5 Candidates:")
    for item in top_100[:5]:
        cand = item["candidate"]
        print(f"Rank {item['rank']}: {item['candidate_id']} | Score: {item['final_score']:.4f} | Title: {cand['profile']['current_title']} | Experience: {cand['profile']['years_of_experience']} yrs")
        if item["is_honeypot_flagged"]:
            print(f"  WARNING: Honeypot flagged! Reason: {item['honeypot_reason']}")

if __name__ == "__main__":
    run_submission_pipeline()
