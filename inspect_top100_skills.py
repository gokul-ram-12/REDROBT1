import pandas as pd
import json
from collections import Counter
from src.candidate_builder import build_candidate_text

def main():
    # Load submission.csv
    print("Loading submission.csv...")
    sub_df = pd.read_csv("submission.csv")
    top_100_ids = set(sub_df.head(100)["candidate_id"])
    
    # Load corresponding candidates from jsonl
    print("Scanning data/candidates.jsonl...")
    top_100_candidates = {}
    with open("data/candidates.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            cand = json.loads(line)
            cid = cand["candidate_id"]
            if cid in top_100_ids:
                top_100_candidates[cid] = cand
                if len(top_100_candidates) == len(top_100_ids):
                    break
                    
    # Target keywords to count
    keywords = [
        "retrieval",
        "ranking",
        "recommendation systems",
        "search",
        "embeddings",
        "vector search",
        "faiss",
        "bm25",
        "nlp",
        "llm",
        "machine learning"
    ]
    
    # Initialize counters for candidate-level occurrence and overall count
    keyword_candidate_presence = {kw: 0 for kw in keywords}
    keyword_total_occurrences = {kw: 0 for kw in keywords}
    
    # Skill frequency counter
    all_skills = []
    
    for cid, cand in top_100_candidates.items():
        text = build_candidate_text(cand).lower()
        
        # Check keyword occurrences in full text representation
        for kw in keywords:
            count = text.count(kw)
            if count > 0:
                keyword_candidate_presence[kw] += 1
                keyword_total_occurrences[kw] += count
                
        # Aggregate candidate skills
        cand_skills = cand.get("skills", [])
        for s in cand_skills:
            skill_name = s.get("name", "").strip()
            if skill_name:
                all_skills.append(skill_name)
                
    # Sort skills by count
    skill_counts = Counter(all_skills)
    
    print("\n==================================================")
    print("KEYWORD ANALYSIS (In Candidate Text Profiles)")
    print("==================================================")
    print(f"{'Keyword':<25} | {'Candidates Present':<20} | {'Total Mentions':<15}")
    print("-" * 66)
    for kw in keywords:
        presence = keyword_candidate_presence[kw]
        total = keyword_total_occurrences[kw]
        print(f"{kw:<25} | {presence:<20} | {total:<15}")
        
    print("\n==================================================")
    print("MOST COMMON TECHNICAL SKILLS (Top 100 Candidates)")
    print("==================================================")
    for skill, count in skill_counts.most_common(30):
        print(f"{count:2d} x {skill}")

if __name__ == "__main__":
    main()
