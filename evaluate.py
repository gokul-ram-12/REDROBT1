import pandas as pd
import json
import os
import sys

def main():
    if not os.path.exists("submission.csv"):
        print("Error: submission.csv not found. Please run the pipeline first.")
        sys.exit(1)
        
    print("Loading submission.csv...")
    sub_df = pd.read_csv("submission.csv")
    
    print("Loading candidates for evaluation...")
    candidates = {}
    with open("data/candidates.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            cand = json.loads(line)
            candidates[cand["candidate_id"]] = cand
            
    print("\n==================================================")
    print("           OFFLINE EVALUATION REPORT              ")
    print("==================================================\n")
    
    total_ranked = len(sub_df)
    print(f"Total Ranked Candidates: {total_ranked}")
    
    # Filter the top subsets
    top_10 = sub_df.head(10)
    top_25 = sub_df.head(25)
    top_50 = sub_df.head(50)
    top_100 = sub_df.head(100)
    
    # Helper to check AI titles
    ai_keywords = [
    "ai",
    "ml",
    "machine learning",
    "applied ml",
    "applied scientist",
    "data scientist",
    "nlp",
    "retrieval",
    "search",
    "ranking",
    "recommendation",
    "recommender",
    "information retrieval",
    "deep learning",
    "llm",
    "generative ai"]
    
    # Analysis metrics
    for name, df in [("Top 10", top_10), ("Top 25", top_25), ("Top 50", top_50), ("Top 100", top_100)]:
        ai_title_count = 0
        avg_exp = 0.0
        open_to_work_count = 0
        avg_notice_period = 0.0
        avg_response_rate = 0.0
        avg_github_score = 0.0
        consulting_firm_count = 0
        cv_speech_only_count = 0
        
        for _, row in df.iterrows():
            cid = row["candidate_id"]
            cand = candidates.get(cid)
            if not cand:
                continue
                
            title = cand["profile"].get("current_title", "").lower()
            if any(kw in title for kw in ai_keywords):
                ai_title_count += 1
                
            avg_exp += cand["profile"].get("years_of_experience", 0.0)
            
            signals = cand.get("redrob_signals", {})
            if signals.get("open_to_work_flag", False):
                open_to_work_count += 1
                
            avg_notice_period += signals.get("notice_period_days", 90)
            avg_response_rate += signals.get("recruiter_response_rate", 0.0)
            
            github = signals.get("github_activity_score", -1)
            if github > 0:
                avg_github_score += github
                
            # Consulting firm check
            history = cand.get("career_history", [])
            consulting_keywords = ["tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini", "tech mahindra", "hcl"]
            if history and all(any(kw in j.get("company", "").lower() for kw in consulting_keywords) for j in history):
                consulting_firm_count += 1
                
            # CV/speech only check
            skills = [s.get("name", "").lower() for s in cand.get("skills", [])]
            skills_text = " ".join(skills)
            cv_speech_keywords = ["computer vision", "opencv", "yolo", "cnn", "image", "speech recognition", "asr", "tts", "robotics"]
            ir_nlp_keywords = ["nlp", "natural language", "retrieval", "search", "ranking", "elasticsearch", "faiss", "bm25", "information retrieval"]
            if any(kw in skills_text for kw in cv_speech_keywords) and not any(kw in skills_text for kw in ir_nlp_keywords):
                cv_speech_only_count += 1
                
        n = len(df)
        print(f"--- {name} Metrics (N={n}) ---")
        print(f"  AI/ML Current Title Fit: {ai_title_count}/{n} ({ai_title_count/n*100:.1f}%)")
        print(f"  Average Experience: {avg_exp/n:.2f} years")
        print(f"  Open to Work: {open_to_work_count}/{n} ({open_to_work_count/n*100:.1f}%)")
        print(f"  Average Notice Period: {avg_notice_period/n:.1f} days")
        print(f"  Average Recruiter Response Rate: {avg_response_rate/n*100:.1f}%")
        print(f"  Average GitHub Score (if active): {avg_github_score/n:.1f}")
        print(f"  Consulting Firms Only: {consulting_firm_count}/{n}")
        print(f"  CV/Speech-Only Skills: {cv_speech_only_count}/{n}")
        print()
        
    print("==================================================")
    print("            TOP 10 CANDIDATES INSPECTION          ")
    print("==================================================")
    for i, row in top_10.iterrows():
        cid = row["candidate_id"]
        cand = candidates[cid]
        profile = cand["profile"]
        signals = cand["redrob_signals"]
        print(f"Rank {row['rank']}: {cid} (Score: {row['score']:.4f})")
        print(f"  Name: {profile.get('anonymized_name')}")
        print(f"  Current Title: {profile.get('current_title')} at {profile.get('current_company')}")
        print(f"  Experience: {profile.get('years_of_experience')} yrs | Location: {profile.get('location')}, {profile.get('country')}")
        print(f"  Open to Work: {signals.get('open_to_work_flag')} | Notice Period: {signals.get('notice_period_days')} days")
        print(f"  Reasoning: {row['reasoning']}")
        print("-" * 50)

if __name__ == "__main__":
    main()
