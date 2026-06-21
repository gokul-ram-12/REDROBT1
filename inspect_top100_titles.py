import pandas as pd
import json
from collections import Counter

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
                    
    # Align to the actual rank order in submission.csv
    ordered_candidates = []
    for cid in sub_df.head(100)["candidate_id"]:
        if cid in top_100_candidates:
            ordered_candidates.append(top_100_candidates[cid])
            
    # Extract titles, companies, and industries
    titles = []
    companies = []
    industries = []
    
    for cand in ordered_candidates:
        profile = cand.get("profile", {})
        titles.append(profile.get("current_title", "N/A"))
        companies.append(profile.get("current_company", "N/A"))
        industries.append(profile.get("current_industry", "N/A"))
        
    # Compute frequency distributions
    title_counts = Counter(titles)
    company_counts = Counter(companies)
    industry_counts = Counter(industries)
    
    print("\n==================================================")
    # Print Titles
    print("FREQUENCY DISTRIBUTION: JOB TITLES (Top 100 Candidates)")
    print("==================================================")
    for title, count in title_counts.most_common():
        print(f"{count:2d} x {title}")
        
    print("\n==================================================")
    # Print Companies
    print("FREQUENCY DISTRIBUTION: COMPANIES (Top 100 Candidates)")
    print("==================================================")
    for company, count in company_counts.most_common():
        print(f"{count:2d} x {company}")
        
    print("\n==================================================")
    # Print Industries
    print("FREQUENCY DISTRIBUTION: INDUSTRIES (Top 100 Candidates)")
    print("==================================================")
    for industry, count in industry_counts.most_common():
        print(f"{count:2d} x {industry}")
        
if __name__ == "__main__":
    main()
