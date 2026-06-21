# TalentGPT: Founding AI Engineer Candidate Matching & Re-ranking System

This repository implements a production-grade, two-stage search and re-ranking pipeline designed to discover, match, and rank the top AI/ML candidates for the founding team role at **Redrob AI**.

The system balances technical qualification, production deployment experience, marketplace availability signals, and candidate career history, matching them closely with the criteria detailed in the Job Description.

---

## 🏗️ Two-Stage Pipeline Architecture

```mermaid
graph TD
    JD["Job Description Query"] --> BM25["BM25 Index (Sparse)"]
    JD --> FAISS["FAISS Vector Index (Dense)"]
    BM25 --> Pool["Candidate Pool (K=500 + K=500)"]
    FAISS --> Pool
    Pool --> Feats["Feature Extraction"]
    Feats --> Semantic["1. Semantic Fit (42%)"]
    Feats --> Retrieval["2. Normalized Retrieval (25%)"]
    Feats --> Prod["3. Production ML Fit (15%)"]
    Feats --> Beh["4. Platform Behavior (10%)"]
    Feats --> Cons["5. Career Consistency (5%)"]
    Feats --> Rec["6. Recruitability (3%)"]
    Semantic --> Formula["Weighted Scoring Formula"]
    Retrieval --> Formula
    Prod --> Formula
    Beh --> Formula
    Cons --> Formula
    Rec --> Formula
    HP["Honeypot Detector"] --> Formula
    Formula --> Rank["Sort & Rank Candidates"]
    Rank --> Sub["Top-100 Submission.csv"]
```

### 1. Stage 1: Hybrid Retrieval
We run a parallel, high-throughput retrieval pass over the candidate database using:
* **Sparse Keyword Retrieval (BM25)**: Evaluates term matching between the query and candidate documents.
* **Dense Semantic Retrieval (FAISS)**: Uses `sentence-transformers/all-MiniLM-L6-v2` embeddings to perform vector search against the candidate corpus.
* **Pool Size**: Retrieves `TOP_K_BM25 = 500` and `TOP_K_FAISS = 500` candidates, merging them into an unified candidate pool (averaging ~810 unique candidates). This ensures 100% recall coverage of key candidates without overloading the CPU budget.

### 2. Stage 2: Multidimensional Re-ranking
Once the candidate pool is retrieved, we extract multi-faceted features and perform a weighted score aggregation.

---

## 🧮 Weighted Scoring Formula (Experiment V4)

The final score for each candidate is computed as:

$$\text{Final Score} = \text{Score}_{\text{weighted}} - \text{Honeypot Penalty}$$

Where the weighted components are:

| Component | Weight | Description |
| :--- | :---: | :--- |
| **Semantic Fit** | **42%** | Keyword frequency matching against JD-specific terms + a **Title Bonus (+0.10)** for candidates with matching current titles (e.g., *Search Engineer*, *NLP Engineer*, *Recommendation Systems Engineer*). Capped at **1.20**. |
| **Retrieval Strength** | **25%** | Combined BM25 and FAISS retrieval scores, normalized via Min-Max scaling across the retrieved pool. |
| **Production ML Fit** | **15%** | Matches candidate experience against terms representing production deployment lifecycle (e.g., *serving, pipeline, API, docker, kubernetes, monitoring*). |
| **Behavioral Signals** | **10%** | Redrob platform signals representing actual responsiveness and login engagement. |
| **Career Consistency** | **5%** | Experience consistency (discounting irrelevant fields like sales, marketing, HR) and years of experience fit (ideal target: **7 years**). |
| **Recruitability** | **3%** | Notice period duration, relocation willingness, and geographic location fit. |

### 🛑 Honeypot Penalty
Candidates attempting to game the search engine by stuffing their profile with keywords are caught by the `honeypot_detector`. If a profile shows abnormally repetitive term distributions, a heavy penalty is deducted from the final score, filtering them out of the Top-100 list.

---

## 📊 Offline Evaluation Summary

Under the V4 configuration, the pipeline achieves the following benchmarks:

* **Top-100 AI/ML Title Fit**: **100.0%** (every candidate in the Top-100 holds a relevant AI/ML role).
* **CV/Speech-Only False Positives**: **0/10** in the Top-10 (candidates from unrelated domains like CV or Speech are filtered out, focusing purely on NLP, Search, and Retrieval).
* **Availability Bias Mitigated**: Reducing recruitability weight to 3% ensures candidates are ranked primarily by their technical expertise rather than their notice period or login cadence.

---

## 🚀 How to Run the Pipeline

Ensure you are inside the project's virtual environment, then execute:

```powershell
# 1. Build document representations, embeddings, and indices (if missing)
python run_pipeline.py

# 2. Generate the submission file
python generate_submission.py

# 3. View the evaluation report
python evaluate.py
```

All diagnostic logs can be produced using `debug_weights.py` and `debug_profiles.py` within the root directory.
