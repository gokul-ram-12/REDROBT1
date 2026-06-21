import os

# Model
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Retrieval thresholds
TOP_K_BM25 = 500
TOP_K_FAISS = 500

FINAL_TOP_K = 100

# File Paths
DATA_DIR = "data"
ARTIFACTS_DIR = "artifacts"

CANDIDATES_PATH = os.path.join(DATA_DIR, "candidates.jsonl")
JOB_DESCRIPTION_PATH = os.path.join(DATA_DIR, "job_description.txt")
SAMPLE_SUBMISSION_PATH = os.path.join(DATA_DIR, "sample_submission.csv")

CANDIDATE_TEXTS_PATH = os.path.join(ARTIFACTS_DIR, "candidate_texts.pkl")
EMBEDDINGS_PATH = os.path.join(ARTIFACTS_DIR, "embeddings.npy")
FAISS_INDEX_PATH = os.path.join(ARTIFACTS_DIR, "faiss.index")
BM25_PATH = os.path.join(ARTIFACTS_DIR, "bm25.pkl")

SUBMISSION_PATH = "submission.csv"
