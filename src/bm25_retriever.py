import pickle
import os
import re
from rank_bm25 import BM25Okapi

print("Loading documents from artifacts/candidate_texts.pkl...")
with open("artifacts/candidate_texts.pkl", "rb") as f:
    documents = pickle.load(f)

print("Tokenizing documents (lowercasing and extracting words)...")
tokenized = [
    re.findall(r"\b\w+\b", d.lower())
    for d in documents
]

print("Building BM25 index...")
bm25 = BM25Okapi(tokenized)

os.makedirs("artifacts", exist_ok=True)
print("Saving BM25 index to artifacts/bm25.pkl...")
with open("artifacts/bm25.pkl", "wb") as f:
    pickle.dump(bm25, f)

print("BM25 index saved.")
