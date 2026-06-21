import pickle
import os

from src.data_loader import load_candidates
from src.candidate_builder import build_candidate_text

os.makedirs("artifacts", exist_ok=True)

print("Loading candidates from data/candidates.jsonl...")
candidates = load_candidates("data/candidates.jsonl")

print("Building candidate texts...")
documents = []
for candidate in candidates:
    documents.append(build_candidate_text(candidate))

print("Saving texts to artifacts/candidate_texts.pkl...")
with open("artifacts/candidate_texts.pkl", "wb") as f:
    pickle.dump(documents, f)

print("saved")
