import pickle
import numpy as np
import os
import torch

# Explicitly optimize PyTorch CPU threads for 16 cores
torch.set_num_threads(16)
torch.set_num_interop_threads(1)

from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

def main():
    print(f"CUDA available: {torch.cuda.is_available()}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading embedding model '{MODEL_NAME}' on {device}...")
    model = SentenceTransformer(MODEL_NAME, device=device)

    print("Loading documents from artifacts/candidate_texts.pkl...")
    with open("artifacts/candidate_texts.pkl", "rb") as f:
        documents = pickle.load(f)

    print(f"Encoding {len(documents)} documents (batch_size=512)...")
    embeddings = model.encode(
        documents,
        batch_size=512,
        show_progress_bar=True,
        normalize_embeddings=True
    )

    os.makedirs("artifacts", exist_ok=True)
    print("Saving embeddings to artifacts/embeddings.npy...")
    np.save("artifacts/embeddings.npy", embeddings)

    print(f"Saved {embeddings.shape[0]} embeddings of shape {embeddings.shape}")

if __name__ == "__main__":
    main()
