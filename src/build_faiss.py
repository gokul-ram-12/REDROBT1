import faiss
import numpy as np
import os

print("Loading embeddings from artifacts/embeddings.npy...")
embeddings = np.load("artifacts/embeddings.npy")

dimension = embeddings.shape[1]
print(f"Creating FAISS index with dimension {dimension}...")

# IndexFlatIP is inner product (cosine similarity since embeddings are normalized)
index = faiss.IndexFlatIP(dimension)

print("Adding embeddings to FAISS index...")
index.add(embeddings.astype("float32"))

os.makedirs("artifacts", exist_ok=True)
print("Writing index to artifacts/faiss.index...")
faiss.write_index(index, "artifacts/faiss.index")

print(f"FAISS index built with {index.ntotal} total entries.")
