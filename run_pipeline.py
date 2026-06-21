import os
import subprocess
import sys

def main():
    print("==================================================")
    print("TalentGPT Candidate Matching & Re-ranking Pipeline")
    print("==================================================")
    
    # Check artifacts existence and build if missing
    os.makedirs("artifacts", exist_ok=True)
    
    # Step 1: Candidate Texts
    if not os.path.exists("artifacts/candidate_texts.pkl"):
        print("\n--- [Step 1] Building candidate document texts ---")
        subprocess.run([sys.executable, "build_documents.py"], check=True)
    else:
        print("[OK] artifacts/candidate_texts.pkl already exists.")
        
    # Step 2: Embeddings
    if not os.path.exists("artifacts/embeddings.npy"):
        print("\n--- [Step 2] Building sentence embeddings ---")
        subprocess.run([sys.executable, "-m", "src.build_embeddings"], check=True)
    else:
        print("[OK] artifacts/embeddings.npy already exists.")
        
    # Step 3: FAISS Index
    if not os.path.exists("artifacts/faiss.index"):
        print("\n--- [Step 3] Building FAISS vector index ---")
        subprocess.run([sys.executable, "-m", "src.build_faiss"], check=True)
    else:
        print("[OK] artifacts/faiss.index already exists.")
        
    # Step 4: BM25 Index
    if not os.path.exists("artifacts/bm25.pkl"):
        print("\n--- [Step 4] Building BM25 keyword index ---")
        subprocess.run([sys.executable, "-m", "src.bm25_retriever"], check=True)
    else:
        print("[OK] artifacts/bm25.pkl already exists.")
        
    # Step 5: Generate submission.csv
    print("\n--- [Step 5] Running Retrieval, Scoring, and Ranking Pipeline ---")
    subprocess.run([sys.executable, "generate_submission.py"], check=True)
    
    print("\nPipeline execution complete!")
    print("==================================================")

if __name__ == "__main__":
    main()
