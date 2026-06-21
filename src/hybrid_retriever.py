import faiss
import pickle
import numpy as np
import re

from sentence_transformers import SentenceTransformer
from src.config import *

model = SentenceTransformer(EMBED_MODEL)

faiss_index = faiss.read_index(
    "artifacts/faiss.index"
)

bm25 = pickle.load(
    open("artifacts/bm25.pkl", "rb")
)

documents = pickle.load(
    open("artifacts/candidate_texts.pkl", "rb")
)


def retrieve_candidates(query):

    # ---------- BM25 ----------

    bm25_scores = bm25.get_scores(
        re.findall(r"\b\w+\b", query.lower())
    )

    bm25_top = np.argsort(
        bm25_scores
    )[::-1][:TOP_K_BM25]

    # ---------- FAISS ----------

    q_emb = model.encode(
        [query],
        normalize_embeddings=True
    )

    faiss_scores, faiss_ids = faiss_index.search(
        q_emb.astype("float32"),
        TOP_K_FAISS
    )

    faiss_top = faiss_ids[0]
    faiss_top_scores = faiss_scores[0]

    candidate_pool = set()
    bm25_score_map = {}
    faiss_score_map = {}

    for idx in bm25_top:
        idx_int = int(idx)
        candidate_pool.add(idx_int)
        bm25_score_map[idx_int] = float(bm25_scores[idx_int])

    for rank, idx in enumerate(faiss_top):
        idx_int = int(idx)
        candidate_pool.add(idx_int)
        faiss_score_map[idx_int] = float(faiss_top_scores[rank])

    # Minimum FAISS score retrieved (to use as fallback for candidates not retrieved by FAISS)
    min_faiss_score = float(np.min(faiss_top_scores))

    pool_list = list(candidate_pool)
    pool_scores = {}

    for idx in pool_list:
        b_score = bm25_score_map.get(idx, float(bm25_scores[idx]))
        f_score = faiss_score_map.get(idx, min_faiss_score - 0.01)
        pool_scores[idx] = {
            "bm25": b_score,
            "faiss": f_score
        }

    return pool_list, pool_scores

