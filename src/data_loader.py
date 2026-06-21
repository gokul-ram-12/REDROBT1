import json
from tqdm import tqdm


def load_candidates(path):
    candidates = []
    with open(path, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc="Loading candidates"):
            candidates.append(json.loads(line))
    return candidates


def load_job_description(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()
