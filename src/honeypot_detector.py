from collections import Counter


def keyword_penalty(text):
    import re
    words = re.findall(r"\b\w+\b", text.lower())
    
    stop_words = {
        "the", "and", "a", "of", "to", "in", "for", "with", "on", "at", "by", "an", "is", "from", 
        "that", "this", "as", "are", "was", "were", "or", "it", "its", "about", "be", "been",
        "has", "have", "had", "months", "years", "engineer", "engineering", "developer", "development",
        "experience", "work", "role", "team", "project", "using", "used", "working", "responsibilities"
    }
    
    counter = Counter(words)
    penalty = 0.0
    for word, count in counter.items():
        if word in stop_words:
            continue
        if count > 15:
            penalty += 0.2
    return penalty


def skill_penalty(candidate):
    skills = candidate.get("skills", [])
    exp = (
        candidate["profile"]
        .get("years_of_experience", 0)
    )
    if exp is None:
        exp = 0

    if len(skills) > exp * 8:
        return 0.3
    return 0.0


def behavior_penalty(candidate):
    signals = candidate.get("redrob_signals", {})
    if not signals:
        return 0.0

    # Adjusted to match the actual schema field name: profile_views_received_30d
    views = signals.get("profile_views_received_30d", 0)
    saves = signals.get("saved_by_recruiters_30d", 0)

    if views > 100 and saves == 0:
        return 0.3

    return 0.0


def consulting_firm_penalty(candidate):
    history = candidate.get("career_history", [])
    if not history:
        return 0.0

    consulting_keywords = [
        "tcs", "tata consultancy", "infosys", "wipro", "accenture", "cognizant",
        "capgemini", "tech mahindra", "hcl", "l&t", "lnt", "mindtree", "deloitte",
        "ey", "pwc", "kpmg", "genpact", "mu sigma", "fractal analytics"
    ]

    total_jobs = len(history)
    consulting_jobs = 0

    for job in history:
        company = job.get("company", "").lower()
        if any(kw in company for kw in consulting_keywords):
            consulting_jobs += 1

    if consulting_jobs == total_jobs and total_jobs > 0:
        # Worked ONLY at consulting firms in their entire career
        return 0.15

    return 0.0


def cv_speech_only_penalty(candidate):
    skills = [s.get("name", "").lower() for s in candidate.get("skills", [])]
    text = " ".join(skills).lower()

    cv_speech_keywords = [
        "computer vision", "opencv", "yolo", "cnn", "image", "speech recognition",
        "asr", "tts", "robotics", "ros", "object detection", "segmentation", "audio"
    ]

    ir_nlp_keywords = [
        "nlp", "natural language", "retrieval", "search", "ranking", "elasticsearch",
        "faiss", "bm25", "information retrieval", "rag", "embeddings", "bert",
        "transformers", "sentence transformers", "vector search"
    ]

    has_cv_speech = any(kw in text for kw in cv_speech_keywords)
    has_ir_nlp = any(kw in text for kw in ir_nlp_keywords)

    if has_cv_speech and not has_ir_nlp:
        # CV/speech/robotics only, missing IR/NLP exposure
        return 0.10

    return 0.0


def total_honeypot_penalty(candidate, text):
    penalty = 0.0
    penalty += keyword_penalty(text)
    penalty += skill_penalty(candidate)
    penalty += behavior_penalty(candidate)
    penalty += consulting_firm_penalty(candidate)
    penalty += cv_speech_only_penalty(candidate)
    return penalty

