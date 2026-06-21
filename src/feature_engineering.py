RETRIEVAL_TERMS = [
    "retrieval",
    "ranking",
    "search",
    "matching",
    "recommendation",
    "vector",
    "embedding",
    "faiss",
    "bm25",
    "pinecone",
    "milvus",
    "weaviate",
    "elasticsearch"
]

def semantic_score(text, candidate=None):
    text = text.lower()
    hits = 0
    for term in RETRIEVAL_TERMS:
        if term in text:
            hits += 1
    keyword_score = hits / len(RETRIEVAL_TERMS)

    title_bonus = 0.0
    if candidate:
        current_title = candidate.get("profile", {}).get("current_title", "").lower()
        RETRIEVAL_TITLES = [
            "search engineer",
            "recommendation systems engineer",
            "ranking engineer",
            "retrieval engineer",
            "applied scientist",
            "nlp engineer"
        ]
        for t in RETRIEVAL_TITLES:
            if t in current_title:
                title_bonus += 0.10

    return min(1.2, keyword_score + title_bonus)

PRODUCTION_TERMS = [
    "production",
    "deployment",
    "api",
    "pipeline",
    "serving",
    "monitoring",
    "ab testing",
    "kubernetes",
    "docker"
]

def production_score(text):
    text = text.lower()
    hits = 0
    for term in PRODUCTION_TERMS:
        if term in text:
            hits += 1
    return hits / len(PRODUCTION_TERMS)

def experience_score(candidate):
    years = (
        candidate["profile"]
        .get("years_of_experience", 0)
    )
    if years is None:
        years = 0

    ideal = 7
    score = 1 - abs(years - ideal)/10
    return max(0, score)


def recruitability_score(candidate):
    signals = candidate.get("redrob_signals", {})
    profile = candidate.get("profile", {})
    
    score = 0.0
    
    # 1. Open to work
    if signals.get("open_to_work_flag", False):
        score += 0.4
        
    # 2. Notice period
    notice_period = signals.get("notice_period_days", 90)
    if notice_period <= 30:
        score += 0.3
    elif notice_period <= 60:
        score += 0.15
    elif notice_period <= 90:
        score += 0.05
        
    # 3. Location and Relocation
    country = profile.get("country", "").lower()
    location = profile.get("location", "").lower()
    willing_to_relocate = signals.get("willing_to_relocate", False)
    
    # Preferred cities
    preferred_cities = ["noida", "pune", "delhi", "ncr", "mumbai", "hyderabad"]
    is_preferred_city = any(city in location for city in preferred_cities)
    
    if country == "india":
        if is_preferred_city:
            score += 0.3
        elif willing_to_relocate:
            score += 0.2
        else:
            score += 0.05
    else:
        if willing_to_relocate:
            score += 0.1
        else:
            score += 0.0
            
    return score


def title_consistency_score(candidate):
    history = candidate.get("career_history", [])
    if not history:
        return 0.5
        
    irrelevant_keywords = [
        "marketing", "sales", "graphic", "designer", "support", "customer service",
        "customer support", "content writer", "seo", "hr", "recruiter", "talent acquisition",
        "social media", "brand manager", "accountant", "finance", "operations", "sales representative",
        "administrative", "office assistant", "clerk", "telecaller"
    ]
    
    relevant_keywords = [
        "machine learning", "ml", "ai", "nlp", "computer vision", "data scientist",
        "software engineer", "developer", "programmer", "tech lead", "architect",
        "retrieval", "search", "ranking", "deep learning", "data engineer", "backend",
        "data analyst", "applied scientist", "research engineer"
    ]
    
    total_relevant_months = 0
    total_irrelevant_months = 0
    has_recent_irrelevant = False
    
    for i, job in enumerate(history):
        title = job.get("title", "").lower()
        duration = job.get("duration_months", 0)
        if duration is None:
            duration = 0
            
        is_irrelevant = any(kw in title for kw in irrelevant_keywords)
        is_relevant = any(kw in title for kw in relevant_keywords)
        
        if is_irrelevant:
            total_irrelevant_months += duration
            if i <= 1:
                has_recent_irrelevant = True
        elif is_relevant:
            total_relevant_months += duration
            
    if total_relevant_months + total_irrelevant_months == 0:
        return 0.5
        
    ratio = total_relevant_months / (total_relevant_months + total_irrelevant_months)
    score = ratio
    
    if has_recent_irrelevant:
        score *= 0.5
        
    current_title = candidate.get("profile", {}).get("current_title", "").lower()
    is_current_irrelevant = any(kw in current_title for kw in irrelevant_keywords)
    if is_current_irrelevant:
        score = 0.0
        
    return score

