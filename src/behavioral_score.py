def behavioral_score(signals):
    if not signals:
        return 0.0

    # 1. Recruiter Response Rate (already 0.0 - 1.0, or -1 if no history)
    response_rate = signals.get("recruiter_response_rate", 0.0)
    if response_rate < 0:
        response_rate = 0.0

    # 2. Interview Completion Rate (already 0.0 - 1.0)
    completion_rate = signals.get("interview_completion_rate", 0.0)
    if completion_rate < 0:
        completion_rate = 0.0

    # 3. Offer Acceptance Rate (0.0 - 1.0, or -1 if no history)
    offer_rate = signals.get("offer_acceptance_rate", 0.0)
    if offer_rate < 0:
        offer_rate = 0.5  # Neutral if no offer history

    # 4. Saved by Recruiters 30d (Raw count, max in dataset is 80, median 7. Let's cap and normalize)
    saves = signals.get("saved_by_recruiters_30d", 0)
    normalized_saves = min(1.0, max(0.0, saves) / 30.0)

    # 5. GitHub Activity Score (0 - 100, or -1. Let's normalize)
    github = signals.get("github_activity_score", -1)
    normalized_github = 0.0 if github < 0 else (github / 100.0)

    # 6. Search Appearance 30d (Raw count, max is 1490, median 105. Let's cap and normalize)
    searches = signals.get("search_appearance_30d", 0)
    normalized_searches = min(1.0, max(0.0, searches) / 300.0)

    score = (
        0.25 * response_rate +
        0.20 * completion_rate +
        0.20 * offer_rate +
        0.15 * normalized_saves +
        0.10 * normalized_github +
        0.10 * normalized_searches
    )

    return score

