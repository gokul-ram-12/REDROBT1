def generate_reason(
    candidate,
    score
):

    title = (
        candidate["profile"]
        .get(
            "current_title",
            ""
        )
    )

    exp = (
        candidate["profile"]
        .get(
            "years_of_experience",
            0
        )
    )

    return (
        f"{title} "
        f"with {exp} years experience. "
        f"Strong retrieval/ranking "
        f"signals and recruiter engagement."
    )
