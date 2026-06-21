def build_candidate_text(candidate):
    profile = candidate.get("profile", {})

    headline = profile.get("headline", "")
    summary = profile.get("summary", "")
    current_title = profile.get("current_title", "")
    current_company = profile.get("current_company", "")
    industry = profile.get("current_industry", "")

    edu_list = []
    for e in candidate.get("education", []):
        inst = e.get("institution", "")
        deg = e.get("degree", "")
        field = e.get("field_of_study", "")
        tier = e.get("tier", "unknown").replace("_", " ")
        edu_list.append(f"{deg} in {field} from {inst} ({tier})")
    edu_text = "; ".join(edu_list)

    skills = []
    for s in candidate.get("skills", []):
        name = s.get("name", "")
        prof = s.get("proficiency", "")
        dur = s.get("duration_months", 0)
        if prof or dur:
            skills.append(f"{name} ({prof.capitalize()}, {dur} months)")
        else:
            skills.append(name)
    skill_text = ", ".join(skills)

    career = []
    for job in candidate.get("career_history", []):
        title = job.get("title", "")
        company = job.get("company", "")
        dur_months = job.get("duration_months", 0)
        job_ind = job.get("industry", "")
        desc = job.get("description", "")
        career.append(
            f"Title: {title} at {company} ({dur_months} months, Industry: {job_ind})\nDescription: {desc}"
        )
    career_text = "\n".join(career)

    text = f"""
    Current Title: {current_title}
    Current Company: {current_company}
    Industry: {industry}

    Career History:
    {career_text}

    Skills:
    {skill_text}

    Education:
    {edu_text}

    Headline: {headline}
    Summary: {summary}
    """

    return text
