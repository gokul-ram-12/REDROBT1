import os
import streamlit as st
import pandas as pd
import json
import subprocess
import sys

# Page Configuration
st.set_page_config(
    page_title="TalentGPT | AI Candidate Matching",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Premium Style Injector
st.markdown("""
<style>
    /* Gradient Background for App */
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
        color: #f1f5f9;
    }
    
    /* Header Section */
    .main-title {
        background: linear-gradient(90deg, #a5b4fc 0%, #c084fc 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 2.8rem;
        margin-bottom: 5px;
    }
    .subtitle {
        color: #94a3b8;
        font-size: 1.15rem;
        margin-bottom: 25px;
    }
    
    /* Glassmorphism Cards */
    .glass-card {
        background: rgba(30, 41, 59, 0.4);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 22px;
        margin-bottom: 15px;
        backdrop-filter: blur(12px);
        transition: all 0.3s ease;
    }
    .glass-card:hover {
        border-color: rgba(165, 180, 252, 0.4);
        box-shadow: 0 10px 30px rgba(99, 102, 241, 0.15);
        transform: translateY(-2px);
    }
    
    /* Metric Card styling */
    .metric-val {
        font-size: 2rem;
        font-weight: 700;
        color: #cbd5e1;
    }
    .metric-lbl {
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748b;
    }
    
    /* Badges */
    .badge-primary {
        background: linear-gradient(90deg, #6366f1 0%, #4f46e5 100%);
        color: #ffffff;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        display: inline-block;
        margin-right: 5px;
    }
    .badge-success {
        background: #10b981;
        color: #ffffff;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        display: inline-block;
        margin-right: 5px;
    }
    .badge-warning {
        background: #f59e0b;
        color: #ffffff;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        display: inline-block;
        margin-right: 5px;
    }
    .badge-error {
        background: #ef4444;
        color: #ffffff;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        display: inline-block;
        margin-right: 5px;
    }
    
    /* Title Row */
    .card-title {
        font-size: 1.35rem;
        font-weight: 700;
        color: #f8fafc;
        margin-bottom: 8px;
    }
    
    /* Scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    ::-webkit-scrollbar-track {
        background: #0f172a;
    }
    ::-webkit-scrollbar-thumb {
        background: #334155;
        border-radius: 4px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: #475569;
    }
</style>
""", unsafe_allow_html=True)

# Cache Loaders
@st.cache_resource
def load_all_candidates():
    candidates = []
    if os.path.exists("data/candidates.jsonl"):
        with open("data/candidates.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                candidates.append(json.loads(line))
    return candidates

@st.cache_data
def load_job_desc():
    if os.path.exists("data/job_description.txt"):
        with open("data/job_description.txt", "r", encoding="utf-8") as f:
            return f.read()
    return "Job Description not found."

# Load candidates and JD
candidates_list = load_all_candidates()
candidates_map = {c["candidate_id"]: c for c in candidates_list}
jd_text = load_job_desc()

# Sidebar Info
st.sidebar.markdown("<h2 style='text-align: center; color: #a5b4fc;'>🤖 TalentGPT</h2>", unsafe_allow_html=True)
st.sidebar.markdown("---")

# Main Page Header
st.markdown("<div class='main-title'>TalentGPT</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>AI-Native Talent Discovery & Re-ranking for 100K candidates</div>", unsafe_allow_html=True)

# Check if submission file exists
pipeline_executed = os.path.exists("submission.csv")

if not pipeline_executed:
    st.warning("⚠️ The matching pipeline has not been executed yet. We need to index the 100K candidates (BM25 & FAISS) and rank them.")
    if st.button("🚀 Run Matching Pipeline (End-to-End)", type="primary"):
        with st.status("Running pipeline... (Building document caches, embeddings, FAISS/BM25 indexing, re-ranking)", expanded=True) as status:
            try:
                st.write("1. Initializing environment and building document strings...")
                subprocess.run([sys.executable, "run_pipeline.py"], check=True)
                status.update(label="Matching pipeline executed successfully!", state="complete", expanded=False)
                st.rerun()
            except Exception as e:
                st.error(f"Error executing pipeline: {e}")
                status.update(label="Pipeline run failed", state="error")
else:
    # Load Submission
    @st.cache_data
    def load_submission():
        return pd.read_csv("submission.csv")
    
    df_sub = load_submission()
    
    # Overview metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown("""
        <div class='glass-card' style='text-align: center;'>
            <div class='metric-val'>100,000</div>
            <div class='metric-lbl'>Total Candidates Pool</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class='glass-card' style='text-align: center;'>
            <div class='metric-val'>{len(df_sub)}</div>
            <div class='metric-lbl'>Ranked Matches</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        avg_score = df_sub["score"].mean()
        st.markdown(f"""
        <div class='glass-card' style='text-align: center;'>
            <div class='metric-val'>{avg_score:.3f}</div>
            <div class='metric-lbl'>Avg Match Score</div>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        # Count open to work candidates in top 100
        open_count = 0
        for cid in df_sub["candidate_id"]:
            if cid in candidates_map:
                if candidates_map[cid].get("redrob_signals", {}).get("open_to_work_flag", False):
                    open_count += 1
        st.markdown(f"""
        <div class='glass-card' style='text-align: center;'>
            <div class='metric-val'>{open_count}</div>
            <div class='metric-lbl'>Open To Work in Top 100</div>
        </div>
        """, unsafe_allow_html=True)

    # Main Tabs
    tab_candidates, tab_jd, tab_stats = st.tabs(["🎯 Top Candidates Explorer", "📄 Job Description Details", "📈 Distribution Analytics"])
    
    with tab_candidates:
        # Filters
        st.markdown("### Interactive Filters")
        f_col1, f_col2, f_col3 = st.columns(3)
        with f_col1:
            search_query = st.text_input("🔍 Search by name, title, or skills", "")
        with f_col2:
            min_exp, max_exp = st.slider(
                "Years of Experience",
                min_value=0.0,
                max_value=30.0,
                value=(4.0, 12.0),
                step=0.5
            )
        with f_col3:
            work_modes = st.multiselect(
                "Preferred Work Mode",
                options=["remote", "hybrid", "onsite", "flexible"],
                default=["remote", "hybrid", "onsite", "flexible"]
            )
            
        # Enrich and filter
        filtered_candidates = []
        for idx, row in df_sub.iterrows():
            cid = row["candidate_id"]
            if cid not in candidates_map:
                continue
            cand = candidates_map[cid]
            profile = cand.get("profile", {})
            name = profile.get("anonymized_name", "")
            title = profile.get("current_title", "")
            exp = profile.get("years_of_experience", 0.0)
            work_mode = cand.get("redrob_signals", {}).get("preferred_work_mode", "")
            
            # Apply filters
            if not (min_exp <= exp <= max_exp):
                continue
            if work_mode not in work_modes:
                continue
            
            skills = " ".join([s.get("name", "") for s in cand.get("skills", [])])
            if search_query:
                query_lower = search_query.lower()
                matches_search = (
                    query_lower in name.lower() or 
                    query_lower in title.lower() or 
                    query_lower in skills.lower() or 
                    query_lower in cid.lower()
                )
                if not matches_search:
                    continue
                    
            filtered_candidates.append({
                "rank": row["rank"],
                "candidate_id": cid,
                "name": name,
                "title": title,
                "experience": exp,
                "score": row["score"],
                "reasoning": row["reasoning"],
                "work_mode": work_mode
            })
            
        # Display Candidate List split with detail panel
        if not filtered_candidates:
            st.info("No candidates match the specified filters.")
        else:
            col_list, col_detail = st.columns([1.1, 1.4])
            
            with col_list:
                st.markdown(f"**Found {len(filtered_candidates)} candidates**")
                
                # Selection box
                selected_candidate_str = st.radio(
                    "Select a candidate to inspect detail:",
                    options=[f"#{c['rank']} - {c['name']} ({c['title']})" for c in filtered_candidates],
                    label_visibility="collapsed"
                )
                
                selected_rank = int(selected_candidate_str.split(" - ")[0].replace("#", ""))
                selected_item = next(c for c in filtered_candidates if c["rank"] == selected_rank)
                
            with col_detail:
                # Retrieve the complete candidate profile
                cand_id = selected_item["candidate_id"]
                candidate_data = candidates_map[cand_id]
                profile = candidate_data.get("profile", {})
                signals = candidate_data.get("redrob_signals", {})
                
                # Detail Card
                st.markdown(f"""
                <div class='glass-card'>
                    <div style='display: flex; justify-content: space-between; align-items: center;'>
                        <div class='card-title'>{profile.get('anonymized_name')}</div>
                        <span class='score-badge'>Rank #{selected_item['rank']} (Score: {selected_item['score']:.4f})</span>
                    </div>
                    <div style='color: #6366f1; font-weight: 600; font-size: 1.05rem; margin-bottom: 12px;'>
                        {profile.get('current_title')} at {profile.get('current_company')}
                    </div>
                    <div style='margin-bottom: 15px;'>
                        <span class='badge-primary'>{profile.get('years_of_experience')} Years Exp</span>
                        <span class='badge-success'>{profile.get('location')}, {profile.get('country')}</span>
                        <span class='badge-primary'>Mode: {signals.get('preferred_work_mode')}</span>
                        {"<span class='badge-success'>Open to Work</span>" if signals.get('open_to_work_flag') else ""}
                    </div>
                    <div style='background: rgba(0,0,0,0.2); border-radius: 8px; padding: 12px; font-size: 0.9rem; margin-bottom: 15px;'>
                        <strong>Reasoning:</strong><br/>
                        <em>{selected_item['reasoning']}</em>
                    </div>
                    <div style='font-size: 0.95rem; line-height: 1.5;'>
                        <strong>Summary:</strong><br/>
                        {profile.get('summary')}
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                st.markdown("### 🛠️ Skills & Certifications")
                c_skills, c_certs = st.columns([3, 2])
                with c_skills:
                    st.markdown("**Core Skills**")
                    for s in candidate_data.get("skills", []):
                        prof = s.get("proficiency", "intermediate")
                        badge_cls = "badge-success" if prof in ["advanced", "expert"] else "badge-primary"
                        st.markdown(f"- **{s.get('name')}** <span class='{badge_cls}'>{prof}</span> ({s.get('duration_months', 0)} mos)", unsafe_allow_html=True)
                with c_certs:
                    st.markdown("**Certifications**")
                    certs = candidate_data.get("certifications", [])
                    if not certs:
                        st.text("No certifications listed.")
                    for c in certs:
                        st.markdown(f"- **{c.get('name')}** ({c.get('issuer')} - {c.get('year')})")
                        
                st.markdown("### 💼 Career History")
                for job in candidate_data.get("career_history", []):
                    st.markdown(f"""
                    <div class='glass-card' style='padding: 15px; margin-bottom: 10px;'>
                        <div style='font-weight: 700;'>{job.get('title')} &mdash; {job.get('company')}</div>
                        <div style='color: #64748b; font-size: 0.85rem; margin-bottom: 8px;'>
                            {job.get('start_date')} to {job.get('end_date') or 'Present'} ({job.get('duration_months')} months) | {job.get('company_size')} | {job.get('industry')}
                        </div>
                        <div style='font-size: 0.9rem; color: #cbd5e1;'>
                            {job.get('description')}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                st.markdown("### 🎓 Education")
                for edu in candidate_data.get("education", []):
                    tier = edu.get("tier", "unknown").upper().replace("_", " ")
                    st.markdown(f"""
                    <div class='glass-card' style='padding: 12px; margin-bottom: 8px;'>
                        <div style='font-weight: 600;'>{edu.get('degree')} in {edu.get('field_of_study')}</div>
                        <div style='color: #64748b; font-size: 0.85rem;'>
                            {edu.get('institution')} ({edu.get('start_year')} - {edu.get('end_year')}) | Grade: {edu.get('grade')} | <span class='badge-primary'>{tier}</span>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                st.markdown("### ⚡ Redrob Activity & Engagement Signals")
                sig_col1, sig_col2 = st.columns(2)
                with sig_col1:
                    st.write(f"- **Profile Completeness Score**: {signals.get('profile_completeness_score')}%")
                    st.write(f"- **Recruiter Response Rate**: {signals.get('recruiter_response_rate') * 100:.1f}%")
                    st.write(f"- **Avg Response Time**: {signals.get('avg_response_time_hours')} hours")
                    st.write(f"- **Notice Period**: {signals.get('notice_period_days')} days")
                    sal_range = signals.get('expected_salary_range_inr_lpa', {})
                    st.write(f"- **Expected Salary (LPA)**: ₹{sal_range.get('min')}L - ₹{sal_range.get('max')}L")
                with sig_col2:
                    st.write(f"- **GitHub Activity Score**: {signals.get('github_activity_score') if signals.get('github_activity_score') != -1 else 'N/A'}")
                    st.write(f"- **Interview Completion Rate**: {signals.get('interview_completion_rate') * 100:.1f}%")
                    st.write(f"- **Offer Acceptance Rate**: {signals.get('offer_acceptance_rate') * 100:.1f}%" if signals.get('offer_acceptance_rate') != -1 else "- **Offer Acceptance Rate**: N/A")
                    st.write(f"- **Willing to Relocate**: {'Yes' if signals.get('willing_to_relocate') else 'No'}")
                    st.write(f"- **Connected Channels**: {'Verified Email' if signals.get('verified_email') else ''} {'| Verified Phone' if signals.get('verified_phone') else ''} {'| LinkedIn Connected' if signals.get('linkedin_connected') else ''}")

        # Download submission
        st.markdown("---")
        st.markdown("### 📥 Download Results")
        with open("submission.csv", "r") as f:
            st.download_button(
                label="Download submission.csv",
                data=f.read(),
                file_name="submission.csv",
                mime="text/csv",
                type="primary"
            )

    with tab_jd:
        st.markdown("### Senior AI Engineer Job Description")
        st.text_area("Job Description Text", value=jd_text, height=600, disabled=True)

    with tab_stats:
        st.markdown("### Candidate Pool Distributions")
        
        # Load sample coordinates or experience distribution
        df_top = pd.DataFrame([
            {
                "Candidate ID": c["candidate_id"],
                "Years of Experience": candidates_map[c["candidate_id"]]["profile"]["years_of_experience"],
                "Final Score": c["score"],
                "Title": candidates_map[c["candidate_id"]]["profile"]["current_title"]
            }
            for c in df_sub.to_dict("records")
            if c["candidate_id"] in candidates_map
        ])

        
        if not df_top.empty:
            st.markdown("**Experience Distribution in Top Matches**")
            st.bar_chart(df_top["Years of Experience"].value_counts())
            
            st.markdown("**Top Roles**")
            st.bar_chart(df_top["Title"].value_counts())
            
            st.markdown("**Final Match Scores**")
            st.line_chart(df_top["Final Score"])
