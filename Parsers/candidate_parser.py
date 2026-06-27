"""
STEP 1 — Feature Extraction
============================
Reads sample_candidates.json and extracts only the fields
that will be used in downstream steps:
  - Archetype Detection
  - Rules Filtering
  - Consistency Checking
  - Feature Engineering
  - GBM Ranking

Output: extracted_features.json  (list of flat feature dicts, one per candidate)

Run:
    python feature_extraction.py
"""

import json
from datetime import datetime, date
from pathlib import Path


# ─────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────

CONSULTING_FIRMS = {
    "tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini",
    "hcl", "tech mahindra", "mindtree", "ltimindtree", "mphasis", "hexaware",
    "ibm global", "deloitte", "kpmg", "pwc", "ey", "ernst"
}

PREFERRED_LOCATIONS = {
    "pune", "noida", "delhi ncr", "delhi", "hyderabad",
    "mumbai", "gurugram", "gurgaon", "bangalore", "bengaluru"
}

# Skills that are directly relevant to the JD
# JD_RELEVANT_SKILLS = {
#     # must have
#     "Embeddings", "Sentence Transformers", "Vector Search", "FAISS",
#     "Milvus", "Pinecone", "Weaviate", "Qdrant", "OpenSearch", "Elasticsearch",
#     "Information Retrieval", "BM25", "Recommendation Systems",
#     "NLP", "Hugging Face Transformers", "PyTorch", "Python",
#     # good to have
#     "LoRA", "PEFT", "Fine-tuning LLMs", "MLOps", "MLflow",
#     "Weights & Biases", "Kubeflow", "Feature Engineering",
#     "Deep Learning", "Machine Learning", "scikit-learn", "TensorFlow",
# }

# Skills that are negative signals for this JD
# JD_NEGATIVE_SKILLS = {
#     "Speech Recognition", "TTS", "Object Detection", "YOLO",
#     "Computer Vision", "OpenCV", "CNN", "GANs", "Image Classification",
#     "LangChain", "Prompt Engineering",  # without deeper ML = red flag
#     # completely off-domain
#     "Accounting", "Marketing", "Sales", "SAP", "Tally",
#     "Figma", "Illustrator", "Photoshop", "Content Writing", "SEO",
#     "Excel", "PowerPoint", "Six Sigma", "Scrum", "Agile", "Project Management",
# }

PROFICIENCY_MAP = {"beginner": 1, "intermediate": 2, "advanced": 3, "expert": 4}
EDUCATION_TIER_MAP = {"tier_1": 4, "tier_2": 3, "tier_3": 2, "tier_4": 1, "unknown": 0}


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def classify_company(company: str, industry: str, size: str) -> str:
    """product | it_services | consulting | unknown"""
    if any(firm in company.lower() for firm in CONSULTING_FIRMS):
        return "consulting"
    if "it service" in industry.lower() or "outsourc" in industry.lower():
        if size in ("10001+", "5001-10000", "1001-5000"):
            return "it_services"
    return "product"


def days_since(date_str: str) -> int:
    d = datetime.strptime(date_str, "%Y-%m-%d").date()
    return (date.today() - d).days


# ─────────────────────────────────────────────
# EXTRACTION FUNCTIONS (one per section)
# ─────────────────────────────────────────────

def extract_profile(profile: dict) -> dict:
    location_lower = profile.get("location", "").lower()
    return {
        "candidate_id":         None,           # filled by master fn
        "name":                 profile["anonymized_name"],
        "years_of_experience":  profile["years_of_experience"],
        "current_title":        profile["current_title"],
        "current_company":      profile["current_company"],
        "current_company_type": classify_company(
                                    profile["current_company"],
                                    profile["current_industry"],
                                    profile["current_company_size"]
                                ),
        "current_industry":     profile["current_industry"],
        "location":             profile["location"],
        "country":              profile["country"],
        "in_india":             profile["country"].lower() == "india",
        "in_preferred_location": any(loc in location_lower for loc in PREFERRED_LOCATIONS),
        # summary kept as raw text — used in archetype detection + embedding step
        "summary_text":         profile.get("summary", ""),
    }


def extract_career(career_history: list) -> dict:
    if not career_history:
        return {}

    company_types = [
        classify_company(r["company"], r.get("industry", ""), r.get("company_size", ""))
        for r in career_history
    ]

    consulting_months = sum(
        r["duration_months"] for r, ct in zip(career_history, company_types)
        if ct in ("consulting", "it_services")
    )
    product_months = sum(
        r["duration_months"] for r, ct in zip(career_history, company_types)
        if ct == "product"
    )
    total_months = max(consulting_months + product_months, 1)

    tenures = [r["duration_months"] for r in career_history]
    avg_tenure = sum(tenures) / len(tenures)

    # Combined career description text — used downstream for concept detection
    combined_description = " ".join(r.get("description", "") for r in career_history)

    # Per-role summary (company type + duration) — used in archetype detection
    roles = [
        {
            "title":        r["title"],
            "company":      r["company"],
            "company_type": ct,
            "industry":     r.get("industry", ""),
            "duration_months": r["duration_months"],
            "is_current":   r.get("is_current", False),
        }
        for r, ct in zip(career_history, company_types)
    ]

    return {
        "num_roles":            len(career_history),
        "avg_tenure_months":    round(avg_tenure, 1),
        "is_title_hopper":      avg_tenure < 18,
        "consulting_months":    consulting_months,
        "product_months":       product_months,
        "product_years":        round(product_months / 12, 1),
        "product_ratio":        round(product_months / total_months, 3),
        "consulting_only":      all(ct in ("consulting", "it_services") for ct in company_types),
        "has_product_exp":      product_months > 0,

        "title_history": [
            r["title"]
            for r in career_history
        ],
        "roles":                roles,
        "career_text":          combined_description,   # raw text for downstream
    }


def extract_skills(skills: list, assessment_scores: dict) -> dict:
    if not skills:
        return{
            "total_skill_count": 0,
            "extracted_skills": [],
            "has_assessment_score": False,
            "avg_assessment_score": None,
        }

    extracted_skills = []
    for s in skills:
        name = s["name"]
        entry = {
            "name":            name,
            # "proficiency":     s["proficiency"],
            "proficiency_num": PROFICIENCY_MAP.get(s["proficiency"], 0),
            # "endorsements":    s.get("endorsements", 0),
            # "duration_months": s.get("duration_months", 0),
            # Redrob platform assessment score if available (0-100, verified signal)
            "assessment_score": assessment_scores.get(name),
        }
        extracted_skills.append(entry)

    # Assessment scores are verified by the platform — stronger signal than self-reported
    assessed_scores = [s["assessment_score"] for s in extracted_skills if s["assessment_score"] is not None]

    return {
        "total_skill_count": len(skills),

        "skill_text": " ".join(
            s["name"]
            for s in skills
        ),

        "extracted_skills": extracted_skills,

        "has_assessment_score": len(assessed_scores) > 0,

        "avg_assessment_score":
            round(sum(assessed_scores) / len(assessed_scores), 1)
            if assessed_scores else None,
    }


def extract_education(education: list) -> dict:
    if not education:
        return {"highest_tier": 0, "highest_degree": None, "field": None}

    # Take the most prestigious degree
    best = max(education, key=lambda e: EDUCATION_TIER_MAP.get(e.get("tier", "unknown"), 0))
    return {
        "highest_tier":   EDUCATION_TIER_MAP.get(best.get("tier", "unknown"), 0),
        "highest_degree": best.get("degree"),
        "field":          best.get("field_of_study"),
        "institution":    best.get("institution"),
    }


def extract_signals(signals: dict) -> dict:
    # days_inactive = days_since(signals["last_active_date"])

    # Availability: composite of the signals the JD explicitly cares about
    # activity_score      = max(0.0, 1.0 - (days_inactive / 180))
    # notice              = signals.get("notice_period_days", 90)
    # notice_score        = 1.0 if notice <= 30 else (0.6 if notice <= 60 else 0.3)
    # resp_time_score     = max(0.0, 1.0 - (signals.get("avg_response_time_hours", 200) / 200))
    # open_to_work        = 1.0 if signals.get("open_to_work_flag") else 0.2

    # availability = round(
    #     0.30 * activity_score +
    #     0.25 * signals.get("recruiter_response_rate", 0) +
    #     0.20 * notice_score +
    #     0.15 * open_to_work +
    #     0.10 * resp_time_score,
    #     3
    # )

    # offer_acceptance_rate and github_activity_score use -1 as null sentinel
    # oar = signals.get("offer_acceptance_rate", -1)
    github = signals.get("github_activity_score", -1)

    return {
        # Availability-related
        "open_to_work": signals.get("open_to_work_flag", False),
        "notice_period_days": signals.get("notice_period_days"),
        "recruiter_response_rate": signals.get("recruiter_response_rate", 0),
        "avg_response_time_hours": signals.get("avg_response_time_hours", 0),
        "willing_to_relocate": signals.get("willing_to_relocate", False),
        "last_active_date": signals.get("last_active_date"),

        # Activity-related
        "profile_views_received_30d": signals.get("profile_views_received_30d", 0),
        "applications_submitted_30d": signals.get("applications_submitted_30d", 0),
        "search_appearance_30d": signals.get("search_appearance_30d", 0),
        "saved_by_recruiters_30d": signals.get("saved_by_recruiters_30d", 0),

        # Engagement quality
        "interview_completion_rate": signals.get("interview_completion_rate"),
        "offer_acceptance_rate": signals.get("offer_acceptance_rate"),

        # Profile quality
        "profile_completeness_score": signals.get("profile_completeness_score"),


        # Technical activity
        "github_activity_score": github if github >= 0 else None,

        # Logistics
        # "willing_to_relocate":          signals.get("willing_to_relocate", False),
        "preferred_work_mode":          signals.get("preferred_work_mode"),
        "salary_min_lpa":               signals.get("expected_salary_range_inr_lpa", {}).get("min"),
        "salary_max_lpa":               signals.get("expected_salary_range_inr_lpa", {}).get("max"),
    }


# ─────────────────────────────────────────────
# MASTER EXTRACTION FUNCTION
# ─────────────────────────────────────────────

def extract_features(raw: dict) -> dict:
    """
    Input:  one raw candidate dict from JSON
    Output: flat feature dict for downstream steps
    """
    profile_features  = extract_profile(raw["profile"])
    career_features   = extract_career(raw.get("career_history", []))
    skill_features = extract_skills(
        raw.get("skills", []),
        raw.get("redrob_signals", {}).get("skill_assessment_scores", {})
    )
    education_features = extract_education(raw.get("education", []))
    signal_features   = extract_signals(raw.get("redrob_signals", {}))

    profile_features["candidate_id"] = raw["candidate_id"]

    return {
        **profile_features,
        **career_features,
        **skill_features,
        **education_features,
        **signal_features,
    }