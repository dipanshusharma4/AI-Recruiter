"""
STEP 5 — Feature Engineering
==============================
Converts the enriched candidate dict (after Steps 1-4) into a
flat numeric feature vector for the GBM ranker.

All features must be:
  - Numeric (int or float)
  - Bounded (no unbounded values that would dominate GBM splits)
  - None-safe (nulls filled with sensible defaults)

Input:  filtered candidates from Step 3 + consistency scores from Step 4
Output: same list with feature_vector dict added per candidate
        + a feature matrix CSV for direct GBM training

Run:
    python feature_engineering.py
"""

import json
import csv
from pathlib import Path


# ─────────────────────────────────────────────
# JD CONSTANTS (from jd.json)
# Used to compute JD-relative features
# ─────────────────────────────────────────────

JD_EXP_MIN           = 5
JD_EXP_MAX           = 9
JD_NOTICE_PREFERENCE = 30    # days

ARCHETYPE_SCORE_MAP = {
    # How much does each archetype contribute to JD fit?
    # search_ml_engineer = 1.0 (target)
    # data_engineer = 0.5 (adjacent, has relevant infra skills)
    # generalist_ml = 0.4 (some ML, no search depth)
    # software_engineer = 0.1 (passes filter but not a fit)
    # others = 0.0 (shouldn't reach here but defensive)
    "search_ml_engineer": 1.0,
    "data_engineer":       0.5,
    "generalist_ml":       0.4,
    "software_engineer":   0.1,
    "ml_researcher":       0.0,
    "cv_speech":           0.0,
    "off_domain":          0.0,
}


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def safe(value, default=0.0):
    """Return value if not None, else default."""
    return value if value is not None else default


def clamp(value, lo, hi):
    """Clamp value to [lo, hi] range."""
    return max(lo, min(hi, value))


def bool_to_int(value) -> int:
    return 1 if value else 0


def notice_score(days) -> float:
    """
    Convert notice period days → 0-1 score.
    JD prefers < 30 days. 120+ days is a significant negative.

    30  days → 1.0
    60  days → 0.6
    90  days → 0.3
    120 days → 0.1
    """
    if days is None:
        return 0.3     # unknown = assume mid
    if days <= 30:
        return 1.0
    if days <= 60:
        return 0.6
    if days <= 90:
        return 0.3
    return 0.1


def response_time_score(hours) -> float:
    """
    Convert avg response time → 0-1 score.
    Lower hours = more responsive = better.
    Cap at 200h (beyond that it's effectively unresponsive).
    """
    hours = safe(hours, 200)
    return round(clamp(1.0 - (hours / 200), 0.0, 1.0), 3)


def availability_score(candidate: dict) -> float:
    """
    Composite availability score from behavioral signals.
    Weights match JD's behavioral_importance.

    Components:
      open_to_work          0.30  — explicit signal, highest weight
      recruiter_response    0.25  — are they actually engaging?
      notice_score          0.20  — can they join quickly?
      response_time         0.15  — are they responsive?
      interview_completion  0.10  — do they follow through?
    """
    otw    = 1.0 if candidate.get("open_to_work") else 0.2
    rrr    = clamp(safe(candidate.get("recruiter_response_rate"), 0.0), 0, 1)
    ns     = notice_score(candidate.get("notice_period_days"))
    rts    = response_time_score(candidate.get("avg_response_time_hours"))
    icr    = clamp(safe(candidate.get("interview_completion_rate"), 0.5), 0, 1)

    return round(
        0.30 * otw +
        0.25 * rrr +
        0.20 * ns  +
        0.15 * rts +
        0.10 * icr,
        4
    )


# ─────────────────────────────────────────────
# FEATURE GROUPS
# Each function returns a flat dict of numeric features.
# ─────────────────────────────────────────────

def experience_features(c: dict) -> dict:
    yoe = safe(c.get("years_of_experience"), 0)
    return {
        # Raw experience
        "yoe":              clamp(yoe, 0, 30),

        # Is YoE in the JD's preferred band (5-9)?
        "yoe_in_band":      bool_to_int(JD_EXP_MIN <= yoe <= JD_EXP_MAX),

        # How far below JD min (negative = under-experienced)
        # 0 if at or above minimum
        "yoe_gap":          clamp(yoe - JD_EXP_MIN, -5, 5),
    }


def career_features(c: dict) -> dict:
    return {
        # Product company exposure (higher = better for this JD)
        "product_ratio":        clamp(safe(c.get("product_ratio"), 0), 0, 1),
        "product_years":        clamp(safe(c.get("product_years"), 0), 0, 20),

        # Job stability (lower avg tenure = hopper)
        "avg_tenure_months":    clamp(safe(c.get("avg_tenure_months"), 0), 0, 72),
        "is_title_hopper":      bool_to_int(c.get("is_title_hopper")),

        # Consulting-only career is a soft negative (hard cases caught by rules)
        "consulting_only":      bool_to_int(c.get("consulting_only")),
        "consulting_months":    clamp(safe(c.get("consulting_months"), 0), 0, 120),
    }


def archetype_features(c: dict) -> dict:
    archetype   = c.get("archetype", "off_domain")
    confidence  = safe(c.get("archetype_confidence"), 0)
    raw_scores  = c.get("archetype_scores", {})

    # Archetype fit score — how aligned is this archetype with the JD target
    archetype_fit = ARCHETYPE_SCORE_MAP.get(archetype, 0.0)

    # Raw archetype scores normalized by total
    # These let GBM see "how close was this to being a search_ml_engineer"
    total_score = sum(raw_scores.values()) or 1
    return {
        "is_target_archetype":         bool_to_int(c.get("is_target_archetype")),
        "archetype_fit_score":         archetype_fit,
        "archetype_confidence":        clamp(confidence, 0, 1),

        # Normalized per-archetype scores — GBM can learn from these directly
        "score_search_ml":  round(raw_scores.get("search_ml_engineer", 0) / total_score, 4),
        "score_data_eng":   round(raw_scores.get("data_engineer", 0) / total_score, 4),
        "score_generalist": round(raw_scores.get("generalist_ml", 0) / total_score, 4),
        "score_software":   round(raw_scores.get("software_engineer", 0) / total_score, 4),
    }


def skill_features(c: dict) -> dict:
    total       = safe(c.get("total_skill_count"), 0)
    grounded    = safe(c.get("grounded_relevant_skill_count"), 0)
    ungrounded_ratio = safe(c.get("ungrounded_skill_ratio"), 1.0)
    avg_assess  = c.get("avg_assessment_score")     # None if no assessments

    return {
        # How many relevant skills actually show up in career history
        "grounded_relevant_skills":  clamp(grounded, 0, 20),

        # Ratio of claimed-but-ungrounded skills (1.0 = all skills are padding)
        "ungrounded_skill_ratio":    clamp(ungrounded_ratio, 0, 1),

        # Total skills listed (weak signal — padding common)
        "total_skill_count":         clamp(total, 0, 50),

        # Platform-verified assessment score (0-100). 0 if no assessment.
        # has_assessment is a separate feature so GBM knows 0 means "not taken"
        "avg_assessment_score":      clamp(safe(avg_assess, 0), 0, 100),
        "has_assessment":            bool_to_int(avg_assess is not None),
    }


def behavioral_features(c: dict) -> dict:
    oar    = c.get("offer_acceptance_rate")    # can be null or -1 sentinel
    github = c.get("github_activity_score")    # can be null or -1 sentinel

    # Normalize offer_acceptance_rate: null/-1 → 0.5 (neutral assumption)
    if oar is None or oar == -1:
        oar_val, oar_known = 0.5, 0
    else:
        oar_val, oar_known = clamp(oar, 0, 1), 1

    # github: null → 0, -1 → 0 (no GitHub linked = no signal)
    github_val = clamp(safe(github, 0), 0, 100) if (github and github >= 0) else 0

    return {
        # Composite availability — most important behavioral feature
        "availability_score":         availability_score(c),

        # Raw components (GBM can learn their individual weights)
        "open_to_work":               bool_to_int(c.get("open_to_work")),
        "notice_score":               notice_score(c.get("notice_period_days")),
        "recruiter_response_rate":    clamp(safe(c.get("recruiter_response_rate"), 0), 0, 1),
        "response_time_score":        response_time_score(c.get("avg_response_time_hours")),
        "interview_completion_rate":  clamp(safe(c.get("interview_completion_rate"), 0.5), 0, 1),

        # Engagement quality signals
        "offer_acceptance_rate":      oar_val,
        "offer_acceptance_known":     oar_known,   # GBM needs to know if it was null
        "github_activity_score":      github_val,

        # Profile quality
        "profile_completeness":       clamp(safe(c.get("profile_completeness_score"), 0), 0, 100),
    }


def location_features(c: dict) -> dict:
    return {
        "in_preferred_location": bool_to_int(c.get("in_preferred_location")),
        "willing_to_relocate":   bool_to_int(c.get("willing_to_relocate")),

        # Combined: in preferred location OR willing to move there
        "location_fit":          bool_to_int(
                                     c.get("in_preferred_location") or
                                     c.get("willing_to_relocate")
                                 ),
    }


def education_features(c: dict) -> dict:
    return {
        # tier_1=4, tier_2=3, tier_3=2, tier_4=1, unknown=0
        "education_tier": safe(c.get("highest_tier"), 0),
    }


# ─────────────────────────────────────────────
# MASTER FUNCTION
# ─────────────────────────────────────────────

# Ordered list of feature names — must match what build_feature_vector returns
FEATURE_NAMES = [
    # Experience
    "yoe", "yoe_in_band", "yoe_gap",
    # Career
    "product_ratio", "product_years", "avg_tenure_months",
    "is_title_hopper", "consulting_only", "consulting_months",
    # Archetype
    "is_target_archetype", "archetype_fit_score", "archetype_confidence",
    "score_search_ml", "score_data_eng", "score_generalist", "score_software",
    # Skills
    "grounded_relevant_skills", "ungrounded_skill_ratio", "total_skill_count",
    "avg_assessment_score", "has_assessment",
    # Behavioral
    "availability_score", "open_to_work", "notice_score",
    "recruiter_response_rate", "response_time_score",
    "interview_completion_rate", "offer_acceptance_rate",
    "offer_acceptance_known", "github_activity_score", "profile_completeness",
    # Location
    "in_preferred_location", "willing_to_relocate", "location_fit",
    # Education
    "education_tier",
]


def build_feature_vector(candidate: dict) -> dict:
    """
    Combine all feature groups into one flat numeric dict.
    This is the direct input to the GBM ranker.
    """
    vector = {}
    vector.update(experience_features(candidate))
    vector.update(career_features(candidate))
    vector.update(archetype_features(candidate))
    vector.update(skill_features(candidate))
    vector.update(behavioral_features(candidate))
    vector.update(location_features(candidate))
    vector.update(education_features(candidate))
    return vector


def build_feature_vector_batch(candidates: list) -> list:
    """Add feature_vector to each candidate. Returns same list."""
    for c in candidates:
        c["feature_vector"] = build_feature_vector(c)
    return candidates


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    INPUT_PATH   = Path("/mnt/user-data/outputs/step3_filtered.json")
    OUTPUT_JSON  = Path("/mnt/user-data/outputs/step5_features.json")
    OUTPUT_CSV   = Path("/mnt/user-data/outputs/step5_feature_matrix.csv")

    candidates = json.load(open(INPUT_PATH))
    passed = [c for c in candidates if c.get("passed_rules_filter")]
    print(f"Building feature vectors for {len(passed)} candidates...")

    passed = build_feature_vector_batch(passed)

    # Save enriched JSON
    with open(OUTPUT_JSON, "w") as f:
        json.dump(passed, f, indent=2)

    # Save feature matrix CSV for GBM training
    # Each row = one candidate, columns = features
    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["candidate_id"] + FEATURE_NAMES)
        writer.writeheader()
        for c in passed:
            row = {"candidate_id": c["candidate_id"]}
            row.update(c["feature_vector"])
            writer.writerow(row)

    print(f"Saved JSON  → {OUTPUT_JSON}")
    print(f"Saved CSV   → {OUTPUT_CSV}")

    # ── Sanity check on sample candidate ──────────────────────────────────
    sample = next((c for c in passed if c["candidate_id"] == "CAND_0099999"), passed[0])
    fv = sample["feature_vector"]

    print(f"\n{'='*55}")
    print(f"FEATURE VECTOR — {sample['candidate_id']} ({sample['current_title']})")
    print(f"{'='*55}")

    groups = {
        "Experience":  ["yoe", "yoe_in_band", "yoe_gap"],
        "Career":      ["product_ratio", "product_years", "avg_tenure_months",
                        "is_title_hopper", "consulting_only"],
        "Archetype":   ["is_target_archetype", "archetype_fit_score",
                        "archetype_confidence", "score_search_ml", "score_software"],
        "Skills":      ["grounded_relevant_skills", "ungrounded_skill_ratio",
                        "avg_assessment_score", "has_assessment"],
        "Behavioral":  ["availability_score", "open_to_work", "notice_score",
                        "recruiter_response_rate", "interview_completion_rate"],
        "Location":    ["in_preferred_location", "willing_to_relocate", "location_fit"],
        "Education":   ["education_tier"],
    }

    for group, features in groups.items():
        print(f"\n  {group}")
        for feat in features:
            val = fv.get(feat, "MISSING")
            print(f"    {feat:<30}  {val}")

    print(f"\n  Total features: {len(FEATURE_NAMES)}")
    print(f"\n{'='*55}")
    print("EXPECTED GBM SCORE: LOW")
    print("Reasons:")
    print(f"  archetype_fit_score = {fv['archetype_fit_score']}  (software_engineer, not target)")
    print(f"  grounded_relevant   = {fv['grounded_relevant_skills']}  (zero relevant skills in career)")
    print(f"  ungrounded_ratio    = {fv['ungrounded_skill_ratio']}  (all skills ungrounded)")
    print(f"  notice_score        = {fv['notice_score']}  (120 days notice)")
    print(f"  location_fit        = {fv['location_fit']}  (Bhubaneswar, no relocation)")
