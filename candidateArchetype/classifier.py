"""
classifier.py
Step 2 - Archetype Detection
 
Priority order:
  1. Hard title override  → off_domain titles always win, no scoring needed
  2. Title scoring        → highest weight, most reliable signal  
  3. Career + Skill scoring → tiebreaker for ambiguous titles
"""
 
from .archetype_definitions import ARCHETYPE_DEFINITIONS
 
TITLE_WEIGHT   = 5
SKILL_WEIGHT   = 2   # reduced from 3 — skills alone should not override title
CAREER_WEIGHT  = 3   # raised — career text is more reliable than skills list
SUMMARY_WEIGHT = 1
 
 
def contains(text: str, keyword: str) -> bool:
    if not text:
        return False
    return keyword.lower() in text.lower()
 
 
def score_field(text: str, keywords: list, weight: int) -> tuple:
    score, matched = 0, []
    for keyword in keywords:
        if contains(text, keyword):
            score += weight
            matched.append(keyword)
    return score, matched
 
 
def check_hard_title_override(title: str) -> bool:
    """
    Returns True if this title is in the hard override list.
    Hard override = off_domain no matter what skills are listed.
 
    Why this exists:
      A Project Manager who listed Pinecone and FAISS in their skills
      is still a Project Manager. Skill keywords should never be able
      to promote an off_domain title into search_ml_engineer.
      The scoring system cannot handle this — only a hard check can.
    """
    override_titles = ARCHETYPE_DEFINITIONS["off_domain"]["hard_title_override"]
    title_lower = title.lower()
    return any(t in title_lower for t in override_titles)
 
 
def score_archetype(candidate: dict, archetype: str, definition: dict) -> tuple:
    title   = candidate.get("current_title", "")
    skills  = candidate.get("skill_text", "")
    career  = candidate.get("career_text", "")
    summary = candidate.get("summary_text", "")
 
    total_score, matched_signals = 0, []
 
    # Title
    s, m = score_field(title, definition["title"], TITLE_WEIGHT)
    total_score += s
    matched_signals.extend(m)
 
    # Skills
    s, m = score_field(skills, definition["skills"], SKILL_WEIGHT)
    total_score += s
    matched_signals.extend(m)
 
    # Career
    s, m = score_field(career, definition["career"], CAREER_WEIGHT)
    total_score += s
    matched_signals.extend(m)
 
    # Summary — check all keywords from this archetype
    all_keywords = definition["title"] + definition["skills"] + definition["career"]
    s, m = score_field(summary, all_keywords, SUMMARY_WEIGHT)
    total_score += s
    matched_signals.extend(m)
 
    return total_score, list(set(matched_signals))
 
 
def detect_archetype(candidate: dict, jd_features: dict) -> dict:
 
    title = candidate.get("current_title", "")
 
    # ── Step 1: Hard title override ──────────────────────────────────────────
    # Check BEFORE any scoring. Off_domain titles always win.
    if check_hard_title_override(title):
        off_def = ARCHETYPE_DEFINITIONS["off_domain"]
        _, signals = score_archetype(candidate, "off_domain", off_def)
        return {
            "archetype":            "off_domain",
            "archetype_confidence": 1.0,   # certain — title is definitive
            "is_target_archetype":  False,
            "archetype_signals":    signals,
            "archetype_scores":     {"off_domain": 999, "others": "skipped"},
        }
 
    # ── Step 2: Score remaining archetypes ───────────────────────────────────
    scores, signals = {}, {}
 
    for archetype, definition in ARCHETYPE_DEFINITIONS.items():
        if archetype == "off_domain":
            # Still score off_domain for candidates who slipped past hard check
            # (e.g. ambiguous titles like "Manager" without a qualifier)
            score, matched = score_archetype(candidate, archetype, definition)
        else:
            score, matched = score_archetype(candidate, archetype, definition)
 
        scores[archetype] = score
        signals[archetype] = matched
 
    predicted   = max(scores, key=scores.get)
    best_score  = scores[predicted]
    total_score = sum(scores.values())
 
    confidence = round(best_score / total_score, 2) if total_score > 0 else 0.0
    # If generalist_ml and software_engineer are within 30% of each other,
    # prefer generalist_ml — an ML person with web skills is still an ML person
    if predicted == "software_engineer":
        ml_score   = scores.get("generalist_ml", 0)
        sw_score   = scores.get("software_engineer", 0)
        if ml_score > 0 and ml_score >= sw_score * 0.7:
            predicted = "generalist_ml"
            best_score = ml_score

    # Same for search_ml_engineer vs software_engineer
    if predicted == "software_engineer":
        search_score = scores.get("search_ml_engineer", 0)
        sw_score     = scores.get("software_engineer", 0)
        if search_score > 0 and search_score >= sw_score * 0.7:
            predicted = "search_ml_engineer"
            best_score = search_score
 
    return {
        "archetype":           predicted,
        "archetype_confidence": confidence,
        "is_target_archetype": predicted == jd_features.get("target_archetype"),
        "archetype_signals":   signals[predicted],
        "archetype_scores":    scores,
    }
 
 
# ── Test against the known problem candidates ─────────────────────────────────
if __name__ == "__main__":
    import json
 
    JD_FEATURES = {"target_archetype": "search_ml_engineer"}
 
    TEST_CASES = [
        {
            "candidate_id": "CAND_0000021",
            "current_title": "Project Manager",
            "skill_text": "Pinecone FAISS vector search vector database project management",
            "career_text": "Managed delivery of ML platform projects. Coordinated with engineers.",
            "summary_text": "Project manager with exposure to AI teams.",
        },
        {
            "candidate_id": "CAND_0000013",
            "current_title": "Civil Engineer",
            "skill_text": "React Flask Spring Boot",
            "career_text": "Structural analysis and design of buildings. Site management.",
            "summary_text": "Civil engineer with some web development skills.",
        },
        {
            "candidate_id": "CAND_0000031",
            "current_title": "Recommendation Systems Engineer",
            "skill_text": "Pinecone sentence transformers recommendation FAISS NLP",
            "career_text": "Trained and shipped ranking models using XGBoost. Built recommendation feed.",
            "summary_text": "ML engineer specialising in retrieval and ranking.",
        },
        {
            "candidate_id": "CAND_0000001",
            "current_title": "Backend Engineer",
            "skill_text": "Spark Airflow Kafka dbt SQL",
            "career_text": "Built streaming pipelines on Kafka. Managed Airflow DAGs for batch processing.",
            "summary_text": "Data engineering professional.",
        },
    ]
 
    print(f"{'ID':<16} {'Title':<38} {'Archetype':<22} {'Conf':<6} {'Override?'}")
    print("-" * 100)
    for c in TEST_CASES:
        result = detect_archetype(c, JD_FEATURES)
        override = "HARD OVERRIDE" if (result["archetype"] == "off_domain" and result["archetype_confidence"] == 1.0) else ""
        print(
            f"{c['candidate_id']:<16} "
            f"{c['current_title']:<38} "
            f"{result['archetype']:<22} "
            f"{result['archetype_confidence']:<6} "
            f"{override}"
        )