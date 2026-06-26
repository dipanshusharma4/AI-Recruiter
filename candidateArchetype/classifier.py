"""
classifier.py

Step 2 - Archetype Detection

Uses weighted scoring based on:
1. Current Title
2. Skills
3. Career History
4. Professional Summary
"""

from .archetype_definitions import ARCHETYPE_DEFINITIONS
from .preprocess import build_candidate_text


# Heuristic Weights: The fundamental problem was that skills outscored career history.
# Rebalanced to make career history (8) the ground truth and skills (1) a weak signal.
TITLE_WEIGHT = 10
CAREER_WEIGHT = 8
SUMMARY_WEIGHT = 2
SKILL_WEIGHT = 1


def contains(text, keyword):
    if not text:
        return False
    return keyword.lower() in text.lower()


def score_field(text, keywords, weight):
    score = 0
    matched = []

    for keyword in keywords:
        if contains(text, keyword):
            score += weight
            matched.append(keyword)

    return score, matched


def score_archetype(candidate, definition):

    total_score = 0
    matched_signals = []

    title = candidate.get("current_title", "")
    skills = candidate.get("skill_text", "")
    career = candidate.get("career_text", "")
    summary = candidate.get("summary_text", "")

    # ---------- TITLE ----------
    score, matches = score_field(
        title,
        definition["title"],
        TITLE_WEIGHT
    )

    total_score += score
    matched_signals.extend(matches)

    # ---------- SKILLS ----------
    score, matches = score_field(
        skills,
        definition["skills"],
        SKILL_WEIGHT
    )

    total_score += score
    matched_signals.extend(matches)

    # ---------- CAREER ----------
    score, matches = score_field(
        career,
        definition["career"],
        CAREER_WEIGHT
    )

    total_score += score
    matched_signals.extend(matches)

    # ---------- SUMMARY ----------
    all_keywords = (
        definition["title"]
        + definition["skills"]
        + definition["career"]
    )

    score, matches = score_field(
        summary,
        all_keywords,
        SUMMARY_WEIGHT
    )

    total_score += score
    matched_signals.extend(matches)

    return total_score, list(set(matched_signals))


def detect_archetype(candidate, jd_features):

    scores = {}

    signals = {}

    for archetype, definition in ARCHETYPE_DEFINITIONS.items():

        score, matched = score_archetype(
            candidate,
            definition
        )

        scores[archetype] = score
        signals[archetype] = matched

    predicted = max(scores, key=scores.get)

    best_score = scores[predicted]

    total_score = sum(scores.values())

    confidence = 0

    if total_score > 0:
        confidence = round(best_score / total_score, 2)

    # This catches any remaining keyword stuffer edge cases without needing Step 4.
    if confidence < 0.45:
        predicted = "uncertain"

    return {

        "archetype": predicted,

        "archetype_confidence": confidence,

        "is_target_archetype":
            predicted == jd_features.get("target_archetype", ""),

        "archetype_signals":
            signals.get(predicted, []),

        # Useful for debugging and future ranking
        "archetype_scores":
            scores
    }