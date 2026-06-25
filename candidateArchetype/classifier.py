"""
classifier.py

Step 2 - Archetype Detection

Uses title, skills and career text to assign
an archetype to every candidate.
"""

from archetype_definitions import ARCHETYPES


# ------------------------------
# helper
# ------------------------------

def contains(text, keyword):
    return keyword.lower() in text.lower()


# ------------------------------
# score one archetype
# ------------------------------

def score_archetype(candidate, archetype):

    score = 0

    signals = []

    title = candidate.get("current_title", "")
    skills = candidate.get("skill_text", "")
    career = candidate.get("career_text", "")

    # ---------------- TITLE ----------------

    for word in archetype["title"]:

        if contains(title, word):

            score += 3

            signals.append(word)

    # ---------------- SKILLS ----------------

    for word in archetype["skills"]:

        if contains(skills, word):

            score += 2

            signals.append(word)

    # ---------------- CAREER ----------------

    for word in archetype["career"]:

        if contains(career, word):

            score += 2

            signals.append(word)

    return score, signals


# ------------------------------
# classify candidate
# ------------------------------

def detect_archetype(candidate, jd_features):

    archetype_scores = {}

    archetype_signals = {}

    total_score = 0

    # score every archetype

    for name, definition in ARCHETYPES.items():

        score, signals = score_archetype(candidate, definition)

        archetype_scores[name] = score

        archetype_signals[name] = signals

        total_score += score

    # winner

    predicted = max(archetype_scores, key=archetype_scores.get)

    winner_score = archetype_scores[predicted]

    # confidence

    if total_score == 0:

        confidence = 0

    else:

        confidence = round(winner_score / total_score, 2)

    # compare with jd

    is_target = predicted == jd_features["target_archetype"]

    return {

        "archetype": predicted,

        "archetype_confidence": confidence,

        "is_target_archetype": is_target,

        "archetype_signals": archetype_signals[predicted]

    }