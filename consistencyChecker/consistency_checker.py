import re
import string
from typing import Any

# ─────────────────────────────────────────────────────────────────────────────
# Module-level constants — compiled once, reused across all candidates
# ─────────────────────────────────────────────────────────────────────────────

# Translation table: replaces every ASCII punctuation character with a space.
# Keeps alphanumeric + whitespace so substring search stays reliable.
_PUNCT_TABLE: dict[int, int | None] = str.maketrans(
    string.punctuation, " " * len(string.punctuation)
)

# Pre-compiled regex cache: maps normalised skill token → compiled pattern.
# Used only for very short (≤ 2 char) skill names that need word-boundary
# matching to avoid spurious substring hits (e.g. "R" inside "framework").
_BOUNDARY_PATTERN_CACHE: dict[str, re.Pattern] = {}


def _get_boundary_pattern(token: str) -> re.Pattern:
    """Return a cached word-boundary regex for `token`."""
    try:
        return _BOUNDARY_PATTERN_CACHE[token]
    except KeyError:
        pat = re.compile(r"\b" + re.escape(token) + r"\b")
        _BOUNDARY_PATTERN_CACHE[token] = pat
        return pat


def _normalise(text: str) -> str:
    """Lowercase + replace punctuation with spaces, collapse runs of whitespace."""
    return text.lower().translate(_PUNCT_TABLE)


# ─────────────────────────────────────────────────────────────────────────────
# Core per-skill scoring
# ─────────────────────────────────────────────────────────────────────────────

def _score_skill(skill: dict, norm_career: str) -> float:
    """
    Return 1.0 if the skill is grounded in career text (or has a platform
    assessment score), 0.0 otherwise.

    Parameters
    ----------
    skill       : single skill dict with keys: name, proficiency_num,
                  assessment_score (may be None)
    norm_career : pre-normalised career_text for this candidate
    """
    # CRITICAL OVERRIDE: platform-verified assessment score → always grounded
    if skill.get("assessment_score") is not None:
        return 1.0

    norm_skill = _normalise(skill.get("name", ""))
    stripped = norm_skill.strip()
    if not stripped:
        # Empty skill name — treat as ungrounded
        return 0.0

    # Short tokens (≤ 2 chars, e.g. "R", "Go", "C#") need word boundaries
    # to avoid false positives; longer tokens use fast plain substring check.
    if len(stripped) <= 2:
        return 1.0 if _get_boundary_pattern(stripped).search(norm_career) else 0.0

    return 1.0 if stripped in norm_career else 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def check_consistency(candidate: dict) -> dict:
    """
    Annotate a single candidate dict in-place with consistency features and
    return it.

    Mutates `candidate` by:
      - Adding `history_alignment_score` and `is_ungrounded` to every entry
        in `extracted_skills`.
      - Adding top-level summary fields:
          ungrounded_skill_count, ungrounded_skill_ratio,
          grounded_relevant_skill_count

    Parameters
    ----------
    candidate : feature dict produced by candidate_parser.extract_features()

    Returns
    -------
    The same dict, mutated in-place (also returned for convenience in
    list-comprehension / pipeline patterns).
    """
    skills: list = candidate.get("extracted_skills", [])
    total: int = candidate.get("total_skill_count", len(skills))
    career_text: str = candidate.get("career_text", "")

    # Normalise career text ONCE per candidate — all skill checks reuse this
    norm_career: str = _normalise(career_text)

    ungrounded_count: int = 0
    grounded_count: int = 0

    for skill in skills:
        score = _score_skill(skill, norm_career)
        skill["history_alignment_score"] = score
        skill["is_ungrounded"] = score == 0.0

        if score == 0.0:
            ungrounded_count += 1
        else:
            grounded_count += 1

    safe_total = total if total > 0 else max(len(skills), 1)

    candidate["ungrounded_skill_count"]       = ungrounded_count
    candidate["ungrounded_skill_ratio"]       = round(ungrounded_count / safe_total, 4)
    candidate["grounded_relevant_skill_count"] = grounded_count

    return candidate


# def check_consistency_batch(candidates: list) -> list:
#     """
#     Run consistency checking over an entire list of candidate dicts.

#     Processes records sequentially in pure Python — no threads, no processes —
#     which is intentional: the GIL-free overhead of spawning threads/processes
#     would only help if the workload were CPU-bound across multiple cores, but
#     this function is intentionally I/O-light and memory-bound, so a simple
#     loop is fastest for the target machine.

#     Parameters
#     ----------
#     candidates : list of feature dicts (from candidate_parser or loaded from
#                  extracted_features.json)

#     Returns
#     -------
#     The same list, each dict mutated in-place.
#     """
#     for candidate in candidates:
#         check_consistency(candidate)
#     return candidates

