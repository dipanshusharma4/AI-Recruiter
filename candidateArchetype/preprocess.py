"""
preprocess.py

Builds a rich textual representation of every candidate.
This text will later be embedded using Sentence Transformers.
"""

from typing import Dict


def safe_get(candidate: Dict, key: str):
    """
    Safely fetch any field from candidate.
    Returns empty string if field doesn't exist.
    """
    value = candidate.get(key, "")

    if value is None:
        return ""

    return str(value)


def build_candidate_text(candidate: Dict):
    """
    Converts structured candidate information
    into one semantic document.
    """

    title = safe_get(candidate, "current_title")

    summary = safe_get(candidate, "summary_text")

    career = safe_get(candidate, "career_text")

    skills = safe_get(candidate, "skill_text")

    text = f"""
Current Job Title:
{title}

Professional Summary:
{summary}

Career History:
{career}

Skills:
{skills}
"""

    return text.strip()