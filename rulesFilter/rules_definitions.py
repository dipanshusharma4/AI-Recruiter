"""
rules_definitions.py  —  Step 3: Rules Filtering
Configuration only. No logic here.

Each rule has:
    field            : candidate field(s) to check
    operator         : how to check it  (implemented in filter.py)
    value            : static value OR dotted key path into jd_features
    jd_driven        : True  → value is resolved from jd_features at runtime
                       False → value is used as-is
    rejection_reason : label written to the candidate if this rule fires
"""

RULES = [

    # ── 1. Archetype hard disqualifiers ───────────────────────────────────────
    # Archetypes that are completely unfit for this JD.
    {
        "field":            "archetype",
        "operator":         "in",
        "value":            ["off_domain", "cv_speech", "ml_researcher"],
        "jd_driven":        False,
        "rejection_reason": "disqualified_archetype",
    },

    # ── 2. Consulting-only career ─────────────────────────────────────────────
    # Every single role in career history was at a consulting / IT-services firm.
    {
        "field":            "consulting_only",
        "operator":         "is_true",
        "value":            None,
        "jd_driven":        False,
        "rejection_reason": "consulting_only_career",
    },

    # ── 3. Experience too low ─────────────────────────────────────────────────
    # Hard floor = jd_features["experience_range"]["min"] - 1
    # The -1 buffer avoids cutting borderline candidates.
    {
        "field":            "years_of_experience",
        "operator":         "less_than_jd_min",
        "value":            "experience_range.min",
        "jd_driven":        True,
        "rejection_reason": "experience_too_low",
    },

    # ── 4. Not in India and not willing to relocate ───────────────────────────
    # Both conditions must be true to reject.
    {
        "field":            ["in_india", "willing_to_relocate"],
        "operator":         "not_in_india_no_relocation",
        "value":            None,
        "jd_driven":        False,
        "rejection_reason": "not_in_india_no_relocation",
    },

    # ── 5. Completely inactive ────────────────────────────────────────────────
    # Not active for over a year AND not open to work.
    {
        "field":            ["last_active_date", "open_to_work"],
        "operator":         "completely_inactive",
        "value":            365,
        "jd_driven":        False,
        "rejection_reason": "completely_inactive",
    },

]
