"""
filter.py  —  Step 3: Rules Filtering

Applies each rule from rules_definitions.py against every candidate.
First rule that fires rejects the candidate and stops (short-circuit).

Output fields added per candidate:
    passed_rules_filter  bool        True = proceeds to Step 4
    rejection_reason     str | None  Rule label that fired. None if passed.
"""

from datetime import datetime, date
from typing import Any

from rules_definitions import RULES


# ─────────────────────────────────────────────────────────────────────────────
# JD value resolver  (handles dotted key paths like "experience_range.min")
# ─────────────────────────────────────────────────────────────────────────────

def _resolve_jd_value(jd_features: dict, dotted_key: str) -> Any:
    node = jd_features
    for k in dotted_key.split("."):
        node = node[k]
    return node


# ─────────────────────────────────────────────────────────────────────────────
# Operator implementations
# ─────────────────────────────────────────────────────────────────────────────

def _op_in(candidate: dict, rule: dict, jd_features: dict) -> bool:
    """Fires when candidate[field] is in rule['value'] list."""
    return candidate.get(rule["field"]) in rule["value"]


def _op_is_true(candidate: dict, rule: dict, jd_features: dict) -> bool:
    """Fires when candidate[field] is truthy."""
    return bool(candidate.get(rule["field"]))


def _op_less_than_jd_min(candidate: dict, rule: dict, jd_features: dict) -> bool:
    """Fires when years_of_experience < (jd_min - 1). Buffer avoids cutting borderline candidates."""
    jd_min     = _resolve_jd_value(jd_features, rule["value"])
    hard_floor = max(0, jd_min - 1)
    yoe        = candidate.get(rule["field"], 0) or 0
    return yoe < hard_floor


def _op_not_in_india_no_relocation(candidate: dict, rule: dict, jd_features: dict) -> bool:
    """Fires when candidate is NOT in India AND is NOT willing to relocate."""
    return (not candidate.get("in_india", False)) and (not candidate.get("willing_to_relocate", False))


def _op_completely_inactive(candidate: dict, rule: dict, jd_features: dict) -> bool:
    """Fires when days since last_active_date > threshold AND open_to_work is False."""
    raw_date = candidate.get("last_active_date")
    if not raw_date:
        return False
    try:
        last_active   = datetime.strptime(raw_date, "%Y-%m-%d").date()
        days_inactive = (date.today() - last_active).days
    except (ValueError, TypeError):
        return False
    return days_inactive > rule["value"] and not candidate.get("open_to_work", False)


# ─────────────────────────────────────────────────────────────────────────────
# Operator registry — add new operators here
# ─────────────────────────────────────────────────────────────────────────────

OPERATOR_MAP = {
    "in":                           _op_in,
    "is_true":                      _op_is_true,
    "less_than_jd_min":             _op_less_than_jd_min,
    "not_in_india_no_relocation":   _op_not_in_india_no_relocation,
    "completely_inactive":          _op_completely_inactive,
}


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def apply_rules_filter(candidate: dict, jd_features: dict) -> dict:
    """Apply all rules to a single candidate. First rule that fires rejects. Mutates in-place."""
    for rule in RULES:
        fired = OPERATOR_MAP[rule["operator"]](candidate, rule, jd_features)
        if fired:
            candidate["passed_rules_filter"] = False
            candidate["rejection_reason"]    = rule["rejection_reason"]
            return candidate

    candidate["passed_rules_filter"] = True
    candidate["rejection_reason"]    = None
    return candidate


def apply_rules_filter_batch(candidates: list, jd_features: dict) -> list:
    """Run rules filtering over an entire list of candidates."""
    for candidate in candidates:
        apply_rules_filter(candidate, jd_features)
    return candidates


def filter_summary(candidates: list) -> dict:
    """Return pass/fail counts and per-rule breakdown for logging."""
    total    = len(candidates)
    passed   = sum(1 for c in candidates if c.get("passed_rules_filter"))
    rejected = total - passed

    reason_counts = {}
    for c in candidates:
        reason = c.get("rejection_reason")
        if reason:
            reason_counts[reason] = reason_counts.get(reason, 0) + 1

    return {
        "total":               total,
        "passed":              passed,
        "rejected":            rejected,
        "pass_rate":           round(passed / total, 4) if total else 0.0,
        "rejection_breakdown": reason_counts,
    }