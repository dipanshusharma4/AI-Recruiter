"""
filter.py  —  Step 3: Rules Filtering

Applies each rule from rules_definitions.py against every candidate.
ALL rules are checked — no short-circuit — so multiple violations
are captured and stored.

Output fields added per candidate:
    passed_rules_filter  bool         True = proceeds to Step 4
    rejection_reasons    list[str]    All rules that fired. Empty if passed.
    rejection_reason     str | None   Primary reason (first that fired). None if passed.
                                      Kept for backward compatibility with downstream steps.
"""

from datetime import datetime, date
from typing import Any

from .rules_definitions import RULES


# ─────────────────────────────────────────────────────────────────────────────
# JD value resolver
# ─────────────────────────────────────────────────────────────────────────────

def _resolve_jd_value(jd_features: dict, dotted_key: str) -> Any:
    node = jd_features
    for k in dotted_key.split("."):
        node = node[k]
    return node


# ─────────────────────────────────────────────────────────────────────────────
# Operator implementations
# ─────────────────────────────────────────────────────────────────────────────

def _op_less_than(candidate: dict, rule: dict, jd_features: dict) -> bool:

    if rule["jd_driven"]:
        value = _resolve_jd_value(jd_features, rule["value"])

        # Optional 1-year buffer for experience
        if rule["field"] == "years_of_experience":
            value -= 1
    else:
        value = rule["value"]

    return (candidate.get(rule["field"], 0) or 0) < value 


def _op_in(candidate: dict, rule: dict, jd_features: dict) -> bool:
    return candidate.get(rule["field"]) in rule["value"]


def _op_is_true(candidate: dict, rule: dict, jd_features: dict) -> bool:
    return bool(candidate.get(rule["field"]))


# def _op_less_than(candidate: dict, rule: dict, jd_features: dict) -> bool:
#     return (candidate.get(rule["field"], 0) or 0) < rule["value"]


def _op_not_in_india_no_relocation(candidate: dict, rule: dict, jd_features: dict) -> bool:
    return (
        not candidate.get("in_india", False)
        and not candidate.get("willing_to_relocate", False)
    )


def _op_completely_inactive(candidate: dict, rule: dict, jd_features: dict) -> bool:
    """Uses pre-computed days_inactive from Step 1 — no date parsing needed."""
    days = candidate.get("days_inactive", 0) or 0
    return days > rule["value"] and not candidate.get("open_to_work", False)


OPERATOR_MAP = {
    "in":                          _op_in,
    "is_true":                     _op_is_true,
    "less_than":                   _op_less_than,
    "not_in_india_no_relocation":  _op_not_in_india_no_relocation,
    "completely_inactive":         _op_completely_inactive,
}


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def apply_rules_filter(candidate: dict, jd_features: dict) -> dict:
    """
    Apply ALL rules to a single candidate.
    No short-circuit — every rule is checked so all violations are recorded.
    """
    fired_reasons = []

    for rule in RULES:
        operator_fn = OPERATOR_MAP[rule["operator"]]
        if operator_fn(candidate, rule, jd_features):
            fired_reasons.append(rule["rejection_reason"])

    if fired_reasons:
        candidate["passed_rules_filter"] = False
        candidate["rejection_reasons"]   = fired_reasons
        candidate["rejection_reason"]    = fired_reasons[0]   # primary reason
    else:
        candidate["passed_rules_filter"] = True
        candidate["rejection_reasons"]   = []
        candidate["rejection_reason"]    = None

    return candidate


def apply_rules_filter_batch(candidates: list, jd_features: dict) -> list:
    for candidate in candidates:
        apply_rules_filter(candidate, jd_features)
    return candidates


def filter_summary(candidates: list) -> dict:
    """Pass/fail counts and per-rule breakdown."""
    total    = len(candidates)
    passed   = sum(1 for c in candidates if c.get("passed_rules_filter"))
    rejected = total - passed

    # Count every rule that fired (not just the primary)
    reason_counts = {}
    for c in candidates:
        for reason in c.get("rejection_reasons", []):
            reason_counts[reason] = reason_counts.get(reason, 0) + 1

    # Candidates who triggered more than one rule
    multi_violation = [
        {
            "candidate_id":       c.get("candidate_id"),
            "current_title":      c.get("current_title"),
            "rejection_reasons":  c.get("rejection_reasons"),
        }
        for c in candidates
        if len(c.get("rejection_reasons", [])) > 1
    ]

    return {
        "total":               total,
        "passed":              passed,
        "rejected":            rejected,
        "pass_rate":           round(passed / total, 4) if total else 0.0,
        "rejection_breakdown": reason_counts,
        "multi_violation":     multi_violation,
    }