"""
main.py  —  Step 3: Rules Filtering

Reads Step 2 output, applies hard disqualifier rules,
saves step3_output.json with passed_rules_filter and rejection_reason
added to every candidate.

Usage:
    cd AI-Recruiter
    python rulesFilter/main.py
"""

import json
import sys
import os
from pathlib import Path

# ── Make sure filter.py and rules_definitions.py are importable ──────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from filter import apply_rules_filter_batch, filter_summary


# ─────────────────────────────────────────────────────────────────────────────
# Paths  (everything relative to the AI-Recruiter root)
# ─────────────────────────────────────────────────────────────────────────────

ROOT = Path(__file__).resolve().parent.parent

STEP2_OUTPUT  = ROOT / "candidateArchetype" / "output" / "step2_output.json"
JD_FEATURES   = ROOT / "jd_features.json"
OUTPUT_DIR    = ROOT / "rulesFilter" / "output"
OUTPUT_FILE   = OUTPUT_DIR / "step3_output.json"


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_json(path: Path) -> dict | list:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():

    # 1. Load inputs
    print(f"Loading candidates from : {STEP2_OUTPUT}")
    candidates  = load_json(STEP2_OUTPUT)
    jd_features = load_json(JD_FEATURES)
    print(f"Loaded {len(candidates)} candidates\n")

    # 2. Apply rules
    # 2. Apply rules
    candidates = apply_rules_filter_batch(candidates, jd_features)

    SUMMARY_FILE = OUTPUT_DIR / "step3_summary.json"

    # 3. Summarise
    summary = filter_summary(candidates)
    save_json(summary, SUMMARY_FILE)

    # 4. Save output
    save_json(candidates, OUTPUT_FILE)

    # 5. Print report
    print("=" * 45)
    print("  Step 3 — Rules Filtering Complete")
    print("=" * 45)
    print(f"  Candidates Processed : {summary['total']}")
    print(f"  Passed               : {summary['passed']}")
    print(f"  Rejected             : {summary['rejected']}")
    print(f"  Pass Rate            : {summary['pass_rate'] * 100:.1f}%")
    print()
    if summary["rejection_breakdown"]:
        print("  Rejection Breakdown:")
        for reason, count in summary["rejection_breakdown"].items():
            print(f"    {reason:<40} {count}")
    print()
    print(f"  Output saved to : {OUTPUT_FILE}")
    print("=" * 45)


if __name__ == "__main__":
    main()