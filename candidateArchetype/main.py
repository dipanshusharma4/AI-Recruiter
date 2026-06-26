"""
main.py

Step 2 - Candidate Archetype Detection

Pipeline:

Extracted Features
        ↓
Detect Archetype
        ↓
Append Results
        ↓
Save step2_output.json
"""

import json
from pathlib import Path

from .classifier import detect_archetype


# ----------------------------
# Paths
# ----------------------------

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

EXTRACTED_FEATURES_PATH = BASE_DIR / "extracted_features.json"

JD_FEATURES_PATH = BASE_DIR / "jd_features.json"

OUTPUT_PATH = BASE_DIR / "candidateArchetype" / "output" / "step2_output.json"


# ----------------------------
# Load JSON
# ----------------------------

def load_json(path):

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ----------------------------
# Save JSON
# ----------------------------

def save_json(data, path):

    with open(path, "w", encoding="utf-8") as f:

        json.dump(
            data,
            f,
            indent=4,
            ensure_ascii=False
        )


# ----------------------------
# Main
# ----------------------------

def main():

    candidates = load_json(EXTRACTED_FEATURES_PATH)

    jd_features = load_json(JD_FEATURES_PATH)

    output = []

    print(f"Loaded {len(candidates)} candidates")

    for candidate in candidates:

        archetype = detect_archetype(
            candidate,
            jd_features
        )

        candidate.update(archetype)

        output.append(candidate)

    save_json(
        output,
        OUTPUT_PATH
    )

    print()

    print("===================================")

    print("Step 2 Completed Successfully")

    print(f"Candidates Processed : {len(output)}")

    print(f"Output Saved : {OUTPUT_PATH}")

    print("===================================")


if __name__ == "__main__":

    main()