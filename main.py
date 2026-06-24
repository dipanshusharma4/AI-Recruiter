import json
from Parsers.candidate_parser import extract_features


import json
from Parsers.candidate_parser import extract_features


def main():
    with open("sample_candidates.json", "r", encoding="utf-8") as f:
        candidates = json.load(f)

    extracted_candidates = []

    for candidate in candidates:
        extracted = extract_features(candidate)
        extracted_candidates.append(extracted)

    # Save to JSON file
    with open("extracted_features.json", "w", encoding="utf-8") as f:
        json.dump(extracted_candidates, f, indent=4, ensure_ascii=False)

    print(f"Saved {len(extracted_candidates)} candidates to extracted_features.json")


if __name__ == "__main__":
    main()