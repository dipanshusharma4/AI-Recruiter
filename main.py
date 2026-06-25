import json
import time

from Parsers.candidate_parser import extract_features
from Parsers.consistency_checker import check_consistency_batch


def main():
    # Step 1 / Step 2: Feature Extraction
    print("Step 1/2 — Feature Extraction...")
    with open("sample_candidates.json", "r", encoding="utf-8") as f:
        candidates = json.load(f)

    t0 = time.perf_counter()
    extracted_candidates = [extract_features(c) for c in candidates]
    extraction_ms = (time.perf_counter() - t0) * 1000
    print(f"  Extracted {len(extracted_candidates):,} candidates in {extraction_ms:.1f} ms")

    # Save raw extracted features (pre-consistency-check snapshot)
    with open("extracted_features.json", "w", encoding="utf-8") as f:
        json.dump(extracted_candidates, f, indent=4, ensure_ascii=False)
    print(f"  Saved raw features -> extracted_features.json")

    # Step 4: Consistency Checking 
    print("\nStep 4 — Consistency Checking...")
    t1 = time.perf_counter()
    check_consistency_batch(extracted_candidates)   # mutates in-place
    consistency_ms = (time.perf_counter() - t1) * 1000
    per_candidate_ms = consistency_ms / len(extracted_candidates) if extracted_candidates else 0

    print(f"  Processed {len(extracted_candidates):,} candidates in {consistency_ms:.1f} ms")
    print(f"  Per-candidate: {per_candidate_ms:.4f} ms  (budget: < 0.50 ms)")
    if per_candidate_ms < 0.5:
        print("  [PASS] Within performance budget.")
    else:
        print("  [WARN] Exceeds 0.5 ms per-candidate budget — investigate bottleneck.")

    # Save post-consistency annotated features
    with open("extracted_features.json", "w", encoding="utf-8") as f:
        json.dump(extracted_candidates, f, indent=4, ensure_ascii=False)
    print(f"  Saved annotated features -> extracted_features.json")

    # Pipeline summary 
    total_ms = extraction_ms + consistency_ms
    print(f"\nPipeline complete. Total time: {total_ms:.1f} ms")


if __name__ == "__main__":
    main()
