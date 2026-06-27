import json
import time
from pathlib import Path

from Parsers.candidate_parser import extract_features
from candidateArchetype.classifier import detect_archetype
from rulesFilter.filter import apply_rules_filter, filter_summary
from consistencyChecker.consistency_checker import check_consistency
from featureEngineering.feature_engineering import build_feature_vector_batch
from collections import Counter
from embeddingSimilarity.embedding_similarity import run_embedding_similarity


BASE_DIR = Path(__file__).parent

INPUT_PATH = BASE_DIR / "sample_candidates.jsonl"
JD_PATH = BASE_DIR / "jd_features.json"

OUTPUT_PATH = (
    BASE_DIR
    / "output"
    / "pipeline_output.json"
)

SUMMARY_PATH = (
    BASE_DIR
    / "output"
    / "pipeline_summary.json"
)

CACHE_PATH = BASE_DIR / "output" / "candidate_embeddings.npy"


def load_candidates(file_path):
    """
    Load candidates from either a .json or .jsonl file.

    Returns:
        list[dict]
    """


    file_path = Path(file_path)

    with open(file_path, "r", encoding="utf-8") as f:

        if file_path.suffix.lower() == ".json":
            return json.load(f)

        elif file_path.suffix.lower() == ".jsonl":
            return [
                json.loads(line)
                for line in f
                if line.strip()
            ]

        else:
            raise ValueError(
                f"Unsupported file type: {file_path.suffix}. "
                "Expected .json or .jsonl"
            )

def main():

    start_time = time.perf_counter()
    # Load input files
    candidates = load_candidates(INPUT_PATH)

    with open(JD_PATH, "r", encoding="utf-8") as f:
        jd_features = json.load(f)

    print(f"Loaded {len(candidates)} candidates")


    # -----------------------------
    # Step 1 - Step 4
    # -----------------------------
    print("\n===== STEP 1 : Feature Extraction =====")
    print("===== STEP 2 : Archetype Detection =====")
    print("===== STEP 3 : Rules Filtering =====")
    print("===== STEP 4 : Consistency Checking =====")
    print("===== STEP 5 : Feature Engineering =====")
    print("===== STEP 6 : Embedding Similarity =====")

    filtered_candidates = []
    all_candidates_after_filter  = []
    

    step2_candidates = []

    for candidate in candidates:

        # Step 1: Feature Extraction
        extracted = extract_features(candidate)

        # Step 2: Archetype Detection
        archetype = detect_archetype(
            extracted,
            jd_features
        )
        extracted.update(archetype)

        # Save Step 2 output for analysis
        step2_candidates.append(extracted.copy())

        # Step 3
        extracted = apply_rules_filter(
            extracted,
            jd_features
        )
        all_candidates_after_filter.append(extracted)
        #from now we are using only filtered candidates reduce computation
        if extracted["passed_rules_filter"]:
            # Step 4 : Consistency Checking
            extracted = check_consistency(extracted)
            filtered_candidates.append(extracted)
        

    # Step 5 : Feature Engineering
    filtered_candidates = build_feature_vector_batch(filtered_candidates)

    # Step 6
    filtered_candidates = run_embedding_similarity(
        filtered_candidates,
        jd_path=str(JD_PATH),
        embeddings_cache=str(CACHE_PATH)
    )

    print("\nArchetype Distribution:")
    arch_dist = Counter(c["archetype"] for c in step2_candidates)

    for arch, count in arch_dist.most_common():
        print(f"{count:>7}  {arch}")
    summary = filter_summary(all_candidates_after_filter )
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)
    

    

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(filtered_candidates, f, indent=4, ensure_ascii=False)


    total_time = time.perf_counter() - start_time

    print("===================================")
    print("Pipeline Execution Complete")
    print("===================================")

    print(f"Total Candidates : {len(candidates)}")
    print(f"Passed           : {summary['passed']}")
    print(f"Rejected         : {summary['rejected']}")
    print(f"Pass Rate        : {summary['pass_rate']*100:.1f}%")
    print(f"Execution Time   : {total_time:.2f} seconds")

    print("\nRejection Breakdown:")
    for reason, count in summary["rejection_breakdown"].items():
        print(f"  {reason:<35} {count}")

    print(f"\nPipeline output saved to : {OUTPUT_PATH}")
    
    print(f"Summary saved to         : {SUMMARY_PATH}")


if __name__ == "__main__":
    main()