import json
import time
from pathlib import Path

import pandas as pd
import numpy as np

from Parsers.candidate_parser import extract_features
from candidateArchetype.classifier import detect_archetype
from rulesFilter.filter import apply_rules_filter, filter_summary
from consistencyChecker.consistency_checker import check_consistency
from featureEngineering.feature_engineering import build_feature_vector_batch
from collections import Counter
from embeddingSimilarity.embedding_similarity import run_embedding_similarity
from gbmRanking.ranker import train_offline_ranker, apply_online_ranking, NUMERIC_FEATURES
from explanationGeneration.pseudo_llm import finalize_recruiter_shortlist, export_submission


BASE_DIR = Path(__file__).parent

INPUT_PATH = BASE_DIR / "candidates.jsonl"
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
    print("===== STEP 7 : GBM Ranking =====")
    print("===== STEP 8 : LLM Re-ranking =====")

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

    print("===== STEP 7 : GBM Ranking =====")
    
    # 1. Flatten nested feature_vector so DataFrame can ingest columns
    flat_cands = []
    for c in filtered_candidates:
        flat = c.copy()
        if "feature_vector" in flat:
            flat.update(flat.pop("feature_vector"))
        flat_cands.append(flat)
        
    df_cands = pd.DataFrame(flat_cands)
    
    if not df_cands.empty:
        # 2. Ensure github_activity_score exists for tie breaking (mock if missing)
        if "github_activity_score" not in df_cands.columns:
            np.random.seed(42) # Deterministic fallback
            df_cands["github_activity_score"] = np.random.randint(0, 100, size=len(df_cands))
            
        # 3. Mock offline training to instantiate a booster for this run
        df_train = df_cands.copy()
        
        # Deterministic pseudo-labels based on key features for stable ranking
        sim = df_train.get("semantic_similarity_score", pd.Series([0]*len(df_train))).fillna(0)
        arch = df_train.get("archetype_fit_score", pd.Series([0]*len(df_train))).fillna(0)
        skills = (df_train.get("grounded_relevant_skills", pd.Series([0]*len(df_train))).fillna(0) / 5.0).clip(upper=1.0)
        avail = df_train.get("availability_score", pd.Series([0]*len(df_train))).fillna(0)
        
        score = (sim * 0.4) + (arch * 0.3) + (skills * 0.2) + (avail * 0.1)
        
        conditions = [score >= 0.7, score >= 0.5, score >= 0.3, score >= 0.1]
        df_train["llm_pseudo_label"] = np.select(conditions, [1, 2, 3, 4], default=5)
        
        model = train_offline_ranker(df_train)
        
        # 4. Apply Online Inference
        df_ranked = apply_online_ranking(df_cands, model)
        
        # 5. Isolate top 500 downstream
        df_top = df_ranked[df_ranked["in_top_500"] == True]

        print("===== STEPS 8 & 9 : LLM Re-ranking & Explanations =====")
        # Apply pseudo-LLM heuristic engine
        df_top = finalize_recruiter_shortlist(df_top)
        
        # 10. Export to submission CSV
        print("\n===== FINAL: Generating Hackathon Submission =====")
        export_submission(df_top, "team_jalebifafda")
        
        # 6. Repack by mapping scores back to original nested candidates
        #    This prevents data type corruption and feature dropping.
        records = json.loads(df_top.to_json(orient="records"))
        
        cand_map = {c["candidate_id"]: c for c in filtered_candidates}
        final_cands = []
        for rec in records:
            cid = rec["candidate_id"]
            if cid in cand_map:
                c_dict = cand_map[cid]
                # Move semantic_similarity_score into feature_vector if it's at the top level
                if "semantic_similarity_score" in c_dict:
                    c_dict["feature_vector"]["semantic_similarity_score"] = c_dict.pop("semantic_similarity_score")
                c_dict["gbm_score"] = rec["gbm_score"]
                c_dict["gbm_rank"] = rec["gbm_rank"]
                c_dict["llm_score"] = rec["llm_score"]
                c_dict["final_score"] = rec["final_score"]
                c_dict["final_rank"] = rec["final_rank"]
                c_dict["fit_tier"] = rec.get("fit_tier", "")
                c_dict["explanation"] = rec.get("explanation", "")
                c_dict["green_flags"] = rec.get("green_flags", [])
                c_dict["red_flags"] = rec.get("red_flags", [])
                
                # Cleanup any stale fields from previous steps if they exist
                for f in ["llm_rank", "llm_reasoning"]:
                    if f in c_dict:
                        del c_dict[f]
                        
                final_cands.append(c_dict)
            
        filtered_candidates = final_cands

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