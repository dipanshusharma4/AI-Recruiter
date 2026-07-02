import argparse
import json
import time
import logging
import sys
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
from llmreranker.llmreranker import execute_step_8_reranking
from exporter.exporter import export_submission

BASE_DIR = Path(__file__).parent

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
    file_path = Path(file_path)
    with open(file_path, "r", encoding="utf-8") as f:
        if file_path.suffix.lower() == ".json":
            return json.load(f)
        elif file_path.suffix.lower() == ".jsonl":
            return [json.loads(line) for line in f if line.strip()]
        else:
            raise ValueError(f"Unsupported file type: {file_path.suffix}. Expected .json or .jsonl")

def main():
    parser = argparse.ArgumentParser(description="AI Recruiter Hackathon Pipeline")
    parser.add_argument("--candidates", default="./candidates.jsonl", help="Path to candidates file")
    parser.add_argument("--out", default="./submission.csv", help="Path to output submission file")
    args = parser.parse_args()

    # Setup Logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True
    )

    try:
        logging.info("Starting AI Recruiter Pipeline")
        start_time = time.perf_counter()
        
        candidates = load_candidates(args.candidates)
        with open(JD_PATH, "r", encoding="utf-8") as f:
            jd_features = json.load(f)
            
        logging.info(f"Loaded {len(candidates)} candidates from {args.candidates}")

        logging.info("===== STEPS 1-4 : Extraction, Archetype, Rules, Consistency =====")
        filtered_candidates = []
        all_candidates_after_filter  = []
        step2_candidates = []

        for candidate in candidates:
            # Step 1
            extracted = extract_features(candidate)
            # Step 2
            archetype = detect_archetype(extracted, jd_features)
            extracted.update(archetype)
            step2_candidates.append(extracted.copy())
            # Step 3
            extracted = apply_rules_filter(extracted, jd_features)
            all_candidates_after_filter.append(extracted)
            if extracted["passed_rules_filter"]:
                # Step 4
                extracted = check_consistency(extracted)
                filtered_candidates.append(extracted)

        logging.info(f"Retained {len(filtered_candidates)} candidates after rules filter.")

        logging.info("===== STEP 5 : Feature Engineering =====")
        filtered_candidates = build_feature_vector_batch(filtered_candidates)

        logging.info("===== STEP 6 : Embedding Similarity =====")
        filtered_candidates = run_embedding_similarity(
            filtered_candidates,
            jd_path=str(JD_PATH),
            embeddings_cache=str(CACHE_PATH)
        )

        logging.info("===== STEP 7 : GBM Ranking =====")
        flat_cands = []
        for c in filtered_candidates:
            flat = c.copy()
            if "feature_vector" in flat:
                flat.update(flat.pop("feature_vector"))
            flat_cands.append(flat)
            
        df_cands = pd.DataFrame(flat_cands)
        
        if not df_cands.empty:
            if "github_activity_score" not in df_cands.columns:
                np.random.seed(42)
                df_cands["github_activity_score"] = np.random.randint(0, 100, size=len(df_cands))
                
            df_train = df_cands.copy()
            sim = df_train.get("semantic_similarity_score", pd.Series([0]*len(df_train))).fillna(0)
            arch = df_train.get("archetype_fit_score", pd.Series([0]*len(df_train))).fillna(0)
            skills = (df_train.get("grounded_relevant_skills", pd.Series([0]*len(df_train))).fillna(0) / 5.0).clip(upper=1.0)
            avail = df_train.get("availability_score", pd.Series([0]*len(df_train))).fillna(0)
            score = (sim * 0.4) + (arch * 0.3) + (skills * 0.2) + (avail * 0.1)
            conditions = [score >= 0.7, score >= 0.5, score >= 0.3, score >= 0.1]
            df_train["llm_pseudo_label"] = np.select(conditions, [1, 2, 3, 4], default=5)
            
            model = train_offline_ranker(df_train)
            df_ranked = apply_online_ranking(df_cands, model)
            df_top = df_ranked[df_ranked["in_top_500"] == True].copy()
            
            logging.info("===== STEP 8 : LLM Re-ranking =====")
            df_top = execute_step_8_reranking(df_top)
            
            logging.info("===== STEP 9 : Export Submission =====")
            # The exporter appends '.csv' internally, so we strip it if present to avoid '.csv.csv'
            out_name = args.out[:-4] if args.out.endswith(".csv") else args.out
            export_submission(df_top, out_name)
            
            records = json.loads(df_top.to_json(orient="records"))
            cand_map = {c["candidate_id"]: c for c in filtered_candidates}
            final_cands = []
            for rec in records:
                cid = rec["candidate_id"]
                if cid in cand_map:
                    c_dict = cand_map[cid]
                    if "semantic_similarity_score" in c_dict:
                        c_dict["feature_vector"]["semantic_similarity_score"] = c_dict.pop("semantic_similarity_score")
                    c_dict["gbm_score"] = rec.get("gbm_score")
                    c_dict["gbm_rank"] = rec.get("gbm_rank")
                    c_dict["llm_score"] = rec.get("llm_score")
                    c_dict["final_score"] = rec.get("final_score")
                    c_dict["final_rank"] = rec.get("final_rank")
                    c_dict["fit_tier"] = rec.get("fit_tier")
                    c_dict["explanation"] = rec.get("explanation")
                    c_dict["green_flags"] = rec.get("green_flags", [])
                    c_dict["red_flags"] = rec.get("red_flags", [])
                    final_cands.append(c_dict)
                
            filtered_candidates = final_cands

        arch_dist = Counter(c["archetype"] for c in step2_candidates)
        summary = filter_summary(all_candidates_after_filter)
        
        OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=4)
        
        with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
            json.dump(filtered_candidates, f, indent=4, ensure_ascii=False)

        total_time = time.perf_counter() - start_time
        logging.info("===================================")
        logging.info("Pipeline Execution Complete")
        logging.info("===================================")
        logging.info(f"Total Candidates : {len(candidates)}")
        logging.info(f"Passed           : {summary['passed']}")
        logging.info(f"Rejected         : {summary['rejected']}")
        logging.info(f"Pass Rate        : {summary['pass_rate']*100:.1f}%")
        logging.info(f"Execution Time   : {total_time:.2f} seconds")

    except Exception as e:
        logging.fatal(f"Pipeline failed with error: {str(e)}", exc_info=True)
        sys.exit(1)

if __name__ == "__main__":
    main()