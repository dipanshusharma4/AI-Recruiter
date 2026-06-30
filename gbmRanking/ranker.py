"""
STEP 7: GBM Ranking
===================
This module trains an offline LightGBM model using pseudo-labels,
and applies it online to rank candidates and extract the top 500
for downstream processing.
"""

import pandas as pd
# pyrefly: ignore [missing-import]
import lightgbm as lgb

# 36 numeric features from Step 5 (Feature Engineering) and Step 6 (Embedding Similarity)
NUMERIC_FEATURES = [
    # Experience
    "yoe", "yoe_in_band", "yoe_gap",
    # Career
    "product_ratio", "product_years", "avg_tenure_months",
    "is_title_hopper", "consulting_only", "consulting_months",
    # Archetype
    "is_target_archetype", "archetype_fit_score", "archetype_confidence",
    "score_search_ml", "score_data_eng", "score_generalist", "score_software",
    # Skills
    "grounded_relevant_skills", "ungrounded_skill_ratio", "total_skill_count",
    "avg_assessment_score", "has_assessment",
    # Behavioral
    "availability_score", "open_to_work", "notice_score",
    "recruiter_response_rate", "response_time_score",
    "interview_completion_rate", "offer_acceptance_rate",
    "offer_acceptance_known", "github_activity_score", "profile_completeness",
    # Location
    "in_preferred_location", "willing_to_relocate", "location_fit",
    # Education
    "education_tier",
    # Step 6
    "semantic_similarity_score"
]

def train_offline_ranker(df_train: pd.DataFrame) -> lgb.Booster:
    """
    Train an offline LightGBM ranker using pseudo-labels via the lambdarank objective.
    
    Args:
        df_train (pd.DataFrame): Training data containing NUMERIC_FEATURES and 'llm_pseudo_label'.
        
    Returns:
        lgb.Booster: The trained LightGBM booster model.
    """
    missing_cols = [col for col in NUMERIC_FEATURES if col not in df_train.columns]
    if missing_cols:
        raise ValueError(f"Missing required numeric features for training: {missing_cols}")
        
    if "llm_pseudo_label" not in df_train.columns:
        raise ValueError("Training data must contain an 'llm_pseudo_label' column.")
        
    # Isolate features, filling NaNs with 0
    X_train = df_train[NUMERIC_FEATURES].fillna(0)
    
    # Invert 1-5 scale to 5-1 so higher target values represent better relevance
    # (LightGBM lambdarank optimizes for higher targets)
    y_train = 6 - df_train["llm_pseudo_label"]
    
    # Create group array (all candidates belong to a single query group)
    # LightGBM lambdarank has a hard limit of 10,000 items per query group.
    # We split into pseudo-groups of size 10,000 to bypass this limitation.
    n_samples = len(df_train)
    max_group_size = 10000
    group = [max_group_size] * (n_samples // max_group_size)
    if n_samples % max_group_size > 0:
        group.append(n_samples % max_group_size)
    
    # Construct LightGBM Dataset for LambdaRank
    train_data = lgb.Dataset(X_train, label=y_train, group=group)
    
    # LambdaRank parameters
    params = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "learning_rate": 0.05,
        "max_depth": 6,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1
    }
    
    # Train the model
    booster = lgb.train(params, train_data, num_boost_round=150)
    return booster


def apply_online_ranking(df_candidates: pd.DataFrame, model: lgb.Booster) -> pd.DataFrame:
    """
    Score candidates using the trained model, rank them, and isolate the top 500.
    
    Args:
        df_candidates (pd.DataFrame): Incoming candidates containing NUMERIC_FEATURES, 
                                      'github_activity_score', and 'candidate_id'.
        model (lgb.Booster): Trained LightGBM model.
        
    Returns:
        pd.DataFrame: The candidates sorted by 'gbm_rank' ascending, with 'gbm_score', 
                      'gbm_rank', and 'in_top_500' columns added.
    """
    missing_cols = [col for col in NUMERIC_FEATURES if col not in df_candidates.columns]
    if missing_cols:
        raise ValueError(f"Missing required numeric features for inference: {missing_cols}")
        
    for col in ["github_activity_score", "candidate_id"]:
        if col not in df_candidates.columns:
            raise ValueError(f"Missing required column for tie-breaking: {col}")
    
    # Extract feature matrix (relying on LightGBM's native missing-value handling)
    X_infer = df_candidates[NUMERIC_FEATURES]
    
    # Predict raw GBM scores
    scores = model.predict(X_infer)
    
    # Mutate a copy of the dataframe
    df_scored = df_candidates.copy()
    df_scored["gbm_score"] = scores
    
    # Sort for tie-breaking: gbm_score (desc), github_activity_score (desc), candidate_id (asc)
    # Using na_position="last" so missing github activity goes to the bottom of the tie break
    df_scored = df_scored.sort_values(
        by=["gbm_score", "github_activity_score", "candidate_id"],
        ascending=[False, False, True],
        na_position="last"
    )
    
    # Compute rank. Since the dataframe is now sorted by the tie-breakers, 
    # method='first' correctly assigns deterministic integer ranks respecting the sort order.
    df_scored["gbm_rank"] = df_scored["gbm_score"].rank(method='first', ascending=False).astype(int)
    
    # Evaluate boolean mask for top 500 downstream processing
    df_scored["in_top_500"] = df_scored["gbm_rank"] <= 500
    
    return df_scored
