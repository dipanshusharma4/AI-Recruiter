import pandas as pd
import numpy as np

def run_pseudo_llm_reranking(df: pd.DataFrame) -> pd.DataFrame:
    """
    Step 8: Pseudo-LLM Heuristic Engine
    Takes the Top 500 candidates and applies fast Python text-mining and logic rules
    to mimic an LLM's qualitative assessment.
    
    Assigns:
    - llm_score (1.0 to 10.0)
    - llm_reasoning (string of flags)
    - llm_rank (integer)
    """
    if df.empty:
        return df

    df = df.copy()

    # 1. Text mining on career_text
    career_text = df["career_text"].fillna("").str.lower()
    
    has_ml = career_text.str.contains(r"\b(?:ml|machine learning|ai|artificial intelligence|deep learning|nlp|computer vision)\b", regex=True)
    has_backend = career_text.str.contains(r"\b(?:backend|python|java|c\+\+|node|go|scala|api|microservices)\b", regex=True)
    has_data = career_text.str.contains(r"\b(?:data|spark|airflow|kafka|sql|hadoop|etl)\b", regex=True)
    
    # 2. Company type logic
    is_product = df["current_company_type"] == "product"
    
    # 3. Notice period logic
    # Assume 90 days if null, as that's standard in some markets like India
    notice = df["notice_period_days"].fillna(90)
    immediate_joiner = notice <= 30
    long_notice = notice > 60
    
    # 4. Calculate simulated LLM score
    # We will build a score out of 10
    score = np.full(len(df), 5.0) # Start with base 5.0
    
    score += has_ml.astype(float) * 2.0
    score += has_backend.astype(float) * 1.0
    score += has_data.astype(float) * 1.0
    score += is_product.astype(float) * 1.0
    score += immediate_joiner.astype(float) * 1.5
    score -= long_notice.astype(float) * 2.0
    
    # If the candidate has a high gbm_score, give a slight boost
    if "gbm_score" in df.columns:
        # Assuming gbm_score is typically between 0 and 1
        # Add up to 1.0 point based on gbm_score
        score += df["gbm_score"].clip(0, 1) * 1.0
        
    # Ensure it's bounded between 1.0 and 10.0
    score = np.clip(score, 1.0, 10.0)
    
    # 5. Generate reasoning flags
    flags = []
    flags.append(np.where(has_ml, "Strong AI/ML background", ""))
    flags.append(np.where(has_backend, "Backend experience", ""))
    flags.append(np.where(has_data, "Data Engineering skills", ""))
    flags.append(np.where(is_product, "Product company pedigree", ""))
    flags.append(np.where(immediate_joiner, "Immediate joiner (\u2264 30 days)", ""))
    flags.append(np.where(long_notice, "Long notice period (> 60 days)", ""))
    
    # Stack flags and join them
    flags_array = np.vstack(flags).T # Shape (N, num_flags)
    
    reasoning = []
    for row in flags_array:
        valid_flags = [f for f in row if f]
        if valid_flags:
            reasoning.append(" | ".join(valid_flags))
        else:
            reasoning.append("Average profile matches basic requirements")
            
    df["llm_score"] = score.round(1)
    df["llm_reasoning"] = reasoning
    
    # 6. Re-rank based on the new llm_score (highest score gets rank 1)
    df["llm_rank"] = df["llm_score"].rank(method="min", ascending=False).astype(int)
    
    # To break ties in llm_rank, we can sort by llm_score DESC, gbm_score DESC
    sort_cols = ["llm_score"]
    sort_asc = [False]
    if "gbm_score" in df.columns:
        sort_cols.append("gbm_score")
        sort_asc.append(False)
        
    df = df.sort_values(by=sort_cols, ascending=sort_asc).reset_index(drop=True)
    
    # Recompute rank sequentially after deterministic sorting
    df["llm_rank"] = np.arange(1, len(df) + 1)
    
    return df

def extract_qualitative_flags(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extracts qualitative green and red flags from candidate profiles.
    """
    if df.empty:
        df = df.copy()
        df["green_flags"] = pd.Series(dtype=object)
        df["red_flags"] = pd.Series(dtype=object)
        return df

    df = df.copy()

    def get_green(row):
        g = []
        ct = str(row["career_text"]).lower() if pd.notna(row["career_text"]) else ""
        cct = str(row["current_company_type"]).lower() if pd.notna(row["current_company_type"]) else ""
        
        import re
        if re.search(r"\b(?:production|shipped|deployed|scale)\b", ct):
            g.append("Proven production deployment history.")
        if cct == "product":
            g.append("Strong product-company background.")
        if re.search(r"\b(?:pinecone|faiss|milvus)\b", ct):
            g.append("Direct experience with target vector infrastructure.")
        return g

    def get_red(row):
        r = []
        ct = str(row["career_text"]).lower() if pd.notna(row["career_text"]) else ""
        cct = str(row["current_company_type"]).lower() if pd.notna(row["current_company_type"]) else ""
        notice = 90 if pd.isna(row["notice_period_days"]) else row["notice_period_days"]
        
        import re
        if notice > 60:
            r.append("High friction: Long notice period.")
        if cct == "consulting":
            r.append("Culture risk: Pure consulting background.")
        
        has_acad = re.search(r"\b(?:academic|research paper|thesis)\b", ct)
        has_prod = re.search(r"\b(?:production|shipped|deployed|scale)\b", ct)
        if has_acad and not has_prod:
            r.append("Risk: Highly academic, lacks shipping evidence.")
        return r

    df["green_flags"] = df.apply(get_green, axis=1)
    df["red_flags"] = df.apply(get_red, axis=1)
    return df

def assign_simulated_llm_scores(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes LLM fit scores and assigns tiers.
    """
    if df.empty:
        return df
    
    df = df.copy()
    
    # Normalized base score using gbm_score (min-max scaled to 2.0-4.0)
    gbm_min = df["gbm_score"].min()
    gbm_max = df["gbm_score"].max()
    if gbm_max > gbm_min:
        baseline = 2.0 + 2.0 * (df["gbm_score"] - gbm_min) / (gbm_max - gbm_min)
    else:
        baseline = df["gbm_score"] * 0 + 3.0
    
    # Calculate modifiers from flags
    num_green = df["green_flags"].apply(len)
    num_red = df["red_flags"].apply(len)
    
    # Calculate final score
    score = baseline + (num_green * 0.5) - (num_red * 0.75)
    
    # Clip between 1.0 and 5.0
    score = score.clip(1.0, 5.0)
    df["llm_score"] = score.round(2)
    
    # Map tier
    tier_conditions = [
        score >= 4.5,
        score >= 3.5,
        score >= 2.5,
        score >= 1.5
    ]
    df["fit_tier"] = np.select(tier_conditions, ["Tier 1", "Tier 2", "Tier 3", "Tier 4"], default="Tier 5")
    
    return df

def finalize_recruiter_shortlist(df_top_500: pd.DataFrame) -> pd.DataFrame:
    """
    Master orchestrator for finalizing the recruiter shortlist.
    """
    if df_top_500.empty:
        return df_top_500
        
    df = extract_qualitative_flags(df_top_500)
    df = assign_simulated_llm_scores(df)
    
    # Calculate unified final_score
    df["final_score"] = (0.4 * df["gbm_score"]) + (0.6 * df["llm_score"])
    
    # Sort for final rank
    df = df.sort_values(
        by=["final_score", "github_activity_score", "candidate_id"],
        ascending=[False, False, True],
        na_position="last"
    ).reset_index(drop=True)
    
    # Assign final rank
    df["final_rank"] = np.arange(1, len(df) + 1)
    
    # Slice top 100
    df = df[df["final_rank"] <= 100].copy()
    
    # Create explanation
    def build_explanation(row):
        tier = str(row.get("fit_tier", "")).replace("Tier ", "")
        yoe = row.get("years_of_experience", row.get("yoe", 0))
        title = row.get("current_title", "Professional")
        if pd.isna(title) or not str(title).strip():
            title = "Professional"
            
        green = row["green_flags"][0] if (isinstance(row.get("green_flags"), list) and len(row["green_flags"]) > 0) else "None"
        red = row["red_flags"][0] if (isinstance(row.get("red_flags"), list) and len(row["red_flags"]) > 0) else "None detected."
        
        return f"Candidate is a Tier {tier} fit with {yoe} years of experience as a {title}. Green flags include: {green}. Risk factors: {red}"
        
    df["explanation"] = df.apply(build_explanation, axis=1)
    
    # Strict assertions
    assert len(df) == 100, f"Output must be sliced to exactly 100 rows, got {len(df)}."
    assert df["final_rank"].is_monotonic_increasing, "Ranks must be strictly ascending from 1."
    assert df["final_score"].is_monotonic_decreasing, "Final scores must be non-increasing as rank drops."
    
    return df

def export_submission(df_top_100: pd.DataFrame, team_jalebifafda: str) -> None:
    """
    Exports the final 100 candidates to a CSV strictly matching the submission spec.
    """
    # 1. Internal Field Mapping
    df_export = df_top_100.copy()
    
    df_export['rank'] = df_export['final_rank'].astype(int)
    df_export['score'] = df_export['final_score'].astype(float)
    df_export['reasoning'] = df_export['explanation'].astype(str)
    
    # Keep only the mandated target columns in exact order
    df_export = df_export[['candidate_id', 'rank', 'score', 'reasoning']]
    
    # 2. Pre-Write Defensive Assertions (The Shield)
    assert len(df_export) == 100, "Validation Failed: Dataframe must contain exactly 100 rows."
    assert list(df_export.columns) == ['candidate_id', 'rank', 'score', 'reasoning'], "Validation Failed: Column schema or ordering mismatch."
    assert set(df_export['rank']) == set(range(1, 101)), "Validation Failed: Ranks must span exactly 1 to 100 with no gaps or duplicates."
    assert df_export['candidate_id'].nunique() == 100, "Validation Failed: Duplicate candidate IDs detected."
    assert df_export['score'].is_monotonic_decreasing, "Validation Failed: Scores are not monotonically non-increasing as rank drops."
    assert not df_export.isnull().any().any(), "Validation Failed: Enforced columns contain invalid NaN/Null values."
    
    # 3. Safe Disk IO Serialization
    output_path = f"{team_jalebifafda}.csv"
    df_export.to_csv(output_path, index=False, encoding='utf-8')
    print(f"Success: Exported {len(df_export)} candidates to {output_path} matching evaluation schema.")

