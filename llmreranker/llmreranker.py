import pandas as pd
import numpy as np
import random
from featureEngineering.feature_engineering import JD_NOTICE_PREFERENCE

def extract_qualitative_flags(df: pd.DataFrame) -> pd.DataFrame:
    df_out = df.copy()

    career_text = df_out.get("career_text", pd.Series([""] * len(df_out))).fillna("").astype(str).str.lower()
    company_type = df_out.get("current_company_type", pd.Series([""] * len(df_out))).fillna("").astype(str).str.lower()
    notice_period = df_out.get("notice_period_days", pd.Series([30] * len(df_out))).fillna(30).astype(int)

    m_prod = career_text.str.contains(r'production|shipped|deployed|scale', regex=True)
    m_db = career_text.str.contains(r'pinecone|faiss|milvus', regex=True)
    m_acad = career_text.str.contains(r'academic|research paper|thesis', regex=True)
    m_prod_co = company_type == 'product'
    m_consulting = company_type == 'consulting'
    m_notice = notice_period > (JD_NOTICE_PREFERENCE * 2) # e.g. > 60

    temp_df = pd.DataFrame({
        'm_prod': m_prod,
        'm_db': m_db,
        'm_acad': m_acad,
        'm_prod_co': m_prod_co,
        'm_consulting': m_consulting,
        'm_notice': m_notice
    })

    def get_green(row):
        flags = []
        if row['m_prod']: flags.append("Proven production deployment history.")
        if row['m_prod_co']: flags.append("Strong product-company background.")
        if row['m_db']: flags.append("Direct experience with target vector infrastructure.")
        return flags

    def get_red(row):
        flags = []
        if row['m_notice']: flags.append("High friction: Long notice period.")
        if row['m_consulting']: flags.append("Potential culture mismatch: Pure consulting background.")
        if row['m_acad'] and not row['m_prod']: flags.append("Risk: Highly academic, lacks shipping evidence.")
        return flags

    df_out['green_flags'] = temp_df.apply(get_green, axis=1)
    df_out['red_flags'] = temp_df.apply(get_red, axis=1)

    return df_out

def assign_simulated_llm_scores(df: pd.DataFrame) -> pd.DataFrame:
    df_out = df.copy()
    
    # 1. Baseline Score from gbm_rank
    gbm_rank = df_out.get("gbm_rank", pd.Series([500] * len(df_out))).fillna(500).astype(int)
    
    conditions = [
        gbm_rank <= 100,
        gbm_rank <= 300
    ]
    choices = [3.5, 2.5]
    base_score = np.select(conditions, choices, default=1.5)
    
    # 2. Add / Subtract flags
    green_count = df_out["green_flags"].apply(len)
    red_count = df_out["red_flags"].apply(len)
    
    raw_score = base_score + (green_count * 0.5) - (red_count * 0.75)
    
    # 3. Clip strictly between 1.0 and 5.0
    df_out["llm_score"] = raw_score.clip(1.0, 5.0)
    
    # 4. fit_tier Assignment
    tier_conditions = [
        df_out["llm_score"] >= 4.5,
        df_out["llm_score"] >= 3.5,
        df_out["llm_score"] >= 2.5,
        df_out["llm_score"] >= 1.5
    ]
    tier_choices = [
        "Tier 1",
        "Tier 2",
        "Tier 3",
        "Tier 4"
    ]
    df_out["fit_tier"] = np.select(tier_conditions, tier_choices, default="Tier 5")
    
    return df_out


def generate_varied_reasoning(row: pd.Series) -> str:
    title = row.get('current_title', 'Professional')
    if not isinstance(title, str) or not title.strip():
        title = 'Professional'
        
    yoe = row.get('years_of_experience', 0)
    tier = row.get('fit_tier', 'Tier 5')
    
    green_flags = row.get('green_flags', [])
    red_flags = row.get('red_flags', [])
    
    has_green = isinstance(green_flags, list) and len(green_flags) > 0
    has_red = isinstance(red_flags, list) and len(red_flags) > 0
    
    green_fact = green_flags[0] if has_green else "core technical alignment"
    red_fact = red_flags[0] if has_red else None
    
    is_low_tier = tier in ["Tier 4", "Tier 5"]
    
    # 1. Opening Patterns
    openings = [
        f"With {yoe} years of experience, this {title} represents a {tier} fit.",
        f"This candidate brings {yoe} years of industry experience as a {title}.",
        f"A {title} with {yoe} years of experience who emerged as a {tier} profile."
    ]
    
    # 2. Fit / Middle Patterns
    middles = [
        f"They demonstrate strong capability in {green_fact}.",
        f"The profile is highlighted by their background in {green_fact}.",
        f"They show proven evidence of {green_fact}."
    ]
    
    # 3. Constraint / End Patterns
    if has_red:
        if is_low_tier:
            ends = [
                f"We categorized this as {tier} primarily due to this constraint: {red_fact}",
                f"This lower {tier} placement is driven by a notable risk: {red_fact}",
                f"Their {tier} ranking reflects the following concern: {red_fact}"
            ]
        else:
            ends = [
                f"However, we note the following constraint: {red_fact}",
                f"A notable risk factor to evaluate is: {red_fact}",
                f"One area of concern during screening is: {red_fact}"
            ]
    else:
        ends = [
            "They show excellent logistical alignment with our hiring cadence.",
            "No major red flags were detected during the automated screen.",
            "The profile presents cleanly with strong logistical alignment."
        ]
        
    parts = [random.choice(openings)]
    if has_green:
        parts.append(random.choice(middles))
    parts.append(random.choice(ends))
    
    return " ".join(parts)


def finalize_recruiter_shortlist(df: pd.DataFrame) -> pd.DataFrame:
    df_out = df.copy()
    
    # 1. Calculate and Normalize final_score to [0, 5]
    raw_final = (0.4 * df_out['gbm_score']) + (0.6 * df_out['llm_score'])
    f_min = raw_final.min()
    f_max = raw_final.max()
    
    if f_max > f_min:
        df_out['final_score'] = 5.0 * (raw_final - f_min) / (f_max - f_min)
    else:
        df_out['final_score'] = raw_final.clip(0, 5.0)
        
    df_out['final_score'] = df_out['final_score'].round(4)
    
    # Ensure github_activity_score exists for tie-breaking
    if 'github_activity_score' not in df_out.columns:
        df_out['github_activity_score'] = 0
    else:
        df_out['github_activity_score'] = df_out['github_activity_score'].fillna(0)
        
    # 2. Deterministic final_rank
    df_out = df_out.sort_values(
        by=['final_score', 'github_activity_score', 'candidate_id'],
        ascending=[False, False, True]
    )
    
    df_out['final_rank'] = np.arange(1, len(df_out) + 1)
    df_out = df_out[df_out['final_rank'] <= 100].copy()
    
    # 3. Generate Fact-Anchored explanation
    df_out['explanation'] = df_out.apply(generate_varied_reasoning, axis=1)
    
    # 4. Schema & Monotonicity Validation Assertions
    assert len(df_out) == 100, f"Output must be sliced to exactly 100 rows. Found {len(df_out)}."
    assert df_out['final_rank'].is_monotonic_increasing, "Ranks must be strictly ascending from 1."
    assert df_out['final_score'].is_monotonic_decreasing, "Final scores must be non-increasing as rank drops."
    
    return df_out


def execute_step_8_reranking(df_top_500: pd.DataFrame) -> pd.DataFrame:
    """
    Step 8 & 9: Final Ranking & Slicing
    """
    # 1. Extract qualitative flags
    df = extract_qualitative_flags(df_top_500)
    
    # 2. Assign Tier and Score
    df = assign_simulated_llm_scores(df)

    # 3. Final Rank, Score & Slice
    df = finalize_recruiter_shortlist(df)

    return df
