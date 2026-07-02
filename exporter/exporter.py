import pandas as pd

def export_submission(df_top_100: pd.DataFrame, team_id: str) -> None:
    # 1. Internal Field Mapping
    df = df_top_100.copy()
    
    # Rename columns
    rename_map = {
        'final_rank': 'rank',
        'final_score': 'score',
        'explanation': 'reasoning'
    }
    df = df.rename(columns=rename_map)
    
    # Keep only mandated columns in exact order
    target_cols = ['candidate_id', 'rank', 'score', 'reasoning']
    df = df[target_cols]
    
    # Explicit casts
    df['rank'] = df['rank'].astype(int)
    df['score'] = df['score'].astype(float)
    df['reasoning'] = df['reasoning'].astype(str)
    
    # 2. Pre-Write Defensive Assertions (The Shield)
    assert len(df) == 100, "Validation Failed: Dataframe must contain exactly 100 rows."
    assert list(df.columns) == ['candidate_id', 'rank', 'score', 'reasoning'], "Validation Failed: Column schema or ordering mismatch."
    assert set(df['rank']) == set(range(1, 101)), "Validation Failed: Ranks must span exactly 1 to 100 with no gaps or duplicates."
    assert df['candidate_id'].nunique() == 100, "Validation Failed: Duplicate candidate IDs detected."
    assert df['score'].is_monotonic_decreasing, "Validation Failed: Scores are not monotonically non-increasing as rank drops."
    assert not df.isnull().any().any(), "Validation Failed: Enforced columns contain invalid NaN/Null values."
    
    # 3. Safe Disk IO Serialization
    output_path = f"{team_id}.csv"
    df.to_csv(output_path, index=False, encoding='utf-8')
    
    print(f"Success: Verified and serialized exactly {len(df)} records to {output_path}.")
