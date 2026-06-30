# AI-Recruiter

An Ultimate AI Recruiter for Companies/Firms designed to deeply analyze candidate data beyond keyword matching. 

## Project Goal
Read a job description and actually understand what the role needs, not just pull out words. Look at the full picture, career history, skills, behavioral signals, platform activity, and figure out who genuinely fits. Deliver a shortlist that a recruiter can trust.

---

## 🚀 Getting Started

### Prerequisites
Make sure you have Python installed. The project relies on packages like `pandas`, `numpy`, `lightgbm`, `sentence-transformers`, and `faiss-cpu`.

### Installation
Install all required dependencies using `pip`:

```bash
pip install -r requirements.txt
```

### Running the Pipeline
To execute the end-to-end integration test on the candidate database, simply run:

```bash
python main.py
```

The pipeline will process the candidate data (from `candidates.jsonl` / `sample_candidates.json`) against the target Job Description (`jd_features.json`), generating ranked outputs in the `output/` directory:
- `output/pipeline_output.json`: The final 500 top-ranked candidates with preserved schema and full feature vectors.
- `output/pipeline_summary.json`: A summary of candidates passed, rejected, and archetype distributions.

---

## ⚙️ The 7-Step Pipeline Architecture

The AI Recruiter system processes candidates sequentially through a 7-stage funnel. This guarantees that only the most qualified candidates reach the final LightGBM ranking engine.

### Step 1: Feature Extraction (`Parsers/candidate_parser.py`)
Extracts, cleans, and standardizes raw JSON data into core metrics. 
- Computes `years_of_experience`, `current_title`, and `total_skill_count`.
- Derives complex historical metrics mathematically (e.g., categorizing career history into `product_years` and `consulting_months` to establish a `product_ratio`).

### Step 2: Archetype Detection (`candidateArchetype/classifier.py`)
Analyzes the candidate's core stack and career history to map them to specific engineering archetypes (e.g., `software_engineer`, `data_engineer`, `search_ml_engineer`). 
- Safeguards against keyword stuffing (e.g., preventing a frontend dev from being tagged as ML simply because they mention "OpenAI").

### Step 3: Rules Filtering (`rulesFilter/filter.py`)
Acts as a hard shield. Automatically disqualifies candidates who do not meet strict baseline requirements.
- Rejects candidates with `< 3` years of experience.
- Rejects candidates belonging to disqualified archetypes (e.g., `off_domain`).
- Disqualifies candidates with entirely consulting-based backgrounds (`consulting_only = true`), depending on role constraints.

### Step 4: Consistency Checking (`consistencyChecker/consistency_checker.py`)
Performs a deep narrative audit on the candidate's claimed skills. 
- Analyzes historical job descriptions to find empirical evidence of the skills.
- Skills lacking narrative evidence are strictly penalized as ungrounded padding.
- Computes an overall `ungrounded_skill_ratio` to quantify resume honesty.

### Step 5: Feature Engineering (`featureEngineering/feature_engineering.py`)
Assembles 36 precise numeric features representing the candidate's technical and behavioral quality.
- Translates behavioral signals (response times, open-to-work flags) into weighted scores (`availability_score`).
- Preserves full floating-point precision on all generated metrics for downstream training stability.

### Step 6: Embedding Similarity (`embeddingSimilarity/embedding_similarity.py`)
Generates dense semantic embeddings for both the candidate's career narrative and the target Job Description.
- Uses `sentence-transformers` and `FAISS` to execute fast cosine similarity checks.
- Includes dynamic cache invalidation to ensure `semantic_similarity_score` is recomputed if candidate batches change.

### Step 7: GBM Ranking (`gbmRanking/ranker.py` & `main.py`)
Trains a deterministic offline LightGBM (`lambdarank`) model to score and rank the passing candidates.
- Generates intelligent, deterministic mock pseudo-labels based on key signals (semantic similarity, archetype fit, skill grounding, and availability) to stabilize training.
- Returns the exact `gbm_score` and `gbm_rank` for each candidate.
- Intelligently repacks the output so the pristine JSON candidate objects maintain full structural integrity (nested dictionaries, correct boolean data types) without feature dropping.
