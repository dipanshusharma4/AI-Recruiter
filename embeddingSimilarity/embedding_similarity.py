"""
STEP 6 — Embedding Similarity
==============================
Computes semantic similarity between each candidate's career text
and the JD embedding_text from jd.json.

Why:
  Rules filter + archetype detection catches hard disqualifiers.
  Embedding similarity catches semantic fit — candidates whose career
  history is conceptually close to the JD even without exact keyword
  matches.

Model:
  BAAI/bge-small-en-v1.5
  - Trained specifically for retrieval tasks (better domain separation
    than general models like all-MiniLM-L6-v2)
  - Asymmetric encoding: JD gets a query prefix, candidates do not
  - 384-dim vectors, ~130MB, fast on CPU

Input:  pipeline_output.json (passed candidates after Step 3 + 4)
Output: step6_with_similarity.json (same candidates + semantic_similarity_score)

Run:
    pip install sentence-transformers faiss-cpu
    python embedding_similarity.py
"""

import json
import numpy as np
from pathlib import Path


# ─────────────────────────────────────────────
# LOAD JD FROM jd.json
# ─────────────────────────────────────────────

def load_jd(jd_path: str):
    with open(jd_path, "r", encoding="utf-8") as f:
        jd = json.load(f)

    return jd["embedding_text"]
    
# ─────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────

def load_model(model_name: str = "BAAI/bge-small-en-v1.5"):
    """
    Load the bi-encoder model.

    BAAI/bge-small-en-v1.5 chosen over all-MiniLM-L6-v2 because:
      - MiniLM compresses all professional English into 0.17-0.55 range
        with poor discrimination between domains
      - BGE is trained on retrieval tasks via contrastive learning —
        understands that "Kafka pipelines" and "ranking systems" are
        semantically far apart even as professional English sentences
      - BGE requires asymmetric encoding: query prefix on JD side only

    First run downloads ~130MB and caches locally.
    Subsequent runs load from cache instantly.
    """
    from sentence_transformers import SentenceTransformer
    print(f"Loading model: {model_name}")
    model = SentenceTransformer(model_name)
    
    # Restrict max_seq_length to 256 to drastically reduce extreme padding computation on CPU
    model.max_seq_length = 256
    print(f"Model ready — dim: {model.get_sentence_embedding_dimension()}")
    return model


# ─────────────────────────────────────────────
# EMBEDDING
# ─────────────────────────────────────────────

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def embed_single(model, text: str, is_query: bool = False) -> np.ndarray:
    """
    Embed one text string.
    is_query=True  → JD side (adds BGE query prefix)
    is_query=False → candidate side (no prefix)
    """
    if is_query:
        text = BGE_QUERY_PREFIX + text
    return model.encode(text, normalize_embeddings=True)


def embed_batch(model, texts: list, batch_size: int = 32,
                is_query: bool = False) -> np.ndarray:
    """
    Embed a list of texts efficiently in batches.

    At 14K candidates (post-filter):
      - 1 batch call, ~2-3 min on CPU, ~15s on GPU
      - Output shape: (N, 384)
      - normalize_embeddings=True → cosine sim = dot product

    is_query=False for all candidate texts (passages, not queries).
    """
    if is_query:
        texts = [BGE_QUERY_PREFIX + t for t in texts]

    return model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )


# ─────────────────────────────────────────────
# FAISS INDEX
# ─────────────────────────────────────────────

def build_index(vectors: np.ndarray):
    """
    Store candidate vectors in a FAISS flat inner-product index.

    IndexFlatIP = exact inner product (dot product).
    Since vectors are L2-normalized, IP == cosine similarity.

    At 14K candidates × 384 dims × 4 bytes = ~21MB RAM. Trivial.
    At 100K candidates: ~150MB. Still fine.

    For 10M+ candidates use IndexIVFFlat for approximate search.
    """
    import faiss
    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(vectors.astype(np.float32))
    print(f"FAISS index: {index.ntotal} vectors, dim={dim}")
    return index


def search_all(index, jd_vector: np.ndarray) -> tuple:
    """
    Return similarity scores for ALL candidates against the JD.
    Returns (scores, indices) each of length N.
    """
    import faiss
    query = jd_vector.reshape(1, -1).astype(np.float32)
    scores, indices = index.search(query, index.ntotal)
    return scores[0], indices[0]


# ─────────────────────────────────────────────
# CANDIDATE TEXT BUILDER
# ─────────────────────────────────────────────

def build_candidate_text(candidate: dict) -> str:
    """
    Build a single text from the candidate for embedding.

    Uses career_text only — not skill_text or summary_text.

    Why career_text only:
      - career_text = what the person actually did (grounded, hard to fake)
      - skill_text  = word list ("Python FAISS Spark") — embeds poorly,
                      the model sees unrelated tokens not a coherent description
      - summary_text = often generic self-description, low signal

    In testing: career_text-only gave better score separation than
    weighted combinations of all three fields.
    """
    return candidate.get("career_text", "") or ""


# ─────────────────────────────────────────────
# SCORE INTERPRETATION
# ─────────────────────────────────────────────

def interpret_score(score: float) -> str:
    """
    Empirical thresholds for BGE cosine similarity on career text vs JD.
    Tune these after seeing your full score distribution at 14K candidates.

    BGE gives much better separation than MiniLM:
      Strong fit candidates:    0.55-0.75
      Adjacent (data eng):      0.40-0.55
      Weak (software eng):      0.25-0.40
      Off-domain (filtered):    0.10-0.25
    """
    if score >= 0.55: return "strong match"
    if score >= 0.40: return "moderate match"
    if score >= 0.25: return "weak match"
    return "not a match"


# ─────────────────────────────────────────────
# PERSISTENCE
# ─────────────────────────────────────────────

def save_vectors(vectors: np.ndarray, path: str):
    """
    Save candidate vectors to disk.
    Load with load_vectors() to skip re-embedding on subsequent runs.
    At 14K candidates: ~21MB file.
    """
    np.save(path, vectors)
    print(f"Saved embeddings → {path}")


def load_vectors(path: str) -> np.ndarray:
    return np.load(path)


# ─────────────────────────────────────────────
# MAIN PIPELINE FUNCTION
# ─────────────────────────────────────────────

def run_embedding_similarity(
    candidates: list,
    jd_path: str = "jd.json",
    embeddings_cache: str = None,   # path to .npy cache file, None = recompute
) -> list:
    """
    Input:  candidates who passed rules filter (Step 3) + consistency check (Step 4)
    Output: same list with semantic_similarity_score added to each candidate

    Steps:
      1. Load JD, embed once with query prefix
      2. Build/load candidate vectors (career_text only)
      3. FAISS dot product → scores for all candidates
      4. Add semantic_similarity_score to each candidate dict
      5. Sort descending by score

    embeddings_cache:
      Pass a .npy file path to reuse pre-computed embeddings.
      On first run: leave None → computes and optionally saves.
      On subsequent runs: pass the .npy path → skips embedding step.
    """
    # 1. Load JD and embed
    jd_text = load_jd(jd_path)

    model = load_model()

    print("\nEmbedding JD (query mode)...")
    jd_vector = embed_single(model, jd_text, is_query=True)
    print(f"JD vector shape: {jd_vector.shape}")

    # 2. Build candidate vectors
    use_cache = False
    if embeddings_cache and Path(embeddings_cache).exists():
        print(f"\nLoading cached embeddings from {embeddings_cache}...")
        candidate_vectors = load_vectors(embeddings_cache)
        if len(candidate_vectors) == len(candidates):
            print(f"Loaded: {candidate_vectors.shape}")
            use_cache = True
        else:
            print(f"Cache size mismatch ({len(candidate_vectors)} vs {len(candidates)}). Recomputing...")
            
    if not use_cache:
        print(f"\nEmbedding {len(candidates)} candidates (career_text only)...")
        texts = [build_candidate_text(c) for c in candidates]
        candidate_vectors = embed_batch(model, texts, is_query=False)

        if embeddings_cache:
            save_vectors(candidate_vectors, embeddings_cache)

    # 3. FAISS index + search
    index = build_index(candidate_vectors)
    scores, indices = search_all(index, jd_vector)

    # 4. Map scores back to candidates
    # scores[i] = similarity of candidates[indices[i]] to JD
    score_map = {int(idx): float(score) for idx, score in zip(indices, scores)}
    for i, c in enumerate(candidates):
        c["semantic_similarity_score"] = round(score_map.get(i, 0.0), 4)

    return candidates
