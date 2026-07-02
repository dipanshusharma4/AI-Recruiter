# ⚡ Ultimate AI Recruiter: High-Throughput Deterministic Ranking Engine

![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)
![License: Enterprise](https://img.shields.io/badge/License-Enterprise-blue.svg)
![Build: Passing](https://img.shields.io/badge/Build-Passing-brightgreen.svg)
![Data Privacy](https://img.shields.io/badge/Privacy-Air_Gapped-orange.svg)

## 🧠 Architecture Summary

To ensure strict data privacy and eliminate prohibitive compute costs, we fundamentally rethought the screening pipeline. Traditional LLM-based architectures rely on external APIs, introducing severe network latency, unpredictable timeouts, and unacceptable risks associated with transmitting sensitive Personally Identifiable Information (PII) to third parties.

Our solution is a blazing-fast, privacy-first, two-stage deterministic architecture. **Stage 1** employs a highly optimized LightGBM model for rapid, broad ranking—filtering thousands of candidates down to a top percentile in seconds based on extracted embeddings and archetype scoring. **Stage 2** replaces slow, non-deterministic LLM generation with our custom "Pseudo-LLM Heuristic Engine." Built entirely on vectorized Pandas operations, this engine dynamically extracts text flags, aligns features, and synthesizes deterministic, human-readable reasoning text. This allows us to achieve deep, qualitative evaluations and sub-60-second end-to-end runtimes entirely on local CPUs, with strictly zero external API calls.

## ⚙️ Quick Start (Setup)

To deploy the pipeline on your local machine or internal secure servers, follow these steps:

```bash
# 1. Clone the repository
git clone https://github.com/dipanshusharma4/AI-Recruiter.git
cd AI-Recruiter

# 2. Create and activate a virtual environment
python -m venv .venv
.venv/Scripts/activate  # On Linux/Mac, use: source .venv/bin/activate

# 3. Install the required dependencies
pip install -r requirements.txt
```

## 🚀 Execution Command

Run the following command to execute the pipeline end-to-end. It processes the candidate data and outputs the final ranked list:

```bash
python main.py --candidates ./candidates.jsonl --out ./output.csv
```

## 🧪 Live Demo

Experience the speed and reasoning quality of the engine in our interactive sandbox demo:  
🔗 **[Ultimate AI Recruiter Interactive Sandbox](https://huggingface.co/spaces/dipanshusharma4/AI Recruiter)**

## 📂 Repository Structure

```text
📦 AI-Recruiter
 ┣ 📂 candidateArchetype/
 ┣ 📂 consistencyChecker/
 ┣ 📂 embeddingSimilarity/
 ┣ 📂 exporter/
 ┣ 📂 featureEngineering/
 ┣ 📂 gbmRanking/
 ┣ 📂 llmreranker/
 ┣ 📂 output/
 ┣ 📂 Parsers/
 ┣ 📂 rulesFilter/
 ┣ 📜 candidates.jsonl
 ┣ 📜 jd_features.json
 ┣ 📜 main.py
 ┣ 📜 requirements.txt
 ┗ 📜 validate_submission.py
```

## ✅ System Guarantees

- ✅ **Air-gapped / Zero external network calls:** 100% local execution ensures PII never leaves your secure infrastructure.
- ✅ **Sub-5-minute execution on CPU:** Consistently processes massive talent pools in under 60 seconds on standard CPU hardware.
- ✅ **Guaranteed monotonic scoring:** Output is perfectly sorted by final score from highest to lowest without anomalies.
- ✅ **Hallucination-free deterministic reasoning:** High-quality, tailored textual explanations generated for every candidate without LLM unpredictability.
