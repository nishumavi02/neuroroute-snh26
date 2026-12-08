# NeuroRoute — Self-Optimizing AI Inference Architecture
**SpectoV National Hackathon (SNH'26) · Track 1: Artificial Intelligence · `02SNH-AI-02`**

---

## Overview

Most AI applications route every request through a single static pipeline (`Input → Model → Output`). Simple queries unnecessarily consume frontier-model tokens and latency, while complex or high-risk requests require retrieval, deterministic tools, or secondary verification.

**NeuroRoute** dynamically constructs an execution pathway for each input:

1. **Complexity Estimator (`<5 ms`):** Scores prompt difficulty (`0.0–1.0`) and detects whether **RAG**, deterministic **External Tools**, **Vision**, or **Verification** are required.
2. **Tier 0 — Semantic Vector Cache (`~18 ms`, 0 LLM tokens):** Matches paraphrased recurring queries via blended word and character n-gram cosine similarity.
3. **Dynamic Model/Tool Graph (`networkx` DAG):** Assembles a custom computational graph per request.
4. **Multi-Tier Execution:**
   - **Tier 1 (`gemini-3.5-flash-lite`):** Low-latency inference for simple, low-risk requests.
   - **Tier 2 (`gemma-4-26b-a4b-it` + RAG/Tools):** Knowledge-grounded and tool-assisted inference for moderate requests.
   - **Tier 3 (`gemini-4-hydrogen` + Verifier Critic):** Deep reasoning and secondary verification for complex/high-risk tasks, with cross-tier live failover.
5. **Confidence Check & Auto-Escalation:** Evaluates output reliability and automatically escalates low-confidence responses to the Tier-3 Verifier.
6. **Closed-Loop Self-Optimizer:** Logs telemetry and 1–5 user feedback in SQLite and automatically tunes complexity, cache, and confidence thresholds.

---

## Project Structure

```text
neuroroute-snh26/
├── app.py                        # Interactive Streamlit Dashboard (4 views)
├── benchmark.py                  # Fixed Baseline vs NeuroRoute 21-query benchmark
├── requirements.txt              # Python dependencies
├── .env.example                  # Environment variable template
├── .streamlit/config.toml        # Dual light/dark theme configuration
├── data/
│   ├── knowledge_base.json       # Curated technical knowledge base for RAG
│   └── benchmark_queries.json    # 21 labeled queries across 5 routing categories
├── neuroroute/
│   ├── config.py                 # 4-tier model catalog, pricing, AdaptivePolicy
│   ├── estimator.py              # Stage 1: Complexity Estimator
│   ├── graph_planner.py          # Stage 2: Dynamic DAG & Mermaid graph builder
│   ├── rag_cache.py              # Vector RAG retriever + SQLite Semantic Cache
│   ├── tools.py                  # AST-safe Calculator & Python Code AST Analyzer
│   ├── llm_client.py             # Multi-tier Gemini/Gemma client + live failover
│   ├── verifier.py               # Stage 4 & 5: Confidence Check & Auto-Escalation
│   ├── optimizer.py              # SQLite telemetry store & Self-Optimizer
│   └── pipeline.py               # End-to-end 6-stage orchestrator
├── docs/
│   ├── generate_ppt.py           # Presentation deck generator
│   └── NeuroRoute_SNH26_Presentation.pptx
└── tests/
    └── test_neuroroute.py        # Automated pytest suite
```

---

## Quick Start

```powershell
# 1. Configure environment variable
Copy-Item .env.example .env
# Add your GEMINI_API_KEY inside .env

# 2. Run automated tests
.\.venv\Scripts\python.exe -m pytest -v

# 3. Run the 21-query benchmark comparison
.\.venv\Scripts\python.exe benchmark.py --reset

# 4. Launch the interactive dashboard
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8501
```

---

## Author & Links

* **Author:** Nishu Mavi (`csds23029@glbitm.ac.in`)
* **Challenge:** SNH'26 Track 1 (Artificial Intelligence) — `02SNH-AI-02`
* **Demo Video:** [Watch Demo on Google Drive](https://drive.google.com/file/d/1zmV0XutiSHXbm_MxnwjGXYu1DakybUck/view?usp=sharing)
* **Presentation Deck:** [`docs/NeuroRoute_SNH26_Presentation.pptx`](docs/NeuroRoute_SNH26_Presentation.pptx)
