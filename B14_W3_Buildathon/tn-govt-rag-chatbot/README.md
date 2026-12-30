# 🌾 TN Govt Agriculture Hybrid GraphRAG & Corrective RAG Assistant

An end-to-end **Adaptive Hybrid GraphRAG + Self-RAG + Corrective RAG (CRAG)** assistant for Indian agriculture and paddy schemes covering **Tamil Nadu, Kerala, Karnataka, and Central Government** programs, equipped with **mandatory Stage -1 Input & Stage 5 Output Guardrails**, **FlashRank** local re-ranking, **DuckDuckGo** web fallback, **LangSmith** tracing, and an interactive **Streamlit** studio UI.

![Complete Architecture Flow](../screenshots/complete_architecture_flow.png)

---

## ✨ Key Capabilities

- **Mandatory Input & Output Guardrails (`core/guardrails.py` + `config/nemoguardrails/`)**
  - **NeMo Guardrails (`LLMRails` + Colang):** Runs `self check input` / `self check output` rails (`config/nemoguardrails/config.yml`) and Colang dialog flows (`config/nemoguardrails/rails.co`) for greetings, off-topic queries, and jailbreak attempts—with automatic fallback to the custom `gpt-4o-mini` classifier when `nemoguardrails` is not installed.
  - **Stage -1 Input Guardrail:** Deterministic injection regexes + NeMo/LLM classification block prompt injections, off-topic queries, and unsafe requests before retrieval; masks PII (`EMAIL`, `PAN`, `GOV_ID`, `PHONE`, `BANK_ACCOUNT`) via `sanitize_pii`.
  - **Stage 5 Output Guardrail:** Scrubs output PII, runs NeMo `self check output`, and hard-blocks responses that fail safety (`is_safe=False`) or groundedness (`is_grounded=False`) checks.
- **DeepEval Benchmarking & Live Scoring (`eval/deepeval_eval.py`)**
  - **Offline Benchmark Suite:** Evaluates golden queries (`eval/test_cases.json`) using DeepEval's `FaithfulnessMetric`, `AnswerRelevancyMetric`, `ContextualPrecisionMetric`, and `ContextualRecallMetric`, exporting results to `eval/latest_deepeval_report.json`.
  - **Live Per-Turn Scoring:** Run **📊 Run DeepEval on This Answer** directly inside the Streamlit `Trace & Grades` tab.
- **Adaptive Query Routing (`core/graders.py`)**
  - In **Auto Mode**, `RAGGraders.route_query` classifies each query as `simple` or `complex` and dynamically toggles **RAG-Fusion** (3 alternative queries), **Neo4j Knowledge Graph**, and **Self-RAG**.
- **Hybrid Retrieval & Local Re-Ranking (`core/retrievers.py`)**
  - **Text Path:** Combines **FAISS** (`text-embedding-3-small`) + **BM25** via **Reciprocal Rank Fusion (RRF)** (`k=60`, top 15), then re-ranks locally with **FlashRank** (`ms-marco-MiniLM-L-12-v2`) to `top_n` chunks.
  - **Graph Path:** Extracts query entities (`gpt-4o-mini`) and queries Neo4j's `entity_id_index` fulltext index for up to 25 `(Source) -[:REL]-> (Target)` triples.
- **Self-RAG Escalation & State-Aware CRAG Retry (`core/rag_pipeline.py`)**
  - **Self-RAG Pre-Check:** Grades retrieved context (`0–10`). If insufficient (`score < 7.0`) and not already hybrid, triggers a **1× Hybrid Escalation** (FAISS + BM25 + Neo4j + RAG-Fusion); if still insufficient, falls back to **DuckDuckGo** (`core/web_search.py`).
  - **CRAG Post-Gen Judge:** Evaluates groundedness, relevance, and safety (`≥ 7.5/10` threshold). On failure, runs either **1× Post-Gen Web Fallback** (if web was not yet tried) or **1× LLM-Only Re-gen** with judge feedback.
- **Interactive Streamlit Studio (`app.py`, `ui_components.py`)**
  - Live **UI Color Theme Switcher** (default: `⚡ Neuro Obsidian & Cobalt`, plus `🇮🇳 Civic Indigo & Saffron`, `🌾 Terracotta & Harvest Gold`, `🌊 Midnight Slate & Violet`).
  - Architecture Presets (`Auto`, `Hybrid Graph`, `Standard RAG`, `Graph Only`, `Custom`) synced two-way with sidebar toggles, session telemetry KPIs, and Markdown/JSON export.
  - Per-response **Stage Flow Stepper**, **Guardrail & Privacy Shield Strip** (showing active engine: `NeMo Guardrails + Regex PII` or `Custom LLM + Regex PII`), **Evidence Mix Bar**, **4-Card Telemetry**, and a **4-Tab Inspector** (SVG radial score gauges, execution timeline, on-demand DeepEval metrics, FlashRank chunk scores, Graphviz Neo4j subgraph + filterable triples, and DuckDuckGo source cards).

---

## 📁 Project Structure

```text
tn-govt-rag-chatbot/
├── app.py                      # Streamlit entrypoint, pipeline caching & chat loop
├── ui_components.py            # Themes, sidebar controls, telemetry & 4-tab inspector
├── requirements.txt            # Python dependencies
├── core/
│   ├── guardrails.py           # Stage -1 Input Guardrail, NeMo Guardrails wrapper, PII scrubber & Stage 5 Output Guardrail
│   ├── graders.py              # Adaptive Router, RAG-Fusion, Self-RAG & CRAG Judge (gpt-4o-mini)
│   ├── retrievers.py           # FAISS + BM25 + RRF + FlashRank + Neo4j fulltext retriever
│   ├── web_search.py           # DuckDuckGo fallback (region="in-en") with keyword retry
│   └── rag_pipeline.py         # HybridGraphRAGPipeline orchestration (@traceable)
├── config/
│   └── nemoguardrails/
│       ├── config.yml          # NeMo Guardrails models, self_check_input & self_check_output prompts
│       └── rails.co            # Colang dialog flows (greetings, off-topic, jailbreak)
├── eval/
│   ├── deepeval_eval.py        # DeepEval batch benchmark & single-turn live evaluator
│   └── test_cases.json         # Golden evaluation dataset for regression & guardrail checks
├── ingestion/
│   ├── scraper.py              # Playwright + BeautifulSoup + Markdownify TNAU portal scraper
│   ├── vector_ingest.py        # Markdown header/recursive splitter -> FAISS + chunks.json
│   └── neo4j_ingest.py         # LLMGraphTransformer -> Neo4j __Entity__ graph + fulltext index
└── data/
    ├── tn_govt_data.md         # Scraped TNAU paddy & Indian agriculture schemes Markdown
    └── faiss_index/            # index.faiss, index.pkl, chunks.json
```

---

## ⚙️ Setup & Installation

### 1. Create a Virtual Environment & Install Dependencies
```bash
cd tn-govt-rag-chatbot
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If you plan to re-run `ingestion/scraper.py`, install Playwright's Chromium browser:
```bash
playwright install chromium
```

### 2. Configure Environment Variables (`.env`)
Create a `.env` file in `tn-govt-rag-chatbot/` with your credentials:
```env
OPENAI_API_KEY=your_openai_api_key

NEO4J_URI=neo4j+s://your-neo4j-instance
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_neo4j_password

# Optional: LangSmith Observability
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_api_key
```

---

## 🚀 Running the App

The repository already includes the pre-scraped `data/tn_govt_data.md` and `data/faiss_index/` files. Launch the Streamlit UI directly:

```bash
streamlit run app.py
```

### (Optional) Re-running the Offline Ingestion Pipeline
If you want to refresh the local Markdown, FAISS index, or Neo4j Knowledge Graph from scratch:

```bash
# 1. Scrape TNAU Agritech schemes page -> data/tn_govt_data.md
python ingestion/scraper.py

# 2. Build FAISS vector index & BM25 chunks.json
python ingestion/vector_ingest.py

# 3. Extract entities/relations into Neo4j & build entity_id_index
python ingestion/neo4j_ingest.py
```

---

## 🧪 Evaluation & CLI Module Checks

Run the DeepEval benchmark suite against `eval/test_cases.json`:

```bash
python eval/deepeval_eval.py
```

### Latest DeepEval Benchmark Results (`gpt-4o-mini`, threshold `0.70`)

| Metric | Average Score | Pass Rate | Cases |
| :--- | :---: | :---: | :---: |
| **Answer Relevancy** | **0.95** | **100.0%** (4/4) | 4 RAG |
| **Contextual Precision** | **0.88** | **100.0%** (4/4) | 4 RAG |
| **Contextual Recall** | **0.88** | 75.0% (3/4) | 4 RAG |
| **Faithfulness** | **0.81** | 75.0% (3/4) | 4 RAG |
| **Guardrail Check** (`guardrail_off_topic`) | ✅ Blocked (`3.64s`) | **100.0%** (1/1) | 1 Guardrail |

Each core module also includes a `__main__` smoke test:

```bash
python core/graders.py
python core/retrievers.py
python core/rag_pipeline.py
```

---

## 📝 Data & Scope Notes

- The local TNAU dataset (`data/tn_govt_data.md`) contains historical scheme tables (including `2009–10` and `2010–11` references). The generator prompt explicitly surfaces any source years and distinguishes total **scheme outlay/budget allocations** from **individual farmer subsidies**, while **DuckDuckGo Web Fallback** supplements missing or current-year details.
