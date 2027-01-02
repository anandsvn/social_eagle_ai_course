# 🏛️ TN Govt Schemes Hybrid GraphRAG, NeMo Guardrails & DeepEval Assistant

An end-to-end **Adaptive Hybrid GraphRAG + Self-RAG + Corrective RAG (CRAG)** assistant for Tamil Nadu Government schemes scraped from [`https://www.tn.gov.in/scheme_list.php?dep_id=Mg==`](https://www.tn.gov.in/scheme_list.php?dep_id=Mg==) (**53 schemes + 3 linked PDFs** covering **Agriculture - Farmers Welfare Department** as well as MSME, industrial estate, and employment generation schemes like UYEGP).

Equipped with **NeMo Guardrails** (`self_check_input` & `self_check_output`), **PII scrubbing**, **FlashRank** local re-ranking, **LLM verbatim context compression**, **Neo4j Knowledge Graph** with automatic project switching, **DuckDuckGo** web fallback, **DeepEval** (live + offline 5-metric benchmark suite), **LangSmith** tracing, and an interactive **Streamlit** studio UI.

![Complete Architecture Flow](../screenshots/complete_architecture_flow.png)

---

## ✨ Key Capabilities

- **Multi-Layer Guardrails (`guardrails_config/`, `core/guardrails.py`)**
  - **Stage -1 Input Guardrail:** Deterministic prompt-injection regex + **NeMo Guardrails** (`self_check_input`) + structured domain classifier + `sanitize_pii` (`EMAIL`, `PAN`, `GOV_ID`, `PHONE`, `BANK_ACCOUNT`).
  - **Stage 5 Output Guardrail:** Output PII scrubbing + CRAG safety/groundedness hard-block + **NeMo Guardrails** (`self_check_output`).
- **Adaptive Query Routing & RAG-Fusion (`core/graders.py`)**
  - In **Auto Mode**, `RAGGraders.route_query` classifies each query as `simple` or `complex` and dynamically toggles **RAG-Fusion** (3 alternative queries), **Neo4j Knowledge Graph**, and **Self-RAG**.
- **Hybrid Retrieval, Re-Ranking & Context Compression (`core/retrievers.py`)**
  - **Text Path:** Combines **FAISS** (`text-embedding-3-small`) + **BM25** via **Reciprocal Rank Fusion (RRF)**, re-ranks with **FlashRank** (`ms-marco-MiniLM-L-12-v2`, filtering tail chunks `< 0.15` beyond top 2), and applies **verbatim context compression** (`_compress_chunks`) to strip boilerplate metadata and unrelated PDF table rows.
  - **Graph Path:** Extracts query entities and queries Neo4j's `entity_id_index` fulltext index for up to 25 `(Source) -[:REL]-> (Target)` triples.
- **Self-RAG Escalation & State-Aware CRAG Retry (`core/rag_pipeline.py`)**
  - **Self-RAG Pre-Check:** Grades retrieved context (`0–10`). If `< 7.0` and not already Hybrid, triggers a **1× Hybrid GraphRAG Escalation** (FAISS + BM25 + Neo4j + RAG-Fusion); if still insufficient, falls back to **DuckDuckGo** (`core/web_search.py`).
  - **CRAG Post-Gen Judge:** Evaluates groundedness, relevance, and safety (`>= 7.5/10` threshold), triggering 1× Web Fallback or LLM Re-gen on failure.
- **Auto-Syncing Shared Neo4j Aura DB (`ingestion/neo4j_ingest.py`)**
  - Uses a `(:_ProjectMeta {key: 'active_project'})` marker so a single free Neo4j Aura instance can be shared across projects: on startup, `ensure_neo4j_project_data()` wipes and loads `w3d1_tn_govt_rag_chatbot` only when switching from another project.
- **DeepEval Evaluation (`core/evaluator.py`, `eval/deepeval_suite.py`)**
  - **Offline Benchmark:** Runs golden test cases across **AnswerRelevancy**, **Faithfulness**, **ContextualRelevancy**, **ContextualPrecision**, and **ContextualRecall**, saving reports to `eval/deepeval_results.json`.
  - **Live UI Audit:** Optional **DeepEval Live Metrics** sidebar toggle scores each turn in real time.

---

## 📁 Project Structure

```text
w3d1_tn_govt_rag_chatbot/
├── app.py                      # Streamlit entrypoint, pipeline caching & chat loop
├── ui_components.py            # Themes, sidebar controls, DeepEval/NeMo badges & 4-tab inspector
├── requirements.txt            # Python dependencies
├── guardrails_config/          # NeMo Guardrails configuration
│   ├── config.yml              # Main model (gpt-4o-mini) & input/output rail flows
│   ├── prompts.yml             # self_check_input & self_check_output policies
│   └── rails.co                # Colang greeting & off-topic refusal flows
├── core/
│   ├── guardrails.py           # Stage -1 & Stage 5 Guardrails (Regex + NeMo + PII + CRAG)
│   ├── graders.py              # Adaptive Router, RAG-Fusion, Self-RAG & CRAG Judge
│   ├── retrievers.py           # FAISS + BM25 + RRF + FlashRank + Context Compression + Neo4j
│   ├── evaluator.py            # DeepEval 5-metric RAG evaluator
│   ├── web_search.py           # DuckDuckGo fallback (region="in-en") with keyword retry
│   └── rag_pipeline.py         # HybridGraphRAGPipeline orchestration (@traceable)
├── ingestion/
│   ├── scraper.py              # Playwright + BeautifulSoup + pypdf scraper (53 schemes + 3 PDFs)
│   ├── vector_ingest.py        # Markdown header/recursive splitter (1,169 chunks) -> FAISS + BM25
│   └── neo4j_ingest.py         # LLMGraphTransformer + _ProjectMeta auto-sync -> Neo4j
├── eval/
│   ├── deepeval_suite.py       # Offline golden-dataset DeepEval benchmark
│   └── deepeval_results.json   # Latest DeepEval benchmark report
└── data/
    ├── tn_govt_schemes.md      # Scraped 53 schemes + linked PDF pages (454k chars)
    └── faiss_index/            # index.faiss, index.pkl, chunks.json
```

---

## 🚀 Running the App

```bash
cd /Users/anandhadineshvenkatesan/AV_Universe/CAIE_Social_Eagle_Course/social_eagle_ai_course/B14_W3_D1/w3d1_tn_govt_rag_chatbot
/Users/anandhadineshvenkatesan/AV_Universe/CAIE_Social_Eagle_Course/venv/bin/streamlit run app.py
```

### Environment Variables (`.env`)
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

## 🧪 Running the DeepEval Benchmark

```bash
/Users/anandhadineshvenkatesan/AV_Universe/CAIE_Social_Eagle_Course/venv/bin/python eval/deepeval_suite.py
```

---

## 🔄 Re-running Ingestion (Optional)

```bash
# 1. Scrape 53 schemes + linked PDFs -> data/tn_govt_schemes.md
python ingestion/scraper.py

# 2. Build FAISS vector index & BM25 chunks.json (1,169 chunks)
python ingestion/vector_ingest.py

# 3. Extract entities/relations into Neo4j (auto-clears existing graph by default; pass --no-clear to append)
python ingestion/neo4j_ingest.py
```
