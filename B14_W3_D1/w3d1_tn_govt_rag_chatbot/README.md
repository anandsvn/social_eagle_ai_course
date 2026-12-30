# 🏛️ TN Govt Schemes RAG Assistant (`tn.gov.in` · `dep_id=Mg==`)

An end-to-end **Adaptive Hybrid RAG + Self-RAG + Corrective RAG (CRAG)** assistant for Tamil Nadu Government schemes scraped from [`https://www.tn.gov.in/scheme_list.php?dep_id=Mg==`](https://www.tn.gov.in/scheme_list.php?dep_id=Mg==) (53 schemes covering **Agriculture - Farmers Welfare Department** as well as MSME, industrial estate, and employment generation schemes).

## 📁 Project Structure

```text
w3d1_tn_govt_rag_chatbot/
├── app.py                      # Streamlit entrypoint, pipeline caching & chat loop
├── ui_components.py            # Themes, sidebar controls, telemetry & 4-tab inspector
├── requirements.txt            # Python dependencies
├── core/
│   ├── guardrails.py           # Stage -1 Input Guardrail, PII scrubber & Stage 5 Output Guardrail
│   ├── graders.py              # Adaptive Router, RAG-Fusion, Self-RAG & CRAG Judge (gpt-4o-mini)
│   ├── retrievers.py           # FAISS + BM25 + RRF + FlashRank + optional Neo4j retriever
│   ├── web_search.py           # DuckDuckGo fallback (region="in-en") with keyword retry
│   └── rag_pipeline.py         # HybridGraphRAGPipeline orchestration (@traceable)
├── ingestion/
│   ├── scraper.py              # Playwright + BeautifulSoup scraper for tn.gov.in scheme_list & details
│   ├── vector_ingest.py        # Markdown header/recursive splitter -> FAISS + chunks.json
│   └── neo4j_ingest.py         # Optional LLMGraphTransformer -> Neo4j __Entity__ graph
└── data/
    ├── tn_govt_schemes.md      # Scraped 53 schemes from tn.gov.in
    └── faiss_index/            # index.faiss, index.pkl, chunks.json
```

## 🚀 Running the App

```bash
cd w3d1_tn_govt_rag_chatbot
/Users/anandhadineshvenkatesan/AV_Universe/CAIE_Social_Eagle_Course/venv/bin/streamlit run app.py
```

## 🔄 Re-running Ingestion (Optional)

```bash
python ingestion/scraper.py
python ingestion/vector_ingest.py
# Optional: only pass --clear if using a dedicated Neo4j database
python ingestion/neo4j_ingest.py
```
