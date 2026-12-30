import streamlit as st
from core.rag_pipeline import HybridGraphRAGPipeline
from ui_components import (
    inject_custom_css,
    render_hero_header,
    render_response_dashboard,
    render_sidebar,
    render_welcome_explorer,
)


st.set_page_config(
    page_title="TN Govt Agriculture Hybrid GraphRAG",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Initializing FAISS, BM25, FlashRank & Neo4j pipeline...")
def load_pipeline() -> HybridGraphRAGPipeline:
    return HybridGraphRAGPipeline(generator_model="gpt-4o-mini")


def serialize_result_meta(result: dict) -> dict:
    """Convert pipeline output into lightweight session-state-safe metadata."""
    return {
        "query": result.get("query", ""),
        "answer": result.get("answer", ""),
        "mode_name": result["mode_name"],
        "latency_sec": result["latency_sec"],
        "low_confidence": result["low_confidence"],
        "effective_config": result["effective_config"],
        "route": result["route"],
        "input_guardrail": result.get("input_guardrail"),
        "guardrail_engine": result.get("guardrail_engine", "Custom LLM + Regex PII"),
        "nemo_active": result.get("nemo_active", False),
        "guardrail_blocked": result.get("guardrail_blocked", False),
        "output_blocked": result.get("output_blocked", False),
        "output_block_reason": result.get("output_block_reason"),
        "pii_redacted": result.get("pii_redacted", []),
        "fusion_queries": result["fusion_queries"],
        "vector_docs": [
            {
                "chunk_id": d.metadata.get("chunk_id", "N/A"),
                "breadcrumb": d.metadata.get("breadcrumb", "General"),
                "rerank_score": d.metadata.get("rerank_score", "N/A"),
                "content": d.page_content,
            }
            for d in result["vector_docs"]
        ],
        "graph_facts": result["graph_facts"],
        "graph_entities": result["graph_entities"],
        "self_rag_grade": result["self_rag_grade"],
        "crag_judgment": result["crag_judgment"],
        "crag_retries": result["crag_retries"],
        "crag_history": result["crag_history"],
        "web_searched": result["web_searched"],
        "web_search_attempted": result["web_search_attempted"],
        "web_fallback_stage": result.get("web_fallback_stage"),
        "hybrid_escalated": result.get("hybrid_escalated", False),
        "llm_regenerated": result.get("llm_regenerated", False),
        "web_error": result["web_error"],
        "web_results": result["web_results"],
        "trace_steps": result["trace_steps"],
    }


# ------------------------------------------------------------------
# App Bootstrap
# ------------------------------------------------------------------
inject_custom_css()

if "messages" not in st.session_state:
    st.session_state.messages = []

cfg = render_sidebar(st.session_state.messages)
render_hero_header(cfg)
pipeline = load_pipeline()

# Show categorized sample prompt explorer when chat is empty
if not st.session_state.messages:
    picked_sample = render_welcome_explorer()
    if picked_sample:
        st.session_state.pending_prompt = picked_sample
        st.rerun()

# Render existing conversation history
for msg in st.session_state.messages:
    avatar = "🧑‍🌾" if msg["role"] == "user" else "🌾"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("meta"):
            render_response_dashboard(msg["meta"])

# Chat input (typed or clicked from sample explorer)
user_prompt = st.chat_input(
    "Ask about Tamil Nadu, Kerala, Karnataka, or Central agriculture schemes..."
)
if not user_prompt and st.session_state.get("pending_prompt"):
    user_prompt = st.session_state.pop("pending_prompt")

if user_prompt:
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user", avatar="🧑‍🌾"):
        st.markdown(user_prompt)

    with st.chat_message("assistant", avatar="🌾"):
        with st.status("Running Adaptive Hybrid GraphRAG pipeline...", expanded=True) as status:
            st.write("Executing query routing, retrieval, grading, and generation...")
            result = pipeline.run(user_prompt, rag_config=cfg)
            status.update(
                label=(
                    f"Completed via {result['mode_name']} in {result['latency_sec']}s"
                ),
                state="complete",
                expanded=False,
            )

        st.markdown(result["answer"])
        meta = serialize_result_meta(result)
        render_response_dashboard(meta)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result["answer"],
            "meta": meta,
        }
    )
