import os
import time
import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.set_page_config(
    page_title="RAG Playground",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle custom styling for KPI cards and spacing
st.markdown(
    """
    <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
        div[data-testid="stMetric"] {
            background-color: rgba(128, 128, 128, 0.08);
            border: 1px solid rgba(128, 128, 128, 0.2);
            padding: 12px 16px;
            border-radius: 10px;
        }
        .chunk-card {
            border-left: 3px solid #4F8BF9;
            padding: 8px 12px;
            margin-bottom: 8px;
            background-color: rgba(79, 139, 249, 0.06);
            border-radius: 0 6px 6px 0;
            font-size: 0.9rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# Session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "indexed_config" not in st.session_state:
    st.session_state.indexed_config = None
if "run_history" not in st.session_state:
    st.session_state.run_history = []
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None


def check_backend_health():
    try:
        r = requests.get(f"{BACKEND_URL}/health", timeout=3)
        return r.status_code == 200
    except requests.RequestException:
        return False


# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.title("⚡ RAG Studio")
    backend_ok = check_backend_health()
    if backend_ok:
        st.success("Backend Connected", icon="🟢")
    else:
        st.error("Backend Offline", icon="🔴")

    st.divider()
    st.subheader("1. Document")
    uploaded_file = st.file_uploader("Upload PDF", type="pdf", label_visibility="collapsed")

    st.subheader("2. Indexing Parameters")
    chunk_size = st.slider(
        "Chunk Size (chars)",
        min_value=200,
        max_value=3000,
        value=1000,
        step=100,
        help="Larger chunks keep more context; smaller chunks give tighter matches.",
    )
    chunk_overlap = st.slider(
        "Chunk Overlap (chars)",
        min_value=0,
        max_value=500,
        value=200,
        step=50,
        help="Overlap prevents sentences from getting cut off between chunks.",
    )

    if st.button("⚙️ Process / Re-index PDF", type="primary", use_container_width=True):
        if uploaded_file is None:
            st.warning("Please upload a PDF first.")
        elif chunk_overlap >= chunk_size:
            st.error("Chunk overlap must be smaller than chunk size.")
        else:
            start = time.perf_counter()
            with st.spinner("Chunking & embedding PDF..."):
                try:
                    files = {
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            "application/pdf",
                        )
                    }
                    data = {"chunk_size": chunk_size, "chunk_overlap": chunk_overlap}
                    response = requests.post(
                        f"{BACKEND_URL}/upload",
                        files=files,
                        data=data,
                        timeout=120,
                    )
                    elapsed = round(time.perf_counter() - start, 2)
                    if response.status_code == 200:
                        res = response.json()
                        st.session_state.indexed_config = {
                            "filename": res["filename"],
                            "chunk_size": res["chunk_size"],
                            "chunk_overlap": res["chunk_overlap"],
                            "num_chunks": res["num_chunks"],
                            "index_time_s": elapsed,
                            "file_kb": round(len(uploaded_file.getvalue()) / 1024, 1),
                        }
                        st.session_state.messages = []
                        st.success(f"Indexed {res['num_chunks']} chunks in {elapsed}s")
                    else:
                        st.error(f"Upload failed: {response.text}")
                except requests.RequestException as e:
                    st.error(f"Connection error: {e}")

    st.divider()
    st.subheader("3. Retrieval & LLM (Live)")
    k_value = st.slider(
        "Top-K Retrieved Chunks",
        min_value=1,
        max_value=10,
        value=4,
        step=1,
        help="How many chunks FAISS sends to the LLM for each question.",
    )
    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.0,
        step=0.1,
        help="0.0 = deterministic & factual; higher = more creative.",
    )

    st.divider()
    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
    with col_b:
        if st.button("Clear Logs", use_container_width=True):
            st.session_state.run_history = []
            st.rerun()


# ---------------- MAIN HEADER & KPI STRIP ----------------
st.title("📄 PDF RAG Playground")
st.caption("Experiment with chunking, retrieval Top-K, and LLM temperature in real time.")

cfg = st.session_state.indexed_config
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Active PDF", cfg["filename"][:18] + ("…" if len(cfg["filename"]) > 18 else "") if cfg else "None")
k2.metric("Total Chunks", cfg["num_chunks"] if cfg else "—", f"{cfg['index_time_s']}s" if cfg else None)
k3.metric("Chunk Size / Overlap", f"{cfg['chunk_size']} / {cfg['chunk_overlap']}" if cfg else f"{chunk_size} / {chunk_overlap}")
k4.metric("Top-K (Live)", k_value)
k5.metric("Temperature (Live)", temperature)

tab_chat, tab_compare = st.tabs(["💬 Chat & Retrieved Sources", "🧪 Experiment Log"])

# ---------------- TAB 1: CHAT ----------------
with tab_chat:
    if not cfg:
        st.info("👈 Upload a PDF in the sidebar and click **Process / Re-index PDF** to start.")
    elif not st.session_state.messages:
        st.markdown("##### Quick Test Prompts")
        p1, p2, p3 = st.columns(3)
        if p1.button("Summarize the main topic", use_container_width=True):
            st.session_state.pending_prompt = "Summarize the main topic and architecture described in this document."
        if p2.button("List key components", use_container_width=True):
            st.session_state.pending_prompt = "List the key components or services mentioned in the document."
        if p3.button("Key takeaways", use_container_width=True):
            st.session_state.pending_prompt = "What are the most important takeaways from this PDF?"

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("meta"):
                st.caption(message["meta"])
            if message.get("sources"):
                with st.expander(f"🔎 Inspect {len(message['sources'])} retrieved chunks"):
                    for i, src in enumerate(message["sources"], 1):
                        st.markdown(
                            f"""<div class="chunk-card">
                            <strong>Chunk {i} &middot; Page {src['page']}</strong><br>
                            {src['preview']}...
                            </div>""",
                            unsafe_allow_html=True,
                        )

    user_question = st.chat_input("Ask a question about the uploaded PDF...")
    if st.session_state.pending_prompt:
        user_question = st.session_state.pending_prompt
        st.session_state.pending_prompt = None

    if user_question:
        if not cfg:
            st.warning("Upload and index a PDF in the sidebar first.")
        else:
            st.session_state.messages.append({"role": "user", "content": user_question})
            with st.chat_message("user"):
                st.markdown(user_question)

            with st.chat_message("assistant"):
                start = time.perf_counter()
                with st.spinner(f"Retrieving top {k_value} chunks & generating..."):
                    try:
                        response = requests.post(
                            f"{BACKEND_URL}/ask",
                            json={
                                "question": user_question,
                                "k": k_value,
                                "temperature": temperature,
                            },
                            timeout=120,
                        )
                        latency = round(time.perf_counter() - start, 2)
                        if response.status_code == 200:
                            data = response.json()
                            answer = data["answer"]
                            sources = data["sources"]
                            meta = (
                                f"⏱️ {latency}s  |  "
                                f"k={k_value}  |  temp={temperature}  |  "
                                f"chunk={cfg['chunk_size']}/{cfg['chunk_overlap']}  |  "
                                f"answer={len(answer)} chars"
                            )

                            st.markdown(answer)
                            st.caption(meta)
                            with st.expander(f"🔎 Inspect {len(sources)} retrieved chunks"):
                                for i, src in enumerate(sources, 1):
                                    st.markdown(
                                        f"""<div class="chunk-card">
                                        <strong>Chunk {i} &middot; Page {src['page']}</strong><br>
                                        {src['preview']}...
                                        </div>""",
                                        unsafe_allow_html=True,
                                    )

                            st.session_state.messages.append(
                                {
                                    "role": "assistant",
                                    "content": answer,
                                    "meta": meta,
                                    "sources": sources,
                                }
                            )
                            st.session_state.run_history.insert(
                                0,
                                {
                                    "Question": user_question,
                                    "Chunks": cfg["num_chunks"],
                                    "Size": cfg["chunk_size"],
                                    "Overlap": cfg["chunk_overlap"],
                                    "Top-K": k_value,
                                    "Temp": temperature,
                                    "Latency (s)": latency,
                                    "Answer Preview": answer[:140] + ("..." if len(answer) > 140 else ""),
                                },
                            )
                        else:
                            st.error(f"Error: {response.text}")
                    except requests.RequestException as e:
                        st.error(f"Backend error: {e}")

# ---------------- TAB 2: EXPERIMENT LOG ----------------
with tab_compare:
    st.subheader("Parameter Experiment History")
    if not st.session_state.run_history:
        st.info("Ask a few questions with different **Chunk Size**, **Overlap**, **Top-K**, or **Temperature** values to compare them here.")
    else:
        st.dataframe(
            st.session_state.run_history,
            use_container_width=True,
            hide_index=True,
        )
