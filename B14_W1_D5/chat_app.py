import json
import sqlite3
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
import streamlit as st

DEFAULT_MODEL = "qwen3.5:9b"
PRESET_MODELS = [DEFAULT_MODEL, "qwen2.5:0.5b"]
DEFAULT_OLLAMA_URL = "http://localhost:11434"
MAX_SAVED_HISTORIES = 100
DB_PATH = Path(__file__).with_name("chat_history.db")

# Page Configuration
st.set_page_config(
    page_title="KRATOS AI • Local Intelligence",
    page_icon="⚔️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS (adapts cleanly to both Light & Dark Streamlit themes)
st.markdown(
    """
<style>
    .block-container {
        padding-top: 1.25rem;
        padding-bottom: 2rem;
        max-width: 960px;
    }
    /* Compact sidebar so all sections fit in one viewport */
    section[data-testid="stSidebar"] .block-container {
        padding-top: 0.75rem;
        padding-bottom: 0.75rem;
    }
    section[data-testid="stSidebar"] hr {
        margin: 0.45rem 0;
    }
    section[data-testid="stSidebar"] .stElementContainer {
        margin-bottom: 0.2rem;
    }
    /* Awesome KRATOS AI Hero Banner */
    .hero-card {
        background: linear-gradient(135deg, rgba(220, 38, 38, 0.16), rgba(124, 58, 237, 0.16));
        border: 1px solid rgba(220, 38, 38, 0.30);
        border-radius: 18px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.15rem;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.12);
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 800;
        letter-spacing: 0.04em;
        margin: 0 0 0.45rem 0;
        background: linear-gradient(90deg, #ef4444, #f97316, #a855f7);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-sub {
        font-size: 0.92rem;
        margin: 0;
    }
    .badge {
        display: inline-block;
        padding: 0.22rem 0.7rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        margin-right: 0.4rem;
        border: 1px solid rgba(128, 128, 128, 0.3);
        background: rgba(128, 128, 128, 0.1);
    }
    .status-online {
        color: #10b981;
        border-color: rgba(16, 185, 129, 0.4);
        background: rgba(16, 185, 129, 0.12);
    }
    .status-offline {
        color: #ef4444;
        border-color: rgba(239, 68, 68, 0.4);
        background: rgba(239, 68, 68, 0.12);
    }
    .stChatMessage {
        border-radius: 14px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.5rem;
        border: 1px solid rgba(128, 128, 128, 0.14);
    }
</style>
""",
    unsafe_allow_html=True,
)


def fetch_installed_models(base_url: str) -> tuple[bool, list[str]]:
    """Check if Ollama is reachable and return installed model names."""
    try:
        req = urllib.request.Request(f"{base_url.rstrip('/')}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=2) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = [m["name"] for m in data.get("models", []) if "name" in m]
            return True, models
    except Exception:
        return False, []


def unload_model(base_url: str, model: str) -> bool:
    """Immediately unload a model from RAM/VRAM via keep_alive=0."""
    payload = json.dumps({"model": model, "messages": [], "keep_alive": 0}).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            resp.read()
        return True
    except Exception:
        return False


def model_supports_thinking(model: str) -> bool:
    """Return True if the Ollama model family supports the `think` parameter."""
    lower = model.lower()
    return any(tag in lower for tag in ("qwen3", "deepseek-r1", "qwq", "gpt-oss"))


def stream_ollama_chat(
    base_url: str,
    model: str,
    messages: list[dict],
    think: bool,
    options: dict,
    keep_alive: str | int,
):
    """Yield (thinking_delta, content_delta, stats_dict) tuples from Ollama /api/chat."""
    body = {
        "model": model,
        "messages": messages,
        "stream": True,
        "keep_alive": keep_alive,
        "options": options,
    }
    if model_supports_thinking(model):
        body["think"] = think
    payload = json.dumps(body).encode("utf-8")

    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw_line in resp:
            if not raw_line.strip():
                continue
            chunk = json.loads(raw_line.decode("utf-8"))
            msg = chunk.get("message", {})
            thinking_delta = msg.get("thinking", "") or ""
            content_delta = msg.get("content", "") or ""
            stats = None
            if chunk.get("done"):
                eval_count = chunk.get("eval_count", 0)
                eval_dur_ns = chunk.get("eval_duration", 0)
                tps = (eval_count / (eval_dur_ns / 1e9)) if eval_dur_ns > 0 else 0.0
                stats = {
                    "tokens": eval_count,
                    "tps": tps,
                }
            yield thinking_delta, content_delta, stats


def init_db() -> None:
    """Create the local SQLite table for persistent chat histories if missing."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                updated_at REAL NOT NULL,
                messages TEXT NOT NULL
            )
            """
        )


def list_conversations() -> list[dict]:
    """Return up to the last MAX_SAVED_HISTORIES conversations, newest first."""
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            "SELECT id, title, updated_at, messages FROM conversations ORDER BY updated_at DESC LIMIT ?",
            (MAX_SAVED_HISTORIES,),
        ).fetchall()
    return [
        {
            "id": row[0],
            "title": row[1],
            "updated_at": row[2],
            "messages": json.loads(row[3]),
        }
        for row in rows
    ]


def save_conversation(conv_id: str, messages: list[dict]) -> None:
    """Save or update a conversation and prune older ones beyond MAX_SAVED_HISTORIES."""
    if not messages:
        return
    first_user = next((m["content"] for m in messages if m["role"] == "user"), "New Chat")
    title = first_user.strip().replace("\n", " ")[:42]
    if len(first_user.strip()) > 42:
        title += "…"

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO conversations (id, title, updated_at, messages)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                title = excluded.title,
                updated_at = excluded.updated_at,
                messages = excluded.messages
            """,
            (conv_id, title, time.time(), json.dumps(messages)),
        )
        conn.execute(
            """
            DELETE FROM conversations
            WHERE id NOT IN (
                SELECT id FROM conversations ORDER BY updated_at DESC LIMIT ?
            )
            """,
            (MAX_SAVED_HISTORIES,),
        )


def delete_conversation(conv_id: str) -> None:
    """Delete a single saved conversation."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))


def clear_all_conversations() -> None:
    """Delete all saved conversations."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM conversations")


init_db()

# Initialize Session State
if "conv_id" not in st.session_state:
    st.session_state.conv_id = str(uuid.uuid4())
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

# Sidebar Configuration (Compact single-viewport layout)
with st.sidebar:
    st.markdown("### ⚔️ KRATOS AI")

    if "ollama_url" not in st.session_state:
        st.session_state.ollama_url = DEFAULT_OLLAMA_URL
    ollama_url = st.session_state.ollama_url
    is_online, installed_models = fetch_installed_models(ollama_url)

    model_options = list(PRESET_MODELS)
    for m in installed_models:
        if m not in model_options:
            model_options.append(m)
    default_idx = model_options.index(DEFAULT_MODEL)

    model_name = st.selectbox("🤖 Model", options=model_options, index=default_idx)

    col1, col2 = st.columns(2)
    with col1:
        if st.button("➕ New Chat", use_container_width=True):
            st.session_state.conv_id = str(uuid.uuid4())
            st.session_state.chat_history = []
            st.rerun()
    with col2:
        if st.button("⏏️ Free RAM", use_container_width=True, help="Unload model from RAM now"):
            if unload_model(ollama_url, model_name):
                st.toast(f"Unloaded {model_name} from RAM", icon="✅")
            else:
                st.toast("Could not reach Ollama to unload", icon="⚠️")

    # Middle Section: Chat History (bounded container so sidebar never overflows)
    saved_chats = list_conversations()
    st.divider()
    h_col1, h_col2 = st.columns([0.68, 0.32])
    h_col1.markdown(f"**💬 History ({len(saved_chats)}/{MAX_SAVED_HISTORIES})**")
    if saved_chats and h_col2.button("🧹 Clear", use_container_width=True, help="Clear all saved history"):
        clear_all_conversations()
        st.session_state.conv_id = str(uuid.uuid4())
        st.session_state.chat_history = []
        st.rerun()

    if saved_chats:
        with st.container(height=165, border=False):
            for chat in saved_chats:
                is_active = chat["id"] == st.session_state.conv_id
                c1, c2 = st.columns([0.82, 0.18])
                label = f"{'▶ ' if is_active else ''}{chat['title']}"
                if c1.button(label, key=f"load_{chat['id']}", use_container_width=True):
                    st.session_state.conv_id = chat["id"]
                    st.session_state.chat_history = chat["messages"]
                    st.rerun()
                if c2.button("🗑️", key=f"del_{chat['id']}", help="Delete chat"):
                    delete_conversation(chat["id"])
                    if is_active:
                        st.session_state.conv_id = str(uuid.uuid4())
                        st.session_state.chat_history = []
                    st.rerun()
    else:
        st.caption("No saved chats yet.")

    # Bottom Section: Model Behavior
    st.divider()
    st.markdown("**🎛️ Model Behavior**")

    supports_thinking = model_supports_thinking(model_name)
    enable_reasoning = st.toggle(
        "Reasoning Mode (Accurate)",
        value=True,
        disabled=not supports_thinking,
        help=(
            "Enabled by default to match terminal accuracy. Turn off only for quick trivial chats."
            if supports_thinking
            else f"`{model_name}` does not support thinking mode."
        ),
    )
    effective_reasoning = enable_reasoning and supports_thinking
    show_thinking = st.toggle(
        "Show Thinking Trace",
        value=False,
        disabled=not effective_reasoning,
        help="Model still reasons in background for accuracy; toggle on to inspect its thoughts.",
    )
    strict_mode = st.toggle(
        "🎯 Strict / Deterministic Mode",
        value=False,
        help=(
            "Locks Temperature=0.0, Top-K=1, Top-P=1.0, Repeat Penalty=1.0, Seed=42 "
            "to test the model's exact zero-randomness knowledge ceiling."
        ),
    )
    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.5,
        value=0.6,
        step=0.1,
        disabled=strict_mode,
    )

    keep_alive_choice = st.selectbox(
        "Keep Model in RAM",
        options=["0 (Unload immediately)", "5m (Default)", "30m", "-1 (Keep loaded)"],
        index=2,
        help="Keeps the model warm in RAM/VRAM for faster responses.",
    )
    keep_alive_map = {
        "0 (Unload immediately)": 0,
        "5m (Default)": "5m",
        "30m": "30m",
        "-1 (Keep loaded)": -1,
    }
    keep_alive_val = keep_alive_map[keep_alive_choice]

    with st.expander("⚙️ Advanced (Server, Sampling & Prompt)", expanded=False):
        st.session_state.ollama_url = st.text_input("Ollama Server URL", value=ollama_url)
        top_k = st.number_input(
            "Top-K", min_value=1, max_value=200, value=40, step=1, disabled=strict_mode
        )
        top_p = st.slider(
            "Top-P", min_value=0.1, max_value=1.0, value=0.9, step=0.05, disabled=strict_mode
        )
        repeat_penalty = st.slider(
            "Repeat Penalty",
            min_value=0.8,
            max_value=1.5,
            value=1.1,
            step=0.05,
            disabled=strict_mode,
        )
        seed = st.number_input(
            "Seed (0 = random)",
            min_value=0,
            max_value=2_147_483_647,
            value=0,
            step=1,
            disabled=strict_mode,
        )
        system_prompt = st.text_area(
            "System Prompt (Optional)",
            value="",
            placeholder="Leave empty to match terminal `ollama run` behavior...",
            height=80,
        )

    if strict_mode:
        ollama_options = {
            "temperature": 0.0,
            "top_k": 1,
            "top_p": 1.0,
            "repeat_penalty": 1.0,
            "seed": 42,
        }
    else:
        ollama_options = {
            "temperature": temperature,
            "top_k": int(top_k),
            "top_p": float(top_p),
            "repeat_penalty": float(repeat_penalty),
        }
        if int(seed) > 0:
            ollama_options["seed"] = int(seed)

# Hero Header
status_badge = (
    '<span class="badge status-online">● Ollama Online</span>'
    if is_online
    else '<span class="badge status-offline">● Ollama Offline</span>'
)
thinking_badge = (
    '<span class="badge">🧠 Reasoning: ON</span>'
    if effective_reasoning
    else '<span class="badge">⚡ Fast Mode</span>'
)
strict_badge = '<span class="badge">🎯 Strict (Temp 0)</span>' if strict_mode else ""

st.markdown(
    f"""
<div class="hero-card">
    <div class="hero-title">⚔️ KRATOS AI</div>
    <p class="hero-sub">
        {status_badge}
        <span class="badge">🤖 {model_name}</span>
        {thinking_badge}
        {strict_badge}
    </p>
</div>
""",
    unsafe_allow_html=True,
)

if not is_online:
    st.warning(
        f"Cannot reach Ollama at `{ollama_url}`. Make sure the Ollama app is running "
        f"or start it with `ollama serve`."
    )

# Quick-Start Prompt Chips when chat is empty
if not st.session_state.chat_history:
    st.markdown("##### 💡 Try asking:")
    suggestions = [
        "Explain how LLM quantization works in simple terms.",
        "Write a clean Python function to parse a JSON file safely.",
        "Give me 5 productivity tips for learning AI engineering.",
        "Compare RAG vs fine-tuning with pros and cons.",
    ]
    cols = st.columns(2)
    for idx, suggestion in enumerate(suggestions):
        if cols[idx % 2].button(suggestion, use_container_width=True, key=f"sugg_{idx}"):
            st.session_state.pending_prompt = suggestion
            st.rerun()

# Render Existing Chat History
for message in st.session_state.chat_history:
    role = message["role"]
    avatar = "🧑" if role == "user" else "⚔️"
    with st.chat_message(role, avatar=avatar):
        if role == "assistant" and message.get("thinking"):
            with st.expander("🧠 Thinking Process", expanded=False):
                st.markdown(message["thinking"])
        st.markdown(message["content"])
        if message.get("meta"):
            st.caption(message["meta"])

# Chat Input (either typed or clicked from suggestion chip)
user_input = st.chat_input(f"Ask {model_name} anything...")
prompt = st.session_state.pending_prompt or user_input
st.session_state.pending_prompt = None

if prompt:
    with st.chat_message("user", avatar="🧑"):
        st.markdown(prompt)

    st.session_state.chat_history.append({"role": "user", "content": prompt})

    # Build API message payload
    api_messages = []
    if system_prompt.strip():
        api_messages.append({"role": "system", "content": system_prompt.strip()})
    for m in st.session_state.chat_history:
        api_messages.append({"role": m["role"], "content": m["content"]})

    with st.chat_message("assistant", avatar="⚔️"):
        thinking_expander = (
            st.expander("🧠 Thinking Process", expanded=True)
            if (effective_reasoning and show_thinking)
            else None
        )
        thinking_placeholder = thinking_expander.empty() if thinking_expander else None
        response_placeholder = st.empty()

        full_thinking = ""
        full_response = ""
        meta_text = ""
        start_time = time.perf_counter()
        last_status_update = 0.0

        try:
            response_placeholder.markdown(
                "🧠 *Reasoning...*" if effective_reasoning else "⏳ *Generating...*"
            )
            for t_delta, c_delta, stats in stream_ollama_chat(
                base_url=ollama_url,
                model=model_name,
                messages=api_messages,
                think=effective_reasoning,
                options=ollama_options,
                keep_alive=keep_alive_val,
            ):
                if t_delta:
                    full_thinking += t_delta
                    if thinking_placeholder is not None:
                        thinking_placeholder.markdown(full_thinking + " ▌")
                    elif not full_response:
                        now = time.perf_counter()
                        if now - last_status_update > 0.35:
                            last_status_update = now
                            response_placeholder.markdown(
                                f"🧠 *Reasoning... ({now - start_time:.1f}s)*"
                            )
                if c_delta:
                    full_response += c_delta
                    response_placeholder.markdown(full_response + " ▌")
                if stats is not None:
                    elapsed = time.perf_counter() - start_time
                    meta_text = (
                        f"⚡ {stats['tokens']} tokens • "
                        f"{stats['tps']:.1f} tok/s • "
                        f"{elapsed:.1f}s"
                    )

            if thinking_placeholder is not None:
                thinking_placeholder.markdown(full_thinking or "*No thinking trace emitted.*")

            if not full_response:
                full_response = "*No response returned by model.*"
            response_placeholder.markdown(full_response)

            if meta_text:
                st.caption(meta_text)

            st.session_state.chat_history.append(
                {
                    "role": "assistant",
                    "content": full_response,
                    "thinking": full_thinking if (effective_reasoning and show_thinking) else "",
                    "meta": meta_text,
                }
            )
            save_conversation(st.session_state.conv_id, st.session_state.chat_history)

        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="ignore")
            st.error(
                f"Ollama HTTP {e.code}: {err_body or e.reason}. "
                f"Make sure `{model_name}` is pulled (`ollama pull {model_name}`)."
            )
        except urllib.error.URLError:
            st.error(
                f"Could not connect to Ollama at `{ollama_url}`. "
                "Start Ollama and try again."
            )
        except Exception as e:
            st.error(f"Unexpected error: {e}")
