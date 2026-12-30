import hashlib
import html
import json
import re
from typing import Any
from urllib.parse import urlparse

import streamlit as st
from core.guardrails import is_nemo_available
from core.rag_pipeline import RAGConfig
from eval.deepeval_eval import (
    build_retrieval_context,
    evaluate_single_turn,
    is_deepeval_available,
)


# ------------------------------------------------------------------
# Theme Palettes (Selectable Live in Sidebar)
# ------------------------------------------------------------------
UI_THEMES: dict[str, dict[str, str]] = {
    "⚡ Neuro Obsidian & Cobalt": {
        "is_dark_shell": "1",
        "hero_bg": (
            "radial-gradient(circle at 78% 28%, rgba(79, 107, 255, 0.44) 0%, rgba(79, 107, 255, 0.14) 36%, transparent 68%),"
            "radial-gradient(circle at 12% 85%, rgba(56, 189, 248, 0.16) 0%, transparent 45%),"
            "linear-gradient(145deg, #0b0e17 0%, #101524 58%, #141b33 100%)"
        ),
        "hero_border": "rgba(99, 123, 255, 0.28)",
        "hero_shadow": "rgba(5, 8, 18, 0.65)",
        "hero_subtitle": "#cbd5e1",
        "kicker_bg": "rgba(79, 107, 255, 0.18)",
        "kicker_border": "rgba(129, 140, 248, 0.42)",
        "kicker_text": "#c7d2fe",
        "accent": "#4f6bff",
        "accent_bright": "#7088ff",
        "accent_secondary": "#38bdf8",
        "accent_soft": "rgba(79, 107, 255, 0.14)",
        "accent_border": "rgba(99, 123, 255, 0.36)",
        "pill_active_bg": "rgba(79, 107, 255, 0.26)",
        "pill_active_border": "rgba(129, 140, 248, 0.68)",
        "dot_on": "#4f6bff",
        "graph_node_fill": "#141b33",
        "graph_node_border": "#4f6bff",
    },
    "🇮🇳 Civic Indigo & Saffron": {
        "hero_bg": (
            "radial-gradient(circle at 86% 16%, rgba(251, 191, 36, 0.24) 0%, transparent 40%),"
            "radial-gradient(circle at 12% 88%, rgba(56, 189, 248, 0.20) 0%, transparent 42%),"
            "linear-gradient(135deg, #1e1b4b 0%, #312e81 52%, #3730a3 100%)"
        ),
        "hero_border": "rgba(165, 180, 252, 0.30)",
        "hero_shadow": "rgba(30, 27, 75, 0.32)",
        "hero_subtitle": "#e0e7ff",
        "kicker_bg": "rgba(251, 191, 36, 0.18)",
        "kicker_border": "rgba(251, 191, 36, 0.50)",
        "kicker_text": "#fde68a",
        "accent": "#6366f1",
        "accent_bright": "#818cf8",
        "accent_secondary": "#f59e0b",
        "accent_soft": "rgba(99, 102, 241, 0.14)",
        "accent_border": "rgba(129, 140, 248, 0.42)",
        "pill_active_bg": "rgba(251, 191, 36, 0.22)",
        "pill_active_border": "rgba(252, 211, 77, 0.65)",
        "dot_on": "#fbbf24",
        "graph_node_fill": "#312e81",
        "graph_node_border": "#fbbf24",
    },
    "🌾 Terracotta & Harvest Gold": {
        "hero_bg": (
            "radial-gradient(circle at 86% 18%, rgba(251, 191, 36, 0.24) 0%, transparent 40%),"
            "radial-gradient(circle at 14% 85%, rgba(249, 115, 22, 0.22) 0%, transparent 42%),"
            "linear-gradient(135deg, #431407 0%, #7c2d12 52%, #9a3412 100%)"
        ),
        "hero_border": "rgba(253, 186, 116, 0.28)",
        "hero_shadow": "rgba(67, 20, 7, 0.30)",
        "hero_subtitle": "#ffedd5",
        "kicker_bg": "rgba(251, 191, 36, 0.20)",
        "kicker_border": "rgba(251, 191, 36, 0.52)",
        "kicker_text": "#fef08a",
        "accent": "#ea580c",
        "accent_bright": "#fb923c",
        "accent_secondary": "#eab308",
        "accent_soft": "rgba(234, 88, 12, 0.14)",
        "accent_border": "rgba(251, 146, 60, 0.42)",
        "pill_active_bg": "rgba(251, 191, 36, 0.22)",
        "pill_active_border": "rgba(253, 224, 71, 0.62)",
        "dot_on": "#fde047",
        "graph_node_fill": "#7c2d12",
        "graph_node_border": "#fb923c",
    },
    "🌊 Midnight Slate & Violet": {
        "hero_bg": (
            "radial-gradient(circle at 86% 16%, rgba(168, 85, 247, 0.26) 0%, transparent 42%),"
            "radial-gradient(circle at 12% 86%, rgba(56, 189, 248, 0.18) 0%, transparent 40%),"
            "linear-gradient(135deg, #0f172a 0%, #1e1b4b 50%, #4c1d95 100%)"
        ),
        "hero_border": "rgba(192, 132, 252, 0.28)",
        "hero_shadow": "rgba(15, 23, 42, 0.36)",
        "hero_subtitle": "#e2e8f0",
        "kicker_bg": "rgba(56, 189, 248, 0.16)",
        "kicker_border": "rgba(56, 189, 248, 0.48)",
        "kicker_text": "#bae6fd",
        "accent": "#a855f7",
        "accent_bright": "#c084fc",
        "accent_secondary": "#38bdf8",
        "accent_soft": "rgba(168, 85, 247, 0.14)",
        "accent_border": "rgba(192, 132, 252, 0.42)",
        "pill_active_bg": "rgba(168, 85, 247, 0.26)",
        "pill_active_border": "rgba(216, 180, 254, 0.65)",
        "dot_on": "#38bdf8",
        "graph_node_fill": "#4c1d95",
        "graph_node_border": "#38bdf8",
    },
}

DEFAULT_THEME = "⚡ Neuro Obsidian & Cobalt"


def _get_theme() -> dict[str, str]:
    name = st.session_state.get("ui_theme", DEFAULT_THEME)
    return UI_THEMES.get(name, UI_THEMES[DEFAULT_THEME])


# ------------------------------------------------------------------
# Sample Prompts & Presets
# ------------------------------------------------------------------
SAMPLE_CATEGORIES: dict[str, dict[str, Any]] = {
    "💰 Subsidies": {
        "desc": "Explore capital subsidies, SC/ST farmer benefits, and machinery hire tariffs.",
        "prompts": [
            "What is the subsidy for replacing old pumpsets below 5 HP for SC/ST farmers?",
            "What are the hourly hire charges for Tractor, Bulldozer, and Combine Harvester under the Land Development Scheme?",
        ],
    },
    "🗺️ Districts & Officers": {
        "desc": "Trace district-level scheme coverage and designated agricultural contact officers.",
        "prompts": [
            "Which districts are covered under NABARD assisted Rain Water Harvesting Programme and which officer should farmers contact?",
            "Which districts implement the National Food Security Mission (NFSM) Rice scheme in Tamil Nadu and what is the transplanter subsidy?",
        ],
    },
    "⚖️ Multi-State Compare": {
        "desc": "Cross-compare schemes across Tamil Nadu, Kerala, Karnataka, and Central programs.",
        "prompts": [
            "Compare the paddy subsidies and contact officers for farmers in Tamil Nadu's Seed Village Scheme and Kerala's Crop Insurance Scheme.",
            "Compare short-term Crop Loan, Kisan Credit Card Scheme (KCCS), and Agricultural Term Loan under Central Schemes.",
        ],
    },
    "🌐 Live Web Fallback": {
        "desc": "Test real-time DuckDuckGo fallback when queries go beyond the local knowledge base.",
        "prompts": [
            "What are the latest 2026 Tamil Nadu agriculture schemes announced on tnagrisnet?",
            "What is the current PM-KISAN annual financial benefit and installment structure in India?",
        ],
    },
}

PRESET_PROFILES: dict[str, dict[str, bool]] = {
    "🤖 Auto": {
        "auto_router": True,
        "use_vector": True,
        "use_bm25": True,
        "use_rerank": True,
        "use_neo4j": True,
        "use_fusion": False,
        "use_self_rag": True,
        "use_crag": True,
    },
    "🧬 Hybrid Graph": {
        "auto_router": False,
        "use_vector": True,
        "use_bm25": True,
        "use_rerank": True,
        "use_neo4j": True,
        "use_fusion": True,
        "use_self_rag": True,
        "use_crag": True,
    },
    "📄 Standard RAG": {
        "auto_router": False,
        "use_vector": True,
        "use_bm25": True,
        "use_rerank": True,
        "use_neo4j": False,
        "use_fusion": False,
        "use_self_rag": True,
        "use_crag": True,
    },
    "🕸️ Graph Only": {
        "auto_router": False,
        "use_vector": False,
        "use_bm25": False,
        "use_rerank": False,
        "use_neo4j": True,
        "use_fusion": False,
        "use_self_rag": True,
        "use_crag": True,
    },
    "🛠️ Custom": {},
}


# ------------------------------------------------------------------
# Custom CSS Theme (Dynamic & Light/Dark Adaptive)
# ------------------------------------------------------------------
def inject_custom_css() -> None:
    """Inject modern theme-aware styling that adapts cleanly to light and dark modes."""
    t = _get_theme()
    dark_shell_css = ""
    if t.get("is_dark_shell") == "1":
        dark_shell_css = """
        [data-testid="stAppViewContainer"], .stApp {
            background: radial-gradient(circle at 85% 8%, rgba(79, 107, 255, 0.12) 0%, transparent 38%), #090b10 !important;
            color: #f8fafc !important;
        }
        [data-testid="stHeader"] {
            background: rgba(9, 11, 16, 0.78) !important;
            backdrop-filter: blur(10px);
        }
        [data-testid="stSidebar"] {
            background: #0d1017 !important;
            border-right: 1px solid rgba(255, 255, 255, 0.07) !important;
        }
        [data-testid="stSidebar"] * {
            color: #e2e8f0;
        }
        [data-testid="stChatMessage"],
        .capability-card,
        .metric-card,
        .grade-card-ring,
        .grade-card,
        .source-card,
        .session-kpi,
        .stage-flow,
        .chunk-header-card,
        .triple-card,
        .timeline-item {
            background: #10141e !important;
            border-color: rgba(255, 255, 255, 0.08) !important;
            color: #f1f5f9 !important;
        }
        .stButton > button, .stDownloadButton > button {
            background: #141926 !important;
            border: 1px solid rgba(255, 255, 255, 0.10) !important;
            color: #f8fafc !important;
            border-radius: 12px !important;
            transition: all 0.18s ease !important;
        }
        .stButton > button:hover, .stDownloadButton > button:hover {
            background: linear-gradient(135deg, #4f6bff 0%, #3b55e6 100%) !important;
            border-color: rgba(129, 140, 248, 0.65) !important;
            color: #ffffff !important;
            box-shadow: 0 6px 18px rgba(79, 107, 255, 0.35) !important;
        }
        [data-testid="stBottom"] {
            background: rgba(9, 11, 16, 0.90) !important;
            border-top: 1px solid rgba(255, 255, 255, 0.06);
        }
        """

    st.markdown(
        f"""
        <style>
        {dark_shell_css}
        :root {{
            --ui-accent: {t['accent']};
            --ui-accent-bright: {t['accent_bright']};
            --ui-accent-secondary: {t['accent_secondary']};
            --ui-accent-soft: {t['accent_soft']};
            --ui-accent-border: {t['accent_border']};
        }}

        /* Layout breathing room */
        .block-container {{
            padding-top: 1.4rem;
            padding-bottom: 2.8rem;
            max-width: 1200px;
        }}

        /* Hero Banner */
        .hero-banner {{
            position: relative;
            overflow: hidden;
            background: {t['hero_bg']};
            border: 1px solid {t['hero_border']};
            border-radius: 20px;
            padding: 1.55rem 1.85rem 1.35rem 1.85rem;
            color: #f8fafc;
            box-shadow: 0 14px 34px {t['hero_shadow']};
            margin-bottom: 1.2rem;
        }}
        .hero-banner::after {{
            content: "";
            position: absolute;
            inset: 0;
            background-image: radial-gradient(rgba(255, 255, 255, 0.08) 1px, transparent 1px);
            background-size: 18px 18px;
            pointer-events: none;
            mask-image: linear-gradient(135deg, transparent 35%, rgba(0, 0, 0, 0.65) 100%);
        }}
        .hero-banner > * {{
            position: relative;
            z-index: 1;
        }}

        /* Chat Message Glass Polish */
        [data-testid="stChatMessage"] {{
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 16px;
            padding: 0.75rem 1rem;
            background: rgba(148, 163, 184, 0.03);
            margin-bottom: 0.65rem;
            transition: border-color 0.2s ease;
        }}
        [data-testid="stChatMessage"]:hover {{
            border-color: var(--ui-accent-border);
        }}
        .hero-top-row {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.6rem;
            margin-bottom: 0.55rem;
        }}
        .hero-kicker {{
            display: inline-flex;
            align-items: center;
            gap: 0.38rem;
            background: {t['kicker_bg']};
            border: 1px solid {t['kicker_border']};
            color: {t['kicker_text']};
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            padding: 0.24rem 0.7rem;
            border-radius: 999px;
        }}
        .hero-meta-badges {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.4rem;
        }}
        .hero-meta-tag {{
            font-size: 0.72rem;
            font-weight: 600;
            color: {t['hero_subtitle']};
            background: rgba(255, 255, 255, 0.10);
            border: 1px solid rgba(255, 255, 255, 0.18);
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
        }}
        .hero-title {{
            font-size: 1.82rem;
            font-weight: 800;
            margin: 0 0 0.35rem 0;
            line-height: 1.18;
            letter-spacing: -0.01em;
            color: #ffffff;
        }}
        .hero-subtitle {{
            font-size: 0.94rem;
            color: {t['hero_subtitle']};
            margin: 0 0 1rem 0;
            line-height: 1.48;
            max-width: 880px;
        }}
        .pill-row {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.42rem;
        }}
        .tech-pill {{
            display: inline-flex;
            align-items: center;
            gap: 0.34rem;
            font-size: 0.74rem;
            font-weight: 600;
            padding: 0.24rem 0.68rem;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.12);
            border: 1px solid rgba(255, 255, 255, 0.2);
            color: #f8fafc;
        }}
        .tech-pill.active {{
            background: {t['pill_active_bg']};
            border-color: {t['pill_active_border']};
            color: #ffffff;
        }}
        .tech-pill.off {{
            background: rgba(15, 23, 42, 0.34);
            border-color: rgba(255, 255, 255, 0.10);
            color: rgba(255, 255, 255, 0.46);
            text-decoration: line-through;
        }}
        .pill-dot {{
            width: 6px;
            height: 6px;
            border-radius: 50%;
            display: inline-block;
        }}
        .pill-dot.on {{
            background: {t['dot_on']};
            box-shadow: 0 0 7px {t['dot_on']};
        }}
        .pill-dot.off {{
            background: rgba(255, 255, 255, 0.32);
        }}

        /* Sidebar Styling */
        .sidebar-brand {{
            background: var(--ui-accent-soft);
            border: 1px solid var(--ui-accent-border);
            border-radius: 14px;
            padding: 0.8rem 0.95rem;
            margin-bottom: 0.75rem;
        }}
        .sidebar-brand-title {{
            font-size: 1.05rem;
            font-weight: 800;
            margin: 0 0 0.15rem 0;
        }}
        .sidebar-brand-sub {{
            font-size: 0.78rem;
            opacity: 0.78;
            margin: 0;
            line-height: 1.35;
        }}
        .mode-card {{
            background: var(--ui-accent-soft);
            border: 1px solid var(--ui-accent-border);
            border-left: 4px solid var(--ui-accent);
            border-radius: 12px;
            padding: 0.72rem 0.85rem;
            margin: 0.45rem 0 0.65rem 0;
            font-size: 0.83rem;
            line-height: 1.4;
        }}
        .mini-topology {{
            border: 1px dashed rgba(148, 163, 184, 0.35);
            border-radius: 10px;
            padding: 0.45rem 0.65rem;
            font-size: 0.73rem;
            opacity: 0.86;
            margin-bottom: 0.75rem;
            line-height: 1.45;
        }}
        .session-kpi-grid {{
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.45rem;
            margin: 0.4rem 0 0.7rem 0;
        }}
        .session-kpi {{
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 10px;
            padding: 0.48rem 0.6rem;
            background: rgba(148, 163, 184, 0.06);
        }}
        .session-kpi-label {{
            font-size: 0.67rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            opacity: 0.68;
        }}
        .session-kpi-val {{
            font-size: 0.92rem;
            font-weight: 700;
            font-variant-numeric: tabular-nums;
        }}

        /* Welcome Capability Strip & Tip Banner */
        .capability-grid {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.65rem;
            margin: 0.25rem 0 0.9rem 0;
        }}
        @media (max-width: 900px) {{
            .capability-grid {{
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }}
        }}
        .capability-card {{
            border: 1px solid rgba(148, 163, 184, 0.24);
            border-top: 3px solid var(--ui-accent);
            border-radius: 14px;
            padding: 0.8rem 0.9rem;
            background: rgba(148, 163, 184, 0.05);
        }}
        .capability-icon {{
            font-size: 1.15rem;
            margin-bottom: 0.25rem;
        }}
        .capability-title {{
            font-size: 0.86rem;
            font-weight: 700;
            margin-bottom: 0.18rem;
        }}
        .capability-desc {{
            font-size: 0.77rem;
            opacity: 0.76;
            line-height: 1.38;
        }}
        .tip-banner {{
            border: 1px solid var(--ui-accent-border);
            background: var(--ui-accent-soft);
            border-radius: 12px;
            padding: 0.62rem 0.88rem;
            font-size: 0.82rem;
            margin: 0.65rem 0 0.2rem 0;
            line-height: 1.42;
        }}

        /* Stage Flow Stepper under Assistant Reply */
        .stage-flow {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.32rem;
            margin: 0.8rem 0 0.6rem 0;
            padding: 0.5rem 0.65rem;
            border-radius: 12px;
            border: 1px solid rgba(148, 163, 184, 0.22);
            background: rgba(148, 163, 184, 0.04);
        }}
        .stage-chip {{
            font-size: 0.72rem;
            font-weight: 600;
            padding: 0.2rem 0.55rem;
            border-radius: 8px;
            border: 1px solid rgba(148, 163, 184, 0.28);
            background: rgba(148, 163, 184, 0.08);
        }}
        .stage-chip.on {{
            border-color: var(--ui-accent-border);
            background: var(--ui-accent-soft);
            color: var(--ui-accent-bright);
        }}
        .stage-chip.warn {{
            border-color: rgba(245, 158, 11, 0.58);
            background: rgba(245, 158, 11, 0.14);
            color: #f59e0b;
        }}
        .stage-chip.off {{
            opacity: 0.46;
        }}
        .stage-arrow {{
            opacity: 0.4;
            font-size: 0.74rem;
            font-weight: 700;
        }}

        /* Evidence Mix Bar */
        .evidence-mix-wrap {{
            margin: 0.35rem 0 0.75rem 0;
        }}
        .evidence-mix-label {{
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            font-size: 0.73rem;
            opacity: 0.78;
            margin-bottom: 0.25rem;
        }}
        .evidence-mix-bar {{
            display: flex;
            height: 7px;
            border-radius: 999px;
            overflow: hidden;
            background: rgba(148, 163, 184, 0.18);
        }}
        .ev-seg-vec {{ background: var(--ui-accent); }}
        .ev-seg-graph {{ background: var(--ui-accent-secondary); }}
        .ev-seg-web {{ background: #38bdf8; }}

        /* Metric Cards */
        .metric-grid {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.65rem;
            margin: 0.4rem 0 0.7rem 0;
        }}
        @media (max-width: 768px) {{
            .metric-grid {{
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }}
        }}
        .metric-card {{
            border: 1px solid rgba(148, 163, 184, 0.24);
            border-radius: 14px;
            padding: 0.72rem 0.85rem;
            background: rgba(148, 163, 184, 0.06);
        }}
        .metric-label {{
            font-size: 0.7rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            opacity: 0.7;
            margin-bottom: 0.22rem;
            font-weight: 600;
        }}
        .metric-value {{
            font-size: 1.06rem;
            font-weight: 800;
            line-height: 1.25;
            font-variant-numeric: tabular-nums;
        }}
        .metric-sub {{
            font-size: 0.74rem;
            opacity: 0.72;
            margin-top: 0.2rem;
        }}
        .score-good {{ color: #10b981; }}
        .score-mid  {{ color: #f59e0b; }}
        .score-low  {{ color: #ef4444; }}

        .capability-card, .metric-card, .source-card {{
            transition: transform 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease;
        }}
        .capability-card:hover, .metric-card:hover, .source-card:hover {{
            transform: translateY(-2px);
            border-color: var(--ui-accent-border);
            box-shadow: 0 8px 20px rgba(15, 23, 42, 0.10);
        }}

        /* Guardrail Shield Strip */
        .shield-strip {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin: 0.25rem 0 0.65rem 0;
        }}
        .shield-pill {{
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            font-size: 0.73rem;
            font-weight: 600;
            padding: 0.22rem 0.62rem;
            border-radius: 999px;
            border: 1px solid rgba(148, 163, 184, 0.28);
            background: rgba(148, 163, 184, 0.06);
        }}
        .shield-pill.ok {{
            border-color: rgba(16, 185, 129, 0.42);
            background: rgba(16, 185, 129, 0.10);
            color: #10b981;
        }}
        .shield-pill.warn {{
            border-color: rgba(245, 158, 11, 0.48);
            background: rgba(245, 158, 11, 0.12);
            color: #f59e0b;
        }}
        .shield-pill.block {{
            border-color: rgba(239, 68, 68, 0.50);
            background: rgba(239, 68, 68, 0.12);
            color: #ef4444;
        }}

        /* Radial Ring Grade Card */
        .grade-card-ring {{
            display: flex;
            align-items: center;
            gap: 0.85rem;
            border: 1px solid rgba(148, 163, 184, 0.24);
            border-radius: 14px;
            padding: 0.8rem 0.95rem;
            background: rgba(148, 163, 184, 0.05);
            margin-bottom: 0.65rem;
        }}
        .grade-ring-wrap {{
            flex-shrink: 0;
            width: 56px;
            height: 56px;
        }}

        /* Numbered Vertical Execution Timeline */
        .timeline-wrap {{
            position: relative;
            padding-left: 1.65rem;
            margin: 0.4rem 0 0.8rem 0;
        }}
        .timeline-wrap::before {{
            content: "";
            position: absolute;
            left: 11px;
            top: 8px;
            bottom: 8px;
            width: 2px;
            background: linear-gradient(180deg, var(--ui-accent), var(--ui-accent-secondary));
            opacity: 0.45;
        }}
        .timeline-item {{
            position: relative;
            margin-bottom: 0.45rem;
            padding: 0.45rem 0.75rem;
            border: 1px solid rgba(148, 163, 184, 0.20);
            border-radius: 10px;
            background: rgba(148, 163, 184, 0.04);
            font-size: 0.82rem;
            line-height: 1.44;
        }}
        .timeline-num {{
            position: absolute;
            left: -1.65rem;
            top: 0.48rem;
            width: 22px;
            height: 22px;
            border-radius: 50%;
            background: var(--ui-accent);
            color: #ffffff;
            font-size: 0.66rem;
            font-weight: 800;
            display: flex;
            align-items: center;
            justify-content: center;
            font-variant-numeric: tabular-nums;
            box-shadow: 0 0 0 3px rgba(148, 163, 184, 0.14);
        }}

        /* Inspector Cards */
        .route-banner {{
            border: 1px solid var(--ui-accent-border);
            border-left: 4px solid var(--ui-accent);
            border-radius: 12px;
            padding: 0.72rem 0.9rem;
            background: var(--ui-accent-soft);
            margin-bottom: 0.75rem;
            font-size: 0.86rem;
            line-height: 1.45;
        }}
        .grade-card {{
            border: 1px solid rgba(148, 163, 184, 0.24);
            border-radius: 12px;
            padding: 0.75rem 0.9rem;
            background: rgba(148, 163, 184, 0.05);
            margin-bottom: 0.65rem;
        }}
        .grade-header {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem;
            margin-bottom: 0.35rem;
        }}
        .grade-title {{
            font-size: 0.86rem;
            font-weight: 700;
        }}
        .grade-pill {{
            font-size: 0.72rem;
            font-weight: 700;
            padding: 0.16rem 0.55rem;
            border-radius: 999px;
            font-variant-numeric: tabular-nums;
        }}
        .grade-pill.good {{
            background: rgba(16, 185, 129, 0.16);
            border: 1px solid rgba(16, 185, 129, 0.45);
            color: #10b981;
        }}
        .grade-pill.warn {{
            background: rgba(245, 158, 11, 0.16);
            border: 1px solid rgba(245, 158, 11, 0.45);
            color: #f59e0b;
        }}
        .grade-reason {{
            font-size: 0.82rem;
            opacity: 0.82;
            line-height: 1.42;
        }}
        .trace-step {{
            border-left: 2px solid var(--ui-accent);
            padding: 0.32rem 0.75rem;
            margin: 0.3rem 0;
            font-size: 0.83rem;
            line-height: 1.45;
            background: rgba(148, 163, 184, 0.04);
            border-radius: 0 8px 8px 0;
        }}
        .chunk-header-card {{
            border: 1px solid rgba(148, 163, 184, 0.24);
            border-left: 4px solid var(--ui-accent);
            border-radius: 10px;
            padding: 0.55rem 0.8rem;
            margin: 0.35rem 0 0.3rem 0;
            background: rgba(148, 163, 184, 0.05);
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem;
        }}
        .chunk-id-badge {{
            font-family: monospace;
            font-size: 0.78rem;
            font-weight: 700;
            padding: 0.14rem 0.48rem;
            border-radius: 6px;
            background: var(--ui-accent-soft);
            border: 1px solid var(--ui-accent-border);
            color: var(--ui-accent-bright);
        }}
        .entity-row {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.38rem;
            margin: 0.35rem 0 0.75rem 0;
        }}
        .entity-pill {{
            font-size: 0.76rem;
            font-weight: 600;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            background: var(--ui-accent-soft);
            border: 1px solid var(--ui-accent-border);
            color: var(--ui-accent-bright);
        }}
        .triple-card {{
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 8px;
            padding: 0.42rem 0.7rem;
            margin-bottom: 0.35rem;
            font-size: 0.81rem;
            background: rgba(148, 163, 184, 0.04);
        }}
        .triple-rel {{
            font-family: monospace;
            font-size: 0.75rem;
            font-weight: 700;
            color: var(--ui-accent-secondary);
            padding: 0.08rem 0.35rem;
            border-radius: 5px;
            background: rgba(245, 158, 11, 0.12);
            margin: 0 0.25rem;
        }}

        /* Web Source Cards */
        .source-card {{
            border: 1px solid rgba(148, 163, 184, 0.25);
            border-left: 4px solid var(--ui-accent-secondary);
            border-radius: 12px;
            padding: 0.75rem 0.95rem;
            margin-bottom: 0.65rem;
            background: rgba(148, 163, 184, 0.05);
        }}
        .source-header {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.4rem;
            margin-bottom: 0.28rem;
        }}
        .source-title {{
            font-weight: 700;
            font-size: 0.92rem;
        }}
        .domain-pill {{
            font-size: 0.7rem;
            font-weight: 600;
            padding: 0.14rem 0.5rem;
            border-radius: 999px;
            border: 1px solid rgba(148, 163, 184, 0.3);
            background: rgba(148, 163, 184, 0.1);
            opacity: 0.82;
        }}
        .source-snippet {{
            font-size: 0.84rem;
            opacity: 0.86;
            line-height: 1.48;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------
# Hero Header with Dynamic Active-Engine Pills
# ------------------------------------------------------------------
def render_hero_header(cfg: RAGConfig) -> None:
    """Render the top banner with live pills reflecting active RAG components."""
    engines = [
        ("Adaptive Router", cfg.auto_router),
        ("FAISS Vector", True if cfg.auto_router else cfg.use_vector),
        ("BM25", True if cfg.auto_router else cfg.use_bm25),
        ("FlashRank", True if cfg.auto_router else (cfg.use_rerank and (cfg.use_vector or cfg.use_bm25))),
        ("Neo4j Graph", True if cfg.auto_router else cfg.use_neo4j),
        ("RAG-Fusion", True if cfg.auto_router else cfg.use_fusion),
        ("Self-RAG", True if cfg.auto_router else cfg.use_self_rag),
        (f"CRAG ≥ {cfg.crag_threshold}", cfg.use_crag),
        ("NeMo Guardrails", cfg.use_nemo_guardrails and is_nemo_available()),
        ("DuckDuckGo", cfg.allow_web_fallback),
    ]

    pills_html = "".join(
        f'<span class="tech-pill {"active" if enabled else "off"}">'
        f'<span class="pill-dot {"on" if enabled else "off"}"></span>'
        f"{html.escape(label)}</span>"
        for label, enabled in engines
    )

    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-top-row">
                <div class="hero-kicker">🌾 TNAU Paddy &amp; Indian Agriculture Knowledge System</div>
                <div class="hero-meta-badges">
                    <span class="hero-meta-tag">TN · KL · KA · Central</span>
                    <span class="hero-meta-tag">Top-{cfg.top_n} Rerank</span>
                    <span class="hero-meta-tag">CRAG Guardrail ≥ {cfg.crag_threshold}/10</span>
                </div>
            </div>
            <div class="hero-title">Hybrid GraphRAG &amp; Corrective RAG Assistant</div>
            <div class="hero-subtitle">
                Ask about Tamil Nadu, Kerala, Karnataka, and Central Government farming subsidies,
                eligibility rules, district coverage, machinery hire charges, and contact officers.
            </div>
            <div class="pill-row">{pills_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------
# Interactive Sidebar Control Panel
# ------------------------------------------------------------------
def _init_sidebar_state() -> None:
    defaults = {
        "ui_theme": DEFAULT_THEME,
        "rag_preset": "🤖 Auto",
        "auto_router": True,
        "use_vector": True,
        "use_bm25": True,
        "use_rerank": True,
        "use_neo4j": True,
        "use_fusion": False,
        "use_self_rag": True,
        "use_crag": True,
        "use_nemo_guardrails": is_nemo_available(),
        "allow_web_fallback": True,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _sync_preset_from_toggles() -> None:
    """Keep rag_preset segmented control in sync when toggles change."""
    if st.session_state.get("auto_router"):
        st.session_state["rag_preset"] = "🤖 Auto"
        return

    for name, profile in PRESET_PROFILES.items():
        if name in ("🤖 Auto", "🛠️ Custom") or not profile:
            continue
        if all(st.session_state.get(k) == v for k, v in profile.items()):
            st.session_state["rag_preset"] = name
            return

    st.session_state["rag_preset"] = "🛠️ Custom"


def _on_preset_change() -> None:
    preset = st.session_state.get("rag_preset")
    if not preset:
        return
    if preset == "🛠️ Custom":
        st.session_state["auto_router"] = False
        return
    for k, v in PRESET_PROFILES.get(preset, {}).items():
        st.session_state[k] = v


def _on_auto_router_change() -> None:
    if st.session_state.get("auto_router"):
        st.session_state["rag_preset"] = "🤖 Auto"
        for k, v in PRESET_PROFILES["🤖 Auto"].items():
            st.session_state[k] = v
    else:
        _sync_preset_from_toggles()


def _format_chat_markdown(messages: list[dict[str, Any]]) -> str:
    lines = ["# TN Govt Agriculture Hybrid GraphRAG — Chat Transcript\n"]
    for msg in messages:
        role = "User" if msg["role"] == "user" else "Assistant"
        lines.append(f"## {role}\n{msg['content']}\n")
        meta = msg.get("meta")
        if meta:
            crag = meta.get("crag_judgment")
            score = f"{crag['score']}/10" if crag else "Skipped"
            lines.append(
                f"> Mode: {meta.get('mode_name')} | CRAG Score: {score} | "
                f"Web Fallback: {meta.get('web_searched')} | Latency: {meta.get('latency_sec')}s\n"
            )
    return "\n".join(lines)


def _compute_session_stats(messages: list[dict[str, Any]]) -> dict[str, Any] | None:
    assistant_metas = [
        m["meta"] for m in messages if m.get("role") == "assistant" and m.get("meta")
    ]
    if not assistant_metas:
        return None

    latencies = [float(m.get("latency_sec", 0)) for m in assistant_metas]
    crag_scores = [
        float(m["crag_judgment"]["score"])
        for m in assistant_metas
        if m.get("crag_judgment") and m["crag_judgment"].get("score") is not None
    ]
    web_triggers = sum(1 for m in assistant_metas if m.get("web_searched"))

    return {
        "turns": len(assistant_metas),
        "avg_latency": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        "avg_crag": round(sum(crag_scores) / len(crag_scores), 1) if crag_scores else None,
        "web_triggers": web_triggers,
    }


def render_sidebar(messages: list[dict[str, Any]]) -> RAGConfig:
    """Render sidebar with theme switcher, presets, toggles, sliders, stats, and export."""
    _init_sidebar_state()

    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="sidebar-brand-title">🌾 RAG Studio Controls</div>
                <p class="sidebar-brand-sub">
                    Switch themes, architecture presets, or fine-tune each retrieval stage live.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Live UI Color Theme Switcher
        st.selectbox(
            "🎨 UI Color Theme",
            options=list(UI_THEMES.keys()),
            key="ui_theme",
        )

        # Quick Architecture Preset Switcher
        st.segmented_control(
            "Architecture Preset",
            options=list(PRESET_PROFILES.keys()),
            key="rag_preset",
            on_change=_on_preset_change,
            width="stretch",
        )

        auto_router = st.toggle(
            "Auto Mode (LLM Adaptive Router)",
            key="auto_router",
            on_change=_on_auto_router_change,
            help="ON: Router LLM decides Fusion, Neo4j, and Self-RAG dynamically per query.",
        )

        # Live Mode Summary Card
        if auto_router:
            mode_badge = (
                "🤖 <b>Adaptive Auto Mode</b><br/>"
                "Router dynamically selects Standard RAG vs Hybrid GraphRAG per query."
            )
            topo_parts = ["Query", "Router", "FAISS/BM25 + Neo4j", "Self-RAG", "CRAG"]
        else:
            use_text = st.session_state["use_vector"] or st.session_state["use_bm25"]
            use_graph = st.session_state["use_neo4j"]
            if use_text and use_graph:
                mode_badge = (
                    "🟣 <b>Hybrid GraphRAG</b><br/>"
                    "FAISS/BM25 text retrieval + Neo4j Knowledge Graph active."
                )
            elif use_text:
                mode_badge = (
                    "🔵 <b>Standard RAG</b><br/>"
                    "Vector DB / BM25 text retrieval only."
                )
            elif use_graph:
                mode_badge = (
                    "🕸️ <b>Knowledge Graph RAG</b><br/>"
                    "Neo4j entity relationships only."
                )
            else:
                mode_badge = (
                    "🟠 <b>No Local DB</b><br/>"
                    "Routes directly to DuckDuckGo Web Search."
                )

            topo_parts = ["Query"]
            if st.session_state["use_fusion"]:
                topo_parts.append("Fusion")
            if use_text:
                topo_parts.append("Text DB")
            if use_graph:
                topo_parts.append("Neo4j")
            if st.session_state["use_self_rag"]:
                topo_parts.append("Self-RAG")
            if st.session_state["use_crag"]:
                topo_parts.append("CRAG")

        st.markdown(f'<div class="mode-card">{mode_badge}</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="mini-topology"><b>Flow:</b> {" → ".join(topo_parts)}</div>',
            unsafe_allow_html=True,
        )

        # Section 1: Knowledge Sources
        st.markdown("### 1. Knowledge Sources")
        use_vector = st.toggle(
            "Vector DB (FAISS)", key="use_vector", disabled=auto_router, on_change=_sync_preset_from_toggles
        )
        use_bm25 = st.toggle(
            "BM25 Keyword Search", key="use_bm25", disabled=auto_router, on_change=_sync_preset_from_toggles
        )
        use_rerank = st.toggle(
            "FlashRank Re-ranker",
            key="use_rerank",
            disabled=auto_router or not (use_vector or use_bm25),
            on_change=_sync_preset_from_toggles,
        )
        use_neo4j = st.toggle(
            "Knowledge Graph (Neo4j)", key="use_neo4j", disabled=auto_router, on_change=_sync_preset_from_toggles
        )

        st.divider()

        # Section 2: RAG Strategies
        st.markdown("### 2. RAG Strategies")
        use_fusion = st.toggle(
            "RAG-Fusion (Multi-Query)", key="use_fusion", disabled=auto_router, on_change=_sync_preset_from_toggles
        )
        use_self_rag = st.toggle(
            "Self-RAG (Pre-Gen Check)", key="use_self_rag", disabled=auto_router, on_change=_sync_preset_from_toggles
        )
        st.session_state["use_crag"] = True
        use_crag = st.toggle(
            "Corrective RAG (Post-Gen Guardrail — Mandatory)",
            key="use_crag",
            disabled=True,
            help="Always active alongside Stage -1 Input Guardrail (PII, Scope & Safety).",
        )

        nemo_installed = is_nemo_available()
        if not nemo_installed:
            st.session_state["use_nemo_guardrails"] = False
        use_nemo_guardrails = st.toggle(
            "NeMo Guardrails (Colang + Self-Check)",
            key="use_nemo_guardrails",
            disabled=not nemo_installed,
            help=(
                "Runs NeMo Guardrails input/output rails alongside regex PII scrubbing."
                if nemo_installed
                else "Install nemoguardrails (`pip install nemoguardrails`) to enable."
            ),
        )
        allow_web_fallback = st.toggle("DuckDuckGo Web Fallback", key="allow_web_fallback")

        # Section 3: Collapsible Tuning Sliders
        with st.expander("⚙️ Guardrails & Retrieval Tuning", expanded=False):
            crag_threshold = st.slider(
                "CRAG Pass Threshold (/10)",
                min_value=5.0,
                max_value=9.5,
                value=7.5,
                step=0.5,
            )
            max_retries = st.slider(
                "Max CRAG Web Retries",
                min_value=0,
                max_value=2,
                value=1,
                step=1,
            )
            top_n = st.slider(
                "Top-N Re-ranked Chunks",
                min_value=3,
                max_value=10,
                value=5,
                step=1,
            )

        # Section 4: Live Session Telemetry
        stats = _compute_session_stats(messages)
        if stats:
            st.divider()
            st.markdown("### 📊 Session Telemetry")
            avg_crag_str = f"{stats['avg_crag']}/10" if stats["avg_crag"] is not None else "N/A"
            st.markdown(
                f"""
                <div class="session-kpi-grid">
                    <div class="session-kpi">
                        <div class="session-kpi-label">Queries</div>
                        <div class="session-kpi-val">{stats['turns']}</div>
                    </div>
                    <div class="session-kpi">
                        <div class="session-kpi-label">Avg CRAG</div>
                        <div class="session-kpi-val">{avg_crag_str}</div>
                    </div>
                    <div class="session-kpi">
                        <div class="session-kpi-label">Avg Latency</div>
                        <div class="session-kpi-val">{stats['avg_latency']}s</div>
                    </div>
                    <div class="session-kpi">
                        <div class="session-kpi-label">Web Fallbacks</div>
                        <div class="session-kpi-val">{stats['web_triggers']}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.divider()

        # Session Actions
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("🗑️ Clear Chat", width="stretch"):
                st.session_state.messages = []
                st.rerun()
        with col_b:
            if messages:
                st.download_button(
                    "📥 Export .md",
                    data=_format_chat_markdown(messages),
                    file_name="tn_govt_rag_chat.md",
                    mime="text/markdown",
                    width="stretch",
                )
            else:
                st.button("📥 Export .md", disabled=True, width="stretch")

    return RAGConfig(
        auto_router=auto_router,
        use_vector=use_vector,
        use_bm25=use_bm25,
        use_rerank=use_rerank,
        use_neo4j=use_neo4j,
        use_fusion=use_fusion,
        use_self_rag=use_self_rag,
        use_crag=use_crag,
        use_nemo_guardrails=use_nemo_guardrails,
        allow_web_fallback=allow_web_fallback,
        crag_threshold=crag_threshold,
        max_retries=max_retries,
        top_n=top_n,
    )


# ------------------------------------------------------------------
# Welcome Prompt Explorer (Shown When Chat Is Empty)
# ------------------------------------------------------------------
def render_welcome_explorer() -> str | None:
    """Render architecture capability cards and categorized sample questions."""
    st.markdown(
        """
        <div class="capability-grid">
            <div class="capability-card">
                <div class="capability-icon">🔎</div>
                <div class="capability-title">Hybrid Vector + BM25</div>
                <div class="capability-desc">
                    Combines semantic FAISS search, lexical BM25 matching, and FlashRank re-ranking.
                </div>
            </div>
            <div class="capability-card">
                <div class="capability-icon">🕸️</div>
                <div class="capability-title">Neo4j Knowledge Graph</div>
                <div class="capability-desc">
                    Maps schemes, districts, eligibility criteria, machinery, and nodal officers.
                </div>
            </div>
            <div class="capability-card">
                <div class="capability-icon">🛡️</div>
                <div class="capability-title">Self-RAG &amp; CRAG</div>
                <div class="capability-desc">
                    Grades retrieval relevance pre-generation and verifies groundedness post-generation.
                </div>
            </div>
            <div class="capability-card">
                <div class="capability-icon">🌐</div>
                <div class="capability-title">Live Web Fallback</div>
                <div class="capability-desc">
                    Automatically queries DuckDuckGo when local TNAU records lack current details.
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### ✨ Explore Sample Questions")
    selected_cat = st.pills(
        "Choose a category",
        options=list(SAMPLE_CATEGORIES.keys()),
        default="💰 Subsidies",
        label_visibility="collapsed",
    )
    active_cat = selected_cat or "💰 Subsidies"
    cat_data = SAMPLE_CATEGORIES[active_cat]
    st.caption(cat_data["desc"])

    prompts = cat_data["prompts"]
    cols = st.columns(len(prompts))
    for idx, (col, prompt_text) in enumerate(zip(cols, prompts)):
        with col:
            if st.button(f"💬 {prompt_text}", key=f"sample_{active_cat}_{idx}", width="stretch"):
                return prompt_text

    st.markdown(
        """
        <div class="tip-banner">
            💡 <b>Prompt Tip:</b> Include the <b>State</b> (Tamil Nadu, Kerala, Karnataka, Central),
            <b>Scheme or Equipment</b>, and <b>Farmer Category</b> (e.g., SC/ST, Small/Marginal)
            for the sharpest GraphRAG + Vector retrieval.
        </div>
        """,
        unsafe_allow_html=True,
    )
    return None


# ------------------------------------------------------------------
# Interactive Knowledge Graph Visualizer (Graphviz DOT)
# ------------------------------------------------------------------
_TRIPLE_PATTERN = re.compile(r"^\((.+?)\)\s*-\[:(.+?)\]->\s*\((.+?)\)$")


def _parse_triples(facts: list[str]) -> list[tuple[str, str, str]]:
    triples: list[tuple[str, str, str]] = []
    for fact in facts:
        match = _TRIPLE_PATTERN.match(fact.strip())
        if match:
            triples.append((match.group(1).strip(), match.group(2).strip(), match.group(3).strip()))
    return triples


def _build_graphviz_dot(facts: list[str], max_edges: int = 18) -> str | None:
    """Convert '(A) -[:REL]-> (B)' triples into a theme-styled Graphviz diagram."""
    edges = _parse_triples(facts[:max_edges])
    if not edges:
        return None

    t = _get_theme()

    def _clean(val: str) -> str:
        short = val if len(val) <= 34 else val[:31] + "..."
        return short.replace("\\", "\\\\").replace('"', '\\"')

    lines = [
        "digraph G {",
        '  graph [rankdir=LR, bgcolor="transparent", pad="0.25", nodesep="0.38", ranksep="0.65"];',
        f'  node [shape=box, style="rounded,filled", fillcolor="{t["graph_node_fill"]}", '
        f'color="{t["graph_node_border"]}", fontcolor="#ffffff", fontname="Helvetica", '
        'fontsize="10", margin="0.14,0.07", penwidth="1.3"];',
        '  edge [color="#64748b", fontcolor="#94a3b8", fontname="Helvetica", fontsize="8.5", arrowsize="0.72"];',
    ]
    for src, rel, tgt in edges:
        lines.append(f'  "{_clean(src)}" -> "{_clean(tgt)}" [label=" {_clean(rel)} "];')
    lines.append("}")
    return "\n".join(lines)


def _meta_uid(meta: dict[str, Any]) -> str:
    seed = f"{meta.get('mode_name')}|{meta.get('latency_sec')}|{meta.get('trace_steps')}"
    return hashlib.sha1(seed.encode("utf-8")).hexdigest()[:10]


def _score_ring_svg(score: float, color: str) -> str:
    """Render a compact 56x56 circular radial progress gauge for 0-10 scores."""
    clamped = min(max(float(score), 0.0), 10.0)
    radius = 22
    circumference = 2 * 3.1415926 * radius
    offset = circumference * (1.0 - clamped / 10.0)
    return (
        f'<svg viewBox="0 0 56 56" width="56" height="56">'
        f'<circle cx="28" cy="28" r="{radius}" fill="none" stroke="rgba(148,163,184,0.22)" stroke-width="5"/>'
        f'<circle cx="28" cy="28" r="{radius}" fill="none" stroke="{color}" stroke-width="5" '
        f'stroke-linecap="round" stroke-dasharray="{circumference:.1f}" '
        f'stroke-dashoffset="{offset:.1f}" transform="rotate(-90 28 28)"/>'
        f'<text x="28" y="32" text-anchor="middle" font-size="12" font-weight="800" '
        f'fill="currentColor">{clamped:.1f}</text>'
        f'</svg>'
    )


# ------------------------------------------------------------------
# Assistant Reply Explainability & Telemetry Panel
# ------------------------------------------------------------------
def render_response_dashboard(meta: dict[str, Any]) -> None:
    """Render visual stage flow, evidence mix, metric cards, and 4-tab inspector."""
    eff = meta.get("effective_config", {})
    crag = meta.get("crag_judgment")
    self_rag = meta.get("self_rag_grade")
    route = meta.get("route")
    web_attempted = meta.get("web_search_attempted", meta.get("web_searched", False))
    web_stage = meta.get("web_fallback_stage")
    hybrid_escalated = bool(meta.get("hybrid_escalated", False))
    llm_regenerated = bool(meta.get("llm_regenerated", False))
    web_hits = len(meta.get("web_results", []))
    vector_count = len(meta.get("vector_docs", []))
    graph_count = len(meta.get("graph_facts", []))
    uid = _meta_uid(meta)
    input_guard = meta.get("input_guardrail")
    guardrail_blocked = bool(meta.get("guardrail_blocked", False))
    output_blocked = bool(meta.get("output_blocked", False))
    pii_redacted = meta.get("pii_redacted", [])

    # 1. Pipeline Stage Flow Stepper
    stages = [
        ("Input Guard", True, "warn" if guardrail_blocked else "on"),
        ("Router", bool(eff.get("auto_router")), "on"),
        ("RAG-Fusion", bool(eff.get("use_fusion")), "on"),
        ("FAISS+BM25", bool(eff.get("use_vector") or eff.get("use_bm25")), "on"),
        ("Neo4j", bool(eff.get("use_neo4j")), "on"),
        ("Self-RAG", bool(eff.get("use_self_rag")), "on"),
    ]
    if hybrid_escalated:
        stages.append(("Hybrid Escalated", True, "warn"))
    stages.extend([
        ("Web Fallback", bool(web_attempted), "warn"),
        ("CRAG + Output Guard", bool(eff.get("use_crag")), "warn" if output_blocked else "on"),
    ])
    if llm_regenerated:
        stages.append(("LLM Re-gen", True, "warn"))

    stage_chips = [
        f'<span class="stage-chip {style if is_on else "off"}">'
        f'{"✓ " if (is_on and style == "on") else ("⚡ " if is_on else "○ ")}'
        f"{html.escape(name)}</span>"
        for name, is_on, style in stages
    ]
    flow_html = '<span class="stage-arrow">→</span>'.join(stage_chips)
    st.markdown(f'<div class="stage-flow">{flow_html}</div>', unsafe_allow_html=True)

    # 1b. Guardrail & Privacy Shield Strip
    in_cls = "block" if guardrail_blocked else "ok"
    in_txt = "Blocked" if guardrail_blocked else (
        "Greeting" if (input_guard and input_guard.get("category") == "greeting_or_help") else "Passed"
    )
    pii_cls = "warn" if pii_redacted else "ok"
    pii_txt = f"Masked ({len(pii_redacted)})" if pii_redacted else "Clean"
    out_cls = "block" if output_blocked else "ok"
    out_txt = "Hard-Blocked" if output_blocked else ("Verified" if crag else "Passed")
    guard_engine = str(meta.get("guardrail_engine") or "Custom LLM + Regex PII")

    st.markdown(
        f"""
        <div class="shield-strip">
            <span class="shield-pill {in_cls}">🛡️ Input Guard: {html.escape(in_txt)}</span>
            <span class="shield-pill {pii_cls}">🔒 PII Scrubber: {html.escape(pii_txt)}</span>
            <span class="shield-pill {out_cls}">⚖️ Output Guard: {html.escape(out_txt)}</span>
            <span class="shield-pill ok">🧱 Engine: {html.escape(guard_engine)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 2. Evidence Mix Proportional Bar
    total_ev = vector_count + graph_count + web_hits
    if total_ev > 0:
        v_pct = round((vector_count / total_ev) * 100, 1)
        g_pct = round((graph_count / total_ev) * 100, 1)
        w_pct = round(max(0.0, 100.0 - v_pct - g_pct), 1)
        st.markdown(
            f"""
            <div class="evidence-mix-wrap">
                <div class="evidence-mix-label">
                    <span><b>Evidence Mix ({total_ev} signals)</b></span>
                    <span>📄 Vector/BM25: {vector_count} · 🕸️ Neo4j: {graph_count} · 🌐 Web: {web_hits}</span>
                </div>
                <div class="evidence-mix-bar">
                    <div class="ev-seg-vec" style="width:{v_pct}%;"></div>
                    <div class="ev-seg-graph" style="width:{g_pct}%;"></div>
                    <div class="ev-seg-web" style="width:{w_pct}%;"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # 3. Styled 4-Card Telemetry Row
    if crag:
        score = float(crag["score"])
        score_text = f"{score:.1f} / 10"
        score_cls = "score-good" if score >= 7.5 else ("score-mid" if score >= 5.5 else "score-low")
        grounded_txt = "Grounded" if crag.get("is_grounded") else "Unverified"
        if llm_regenerated:
            crag_sub = f"{grounded_txt} · LLM Re-gen (1x)"
        else:
            crag_sub = f"{grounded_txt} · {meta.get('crag_retries', 0)} retry(s)"
    else:
        score_text = "N/A"
        score_cls = ""
        crag_sub = "Short-circuited by Input Guard" if (input_guard and not input_guard.get("is_allowed", True)) else "CRAG disabled"


    stage_tag = (
        "Pre-Gen"
        if web_stage == "pre_gen"
        else ("Post-Gen" if web_stage == "post_gen" else ("Direct" if web_stage == "direct" else ""))
    )
    if web_attempted and web_hits > 0:
        web_label = f"Triggered ({web_hits} hits)"
        web_sub = f"{stage_tag} DuckDuckGo fallback".strip()
    elif web_attempted:
        web_label = "Attempted (0 hits)"
        web_sub = f"{stage_tag} fallback returned 0 results".strip()
    else:
        web_label = "Not Needed"
        web_sub = (
          "Stopped at Input Guardrail"
          if (input_guard and not input_guard.get("is_allowed", True))
          else "Answered from local KB"
      )

    mode_label = html.escape(str(meta.get("mode_name", "N/A")))
    if hybrid_escalated:
        mode_sub = "Escalated after Self-RAG pre-check"
    elif route:
        mode_sub = f"Complexity: {route.get('complexity', 'auto').title()}"
    else:
        mode_sub = "Manual configuration"

    latency_label = f"{meta.get('latency_sec', 0)}s"
    evidence_sub = f"{vector_count} chunks · {graph_count} graph facts"

    st.markdown(
        f"""
        <div class="metric-grid">
            <div class="metric-card">
                <div class="metric-label">Retrieval Mode</div>
                <div class="metric-value">{mode_label}</div>
                <div class="metric-sub">{html.escape(mode_sub)}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">CRAG Judge Score</div>
                <div class="metric-value {score_cls}">{score_text}</div>
                <div class="metric-sub">{html.escape(crag_sub)}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Web Fallback</div>
                <div class="metric-value">{html.escape(web_label)}</div>
                <div class="metric-sub">{html.escape(web_sub)}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Response Latency</div>
                <div class="metric-value">{html.escape(latency_label)}</div>
                <div class="metric-sub">{html.escape(evidence_sub)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if pii_redacted:
        st.info(
            f"Privacy Guardrail: Sensitive identifiers ({', '.join(pii_redacted)}) "
            "were automatically masked before processing."
        )

    if guardrail_blocked and input_guard:
        st.error(
            f"Input Guardrail Blocked ({input_guard.get('category', 'policy')}): "
            f"{input_guard.get('reason', 'Query outside permitted scope/safety rules.')}"
        )
    elif output_blocked:
        st.error(
            "Output Guardrail Hard-Block: Unverified or unsafe draft was suppressed "
            f"({meta.get('output_block_reason') or 'failed groundedness/safety check'})."
        )
    elif meta.get("low_confidence"):
        st.warning(
            f"Partial confidence: CRAG score stayed below threshold after "
            f"{meta.get('crag_retries', 0)} retry attempt(s). Verify with official TN Govt portals."
        )

    # 4. Interactive 4-Tab Inspector
    with st.expander("🔍 Inspect Pipeline Trace, Vector Chunks, Neo4j Subgraph & Web Sources"):
        tab_trace, tab_chunks, tab_graph, tab_web = st.tabs(
            [
                "🧭 Trace & Grades",
                f"📄 Vector / BM25 ({vector_count})",
                f"🕸️ Neo4j Graph ({graph_count})",
                f"🌐 Web Sources ({web_hits})",
            ]
        )

        # Tab 1: Execution Trace + Grades + JSON Export
        with tab_trace:
            if route:
                st.markdown(
                    f"""
                    <div class="route-banner">
                        <b>🧭 Adaptive Router Decision</b> &nbsp;·&nbsp;
                        Complexity: <b>{html.escape(str(route.get('complexity', 'N/A')).upper())}</b> &nbsp;|&nbsp;
                        Fusion: <b>{'ON' if route.get('use_fusion') else 'OFF'}</b> &nbsp;|&nbsp;
                        Neo4j: <b>{'ON' if route.get('use_neo4j') else 'OFF'}</b> &nbsp;|&nbsp;
                        Self-RAG: <b>{'ON' if route.get('use_self_rag') else 'OFF'}</b><br/>
                        <span style="opacity:0.85;">{html.escape(str(route.get('reason', '')))}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            if self_rag or crag:
                g_col1, g_col2 = st.columns(2)
                with g_col1:
                    if self_rag:
                        sr_score = float(self_rag.get("score", 0))
                        sr_ok = bool(self_rag.get("is_relevant"))
                        pill_cls = "good" if sr_ok else "warn"
                        ring_col = "#10b981" if sr_ok else "#f59e0b"
                        st.markdown(
                            f"""
                            <div class="grade-card-ring">
                                <div class="grade-ring-wrap">{_score_ring_svg(sr_score, ring_col)}</div>
                                <div style="flex:1;">
                                    <div class="grade-header">
                                        <span class="grade-title">🔎 Self-RAG Pre-Check</span>
                                        <span class="grade-pill {pill_cls}">{'Relevant' if sr_ok else 'Weak'}</span>
                                    </div>
                                    <div class="grade-reason">{html.escape(str(self_rag.get('reason', '')))}</div>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                with g_col2:
                    if crag:
                        c_score = float(crag.get("score", 0))
                        c_ok = bool(crag.get("is_grounded"))
                        pill_cls = "good" if c_score >= 7.5 else "warn"
                        ring_col = "#10b981" if c_score >= 7.5 else ("#f59e0b" if c_score >= 5.5 else "#ef4444")
                        st.markdown(
                            f"""
                            <div class="grade-card-ring">
                                <div class="grade-ring-wrap">{_score_ring_svg(c_score, ring_col)}</div>
                                <div style="flex:1;">
                                    <div class="grade-header">
                                        <span class="grade-title">⚖️ CRAG Post-Gen Judge</span>
                                        <span class="grade-pill {pill_cls}">{'Grounded' if c_ok else 'Check'}</span>
                                    </div>
                                    <div class="grade-reason">{html.escape(str(crag.get('reason', '')))}</div>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

            fusion_queries = meta.get("fusion_queries", [])
            if len(fusion_queries) > 1:
                st.markdown("**🔀 RAG-Fusion Expanded Queries**")
                for idx, fq in enumerate(fusion_queries, start=1):
                    st.markdown(f"{idx}. `{fq}`")

            crag_history = meta.get("crag_history", [])
            if crag_history:
                st.markdown("**🔄 CRAG Evaluation History**")
                for item in crag_history:
                    action_lbl = f" ({item['action']})" if item.get("action") else ""
                    safe_lbl = f" | Safe: `{item.get('safe', True)}`" if "safe" in item else ""
                    st.markdown(
                        f"- **Attempt {item['attempt']}{action_lbl}:** `{item['score']}/10` "
                        f"| Grounded: `{item['grounded']}`{safe_lbl} — {item['reason']}"
                    )


            st.markdown("**📋 Step-by-Step Execution Timeline**")
            trace_steps = meta.get("trace_steps", [])
            if trace_steps:
                trace_html = "".join(
                    f'<div class="timeline-item"><span class="timeline-num">{idx:02d}</span>'
                    f'{html.escape(str(step))}</div>'
                    for idx, step in enumerate(trace_steps, start=1)
                )
                st.markdown(f'<div class="timeline-wrap">{trace_html}</div>', unsafe_allow_html=True)
            else:
                st.caption("No trace steps recorded.")

            st.download_button(
                "📦 Download Telemetry & Evidence (.json)",
                data=json.dumps(meta, indent=2, ensure_ascii=False),
                file_name=f"rag_trace_{uid}.json",
                mime="application/json",
                key=f"dl_json_{uid}",
            )

            st.divider()
            st.markdown("**📊 DeepEval Live Metrics (Faithfulness & AnswerRelevancy)**")
            de_key = f"deepeval_res_{uid}"
            if not is_deepeval_available():
                st.caption("Install `deepeval` (`pip install deepeval`) to run live DeepEval scoring.")
            else:
                if st.button("📊 Run DeepEval on This Answer", key=f"deepeval_btn_{uid}"):
                    with st.spinner("Running DeepEval Faithfulness & AnswerRelevancy..."):
                        st.session_state[de_key] = evaluate_single_turn(
                            query=meta.get("query", ""),
                            answer=meta.get("answer", ""),
                            retrieval_context=build_retrieval_context(meta),
                        )
                de_res = st.session_state.get(de_key)
                if de_res:
                    if de_res.get("error"):
                        st.warning(de_res["error"])
                    else:
                        de_cols = st.columns(len(de_res["metrics"]))
                        for col, m in zip(de_cols, de_res["metrics"]):
                            with col:
                                status_icon = "✅" if m["passed"] else "⚠️"
                                st.metric(
                                    label=f"{status_icon} {m['name']}",
                                    value=f"{m['score']:.2f} / 1.0",
                                    delta=f"Threshold ≥ {m['threshold']}",
                                )
                                if m.get("reason"):
                                    st.caption(m["reason"])

        # Tab 2: Vector & BM25 Chunks with FlashRank Confidence Bars
        with tab_chunks:
            docs = meta.get("vector_docs", [])
            if not docs:
                st.info("No Vector/BM25 chunks were retrieved for this query.")
            else:
                for rank, doc in enumerate(docs, start=1):
                    score_val = doc.get("rerank_score")
                    score_badge = (
                        f"FlashRank: {score_val:.4f}"
                        if isinstance(score_val, (int, float))
                        else "FlashRank: N/A"
                    )
                    st.markdown(
                        f"""
                        <div class="chunk-header-card">
                            <div>
                                <b>#{rank}</b> &nbsp;
                                <span class="chunk-id-badge">{html.escape(str(doc.get('chunk_id', 'N/A')))}</span>
                                &nbsp; <span style="font-size:0.86rem;">{html.escape(str(doc.get('breadcrumb', 'General')))}</span>
                            </div>
                            <div style="font-size:0.78rem; font-weight:700; opacity:0.85;">{html.escape(score_badge)}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    if isinstance(score_val, (int, float)):
                        st.progress(min(max(float(score_val), 0.0), 1.0))
                    st.code(doc["content"], language="markdown")

        # Tab 3: Interactive Neo4j Subgraph + Searchable Triple List
        with tab_graph:
            entities = meta.get("graph_entities", [])
            facts = meta.get("graph_facts", [])

            if entities:
                st.markdown("**🏷️ Extracted Query Entities**")
                ent_html = "".join(
                    f'<span class="entity-pill">{html.escape(str(e))}</span>'
                    for e in entities
                )
                st.markdown(f'<div class="entity-row">{ent_html}</div>', unsafe_allow_html=True)

            if not facts:
                st.info("No Neo4j Knowledge Graph triples were retrieved for this query.")
            else:
                dot = _build_graphviz_dot(facts)
                if dot:
                    st.markdown("**🕸️ Retrieved Knowledge Graph Subgraph**")
                    st.graphviz_chart(dot, width="stretch")

                with st.expander(f"Filter & view all {len(facts)} Neo4j triples"):
                    triple_filter = st.text_input(
                        "Filter triples by entity or relation",
                        placeholder="e.g. SUBSIDY, DISTRICT, OFFICER...",
                        key=f"kg_filter_{uid}",
                    ).strip().lower()
                    filtered_facts = [
                        f for f in facts if not triple_filter or triple_filter in f.lower()
                    ]
                    parsed = _parse_triples(filtered_facts)
                    if not filtered_facts:
                        st.caption("No triples match that filter.")
                    elif len(parsed) == len(filtered_facts):
                        triples_html = "".join(
                            f'<div class="triple-card"><b>{html.escape(s)}</b>'
                            f'<span class="triple-rel">-[:{html.escape(r)}]-&gt;</span>'
                            f'<b>{html.escape(t)}</b></div>'
                            for s, r, t in parsed
                        )
                        st.markdown(triples_html, unsafe_allow_html=True)
                    else:
                        for fact in filtered_facts:
                            st.markdown(f"- `{fact}`")

        # Tab 4: Styled DuckDuckGo Web Search Cards
        with tab_web:
            if meta.get("web_error"):
                st.error(f"Web search encountered an error: {meta['web_error']}")

            web_results = meta.get("web_results", [])
            if not web_results:
                st.info("DuckDuckGo Web Search fallback was not triggered for this query.")
            else:
                for idx, item in enumerate(web_results, start=1):
                    raw_url = item.get("url", "")
                    domain = urlparse(raw_url).netloc or "web"
                    title = html.escape(item.get("title", "Untitled"))
                    url = html.escape(raw_url)
                    snippet = html.escape(item.get("snippet", ""))
                    st.markdown(
                        f"""
                        <div class="source-card">
                            <div class="source-header">
                                <div class="source-title">
                                    {idx}. <a href="{url}" target="_blank" rel="noopener noreferrer">{title}</a>
                                </div>
                                <span class="domain-pill">{html.escape(domain)}</span>
                            </div>
                            <div class="source-snippet">{snippet}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
