"""Streamlit Web UI for sudu — LangGraph Research Assistant Agent.

Launch with:
    streamlit run app.py
"""

from __future__ import annotations

import html
import sys
from collections import Counter
from pathlib import Path

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.agent import ResearchAgent

st.set_page_config(
    page_title="sudu — Research Assistant",
    page_icon="🥄",
    layout="wide",
    initial_sidebar_state="expanded",
)

PIPELINE_NODES = [
    ("planner", "Plan"),
    ("researcher", "Research"),
    ("tool_executor", "Tools"),
    ("evaluator", "Check"),
    ("responder", "Answer"),
]

# Cute kawaii pastel "sudu" (spoon) mascot SVG matching a soft storybook aesthetic
MASCOT_SVG = (
    '<svg width="112" height="86" viewBox="0 0 118 92" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<path d="M18 24 L20 19 L22 24 L27 26 L22 28 L20 33 L18 28 L13 26 Z" fill="#C7B9F5"/>'
    '<path d="M98 18 L99.5 14.5 L101 18 L104.5 19.5 L101 21 L99.5 24.5 L98 21 L94.5 19.5 Z" fill="#F4C7D7"/>'
    '<ellipse cx="59" cy="82" rx="30" ry="5" fill="#ECE8F8"/>'
    '<path d="M29 44 C29 22, 43 12, 59 12 C75 12, 89 22, 89 44 C89 60, 77 69, 65 70 L64 77 C64 80, 54 80, 54 77 L53 70 C41 69, 29 60, 29 44 Z" '
    'fill="#ECE6FB" stroke="#9B89D9" stroke-width="2.6" stroke-linejoin="round"/>'
    '<path d="M40 28 C44 21, 51 18, 58 18" stroke="#FFFFFF" stroke-width="3" stroke-linecap="round" opacity="0.85"/>'
    '<circle cx="48" cy="43" r="3.4" fill="#3B3459"/>'
    '<circle cx="46.8" cy="41.8" r="1.1" fill="#FFFFFF"/>'
    '<circle cx="70" cy="43" r="3.4" fill="#3B3459"/>'
    '<circle cx="68.8" cy="41.8" r="1.1" fill="#FFFFFF"/>'
    '<ellipse cx="40.5" cy="49.5" rx="4.5" ry="2.6" fill="#F5B8CC" opacity="0.85"/>'
    '<ellipse cx="77.5" cy="49.5" rx="4.5" ry="2.6" fill="#F5B8CC" opacity="0.85"/>'
    '<path d="M53.5 48.5 C55.5 53, 62.5 53, 64.5 48.5" stroke="#3B3459" stroke-width="2.4" stroke-linecap="round"/>'
    '</svg>'
)

LOGO_ICON_SVG = (
    '<svg width="24" height="24" viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<path d="M8 14 C8 7.5, 11.8 4.5, 16 4.5 C20.2 4.5, 24 7.5, 24 14 C24 19, 20.5 21.8, 17.7 22.3 L17.4 27 C17.4 28.2, 14.6 28.2, 14.6 27 L14.3 22.3 C11.5 21.8, 8 19, 8 14 Z" '
    'fill="#E9E2FA" stroke="#534978" stroke-width="2.1" stroke-linejoin="round"/>'
    '<circle cx="13.5" cy="13.8" r="1.2" fill="#3B3459"/>'
    '<circle cx="18.5" cy="13.8" r="1.2" fill="#3B3459"/>'
    '<path d="M14.5 16.5 C15.3 17.8, 16.7 17.8, 17.5 16.5" stroke="#3B3459" stroke-width="1.4" stroke-linecap="round"/>'
    '</svg>'
)

STARTER_CARDS = [
    {
        "bg": "#EFEBF9",
        "border": "#E3DCF6",
        "icon": (
            '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#554B7A" '
            'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
            '<path d="M9 18h6"/><path d="M10 22h4"/>'
            '<path d="M12 2a7 7 0 0 0-4 12.7V17h8v-2.3A7 7 0 0 0 12 2z"/></svg>'
        ),
        "title": "Research a topic",
        "desc": "Combine local docs and live web search with clean sources",
        "btn": "Run multi-tool research",
        "prompt": (
            "How do LangGraph agents combine ERP, WMS, and MES workflows with "
            "grounded RAG citations?"
        ),
    },
    {
        "bg": "#F7F1DC",
        "border": "#ECE3C5",
        "icon": (
            '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#6E5F36" '
            'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
            '<circle cx="12" cy="12" r="9"/>'
            '<polygon points="16.24 7.76 14.12 14.12 7.76 16.24 9.88 9.88 16.24 7.76"/></svg>'
        ),
        "title": "Follow up smoothly",
        "desc": "Summarize earlier findings straight from saved SQLite memory",
        "btn": "Test memory follow-up",
        "prompt": "Summarize the key takeaways from those sources into 3 concise bullet points.",
    },
    {
        "bg": "#EBF3EC",
        "border": "#DAE9DC",
        "icon": (
            '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#3F6649" '
            'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
            '<path d="M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9L12 3z"/>'
            '<path d="M19 16l.8 2.2L22 19l-2.2.8L19 22l-.8-2.2L16 19l2.2-.8L19 16z"/></svg>'
        ),
        "title": "Test error recovery",
        "desc": "Try a broken link and watch sudu recover gracefully",
        "btn": "Try broken URL test",
        "prompt": (
            "Fetch https://nonexistent.invalid/report and explain how LangGraph agents "
            "handle tool errors gracefully."
        ),
    },
]

CSS = """
<style>
/* Global canvas & cleanup */
.stApp {
  background-color: #FAF9F6;
  color: #2E2A4A;
}
#MainMenu, footer, [data-testid="stAppDeployButton"] { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stExpandSidebarButton"],
[data-testid="collapsedControl"] {
  visibility: visible !important;
  color: #39335A !important;
}
.block-container {
  padding-top: 2.2rem;
  padding-bottom: 5.5rem;
  max-width: 920px;
}

/* Soft pastel lavender sidebar */
section[data-testid="stSidebar"] {
  background-color: #EEEBF9;
  border-right: 1px solid #E3DEF3;
}
section[data-testid="stSidebar"] > div:first-child {
  padding-top: 1.2rem;
}

/* Sidebar brand */
.sudu-brand {
  display: flex; align-items: center; gap: 9px;
  font-size: 1.38rem; font-weight: 800; color: #2E2A4A;
  letter-spacing: -0.02em; margin-bottom: 16px;
}
.side-section {
  font-size: 0.68rem; font-weight: 700; letter-spacing: 0.08em;
  color: #8780A4; text-transform: uppercase; margin: 16px 0 8px 2px;
}
.side-note-card {
  background: #FAF9FE; border: 1px solid #E5DFF5; border-radius: 16px;
  padding: 13px 15px; margin-top: 22px;
  box-shadow: 0 2px 10px rgba(96, 82, 160, 0.05);
}
.side-note-title { font-size: 0.84rem; font-weight: 700; color: #39335A; margin-top: 4px; }
.side-note-sub { font-size: 0.74rem; color: #8780A4; margin-top: 2px; }
.side-profile {
  display: flex; align-items: center; justify-content: space-between;
  margin-top: 18px; padding-top: 12px; border-top: 1px solid #E2DCF2;
}
.side-user { display: flex; align-items: center; gap: 10px; font-weight: 700; color: #39335A; font-size: 0.88rem; }
.avatar-f {
  width: 30px; height: 30px; border-radius: 50%;
  background: #DDD5F7; color: #54468E; font-weight: 800; font-size: 0.82rem;
  display: inline-flex; align-items: center; justify-content: center;
}
.mode-pill {
  font-size: 0.68rem; font-weight: 600; padding: 3px 9px; border-radius: 999px;
  background: #E4DDF8; color: #5C4FA3;
}
.mode-pill.live { background: #DFF3E6; color: #2F6F47; }

/* Sidebar buttons */
section[data-testid="stSidebar"] .stButton > button {
  background: transparent; border: 1px solid transparent; color: #4A4469;
  border-radius: 12px; text-align: left; justify-content: flex-start;
  font-weight: 500; font-size: 0.85rem; padding: 0.45rem 0.75rem;
  box-shadow: none;
}
section[data-testid="stSidebar"] .stButton > button:hover {
  background: #E4DFF6; color: #2E2A4A; border-color: transparent;
}
/* Primary '+ A fresh little chat' white pill button */
section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
  background: #FFFFFF; color: #2E2A4A; font-weight: 600;
  border: 1px solid #E5DFF5; border-radius: 14px; padding: 0.6rem 0.9rem;
  box-shadow: 0 2px 8px rgba(84, 70, 142, 0.06);
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
  background: #FDFCFF; border-color: #C9BDF2; color: #2E2A4A;
}

/* Search input in sidebar */
section[data-testid="stSidebar"] input {
  background-color: #F6F4FC !important;
  border-radius: 12px !important;
  border: 1px solid #E4DEF5 !important;
  font-size: 0.84rem !important;
  color: #39335A !important;
}

/* Main top bar */
.topbar {
  display: flex; align-items: center; justify-content: space-between;
  margin-bottom: 18px;
}
.topbar-left { font-size: 0.82rem; color: #8A83A6; font-weight: 500; }
.topbar-pill {
  font-size: 0.76rem; font-weight: 600; color: #5B5282;
  background: #EFEBF9; border: 1px solid #E4DEF5;
  padding: 5px 14px; border-radius: 999px;
}

/* Empty welcome hero */
.hero-wrap { text-align: center; padding: 22px 0 22px 0; }
.hero-kicker {
  font-size: 0.72rem; font-weight: 700; letter-spacing: 0.12em;
  color: #938CAE; text-transform: uppercase; margin-top: 8px;
}
.hero-title {
  font-size: 2.25rem; font-weight: 800; color: #2E2A4A;
  letter-spacing: -0.025em; margin: 8px 0 10px 0; line-height: 1.15;
}
.hero-sub {
  font-size: 0.94rem; color: #7C7696; line-height: 1.65; margin: 0;
}

/* 3 pastel starter cards */
.starter-card {
  border-radius: 18px; padding: 18px 18px 16px 18px; min-height: 128px;
  margin-bottom: 8px;
}
.starter-title { font-size: 0.94rem; font-weight: 700; color: #2E2A4A; margin-top: 10px; }
.starter-desc { font-size: 0.81rem; color: #6E6888; line-height: 1.45; margin-top: 5px; }
.nudge {
  text-align: center; font-size: 0.76rem; color: #9690AE; margin-top: 8px;
}

/* Subtle starter card & quick action buttons */
[data-testid="stMainBlockContainer"] .stButton > button {
  background: #FFFFFF; color: #584D8B; border: 1px solid #E6E0F5;
  border-radius: 12px; font-size: 0.79rem; font-weight: 600; padding: 0.36rem 0.75rem;
}
[data-testid="stMainBlockContainer"] .stButton > button:hover {
  background: #F3EFFC; border-color: #B7A6EE; color: #2E2A4A;
}

/* Match bottom bar background to warm cream canvas */
div[data-testid="stBottom"], div[data-testid="stBottomBlockContainer"] {
  background-color: #FAF9F6 !important;
}

/* Minimal 5-step pipeline strip (shown once chatting) */
.pipe-strip {
  display: flex; align-items: center; gap: 6px; margin: 0 0 18px 0;
}
.pipe-pill {
  flex: 1; text-align: center; padding: 6px 6px; border-radius: 999px;
  font-size: 0.74rem; font-weight: 600; color: #9892B0;
  background: #F2EFF9; border: 1px solid #E8E3F6;
}
.pipe-pill.on {
  color: #4E3E99; background: #E5DDFB; border-color: #C7B7F4;
}

/* Chat bubbles */
[data-testid="stChatMessage"] {
  background: #FFFFFF;
  border: 1px solid #ECE8F6;
  border-radius: 18px;
  padding: 14px 18px;
  margin-bottom: 12px;
  box-shadow: 0 2px 10px rgba(84, 70, 142, 0.03);
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
  background: #F2EFFA;
  border-color: #E5DFF6;
}

/* Rounded bottom chat input */
[data-testid="stChatInput"] {
  background: #FFFFFF !important;
  border: 1.5px solid #E4DEF5 !important;
  border-radius: 22px !important;
  box-shadow: 0 4px 18px rgba(84, 70, 142, 0.06);
}
[data-testid="stChatInput"] button {
  background-color: #9A84EC !important;
  color: #FFFFFF !important;
  border-radius: 14px !important;
}
[data-testid="stChatInput"] button:hover {
  background-color: #846CE2 !important;
}

/* Clean expander */
[data-testid="stExpander"] {
  background: #FFFFFF;
  border: 1px solid #E8E3F6;
  border-radius: 14px;
}

.disclaimer {
  text-align: center; font-size: 0.72rem; color: #A09AB6; margin-top: 10px;
}
</style>
"""


@st.cache_resource(show_spinner=False)
def get_agent() -> ResearchAgent:
    return ResearchAgent()


def chat_history(state: dict) -> list[tuple[str, str]]:
    """Return clean (role, text) pairs from persisted LangGraph messages."""
    history: list[tuple[str, str]] = []
    for msg in state.get("messages", []):
        if isinstance(msg, HumanMessage) and msg.content:
            history.append(("user", str(msg.content)))
        elif isinstance(msg, AIMessage) and msg.content and not getattr(msg, "tool_calls", None):
            history.append(("assistant", str(msg.content)))
    return history


def thread_label(agent: ResearchAgent, thread_id: str) -> str:
    """Display a friendly short chat title derived from the first user prompt."""
    state = agent.get_thread_state(thread_id)
    for msg in state.get("messages", []):
        if isinstance(msg, HumanMessage) and msg.content:
            text = str(msg.content).strip().replace("\n", " ")
            return text[:30] + ("…" if len(text) > 30 else "")
    return thread_id


def render_pipeline(trace: list[dict]) -> None:
    counts = Counter(step.get("node") for step in trace)
    pills = []
    for key, label in PIPELINE_NODES:
        n = counts.get(key, 0)
        text = f"{label} ×{n}" if n > 1 else label
        pills.append(f'<div class="pipe-pill{" on" if n else ""}">{text}</div>')
    st.markdown(f'<div class="pipe-strip">{"".join(pills)}</div>', unsafe_allow_html=True)


def main() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    agent = get_agent()
    info = agent.provider_info

    # ------------------------------------------------------------------ Sidebar
    with st.sidebar:
        st.markdown(
            f'<div class="sudu-brand">{LOGO_ICON_SVG}<span>sudu</span></div>',
            unsafe_allow_html=True,
        )

        saved_threads = agent.list_threads()
        if "thread_id" not in st.session_state:
            st.session_state.thread_id = saved_threads[-1] if saved_threads else "session-1"

        all_threads = list(saved_threads)
        if st.session_state.thread_id not in all_threads:
            all_threads.append(st.session_state.thread_id)

        if st.button("＋  A fresh little chat", type="primary", use_container_width=True):
            n = len(all_threads) + 1
            while f"session-{n}" in all_threads:
                n += 1
            st.session_state.thread_id = f"session-{n}"
            st.rerun()

        search_term = st.text_input(
            "Search chats",
            placeholder="🔍 Search your chats",
            label_visibility="collapsed",
        ).strip().lower()

        st.markdown('<div class="side-section">Your Research Threads</div>', unsafe_allow_html=True)

        for tid in reversed(all_threads):
            label = thread_label(agent, tid)
            if search_term and search_term not in label.lower() and search_term not in tid.lower():
                continue
            prefix = "● " if tid == st.session_state.thread_id else "○ "
            if st.button(f"{prefix}{label}", key=f"tid_{tid}", use_container_width=True):
                st.session_state.thread_id = tid
                st.rerun()

        st.markdown(
            '<div class="side-note-card">'
            '<div style="color:#8F7CE2;font-size:0.95rem;">✦</div>'
            '<div class="side-note-title">Big ideas start small.</div>'
            '<div class="side-note-sub">Every answer stays saved in SQLite with real sources.</div>'
            "</div>",
            unsafe_allow_html=True,
        )

        mode_cls = "mode-pill live" if info.is_live else "mode-pill"
        mode_txt = f"{info.provider}" if info.is_live else "demo mode"
        st.markdown(
            '<div class="side-profile">'
            '<div class="side-user"><span class="avatar-f">F</span>Faris</div>'
            f'<span class="{mode_cls}">{html.escape(mode_txt)}</span>'
            "</div>",
            unsafe_allow_html=True,
        )

    # ------------------------------------------------------------------ Main
    thread_id = st.session_state.thread_id
    state = agent.get_thread_state(thread_id)
    history = chat_history(state)

    st.markdown(
        '<div class="topbar">'
        '<div class="topbar-left">Your daily dose of grounded research</div>'
        '<div class="topbar-pill">Just you &amp; sudu</div>'
        "</div>",
        unsafe_allow_html=True,
    )

    if not history:
        st.markdown(
            f'<div class="hero-wrap">{MASCOT_SVG}'
            '<div class="hero-kicker">A smart agent. Verified sources.</div>'
            '<div class="hero-title">What’s on your mind?</div>'
            '<p class="hero-sub">A research topic, a link to inspect, or a follow-up question.<br/>'
            "Let’s explore it, together.</p>"
            "</div>",
            unsafe_allow_html=True,
        )

        cols = st.columns(3, gap="medium")
        for idx, (col, card) in enumerate(zip(cols, STARTER_CARDS)):
            with col:
                st.markdown(
                    f'<div class="starter-card" style="background:{card["bg"]};border:1px solid {card["border"]};">'
                    f'{card["icon"]}'
                    f'<div class="starter-title">{html.escape(card["title"])}</div>'
                    f'<div class="starter-desc">{html.escape(card["desc"])}</div>'
                    "</div>",
                    unsafe_allow_html=True,
                )
                if st.button(card["btn"], key=f"starter_{idx}", use_container_width=True):
                    st.session_state.queued_prompt = card["prompt"]
                    st.rerun()

        st.markdown(
            '<div class="nudge">A starting point, if you need a little nudge.</div>',
            unsafe_allow_html=True,
        )
    else:
        render_pipeline(state.get("trace", []))

        for role, content in history:
            avatar = "🧑" if role == "user" else "🥄"
            with st.chat_message(role, avatar=avatar):
                st.markdown(content)

        sources = state.get("sources", [])
        errors = state.get("error_log", [])
        trace = state.get("trace", [])

        # Quick one-click follow-up / error test pills right below active chat
        q1, q2, _ = st.columns([1.2, 1.2, 2.0])
        with q1:
            if st.button("✦ Follow up from memory", key="quick_mem", use_container_width=True):
                st.session_state.queued_prompt = STARTER_CARDS[1]["prompt"]
                st.rerun()
        with q2:
            if st.button("✦ Test broken URL recovery", key="quick_err", use_container_width=True):
                st.session_state.queued_prompt = STARTER_CARDS[2]["prompt"]
                st.rerun()

        if trace:
            with st.expander(f"✦ Agent details · {len(sources)} sources · {len(errors)} errors handled"):
                st.markdown("**LangGraph steps (last turn)**")
                for i, step in enumerate(trace, 1):
                    st.markdown(f"{i}. `{step['node']}` — {html.escape(str(step['summary']))}")
                if errors:
                    st.markdown("**Handled errors**")
                    for e in errors[-5:]:
                        st.markdown(
                            f"- `{e.get('tool')}` ({e.get('error_type')}): "
                            f"{html.escape(str(e.get('message', '')))}"
                        )

    prompt = st.chat_input("Tell me what you're researching…")
    if not prompt:
        prompt = st.session_state.pop("queued_prompt", None)

    if prompt:
        with st.chat_message("user", avatar="🧑"):
            st.markdown(prompt)
        with st.chat_message("assistant", avatar="🥄"):
            with st.spinner("sudu is researching…"):
                agent.ask(prompt, thread_id=thread_id)
        st.rerun()

    st.markdown(
        '<div class="disclaimer">sudu is a LangGraph AI research agent. Every answer is backed by retrieved sources.</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
