"""
PDF Chat – Streamlit UI
=======================
A premium RAG‑powered chat interface for querying uploaded PDFs.
Run:  streamlit run app.py
"""

import os
import io
import logging
import tempfile
from datetime import datetime

import streamlit as st

from logic import (
    init_llm,
    load_and_process_pdfs,
    build_rag_chain,
    query_rag,
    get_sources,
)

# ╭──────────────────────────────────────────────────────────╮
# │                   Page Configuration                     │
# ╰──────────────────────────────────────────────────────────╯
st.set_page_config(
    page_title="PDF Chat · AI Assistant",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ╭──────────────────────────────────────────────────────────╮
# │                  Custom CSS Injection                    │
# ╰──────────────────────────────────────────────────────────╯
st.markdown("""
<style>
/* ── Google Font ─────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* ── Root variables ──────────────────────────────────── */
:root {
    --bg-primary:    #0a0f1a;
    --bg-secondary:  #111827;
    --bg-card:       #1a2236;
    --bg-glass:      rgba(26, 34, 54, 0.65);
    --accent-1:      #6366f1;
    --accent-2:      #818cf8;
    --accent-3:      #a78bfa;
    --accent-glow:   rgba(99, 102, 241, 0.35);
    --text-primary:  #f1f5f9;
    --text-muted:    #94a3b8;
    --border:        rgba(99, 102, 241, 0.18);
    --success:       #34d399;
    --warning:       #fbbf24;
    --error:         #f87171;
}

/* ── Global resets ───────────────────────────────────── */
html, body, [data-testid="stApp"] {
    font-family: 'Inter', sans-serif !important;
    background: var(--bg-primary) !important;
    color: var(--text-primary) !important;
}

/* ── Sidebar ─────────────────────────────────────────── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1424 0%, #111b30 100%) !important;
    border-right: 1px solid var(--border);
}
section[data-testid="stSidebar"] .stMarkdown h1,
section[data-testid="stSidebar"] .stMarkdown h2,
section[data-testid="stSidebar"] .stMarkdown h3 {
    color: var(--accent-2) !important;
}

/* ── Buttons ─────────────────────────────────────────── */
.stButton > button {
    background: linear-gradient(135deg, var(--accent-1) 0%, var(--accent-3) 100%) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.6rem 1.6rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.02em !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 20px var(--accent-glow) !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 30px var(--accent-glow) !important;
}

/* ── File uploader ───────────────────────────────────── */
[data-testid="stFileUploader"] {
    border: 2px dashed var(--border) !important;
    border-radius: 16px !important;
    padding: 1.2rem !important;
    transition: border-color 0.3s ease;
}
[data-testid="stFileUploader"]:hover {
    border-color: var(--accent-2) !important;
}

/* ── Chat messages ───────────────────────────────────── */
[data-testid="stChatMessage"] {
    background: var(--bg-glass) !important;
    backdrop-filter: blur(14px) !important;
    border: 1px solid var(--border) !important;
    border-radius: 16px !important;
    padding: 1rem 1.2rem !important;
    margin-bottom: 0.6rem !important;
    animation: fadeSlideIn 0.4s ease forwards;
}
@keyframes fadeSlideIn {
    from { opacity: 0; transform: translateY(12px); }
    to   { opacity: 1; transform: translateY(0); }
}

/* ── Chat input ──────────────────────────────────────── */
[data-testid="stChatInput"] textarea {
    background: var(--bg-card) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border) !important;
    border-radius: 14px !important;
    font-family: 'Inter', sans-serif !important;
}

/* ── Expanders ───────────────────────────────────────── */
.streamlit-expanderHeader {
    background: var(--bg-card) !important;
    border-radius: 12px !important;
    color: var(--accent-2) !important;
    font-weight: 500 !important;
}
details[data-testid="stExpander"] {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 14px !important;
    margin-bottom: 0.5rem;
}

/* ── Code / console log block ────────────────────────── */
pre, code {
    background: #0d1117 !important;
    border-radius: 10px !important;
    color: #c9d1d9 !important;
    font-size: 0.82rem !important;
}

/* ── Scrollbar polish ────────────────────────────────── */
::-webkit-scrollbar       { width: 6px; }
::-webkit-scrollbar-track { background: var(--bg-primary); }
::-webkit-scrollbar-thumb { background: var(--accent-1); border-radius: 4px; }

/* ── Header bar gradient ─────────────────────────────── */
.header-bar {
    background: linear-gradient(135deg, var(--accent-1), var(--accent-3));
    padding: 1.5rem 2rem;
    border-radius: 18px;
    margin-bottom: 1.6rem;
    box-shadow: 0 8px 32px var(--accent-glow);
}
.header-bar h1 {
    margin: 0; font-size: 1.8rem; font-weight: 700;
}
.header-bar p {
    margin: 0.3rem 0 0; opacity: 0.85; font-size: 0.95rem;
}

/* ── Status badge ────────────────────────────────────── */
.status-badge {
    display: inline-block;
    padding: 0.25rem 0.9rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.04em;
}
.status-ready {
    background: rgba(52, 211, 153, 0.15);
    color: var(--success);
    border: 1px solid rgba(52, 211, 153, 0.35);
}
.status-waiting {
    background: rgba(251, 191, 36, 0.12);
    color: var(--warning);
    border: 1px solid rgba(251, 191, 36, 0.3);
}

/* ── Source cards ─────────────────────────────────────── */
.source-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.55rem;
    transition: border-color 0.25s ease;
}
.source-card:hover { border-color: var(--accent-2); }
.source-card .label {
    font-size: 0.72rem; color: var(--text-muted);
    text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 0.25rem;
}
.source-card .value {
    font-size: 0.92rem; color: var(--text-primary); font-weight: 500;
}
</style>
""", unsafe_allow_html=True)


# ╭──────────────────────────────────────────────────────────╮
# │              In‑memory log capture handler               │
# ╰──────────────────────────────────────────────────────────╯
class _StreamlitLogHandler(logging.Handler):
    """Capture log records into a Streamlit session list."""

    def emit(self, record):
        entry = self.format(record)
        if "console_logs" not in st.session_state:
            st.session_state.console_logs = []
        st.session_state.console_logs.append(entry)


def _setup_logging():
    """Wire up the in‑memory log handler once per session."""
    if "log_handler_installed" not in st.session_state:
        handler = _StreamlitLogHandler()
        handler.setFormatter(
            logging.Formatter("[%(asctime)s] %(levelname)s  %(message)s", datefmt="%H:%M:%S")
        )
        logging.getLogger("pdf_chat").addHandler(handler)
        st.session_state.log_handler_installed = True
        st.session_state.console_logs = []


_setup_logging()


# ╭──────────────────────────────────────────────────────────╮
# │               Session state defaults                     │
# ╰──────────────────────────────────────────────────────────╯
_defaults = {
    "chat_history": [],
    "vectorstore": None,
    "rag_chain": None,
    "retriever": None,
    "llm": None,
    "pdfs_loaded": False,
    "loaded_pdf_names": [],
    "last_sources": [],
}
for k, v in _defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ╭──────────────────────────────────────────────────────────╮
# │                        Header                           │
# ╰──────────────────────────────────────────────────────────╯
st.markdown("""
<div class="header-bar">
    <h1>📄 PDF Chat · AI Assistant</h1>
    <p>Upload your PDFs and ask anything — powered by RAG &amp; Llama 3.3</p>
</div>
""", unsafe_allow_html=True)

# ╭──────────────────────────────────────────────────────────╮
# │                      Sidebar                             │
# ╰──────────────────────────────────────────────────────────╯
with st.sidebar:
    st.markdown("## 📁 Upload PDFs")
    st.caption("Upload up to **5 PDF** files to get started.")

    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        key="pdf_uploader",
    )

    # ── Validate count ────────────────────────────────────
    if uploaded_files and len(uploaded_files) > 5:
        st.error("⚠️ Maximum 5 PDFs allowed. Please remove some files.")
        uploaded_files = uploaded_files[:5]

    # ── Process button ────────────────────────────────────
    process_btn = st.button(
        "🚀  Process PDFs",
        disabled=not uploaded_files,
        use_container_width=True,
    )

    st.markdown("---")

    # ── Status indicator ──────────────────────────────────
    if st.session_state.pdfs_loaded:
        st.markdown(
            '<span class="status-badge status-ready">● Ready to chat</span>',
            unsafe_allow_html=True,
        )
        for name in st.session_state.loaded_pdf_names:
            st.markdown(f"&ensp;📎 `{name}`")
    else:
        st.markdown(
            '<span class="status-badge status-waiting">● Awaiting PDFs</span>',
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown("### ⚙️ Settings")
    show_logs = st.toggle("Show console logs", value=False)
    show_sources = st.toggle("Show sources", value=True)

    st.markdown("---")
    if st.button("🗑️  Clear chat", use_container_width=True):
        st.session_state.chat_history = []
        st.session_state.last_sources = []
        st.rerun()

    st.markdown(
        "<br><p style='text-align:center;color:var(--text-muted);font-size:0.75rem;'>"
        "Built using LangChain &amp; Groq by Swapnil Das</p>",
        unsafe_allow_html=True,
    )


# ╭──────────────────────────────────────────────────────────╮
# │               PDF processing pipeline                   │
# ╰──────────────────────────────────────────────────────────╯
if process_btn and uploaded_files:
    with st.spinner("Processing your PDFs… this may take a moment."):
        # Save uploaded files to temp dir
        tmp_dir = tempfile.mkdtemp()
        pdf_paths = []
        pdf_names = []
        for f in uploaded_files:
            path = os.path.join(tmp_dir, f.name)
            with open(path, "wb") as fp:
                fp.write(f.getbuffer())
            pdf_paths.append(path)
            pdf_names.append(f.name)

        progress = st.progress(0, text="Initialising LLM…")

        # 1) LLM
        llm = init_llm()
        st.session_state.llm = llm
        progress.progress(20, text="Loading & splitting PDFs…")

        # 2) Vectorstore
        vectorstore = load_and_process_pdfs(pdf_paths)
        st.session_state.vectorstore = vectorstore
        progress.progress(70, text="Building RAG chain…")

        # 3) Chain
        rag_chain, retriever = build_rag_chain(llm, vectorstore)
        st.session_state.rag_chain = rag_chain
        st.session_state.retriever = retriever
        progress.progress(100, text="Done!")

        st.session_state.pdfs_loaded = True
        st.session_state.loaded_pdf_names = pdf_names

    st.success(f"✅ {len(pdf_paths)} PDF(s) processed successfully!")
    st.rerun()


# ╭──────────────────────────────────────────────────────────╮
# │                   Chat interface                         │
# ╰──────────────────────────────────────────────────────────╯

# Render history
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"], avatar="🧑‍💻" if msg["role"] == "user" else "🤖"):
        st.markdown(msg["content"])

        # Render sources if attached
        if msg["role"] == "assistant" and show_sources and msg.get("sources"):
            with st.expander("📚 View Sources", expanded=False):
                for src in msg["sources"]:
                    st.markdown(
                        f"""<div class="source-card">
                            <div class="label">Source {src['index']}</div>
                            <div class="value">📄 {os.path.basename(src['source'])}  ·  Page {src['page']}</div>
                            <div style="margin-top:0.4rem;font-size:0.82rem;color:var(--text-muted);">{src['snippet']}…</div>
                        </div>""",
                        unsafe_allow_html=True,
                    )


# Chat input
if prompt_text := st.chat_input("Ask a question about your PDFs…"):
    if not st.session_state.pdfs_loaded:
        st.warning("📌 Please upload and process your PDFs first.")
    else:
        # Display user message
        with st.chat_message("user", avatar="🧑‍💻"):
            st.markdown(prompt_text)
        st.session_state.chat_history.append({"role": "user", "content": prompt_text})

        # Generate response
        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("Thinking…"):
                answer = query_rag(st.session_state.rag_chain, prompt_text)
                sources = get_sources(st.session_state.retriever, prompt_text)

            st.markdown(answer)

            # Sources
            if show_sources and sources:
                with st.expander("📚 View Sources", expanded=False):
                    for src in sources:
                        st.markdown(
                            f"""<div class="source-card">
                                <div class="label">Source {src['index']}</div>
                                <div class="value">📄 {os.path.basename(src['source'])}  ·  Page {src['page']}</div>
                                <div style="margin-top:0.4rem;font-size:0.82rem;color:var(--text-muted);">{src['snippet']}…</div>
                            </div>""",
                            unsafe_allow_html=True,
                        )

        st.session_state.chat_history.append(
            {"role": "assistant", "content": answer, "sources": sources}
        )
        st.session_state.last_sources = sources


# ╭──────────────────────────────────────────────────────────╮
# │                    Console logs                          │
# ╰──────────────────────────────────────────────────────────╯
if show_logs:
    st.markdown("---")
    st.markdown("### 🖥️ Console Logs")
    logs = st.session_state.get("console_logs", [])
    if logs:
        st.code("\n".join(logs), language="log")
    else:
        st.info("No log entries yet — logs appear after PDFs are processed and queries are run.")
