"""
app.py — Interactive Streamlit Web Interface for `nlp_app_wellness_rag` (Group 117)

Provides the two-column Healthcare & Wellness Agentic RAG frontend:
  - Sidebar: BITS Pilani WILP branding, one-click ingestion of the committed
    `wellness_corpus/` folder, drag-and-drop multi-format uploader (PDF, TXT,
    PNG, JPG), vector store reset, and execution trace visibility toggle.
  - Main Workspace: Natural-language query input with live `st.status` streaming
    of Thought-Action-Observation updates.
  - Results View: Grounded answer with validated [S#]/[W#] citations and latency
    telemetry on the left; expandable step-by-step trace log with one-click
    .JSON and .CSV exports on the right.
"""

from pathlib import Path
import tempfile
import streamlit as st

from ingestion import (
    SUPPORTED_TYPES,
    get_wellness_vectorstore,
    index_documents_into_chroma,
    reset_wellness_vectorstore,
)
from wellness_agent import (
    WellnessAgentRunner,
    export_trace_as_json,
    export_trace_as_csv,
)

# ---------------------------------------------------------------------------
# Page Configuration & One-Time Startup Initialization
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="nlp_app_wellness_rag — Healthcare & Wellness Agentic RAG | Group 117",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Auto-index the committed wellness_corpus/ once per session if ChromaDB starts empty
# (e.g., on fresh Colab runtimes, Prayogshala VM resets, or Streamlit Community Cloud).
if "auto_ingested" not in st.session_state:
    store = get_wellness_vectorstore()
    if store._collection.count() == 0:
        corpus_dir = Path("wellness_corpus")
        local_files = sorted(
            p for p in corpus_dir.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_TYPES
        ) if corpus_dir.exists() else []
        if local_files:
            with st.spinner(f"Initializing knowledge base from {len(local_files)} committed corpus files..."):
                index_documents_into_chroma(local_files)
    st.session_state.auto_ingested = True

# Persist the most recent agent run across Streamlit reruns (e.g., when toggling trace view or downloading).
if "last_report" not in st.session_state:
    st.session_state.last_report = None

# ---------------------------------------------------------------------------
# Sidebar: Branding, Knowledge Base Management & Trace Visibility Toggle
# ---------------------------------------------------------------------------
with st.sidebar:
    logo_file = Path("assets/bits_pilani_logo.png")
    if logo_file.exists():
        st.image(str(logo_file), use_container_width=True)
    st.markdown("**BITS Pilani — WILP**")
    st.caption("NLP Applications | Assignment 1 — Group 117")
    st.divider()

    st.header("Knowledge Base Controls")
    # Re-ingest all supported files from the local wellness_corpus/ directory (deduplicated by filename).
    if st.button("Ingest Local wellness_corpus/ Folder", type="primary", use_container_width=True):
        corpus_dir = Path("wellness_corpus")
        local_files = sorted(
            p for p in corpus_dir.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_TYPES
        ) if corpus_dir.exists() else []

        if not local_files:
            st.warning("No supported files found in wellness_corpus/.")
        else:
            with st.spinner(f"Indexing {len(local_files)} files from wellness_corpus/..."):
                stats = index_documents_into_chroma(local_files)
            st.success(f"Indexed {stats['files_processed']} files ({stats['chunks_added']} chunks).")
            st.json(stats["by_type"])
            if stats["skipped"]:
                st.warning(f"Skipped files: {stats['skipped']}")
            if stats.get("warnings"):
                st.warning(f"Cleanup warnings: {stats['warnings']}")

    st.divider()
    # Allow ad-hoc multi-format document uploads; files are staged temporarily before parsing/OCR.
    uploaded_files = st.file_uploader(
        "Or upload additional docs (PDF, TXT, PNG, JPG)",
        type=["pdf", "txt", "png", "jpg", "jpeg"],
        accept_multiple_files=True,
    )

    if st.button("Ingest Uploaded Files", use_container_width=True) and uploaded_files:
        saved_paths = []
        # Stage uploaded bytes into a temporary directory that auto-cleans once indexing finishes.
        with tempfile.TemporaryDirectory() as staging_dir:
            for uf in uploaded_files:
                dest = Path(staging_dir) / uf.name
                dest.write_bytes(uf.getvalue())
                saved_paths.append(dest)
            with st.spinner("Parsing, running OCR (if image), deduplicating, and indexing..."):
                stats = index_documents_into_chroma(saved_paths)

        st.success(f"Indexed {stats['files_processed']} files ({stats['chunks_added']} chunks).")
        st.json(stats["by_type"])
        if stats["skipped"]:
            st.warning(f"Skipped files: {stats['skipped']}")
        if stats.get("warnings"):
            st.warning(f"Cleanup warnings: {stats['warnings']}")

    # Drop only the target ChromaDB collection so the user can rebuild a clean index on demand.
    if st.button("Reset Knowledge Base", use_container_width=True):
        reset_wellness_vectorstore()
        st.info("ChromaDB index cleared. Click ingest to rebuild.")

    st.divider()
    show_agent_trace = st.toggle("Show Agent Execution Trace", value=True)

# ---------------------------------------------------------------------------
# Main Workspace: Header, Query Input & Real-Time Agent Execution
# ---------------------------------------------------------------------------
st.title("🩺 nlp_app_wellness_rag — Healthcare & Wellness Agentic RAG")
st.caption("BITS Pilani WILP | NLP Applications Assignment 1 (Group 117) — Multi-Format Ingestion, Tool-Based Reasoning & Grounded Retrieval")
st.markdown("---")

user_question = st.text_input(
    "Ask a nutrition, dietary guideline, or symptom question:",
    placeholder="e.g., Calculate BMI for 78 kg, 1.74 m and check daily sodium limits for adults.",
)

if st.button("Run Agent", type="primary") and user_question.strip():
    # Fresh runner per query ensures no shared mutable state and fresh ChromaDB collection handle.
    runner = WellnessAgentRunner()
    with st.status("Running Healthcare Agent...", expanded=True) as status_box:
        report = runner.run_query(
            user_question.strip(),
            on_step_callback=lambda update_msg: status_box.write(update_msg),
        )
        status_box.update(
            label=f"Completed in {report['total_latency_ms']} ms",
            state="complete",
        )
    st.session_state.last_report = report

# ---------------------------------------------------------------------------
# Two-Column Output: Grounded Answer (Left) & Execution Trace / Exports (Right)
# ---------------------------------------------------------------------------
if st.session_state.last_report:
    report = st.session_state.last_report
    col_answer, col_trace = st.columns([1.2, 1.0], gap="large")

    # Left column: synthesized markdown response, citation verification, and latency/tool summary.
    with col_answer:
        st.subheader("Final Agent Response")
        st.markdown(report["final_response"])
        if report.get("grounding_status"):
            st.caption(f"Grounding & Citation Status: {report['grounding_status']}")
        if report.get("invalid_citations"):
            st.warning(f"Unsupported citation IDs flagged: {report['invalid_citations']}")
        if report["citations"]:
            st.caption("Validated Citations: " + " | ".join(report["citations"]))
        tb = report.get("tool_call_breakdown", {})
        lb = report.get("latency_breakdown", {})
        st.caption(
            f"Model: {report.get('model', 'Groq')} | "
            f"Total latency: {report['total_latency_ms']} ms "
            f"(LLM & orchestration: {lb.get('observed_llm_and_orchestration_ms', 0.0)} ms) | "
            f"Tools succeeded: {tb.get('succeeded', report['tool_stats'])} | "
            f"Failed: {tb.get('failed', {})} | Blocked: {tb.get('blocked', {})}"
        )

    # Right column: expandable Thought-Action-Observation trace cards and JSON/CSV download buttons.
    with col_trace:
        st.subheader("Agent Execution Trace & Tools Invoked")
        if show_agent_trace:
            if not report["trace_events"]:
                st.info("No external tools were invoked for this query.")
            for ev in report["trace_events"]:
                label = (
                    f"Step {ev['step_index']} — {ev['event_type'].upper()} "
                    f"({ev['tool_name']}) | {ev['latency_ms']} ms"
                )
                # Expand Action steps by default so tool arguments are immediately visible for review.
                with st.expander(label, expanded=(ev["event_type"] == "action")):
                    st.code(ev["payload_preview"], language="text")
        else:
            st.info("Enable 'Show Agent Execution Trace' in the sidebar to inspect tool activity.")

        dl_col1, dl_col2 = st.columns(2)
        dl_col1.download_button(
            "Export Trace (.JSON)",
            data=export_trace_as_json(report),
            file_name="nlp_app_wellness_rag_trace.json",
            mime="application/json",
            use_container_width=True,
        )
        dl_col2.download_button(
            "Export Trace (.CSV)",
            data=export_trace_as_csv(report),
            file_name="nlp_app_wellness_rag_trace.csv",
            mime="text/csv",
            use_container_width=True,
        )
