"""
wellness_agent.py — Core Agentic RAG Orchestrator (Group 117)

Implements the autonomous LangGraph ReAct agent for `nlp_app_wellness_rag`.
Key responsibilities:
  - Dynamic Groq model resolution with automatic fallback to active endpoints.
  - Four-tool reasoning suite: metadata-filtered ChromaDB retrieval, compound
    query decomposition, safe AST health math, and a 4-tier external web/biomedical
    fallback cascade (DuckDuckGo -> NCBI PubMed -> Europe PMC -> Wikipedia).
  - Deterministic per-tool call caps and single-layer bounded 429 retry logic
    with clean per-attempt state resets.
  - Observable Thought-Action-Observation trace logging, separated tool vs. LLM
    latency accounting, post-generation citation validation, and JSON/CSV export.
"""

import ast
import csv
import io
import json
import operator
import os
import re
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from duckduckgo_search import DDGS

from ingestion import DEFAULT_PERSIST_DIR, get_wellness_vectorstore

# Load OPENAI_API_KEY (Groq key) and optional GROQ_MODEL from local .env if present.
load_dotenv()

# ---------------------------------------------------------------------------
# Retrieval, Guardrail, and Retry Configuration
# ---------------------------------------------------------------------------
MIN_RELEVANCE_SCORE = 0.15          # Minimum ChromaDB similarity score before triggering fallback
RETRIEVAL_TOP_K = 4                 # Number of chunks fetched per vector search (~550-650 tokens)
MAX_KB_SEARCHES_PER_QUERY = 2       # Cap local KB calls to prevent infinite ReAct loops
MAX_WEB_SEARCHES_PER_QUERY = 2      # Cap external fallback calls to bound latency
MAX_DECOMPOSE_PER_QUERY = 1         # Allow query decomposition at most once per user prompt
MAX_PRACTICAL_RETRY_WAIT_SEC = 35.0 # Skip auto-retry if Groq asks for a longer cooldown than this

# Priority-ordered list of tool-capable Groq chat models checked during startup.
PREFERRED_GROQ_MODELS = [
    "meta-llama/llama-4-maverick-17b-128e-instruct",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "openai/gpt-oss-120b",
    "qwen/qwen3-32b",
    "llama-3.1-8b-instant",
]


def resolve_active_groq_model() -> str:
    """Selects an active tool-capable Groq model via env override or live /models discovery."""
    override = os.getenv("GROQ_MODEL", "").strip()
    # Ignore legacy default override so we pick from currently active tool-calling models.
    if override and override != "llama-3.3-70b-versatile":
        return override
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    try:
        req = urllib.request.Request(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {api_key}", "User-Agent": "Mozilla/5.0"},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            payload = json.loads(resp.read().decode())
        # Filter out non-chat/specialized endpoints (audio, guardrails, embeddings, vision-only).
        available = [
            m["id"]
            for m in payload.get("data", [])
            if not any(
                bad in m["id"].lower()
                for bad in ["whisper", "guard", "tts", "orpheus", "embed", "vision"]
            )
        ]
        for candidate in PREFERRED_GROQ_MODELS:
            if candidate in available:
                return candidate
        if available:
            return available[0]
    except Exception:
        # Network issues or missing keys fall back safely to the lightweight default below.
        pass
    return "llama-3.1-8b-instant"


# ---------------------------------------------------------------------------
# Safe Arithmetic Evaluator (replaces Python eval() for clinical calculations)
# ---------------------------------------------------------------------------
SAFE_MATH_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def _evaluate_math_node(node):
    """Recursively evaluates an AST math expression using only allowlisted numeric operators."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in SAFE_MATH_OPS:
        return SAFE_MATH_OPS[type(node.op)](
            _evaluate_math_node(node.left),
            _evaluate_math_node(node.right),
        )
    if isinstance(node, ast.UnaryOp) and type(node.op) in SAFE_MATH_OPS:
        return SAFE_MATH_OPS[type(node.op)](_evaluate_math_node(node.operand))
    raise ValueError("Unsupported mathematical expression.")


# ---------------------------------------------------------------------------
# Error Classification & Tool-Outcome Helpers
# ---------------------------------------------------------------------------
def _classify_llm_error(exc: Exception) -> Tuple[bool, Optional[float], str]:
    """Classifies Groq/OpenAI errors without leaking API keys or raw endpoints."""
    raw = str(exc)
    lower = raw.lower()
    if "insufficient_quota" in lower or "exceeded your current quota" in lower:
        return (
            False,
            None,
            "The language model service quota is currently exhausted. Please check API quota settings and retry later.",
        )
    if "429" in lower or "rate limit" in lower or "rate_limit" in lower or "too many requests" in lower:
        # Extract Groq's suggested wait duration (e.g., "try again in 12.5s") when provided.
        delay_match = re.search(r"try again in\s+(\d+(?:\.\d+)?)\s*s", lower)
        retry_after = float(delay_match.group(1)) if delay_match else 4.0
        if retry_after > MAX_PRACTICAL_RETRY_WAIT_SEC:
            return (
                False,
                retry_after,
                f"The language model is temporarily rate-limited and requested waiting {retry_after:.1f}s. "
                "Please retry after the cooldown period.",
            )
        return (
            True,
            retry_after,
            "The language model is temporarily unavailable because its request limit was reached. "
            "Please retry after the service becomes available.",
        )
    return (
        False,
        None,
        "The agent encountered a temporary service error while generating the response. Please retry.",
    )


def _is_tool_failure(content: str) -> bool:
    """Distinguishes failed/empty tool executions from successful tool responses."""
    return (
        "NO_LOCAL_MATCHES_FOUND" in content
        or content.startswith("Vector DB retrieval error")
        or content.startswith("Calculation error")
        or content.startswith("WEB_SEARCH_UNAVAILABLE")
        or content.startswith("WEB_SEARCH_NO_RESULTS")
    )


@dataclass
class TraceEvent:
    """Single step captured during an agent run for UI rendering and JSON/CSV export."""

    step_index: int
    event_type: str
    tool_name: str
    result_count: int
    latency_ms: float
    payload_preview: str


# ---------------------------------------------------------------------------
# Main Agent Orchestrator
# ---------------------------------------------------------------------------
class WellnessAgentRunner:
    """Orchestrates dynamic tool routing with observable traces, measured tool latency, and citation validation."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        max_agent_turns: int = 10,
        persist_dir: str = DEFAULT_PERSIST_DIR,
    ):
        self.active_model = model_name or resolve_active_groq_model()
        self.persist_dir = persist_dir
        self.wellness_store = get_wellness_vectorstore(persist_dir)
        # Single-layer retry policy: disable SDK-level retries so run_query() controls bounded retry once.
        self.llm_backbone = ChatOpenAI(
            model=self.active_model,
            base_url="https://api.groq.com/openai/v1",
            temperature=0.1,
            timeout=30,
            max_retries=0,
        )
        self.max_agent_turns = max_agent_turns

        # Per-query guardrail counters (reset at the start of every run_query attempt).
        self._kb_call_counter = 0
        self._web_call_counter = 0
        self._decompose_call_counter = 0

        # Citation registry mapping IDs ([S1], [W1], ...) to structured source metadata.
        self._citation_map: Dict[str, Dict] = {}
        # Page-level citation map: chunks from the same (source_file, page_number) share one [S#] ID.
        self._source_to_cid: Dict[Tuple[str, int], str] = {}
        self._next_source_idx = 1
        self._next_web_idx = 1

        # Stores exact wall-clock execution durations measured inside each tool wrapper.
        self._tool_exec_durations: Dict[str, List[float]] = {}

        # Bind the four specialized tools and compile the LangGraph ReAct state machine.
        self.tools = self._build_tool_suite()
        self.agent_graph = create_react_agent(
            model=self.llm_backbone,
            tools=self.tools,
        )

    def get_corpus_catalogue(self) -> str:
        """Builds a compact, deduplicated catalogue of indexed files grouped by file_type."""
        try:
            meta_resp = self.wellness_store._collection.get(include=["metadatas"])
            metadatas = meta_resp.get("metadatas") or []
        except Exception:
            metadatas = []

        if not metadatas:
            return "  (No documents currently indexed)"

        # Group unique filenames under their ingestion format tag so the router stays corpus-agnostic.
        by_type: Dict[str, set] = {}
        for item in metadatas:
            if not item:
                continue
            ftype = str(item.get("file_type", "unknown"))
            src = str(item.get("source_file", "unknown"))
            by_type.setdefault(ftype, set()).add(src)

        lines = []
        for ftype in sorted(by_type.keys()):
            files = ", ".join(sorted(by_type[ftype]))
            lines.append(f"  {ftype}: {files}")
        return "\n".join(lines)

    def _build_system_guidance(self) -> str:
        """Constructs the ReAct routing prompt with the live indexed corpus catalogue and citation rules."""
        catalogue = self.get_corpus_catalogue()
        return (
            "You are the nlp_app_wellness_rag Healthcare & Wellness Agentic RAG assistant "
            "for Group 117. Select the appropriate tool(s) concisely:\n"
            "Available Knowledge Base by file_type:\n"
            f"{catalogue}\n"
            "1. Use 'search_wellness_kb' for local nutrition rules, dietary guidelines, fact sheets, "
            "FAQs, or chart lookups. Choose 'file_type_filter' ('long_pdf', 'short_pdf', 'text_faq', "
            "or 'image_ocr') by matching the relevant filename above. If unsure which file applies, "
            "omit 'file_type_filter' to run an unfiltered search. Call 'search_wellness_kb' at most "
            f"{MAX_KB_SEARCHES_PER_QUERY} times per query.\n"
            f"2. Use 'decompose_complex_query' at most {MAX_DECOMPOSE_PER_QUERY} time when comparing "
            "two distinct topics or documents.\n"
            "3. Use 'calculate_health_metric' for BMI, calorie, protein, or sodium arithmetic.\n"
            f"4. Use 'web_search_fallback' at most {MAX_WEB_SEARCHES_PER_QUERY} times if local "
            "documents lack external or recent guidelines.\n"
            "5. If a tool returns TOOL_LIMIT_REACHED, do not call that same tool again; use another "
            "needed tool (e.g., calculator or web search) or write your final answer.\n"
            "6. Grounding & Citations: Every retrieved source chunk is tagged [S1], [S2], etc., and web "
            "results are tagged [W1], [W2], etc. Cite every factual sentence using its exact bracket ID "
            "(e.g., [S1] or [W1]). Never invent citation IDs or cite files not returned in tool "
            "observations. If web search returns WEB_SEARCH_UNAVAILABLE or WEB_SEARCH_NO_RESULTS, "
            "rely only on retrieved local facts and state that external guidelines could not be fetched. "
            "If retrieved evidence is insufficient to answer, explicitly write: "
            "'Grounding status: Insufficient supporting evidence'."
        )

    def _record_tool_duration(self, tool_name: str, duration_ms: float) -> None:
        """Appends a measured tool runtime (in ms) so observations report true execution latency."""
        self._tool_exec_durations.setdefault(tool_name, []).append(round(duration_ms, 1))

    def _register_local_citation(
        self, source_file: str, page_number: int, file_type: str, score: float
    ) -> str:
        """Assigns or reuses a page-level [S#] citation ID for a retrieved local document chunk."""
        key = (source_file, int(page_number))
        if key in self._source_to_cid:
            return self._source_to_cid[key]
        cid = f"S{self._next_source_idx}"
        self._next_source_idx += 1
        self._source_to_cid[key] = cid
        self._citation_map[cid] = {
            "id": cid,
            "kind": "local",
            "source_file": source_file,
            "page_number": int(page_number),
            "file_type": file_type,
            "score": round(float(score), 3),
        }
        return cid

    def _register_web_citation(self, title: str, url: str) -> str:
        """Assigns a unique [W#] citation ID for an external web or biomedical search result."""
        wid = f"W{self._next_web_idx}"
        self._next_web_idx += 1
        self._citation_map[wid] = {
            "id": wid,
            "kind": "web",
            "title": title,
            "url": url,
        }
        return wid

    def _build_tool_suite(self):
        """Constructs the four LangChain @tool callables bound to this runner's vector store and counters."""
        store_ref = self.wellness_store
        llm_ref = self.llm_backbone
        runner_ref = self

        @tool
        def search_wellness_kb(search_query: str, file_type_filter: Optional[str] = None) -> str:
            """
            Searches the local Healthcare & Wellness ChromaDB vector store.
            Optional file_type_filter: 'long_pdf', 'short_pdf', 'text_faq', or 'image_ocr'.
            """
            t0 = time.perf_counter()
            runner_ref._kb_call_counter += 1
            if runner_ref._kb_call_counter > MAX_KB_SEARCHES_PER_QUERY:
                runner_ref._record_tool_duration("search_wellness_kb", (time.perf_counter() - t0) * 1000)
                return (
                    "TOOL_LIMIT_REACHED: Local KB search limit reached. "
                    "Do not call search_wellness_kb again; use other needed tools or write your final response."
                )

            # Validate optional metadata filter; unrecognized values gracefully degrade to unfiltered search.
            valid_types = {"long_pdf", "short_pdf", "text_faq", "image_ocr"}
            chroma_filter = {"file_type": file_type_filter} if file_type_filter in valid_types else None
            fallback_notice = ""

            try:
                scored_hits = store_ref.similarity_search_with_relevance_scores(
                    search_query,
                    k=RETRIEVAL_TOP_K,
                    filter=chroma_filter,
                )
                # If a metadata-filtered search misses the relevance bar, broaden once to the full index.
                if chroma_filter is not None and (
                    not scored_hits or max(s for _, s in scored_hits) < MIN_RELEVANCE_SCORE
                ):
                    scored_hits = store_ref.similarity_search_with_relevance_scores(
                        search_query,
                        k=RETRIEVAL_TOP_K,
                    )
                    fallback_notice = (
                        f"RETRIEVAL_NOTICE: Requested document type '{file_type_filter}' yielded no "
                        f"relevant chunks (score < {MIN_RELEVANCE_SCORE}). "
                        "Fallback performed: unfiltered knowledge-base search.\n\n"
                    )
            except Exception as db_err:
                runner_ref._record_tool_duration("search_wellness_kb", (time.perf_counter() - t0) * 1000)
                return f"Vector DB retrieval error: {db_err}"

            if not scored_hits:
                runner_ref._record_tool_duration("search_wellness_kb", (time.perf_counter() - t0) * 1000)
                return (
                    f"{fallback_notice}NO_LOCAL_MATCHES_FOUND. "
                    "Call web_search_fallback or state insufficient supporting evidence."
                )

            # Gate out low-similarity noise so out-of-domain queries route cleanly to external fallback.
            top_score = max(score for _, score in scored_hits)
            if top_score < MIN_RELEVANCE_SCORE:
                runner_ref._record_tool_duration("search_wellness_kb", (time.perf_counter() - t0) * 1000)
                return (
                    f"{fallback_notice}NO_LOCAL_MATCHES_FOUND (top score {top_score:.2f} < {MIN_RELEVANCE_SCORE}). "
                    "Call web_search_fallback or synthesize only from verified context."
                )

            # Tag each returned chunk with its registered [S#] citation ID for downstream verification.
            formatted_hits = []
            for chunk, score in scored_hits:
                src = str(chunk.metadata.get("source_file", "unknown"))
                pg = int(chunk.metadata.get("page_number", 1))
                ftype = str(chunk.metadata.get("file_type", "unknown"))
                cid = runner_ref._register_local_citation(src, pg, ftype, score)
                formatted_hits.append(
                    f"[{cid}] ({src} | {ftype} | p.{pg} | score={score:.2f}): {chunk.page_content}"
                )

            runner_ref._record_tool_duration("search_wellness_kb", (time.perf_counter() - t0) * 1000)
            return fallback_notice + "\n\n".join(formatted_hits)

        @tool
        def decompose_complex_query(original_question: str) -> str:
            """Splits a compound healthcare or nutrition question into 2-3 focused sub-questions."""
            t0 = time.perf_counter()
            runner_ref._decompose_call_counter += 1
            if runner_ref._decompose_call_counter > MAX_DECOMPOSE_PER_QUERY:
                runner_ref._record_tool_duration("decompose_complex_query", (time.perf_counter() - t0) * 1000)
                return "TOOL_LIMIT_REACHED: Query already decomposed. Proceed to retrieval or final synthesis."
            prompt = (
                "Split the following healthcare/wellness question into 2 to 3 concise, independent "
                "search sub-questions (one per line, no numbering):\n"
                f"{original_question}"
            )
            reply = llm_ref.invoke(prompt)
            runner_ref._record_tool_duration("decompose_complex_query", (time.perf_counter() - t0) * 1000)
            return reply.content.strip()

        @tool
        def calculate_health_metric(math_expression: str) -> str:
            """Evaluates numerical health formulas (e.g., '78 / (1.74 ** 2)' for BMI)."""
            t0 = time.perf_counter()
            try:
                # Parse into an AST expression rather than using eval() to block arbitrary code execution.
                parsed_tree = ast.parse(math_expression, mode="eval")
                computed_val = _evaluate_math_node(parsed_tree.body)
                runner_ref._record_tool_duration("calculate_health_metric", (time.perf_counter() - t0) * 1000)
                return f"{round(float(computed_val), 2)}"
            except Exception as calc_err:
                runner_ref._record_tool_duration("calculate_health_metric", (time.perf_counter() - t0) * 1000)
                return f"Calculation error: {calc_err}"

        @tool
        def web_search_fallback(query_text: str) -> str:
            """Runs live web/biomedical literature search when local documents lack the answer."""
            t0 = time.perf_counter()
            runner_ref._web_call_counter += 1
            if runner_ref._web_call_counter > MAX_WEB_SEARCHES_PER_QUERY:
                runner_ref._record_tool_duration("web_search_fallback", (time.perf_counter() - t0) * 1000)
                return (
                    "TOOL_LIMIT_REACHED: Web search limit reached. "
                    "Do not call web_search_fallback again; synthesize from retrieved evidence."
                )

            snippets = []
            # Tracks whether failures were due to network/API errors vs. genuinely zero matching records.
            had_error = False

            # Tier 1: DuckDuckGo web search (short timeout so throttled cloud/NAT IPs fail fast)
            try:
                with DDGS(timeout=4) as ddg_client:
                    for hit in ddg_client.text(query_text, max_results=3):
                        title = hit.get("title") or "Web Reference"
                        body = hit.get("body") or ""
                        href = hit.get("href") or ""
                        if href:
                            wid = runner_ref._register_web_citation(title, href)
                            snippets.append(f"[{wid}] {title}: {body} ({href})")
            except Exception:
                had_error = True

            # Tier 2: NCBI PubMed E-utilities API (official NLM JSON endpoint, fast & cloud-friendly)
            if not snippets:
                try:
                    encoded = urllib.parse.quote(query_text)
                    esearch_url = (
                        f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
                        f"?db=pubmed&term={encoded}&retmode=json&retmax=3&sort=relevance"
                    )
                    req = urllib.request.Request(esearch_url, headers={"User-Agent": "Mozilla/5.0"})
                    with urllib.request.urlopen(req, timeout=5) as resp:
                        search_data = json.loads(resp.read().decode())
                    pmids = search_data.get("esearchresult", {}).get("idlist", [])[:3]
                    if pmids:
                        sum_url = (
                            f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
                            f"?db=pubmed&id={','.join(pmids)}&retmode=json"
                        )
                        sreq = urllib.request.Request(sum_url, headers={"User-Agent": "Mozilla/5.0"})
                        with urllib.request.urlopen(sreq, timeout=5) as sresp:
                            sum_data = json.loads(sresp.read().decode()).get("result", {})
                        for pmid in pmids:
                            meta = sum_data.get(str(pmid), {})
                            title = meta.get("title") or f"PubMed Article {pmid}"
                            source = meta.get("fulljournalname") or meta.get("source") or "PubMed"
                            pubdate = meta.get("pubdate") or ""
                            link = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
                            wid = runner_ref._register_web_citation(title, link)
                            snippets.append(f"[{wid}] {title} ({source}, {pubdate}) ({link})")
                    # Clear error flag once an upstream tier responds cleanly (even with 0 matches).
                    had_error = False
                except Exception:
                    had_error = True

            # Tier 3: Europe PMC REST API fallback (rich biomedical abstracts when PubMed has no hits)
            if not snippets:
                try:
                    encoded = urllib.parse.quote(query_text)
                    epmc_url = (
                        f"https://www.ebi.ac.uk/europepmc/webservices/rest/search"
                        f"?query={encoded}&format=json&pageSize=3&resultType=core"
                    )
                    req = urllib.request.Request(epmc_url, headers={"User-Agent": "Mozilla/5.0"})
                    with urllib.request.urlopen(req, timeout=5) as resp:
                        payload = json.loads(resp.read().decode())
                    for item in payload.get("resultList", {}).get("result", [])[:3]:
                        title = item.get("title", "Biomedical Reference")
                        abstract = (item.get("abstractText") or item.get("journalTitle") or "")[:260]
                        pmid = item.get("pmid") or item.get("id", "")
                        link = f"https://europepmc.org/article/MED/{pmid}" if pmid else "https://europepmc.org"
                        wid = runner_ref._register_web_citation(title, link)
                        snippets.append(f"[{wid}] {title}: {abstract} ({link})")
                    had_error = False
                except Exception:
                    had_error = True

            # Tier 4: Wikipedia Search API fallback for broad clinical/guideline topics
            if not snippets:
                try:
                    encoded = urllib.parse.quote(query_text)
                    wiki_url = (
                        f"https://en.wikipedia.org/w/api.php"
                        f"?action=query&list=search&srsearch={encoded}&srlimit=3&format=json"
                    )
                    req = urllib.request.Request(wiki_url, headers={"User-Agent": "WellnessRAGAgent/1.0"})
                    with urllib.request.urlopen(req, timeout=5) as resp:
                        wdata = json.loads(resp.read().decode())
                    for item in wdata.get("query", {}).get("search", [])[:3]:
                        title = item.get("title", "Wikipedia Reference")
                        # Strip Wikipedia's HTML highlight spans before passing text to the LLM.
                        raw_snip = re.sub(r"<[^>]+>", "", item.get("snippet") or "")
                        slug = urllib.parse.quote(title.replace(" ", "_"))
                        link = f"https://en.wikipedia.org/wiki/{slug}"
                        wid = runner_ref._register_web_citation(title, link)
                        snippets.append(f"[{wid}] {title}: {raw_snip} ({link})")
                    had_error = False
                except Exception:
                    had_error = True

            runner_ref._record_tool_duration("web_search_fallback", (time.perf_counter() - t0) * 1000)
            if snippets:
                return "WEB_SEARCH_SUCCESS:\n" + "\n".join(snippets)
            if had_error:
                return "WEB_SEARCH_UNAVAILABLE: External search timed out or was unreachable."
            return "WEB_SEARCH_NO_RESULTS: No external records matched the query."

        return [
            search_wellness_kb,
            decompose_complex_query,
            calculate_health_metric,
            web_search_fallback,
        ]

    @staticmethod
    def _count_results(tool_name: str, content: str) -> int:
        """Counts structured items returned by a tool observation for telemetry reporting."""
        if "TOOL_LIMIT_REACHED" in content or _is_tool_failure(content):
            return 0
        if tool_name == "search_wellness_kb":
            return len(re.findall(r"^\[S\d+\]\s+\(", content, flags=re.MULTILINE))
        if tool_name == "web_search_fallback":
            return len(re.findall(r"^\[W\d+\]\s+", content, flags=re.MULTILINE))
        return 1

    @staticmethod
    def _describe_observable_thought(tool_calls: List[Dict]) -> str:
        """Creates a concise observable decision summary without reading hidden reasoning fields."""
        parts = []
        for call in tool_calls:
            name = call.get("name", "tool")
            args = call.get("args") or {}
            if name == "search_wellness_kb":
                flt = args.get("file_type_filter") or "unfiltered"
                q = str(args.get("search_query", ""))[:80]
                parts.append(f"Selected local KB search ({flt}) for '{q}'")
            elif name == "calculate_health_metric":
                parts.append(f"Selected calculator for '{args.get('math_expression', '')}'")
            elif name == "decompose_complex_query":
                parts.append("Selected query decomposition to split compound question")
            elif name == "web_search_fallback":
                q = str(args.get("query_text", ""))[:80]
                parts.append(f"Selected external web fallback for '{q}'")
            else:
                parts.append(f"Selected {name}")
        return "; ".join(parts)

    def _validate_citations(
        self, answer_text: str, succeeded_tools: Dict[str, int]
    ) -> Tuple[List[str], List[Dict], List[str], str, int]:
        """Validates bracket citation IDs against retrieved sources and flags unsupported/uncited claims."""
        # Support both ASCII brackets [S1] and full-width brackets 【S1】 occasionally emitted by LLMs.
        referenced_ids = sorted(set(re.findall(r"[\[【](S\d+|W\d+)[\]】]", answer_text)))
        valid_labels: List[str] = []
        valid_details: List[Dict] = []
        invalid_ids: List[str] = []

        for cid in referenced_ids:
            entry = self._citation_map.get(cid)
            if not entry:
                invalid_ids.append(cid)
                continue
            valid_details.append(entry)
            if entry["kind"] == "local":
                valid_labels.append(f"[{cid}] {entry['source_file']} (Page {entry['page_number']})")
            else:
                valid_labels.append(f"[{cid}] {entry['url']}")

        # Heuristic check for substantive prose lines (>= 40 chars) that omit any citation marker.
        uncited_lines = 0
        for raw_line in answer_text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith(("#", "|", "---", "**Summary", "Grounding status:")):
                continue
            if len(line) < 40:
                continue
            if not re.search(r"[\[【](S\d+|W\d+)[\]】]", line):
                uncited_lines += 1

        # Classify overall grounding status transparently (ID check only; not NLI entailment).
        if invalid_ids:
            status = f"Unsupported citation IDs detected ({', '.join(invalid_ids)}); manual verification required"
        elif succeeded_tools.get("calculate_health_metric", 0) > 0 and len(succeeded_tools) == 1:
            status = "Calculation-only (no document citation required)"
        elif valid_labels and uncited_lines == 0:
            status = "Citations validated; claim-level grounding not verified"
        elif valid_labels and uncited_lines > 0:
            status = (
                f"Citations validated ({uncited_lines} uncited statement(s) detected); "
                "claim-level grounding not verified"
            )
        else:
            status = "Grounding status: Insufficient supporting evidence"

        return valid_labels, valid_details, invalid_ids, status, uncited_lines

    def run_query(
        self,
        patient_query: str,
        on_step_callback: Optional[Callable[[str], None]] = None,
    ) -> Dict:
        """Executes a single user query through the ReAct graph and returns the grounded answer and trace report."""
        start_iso = datetime.now(timezone.utc).isoformat()
        run_start = time.perf_counter()
        final_answer = "Unable to generate a grounded response within the step limit."
        llm_error_status: Optional[str] = None
        system_prompt = self._build_system_guidance()

        # Bounded 2-attempt loop: retries at most once on short transient Groq 429 rate limits.
        attempt = 0
        while attempt < 2:
            attempt += 1
            # Reset all per-attempt counters, citation maps, and trace buffers so a 429 retry starts cleanly.
            self._kb_call_counter = 0
            self._web_call_counter = 0
            self._decompose_call_counter = 0
            self._citation_map = {}
            self._source_to_cid = {}
            self._next_source_idx = 1
            self._next_web_idx = 1
            self._tool_exec_durations = {}

            trace_log: List[TraceEvent] = []
            attempted_calls: Dict[str, int] = {}
            executed_calls: Dict[str, int] = {}
            succeeded_calls: Dict[str, int] = {}
            failed_calls: Dict[str, int] = {}
            blocked_calls: Dict[str, int] = {}
            measured_tool_ms: Dict[str, float] = {}
            duration_cursors: Dict[str, int] = {}
            web_search_status = "not_called"
            observed_llm_orchestration_ms = 0.0
            step_counter = 0
            last_checkpoint = time.perf_counter()
            try:
                stream_iter = self.agent_graph.stream(
                    {
                        "messages": [
                            ("system", system_prompt),
                            ("user", patient_query),
                        ]
                    },
                    # Allow up to max_agent_turns tool+LLM cycles plus small buffer for final synthesis.
                    config={"recursion_limit": self.max_agent_turns * 2 + 3},
                    stream_mode="updates",
                )
                for state_update in stream_iter:
                    now = time.perf_counter()
                    delta_ms = round((now - last_checkpoint) * 1000, 1)

                    for _, node_payload in state_update.items():
                        for msg in node_payload.get("messages", []):
                            # Branch 1: LLM emitted one or more tool calls -> log Thought + Action events.
                            if hasattr(msg, "tool_calls") and msg.tool_calls:
                                observed_llm_orchestration_ms += delta_ms
                                last_checkpoint = now
                                observable_thought = self._describe_observable_thought(msg.tool_calls)
                                step_counter += 1
                                trace_log.append(
                                    TraceEvent(
                                        step_index=step_counter,
                                        event_type="thought",
                                        tool_name="llm_router",
                                        result_count=0,
                                        latency_ms=delta_ms,
                                        payload_preview=observable_thought[:500],
                                    )
                                )
                                if on_step_callback:
                                    on_step_callback(f"Step {step_counter} — Thought: {observable_thought[:120]}")

                                for call in msg.tool_calls:
                                    step_counter += 1
                                    t_name = call["name"]
                                    args_json = json.dumps(call["args"])
                                    attempted_calls[t_name] = attempted_calls.get(t_name, 0) + 1
                                    trace_log.append(
                                        TraceEvent(
                                            step_index=step_counter,
                                            event_type="action",
                                            tool_name=t_name,
                                            result_count=0,
                                            latency_ms=0.0,
                                            payload_preview=args_json,
                                        )
                                    )
                                    if on_step_callback:
                                        on_step_callback(f"Step {step_counter} — Action: `{t_name}`")

                            # Branch 2: Tool returned an observation -> reconcile measured latency and status.
                            elif getattr(msg, "type", None) == "tool":
                                step_counter += 1
                                t_name = msg.name or "tool_output"
                                last_checkpoint = now

                                # Match this tool message to its corresponding measured duration recorded in-tool.
                                idx = duration_cursors.get(t_name, 0)
                                durations = self._tool_exec_durations.get(t_name, [])
                                tool_dur_ms = durations[idx] if idx < len(durations) else delta_ms
                                duration_cursors[t_name] = idx + 1

                                text_out = str(msg.content)
                                is_blocked = text_out.startswith("TOOL_LIMIT_REACHED")
                                if is_blocked:
                                    blocked_calls[t_name] = blocked_calls.get(t_name, 0) + 1
                                else:
                                    executed_calls[t_name] = executed_calls.get(t_name, 0) + 1
                                    measured_tool_ms[t_name] = round(
                                        measured_tool_ms.get(t_name, 0.0) + tool_dur_ms, 1
                                    )
                                    if _is_tool_failure(text_out):
                                        failed_calls[t_name] = failed_calls.get(t_name, 0) + 1
                                    else:
                                        succeeded_calls[t_name] = succeeded_calls.get(t_name, 0) + 1

                                # Track the most recent non-blocked external fallback outcome for telemetry.
                                if t_name == "web_search_fallback" and not is_blocked:
                                    if text_out.startswith("WEB_SEARCH_SUCCESS"):
                                        web_search_status = "WEB_SEARCH_SUCCESS"
                                    elif text_out.startswith("WEB_SEARCH_NO_RESULTS"):
                                        web_search_status = "WEB_SEARCH_NO_RESULTS"
                                    elif text_out.startswith("WEB_SEARCH_UNAVAILABLE"):
                                        web_search_status = "WEB_SEARCH_UNAVAILABLE"

                                res_count = self._count_results(t_name, text_out)
                                trace_log.append(
                                    TraceEvent(
                                        step_index=step_counter,
                                        event_type="observation",
                                        tool_name=t_name,
                                        result_count=res_count,
                                        latency_ms=tool_dur_ms,
                                        payload_preview=text_out[:600],
                                    )
                                )
                                if on_step_callback:
                                    on_step_callback(
                                        f"Step {step_counter} — Observation from `{t_name}` "
                                        f"({res_count} result(s), measured {tool_dur_ms} ms)"
                                    )

                            # Branch 3: Final AI synthesis message (no further tool calls).
                            elif getattr(msg, "type", None) == "ai" and msg.content:
                                observed_llm_orchestration_ms += delta_ms
                                last_checkpoint = now
                                final_answer = msg.content
                break
            except Exception as exc:
                is_transient_429, retry_delay, friendly_msg = _classify_llm_error(exc)
                if is_transient_429 and attempt == 1 and retry_delay and retry_delay <= MAX_PRACTICAL_RETRY_WAIT_SEC:
                    wait_sec = retry_delay + 1.0
                    if on_step_callback:
                        on_step_callback(f"Rate-limited by Groq; retrying once in {wait_sec:.1f}s...")
                    time.sleep(wait_sec)
                    last_checkpoint = time.perf_counter()
                    continue
                final_answer = friendly_msg
                llm_error_status = friendly_msg
                if on_step_callback:
                    on_step_callback(friendly_msg)
                break

        # Post-run citation audit and structured telemetry assembly.
        total_latency_ms = round((time.perf_counter() - run_start) * 1000, 1)
        if llm_error_status:
            valid_citations, citation_details, invalid_citations, uncited_lines = [], [], [], 0
            grounding_status = "LLM unavailable (rate limit / quota)"
        else:
            valid_citations, citation_details, invalid_citations, grounding_status, uncited_lines = (
                self._validate_citations(final_answer, succeeded_calls)
            )
            if invalid_citations:
                final_answer += (
                    f"\n\n> **Citation Warning:** Unsupported citation ID(s) detected and flagged: "
                    f"{', '.join(invalid_citations)}."
                )

        latency_breakdown = {
            "total_ms": total_latency_ms,
            "observed_llm_and_orchestration_ms": round(observed_llm_orchestration_ms, 1),
            "measured_kb_retrieval_ms": measured_tool_ms.get("search_wellness_kb", 0.0),
            "measured_web_search_ms": measured_tool_ms.get("web_search_fallback", 0.0),
            "measured_calculator_ms": measured_tool_ms.get("calculate_health_metric", 0.0),
            "measured_decomposition_ms": measured_tool_ms.get("decompose_complex_query", 0.0),
            "measured_per_tool_ms": measured_tool_ms,
        }

        return {
            "query": patient_query,
            "model": self.active_model,
            "start_time": start_iso,
            "total_latency_ms": total_latency_ms,
            "latency_breakdown": latency_breakdown,
            "tool_stats": executed_calls,
            "tool_call_breakdown": {
                "attempted": attempted_calls,
                "executed": executed_calls,
                "succeeded": succeeded_calls,
                "failed": failed_calls,
                "blocked": blocked_calls,
            },
            "web_search_status": web_search_status,
            "grounding_status": grounding_status,
            "uncited_statement_count": uncited_lines,
            "citations": valid_citations,
            "citation_details": citation_details,
            "invalid_citations": invalid_citations,
            "final_response": final_answer,
            "trace_events": [asdict(ev) for ev in trace_log],
        }


# ---------------------------------------------------------------------------
# Trace Export Helpers (Streamlit UI downloads & offline evaluation logs)
# ---------------------------------------------------------------------------
def export_trace_as_json(run_report: Dict) -> str:
    """Serializes the complete run report (response, citations, and trace events) to pretty JSON."""
    return json.dumps(run_report, indent=2)


def export_trace_as_csv(run_report: Dict) -> str:
    """Flattens step-level trace events into a CSV string for spreadsheet/latency inspection."""
    buffer = io.StringIO()
    fieldnames = [
        "step_index",
        "event_type",
        "tool_name",
        "result_count",
        "latency_ms",
        "payload_preview",
    ]
    writer = csv.DictWriter(buffer, fieldnames=fieldnames)
    writer.writeheader()
    for row in run_report["trace_events"]:
        writer.writerow(row)
    return buffer.getvalue()
