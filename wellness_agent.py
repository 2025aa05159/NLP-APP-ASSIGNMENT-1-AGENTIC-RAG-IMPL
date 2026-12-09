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
from typing import Callable, Dict, List, Optional

from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from duckduckgo_search import DDGS

from ingestion import get_wellness_vectorstore

load_dotenv()

MIN_RELEVANCE_SCORE = 0.15
RETRIEVAL_TOP_K = 4
MAX_KB_SEARCHES_PER_QUERY = 2
MAX_WEB_SEARCHES_PER_QUERY = 2
MAX_DECOMPOSE_PER_QUERY = 1

PREFERRED_GROQ_MODELS = [
    "meta-llama/llama-4-maverick-17b-128e-instruct",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "openai/gpt-oss-120b",
    "qwen/qwen3-32b",
    "llama-3.1-8b-instant",
]


def resolve_active_groq_model() -> str:
    override = os.getenv("GROQ_MODEL", "").strip()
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
        pass
    return "llama-3.1-8b-instant"


SAFE_MATH_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def _evaluate_math_node(node):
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


@dataclass
class TraceEvent:
    step_index: int
    event_type: str
    tool_name: str
    result_count: int
    latency_ms: float
    payload_preview: str


class WellnessAgentRunner:
    """Orchestrates dynamic tool routing with live streaming callbacks and loop guards."""

    def __init__(self, model_name: Optional[str] = None, max_agent_turns: int = 10):
        self.active_model = model_name or resolve_active_groq_model()
        self.wellness_store = get_wellness_vectorstore()
        self.llm_backbone = ChatOpenAI(
            model=self.active_model,
            base_url="https://api.groq.com/openai/v1",
            temperature=0.1,
            timeout=30,
        )
        self.max_agent_turns = max_agent_turns
        self._kb_call_counter = 0
        self._web_call_counter = 0
        self._decompose_call_counter = 0
        self.tools = self._build_tool_suite()

        self.system_guidance = (
            "You are the nlp_app_wellness_rag Healthcare & Wellness Agentic RAG assistant "
            "for Group 117. Select the appropriate tool(s) concisely:\n"
            "1. Use 'search_wellness_kb' for nutrition rules, dietary guidelines, fact sheets, "
            "FAQs, or OCR chart lookups. Optional file_type_filter: 'long_pdf', 'short_pdf', "
            "'text_faq', or 'image_ocr'. Call 'search_wellness_kb' at most 2 times per query.\n"
            "2. Use 'decompose_complex_query' at most once when comparing two distinct sources.\n"
            "3. Use 'calculate_health_metric' for BMI, calorie, protein, or sodium arithmetic.\n"
            "4. Use 'web_search_fallback' at most once if local documents lack external/2026 guidelines.\n"
            "5. If any tool returns STOP_TOOL_CALLS, immediately write your final answer without calling more tools.\n"
            "Always ground factual statements with explicit citations in the format "
            "'Source: <source_file> (Page <page_number>)' or the web URL if fallback was used."
        )

        self.agent_graph = create_react_agent(
            model=self.llm_backbone,
            tools=self.tools,
        )

    def _build_tool_suite(self):
        store_ref = self.wellness_store
        llm_ref = self.llm_backbone
        runner_ref = self

        @tool
        def search_wellness_kb(search_query: str, file_type_filter: Optional[str] = None) -> str:
            """
            Searches the local Healthcare & Wellness ChromaDB vector store.
            Optional file_type_filter: 'long_pdf', 'short_pdf', 'text_faq', or 'image_ocr'.
            """
            runner_ref._kb_call_counter += 1
            if runner_ref._kb_call_counter > MAX_KB_SEARCHES_PER_QUERY:
                return (
                    "STOP_TOOL_CALLS: Local KB search limit reached. "
                    "Do not call search_wellness_kb again; write your final response now."
                )

            valid_types = {"long_pdf", "short_pdf", "text_faq", "image_ocr"}
            chroma_filter = {"file_type": file_type_filter} if file_type_filter in valid_types else None

            try:
                scored_hits = store_ref.similarity_search_with_relevance_scores(
                    search_query,
                    k=RETRIEVAL_TOP_K,
                    filter=chroma_filter,
                )
                if chroma_filter is not None and (
                    not scored_hits or max(s for _, s in scored_hits) < MIN_RELEVANCE_SCORE
                ):
                    scored_hits = store_ref.similarity_search_with_relevance_scores(
                        search_query,
                        k=RETRIEVAL_TOP_K,
                    )
            except Exception as db_err:
                return f"Vector DB retrieval error: {db_err}"

            if not scored_hits:
                return "NO_LOCAL_MATCHES_FOUND. Call web_search_fallback once or answer from available context."

            top_score = max(score for _, score in scored_hits)
            if top_score < MIN_RELEVANCE_SCORE:
                return (
                    f"NO_LOCAL_MATCHES_FOUND (top score {top_score:.2f} < {MIN_RELEVANCE_SCORE}). "
                    "Call web_search_fallback once or synthesize your final answer."
                )

            formatted_hits = []
            for idx, (chunk, score) in enumerate(scored_hits, start=1):
                src = chunk.metadata.get("source_file", "unknown")
                pg = chunk.metadata.get("page_number", 1)
                ftype = chunk.metadata.get("file_type", "unknown")
                formatted_hits.append(
                    f"[{idx}] ({src} | {ftype} | p.{pg} | score={score:.2f}): {chunk.page_content}"
                )
            return "\n\n".join(formatted_hits)

        @tool
        def decompose_complex_query(original_question: str) -> str:
            """Splits a compound healthcare or nutrition question into 2-3 focused sub-questions."""
            runner_ref._decompose_call_counter += 1
            if runner_ref._decompose_call_counter > MAX_DECOMPOSE_PER_QUERY:
                return "STOP_TOOL_CALLS: Query already decomposed. Proceed to retrieval or final synthesis."
            prompt = (
                "Split the following healthcare/wellness question into 2 to 3 concise, independent "
                "search sub-questions (one per line, no numbering):\n"
                f"{original_question}"
            )
            reply = llm_ref.invoke(prompt)
            return reply.content.strip()

        @tool
        def calculate_health_metric(math_expression: str) -> str:
            """Evaluates numerical health formulas (e.g., '78 / (1.74 ** 2)' for BMI)."""
            try:
                parsed_tree = ast.parse(math_expression, mode="eval")
                computed_val = _evaluate_math_node(parsed_tree.body)
                return f"{round(float(computed_val), 2)}"
            except Exception as calc_err:
                return f"Calculation error: {calc_err}"

        @tool
        def web_search_fallback(query_text: str) -> str:
            """Runs live web/biomedical literature search when local documents lack the answer."""
            runner_ref._web_call_counter += 1
            if runner_ref._web_call_counter > MAX_WEB_SEARCHES_PER_QUERY:
                return (
                    "STOP_TOOL_CALLS: Web search limit reached. "
                    "Do not call any more tools; synthesize your final response now."
                )

            snippets = []
            try:
                with DDGS(timeout=5) as ddg_client:
                    for hit in ddg_client.text(query_text, max_results=3):
                        snippets.append(
                            f"- {hit.get('title')}: {hit.get('body')} ({hit.get('href')})"
                        )
            except Exception:
                pass

            if not snippets:
                try:
                    encoded = urllib.parse.quote(query_text)
                    epmc_url = (
                        f"https://www.ebi.ac.uk/europepmc/webservices/rest/search"
                        f"?query={encoded}&format=json&pageSize=3&resultType=core"
                    )
                    req = urllib.request.Request(epmc_url, headers={"User-Agent": "Mozilla/5.0"})
                    with urllib.request.urlopen(req, timeout=10) as resp:
                        payload = json.loads(resp.read().decode())
                    for item in payload.get("resultList", {}).get("result", [])[:3]:
                        title = item.get("title", "Biomedical Reference")
                        abstract = (item.get("abstractText") or item.get("journalTitle") or "")[:260]
                        pmid = item.get("pmid") or item.get("id", "")
                        link = f"https://europepmc.org/article/MED/{pmid}" if pmid else "https://europepmc.org"
                        snippets.append(f"- {title}: {abstract} ({link})")
                except Exception as api_err:
                    return f"Web search unavailable: {api_err}"

            return "\n".join(snippets) if snippets else "No web results returned."

        return [
            search_wellness_kb,
            decompose_complex_query,
            calculate_health_metric,
            web_search_fallback,
        ]

    @staticmethod
    def _count_results(tool_name: str, content: str) -> int:
        if (
            "NO_LOCAL_MATCHES_FOUND" in content
            or "STOP_TOOL_CALLS" in content
            or content.startswith("Calculation error")
            or content.startswith("Web search unavailable")
        ):
            return 0
        if tool_name == "search_wellness_kb":
            return len(re.findall(r"^\[\d+\]\s+\(", content, flags=re.MULTILINE))
        if tool_name == "web_search_fallback":
            return len([ln for ln in content.splitlines() if ln.strip().startswith("- ")])
        return 1

    @staticmethod
    def _extract_citations(answer_text: str) -> List[str]:
        found = re.findall(r"([A-Za-z0-9_\-]+\.(?:pdf|txt|png|jpg|jpeg)\s*\(Page\s*\d+\))", answer_text)
        urls = re.findall(r"https?://[^\s\)\]]+", answer_text)
        return sorted(set(found + urls))

    def run_query(
        self,
        patient_query: str,
        on_step_callback: Optional[Callable[[str], None]] = None,
    ) -> Dict:
        self._kb_call_counter = 0
        self._web_call_counter = 0
        self._decompose_call_counter = 0
        trace_log: List[TraceEvent] = []
        tool_usage_counts: Dict[str, int] = {}
        start_iso = datetime.now(timezone.utc).isoformat()
        run_start = time.perf_counter()
        step_counter = 0
        final_answer = "Unable to generate a grounded response within the step limit."

        try:
            stream_iter = self.agent_graph.stream(
                {
                    "messages": [
                        ("system", self.system_guidance),
                        ("user", patient_query),
                    ]
                },
                config={"recursion_limit": self.max_agent_turns * 2 + 3},
                stream_mode="updates",
            )

            for state_update in stream_iter:
                elapsed_ms = round((time.perf_counter() - run_start) * 1000, 1)

                for _, node_payload in state_update.items():
                    for msg in node_payload.get("messages", []):
                        if hasattr(msg, "tool_calls") and msg.tool_calls:
                            for call in msg.tool_calls:
                                step_counter += 1
                                t_name = call["name"]
                                args_json = json.dumps(call["args"])
                                tool_usage_counts[t_name] = tool_usage_counts.get(t_name, 0) + 1
                                trace_log.append(
                                    TraceEvent(
                                        step_index=step_counter,
                                        event_type="action",
                                        tool_name=t_name,
                                        result_count=0,
                                        latency_ms=elapsed_ms,
                                        payload_preview=args_json,
                                    )
                                )
                                if on_step_callback:
                                    on_step_callback(f"Step {step_counter} — Calling `{t_name}`...")

                        elif getattr(msg, "type", None) == "tool":
                            step_counter += 1
                            t_name = msg.name or "tool_output"
                            text_out = str(msg.content)
                            res_count = self._count_results(t_name, text_out)
                            trace_log.append(
                                TraceEvent(
                                    step_index=step_counter,
                                    event_type="observation",
                                    tool_name=t_name,
                                    result_count=res_count,
                                    latency_ms=elapsed_ms,
                                    payload_preview=text_out[:500],
                                )
                            )
                            if on_step_callback:
                                on_step_callback(
                                    f"Step {step_counter} — Observation from `{t_name}` ({res_count} result(s))"
                                )

                        elif getattr(msg, "type", None) == "ai" and msg.content:
                            final_answer = msg.content

        except Exception as exc:
            final_answer = f"Agent halted safely to prevent an error or infinite loop: {exc}"
            if on_step_callback:
                on_step_callback(f"Safely halted: {exc}")

        total_latency_ms = round((time.perf_counter() - run_start) * 1000, 1)
        return {
            "query": patient_query,
            "model": self.active_model,
            "start_time": start_iso,
            "total_latency_ms": total_latency_ms,
            "tool_stats": tool_usage_counts,
            "citations": self._extract_citations(final_answer),
            "final_response": final_answer,
            "trace_events": [asdict(ev) for ev in trace_log],
        }


def export_trace_as_json(run_report: Dict) -> str:
    return json.dumps(run_report, indent=2)


def export_trace_as_csv(run_report: Dict) -> str:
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
