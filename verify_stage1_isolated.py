from datetime import datetime
import tempfile
import re
import time
import sys
from pathlib import Path
from pypdf import PdfReader

from ingestion import (
    SUPPORTED_TYPES,
    get_wellness_vectorstore,
    index_documents_into_chroma,
    reset_wellness_vectorstore,
)
from wellness_agent import (
    WellnessAgentRunner,
    _classify_llm_error,
    _is_tool_failure,
    export_trace_as_json,
    export_trace_as_csv,
)

RUN_TIMESTAMP = datetime.now().strftime("run_%Y%m%d_%H%M%S")
OUTPUT_DIR = Path("results_stage1_v3") / RUN_TIMESTAMP
INTER_QUERY_PAUSE_SEC = 35.0
SEP_EQ = "========================================================================"
SEP_DASH = "------------------------------------------------------------------------"


def main():
    nih_pdf = Path("wellness_corpus/NIH_VitaminD_FactSheet.pdf")
    print(f"[INFO] Verified NIH_VitaminD_FactSheet.pdf page count: {len(PdfReader(str(nih_pdf)).pages)}")

    corpus_files = sorted(
        p for p in Path("wellness_corpus").iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_TYPES
    )
    assert corpus_files, "No files found in wellness_corpus/"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Saving new traces to {OUTPUT_DIR}/ (original results/ and prior runs are untouched)")

    q5_local_chart_ok = False
    q5_web_status = "not_run"
    q6_autonomous_decomp = False
    controlled_decomp_status = "NOT_RUN"
    automated_smoke_failures = []
    rate_limited_queries = []

    # Isolated temporary ChromaDB directory (working ./chroma_wellness_db is untouched)
    with tempfile.TemporaryDirectory(prefix="chroma_stage1_test_") as isolated_dir:
        print(f"[INFO] Running isolated DB tests in {isolated_dir}")

        # 1. Ingest -> Reset -> Empty check -> Re-ingest -> Dedup -> Fresh handle retrieval
        stats_init = index_documents_into_chroma(corpus_files, persist_dir=isolated_dir)
        assert not stats_init["warnings"], f"Unexpected warnings on initial ingest: {stats_init['warnings']}"
        count_init = get_wellness_vectorstore(isolated_dir)._collection.count()
        assert count_init > 0, "Initial isolated ingestion produced 0 chunks"

        fresh_store = reset_wellness_vectorstore(isolated_dir)
        assert fresh_store._collection.count() == 0, "Reset did not empty isolated collection"

        index_documents_into_chroma(corpus_files, persist_dir=isolated_dir)
        count_re1 = get_wellness_vectorstore(isolated_dir)._collection.count()
        assert count_re1 == count_init, f"Re-ingest chunk mismatch: {count_re1} vs {count_init}"

        stats_dedup = index_documents_into_chroma(corpus_files, persist_dir=isolated_dir)
        count_re2 = get_wellness_vectorstore(isolated_dir)._collection.count()
        assert not stats_dedup["warnings"], f"Cleanup warnings during dedup: {stats_dedup['warnings']}"
        assert count_re2 == count_re1, f"Duplicate chunks detected: {count_re2} vs {count_re1}"

        probe_hits = get_wellness_vectorstore(isolated_dir).similarity_search("vitamin D", k=2)
        assert len(probe_hits) > 0, "Fresh handle retrieval failed after reset + re-ingest"
        print(f"[PASS] Isolated reset, fresh-handle retrieval & dedup verified ({count_re2} chunks, 0 duplicates)")

        # 2. Unit tests: citations, tool failure classifier, imported _classify_llm_error(), single-layer retry config
        unit_runner = WellnessAgentRunner(persist_dir=isolated_dir)
        assert unit_runner.llm_backbone.max_retries == 0, "SDK max_retries must be 0 for single-layer retry"
        unit_runner._register_local_citation("test.pdf", 1, "short_pdf", 0.8)
        valid, _, invalid, status, _ = unit_runner._validate_citations(
            "Supported [S1], full-width 【S1】, and unsupported [S99].", {"search_wellness_kb": 1}
        )
        assert valid == ["[S1] test.pdf (Page 1)"] and invalid == ["S99"] and "Unsupported citation IDs" in status
        assert _is_tool_failure("WEB_SEARCH_UNAVAILABLE: timeout") is True
        assert _is_tool_failure("WEB_SEARCH_SUCCESS:\n[W1] Ref") is False
        is_r, dly, _ = _classify_llm_error(
            Exception("Error 429: Rate limit reached. Try again in 5.5s. Upgrade at https://console.groq.com/settings/billing")
        )
        assert is_r is True and dly == 5.5
        is_q, _, msg_q = _classify_llm_error(Exception("Error 429: insufficient_quota"))
        assert is_q is False and "quota" in msg_q.lower()
        is_u, _, msg_u = _classify_llm_error(ValueError("bad tool argument"))
        assert is_u is False and "quota" not in msg_u.lower() and "rate-limited" not in msg_u.lower()
        print("[PASS] Unit tests (citations, tool failure classifier, imported _classify_llm_error)")

        # 3. Controlled decomposition tool test (direct invocation proves tool works)
        decomp_tool = next(t for t in unit_runner.tools if t.name == "decompose_complex_query")
        try:
            decomp_out = decomp_tool.invoke(
                {
                    "original_question": (
                        "Compare the daily sodium limit in the Dietary Guidelines "
                        "with WHO ORS sodium concentration."
                    )
                }
            )
            sub_qs = [ln.strip() for ln in decomp_out.splitlines() if ln.strip()]
            assert len(sub_qs) >= 2, f"Controlled decomposition tool returned <2 sub-questions: {decomp_out}"
            controlled_decomp_status = f"PASS ({len(sub_qs)} sub-questions generated)"
            print(f"[PASS] Controlled decomposition tool test ({len(sub_qs)} sub-questions generated)")
        except Exception as exc:
            is_retryable, _, friendly = _classify_llm_error(exc)
            if is_retryable or "quota" in friendly.lower() or "rate-limited" in friendly.lower():
                controlled_decomp_status = f"BLOCKED_BY_LLM_LIMIT ({friendly})"
                rate_limited_queries.append(("controlled_decompose_test", friendly))
                print(f"[RATE_LIMITED] Controlled decomposition tool test: {friendly}")
            else:
                raise

        # 4. Automated smoke tests for Q1-Q6 (saved immediately to timestamped OUTPUT_DIR)
        tests = [
            (
                "q1",
                "What are the core food groups and nutrient-dense dietary patterns emphasized across life stages in the Dietary Guidelines for Americans, and what are the daily limits for added sugars and sodium?",
                ["Dietary_Guidelines"],
                ["2,300", "10%"],
            ),
            (
                "q2",
                "According to the NIH Vitamin D fact sheet, what is the primary physiological role of vitamin D, what are the recommended daily intakes (RDAs) across age groups, and what are the main dietary or supplemental sources and deficiency risks?",
                ["NIH_VitaminD_FactSheet.pdf"],
                ["calcium", "600"],
            ),
            (
                "q3",
                "According to the hydration and fever FAQ, what fluids or oral rehydration solutions are recommended to prevent dehydration, what beverages should be avoided, and what fever care guidance is given?",
                ["hydration_and_fever_faq.txt"],
                ["oral rehydration", "fever"],
            ),
            (
                "q4",
                "Calculate the BMI for someone who weighs 92 kg and is 1.68 m tall, classify their obesity tier from the BMI chart, and calculate a daily protein target at 1.2 g per kg of body weight.",
                ["cdc_bmi_classification_chart.png"],
                ["32.6", "110.4", "obes"],
            ),
            (
                "q5",
                "Compare the blood pressure categories in our local chart with the latest global hypertension guidelines and summarize recent clinical blood pressure targets.",
                ["aha_blood_pressure_chart.png"],
                ["120", "130"],
            ),
            (
                "q6_decomp",
                "Compare the daily sodium limit in the Dietary Guidelines for Americans with the standard WHO Oral Rehydration Salts sodium concentration in our hydration FAQ.",
                ["Dietary_Guidelines", "hydration_and_fever_faq.txt"],
                ["2,300", "sodium"],
            ),
        ]

        selected_ids = {arg.strip().lower() for arg in sys.argv[1:] if arg.strip()}
        active_tests = [t for t in tests if not selected_ids or t[0].lower() in selected_ids]
        assert active_tests, f"No test IDs matched {sorted(selected_ids)}. Valid IDs: {[t[0] for t in tests]}"

        for idx, (qid, prompt, required_sources, smoke_terms) in enumerate(active_tests):
            if idx > 0:
                time.sleep(INTER_QUERY_PAUSE_SEC)

            q_runner = WellnessAgentRunner(persist_dir=isolated_dir)
            rep = q_runner.run_query(prompt)
            (OUTPUT_DIR / f"{qid}_trace.json").write_text(export_trace_as_json(rep), encoding="utf-8")
            (OUTPUT_DIR / f"{qid}_trace.csv").write_text(export_trace_as_csv(rep), encoding="utf-8")

            if rep["grounding_status"] == "LLM unavailable (rate limit / quota)":
                rate_limited_queries.append((qid, rep["final_response"]))
                print(
                    f"[{qid}] status=RATE_LIMITED_OR_QUOTA (not counted as code bug; trace saved) | "
                    f"msg={rep['final_response']}"
                )
                continue

            cited_files = [d.get("source_file", "") for d in rep["citation_details"] if d.get("kind") == "local"]
            lower_ans = rep["final_response"].lower()
            # Strip whitespace and thousands commas so '2,300', '2 300', '2\u202f300', and '2300' all match
            compact_ans = re.sub(r"[\s,]+", "", lower_ans)
            has_thought = any(ev["event_type"] == "thought" for ev in rep["trace_events"])
            tb = rep["tool_call_breakdown"]

            missing_sources = [s for s in required_sources if not any(s in f for f in cited_files)]
            missing_terms = [
                t for t in smoke_terms
                if t.lower() not in lower_ans and re.sub(r"[\s,]+", "", t.lower()) not in compact_ans
            ]

            case_errors = []
            if not has_thought:
                case_errors.append("no tool/Thought invoked for evaluation case")
            if rep["invalid_citations"]:
                case_errors.append(f"invalid citations: {rep['invalid_citations']}")
            if missing_sources:
                case_errors.append(f"missing expected sources: {missing_sources} (got {cited_files})")
            if missing_terms:
                case_errors.append(f"missing smoke terms: {missing_terms}")
            if qid == "q4" and tb["succeeded"].get("calculate_health_metric", 0) < 1:
                case_errors.append("calculator tool did not succeed")

            if qid == "q5":
                q5_local_chart_ok = not missing_sources
                q5_web_status = rep["web_search_status"]
            if qid == "q6_decomp":
                q6_autonomous_decomp = tb["succeeded"].get("decompose_complex_query", 0) >= 1

            outcome = "PASS" if not case_errors else "EVAL_FAIL"
            print(
                f"[{qid}] smoke={outcome} | executed={tb['executed']} | succeeded={tb['succeeded']} | "
                f"failed={tb['failed']} | web={rep['web_search_status']} | status={rep['grounding_status']}"
            )
            if case_errors:
                for err in case_errors:
                    print(f"    -> {err}")
                automated_smoke_failures.append((qid, case_errors))

    q5_external_verification = (
        "WEB RESULTS RETRIEVED (factual verification pending)"
        if q5_web_status == "WEB_SEARCH_SUCCESS"
        else f"INCOMPLETE ({q5_web_status})"
    )

    completed_count = len(active_tests) - sum(1 for q, _ in rate_limited_queries if q.startswith("q"))
    passed_count = completed_count - len(automated_smoke_failures)

    # 5. Structured, honest completion summary
    print("\n" + SEP_EQ)
    print("STAGE 1 V3 CONTROLLED TEST SUMMARY (Isolated DB; results/ untouched)")
    print(SEP_EQ)
    print("1. Isolated DB reset, dedup & unit tests : PASS")
    print(f"2. Controlled decomposition tool test    : {controlled_decomp_status}")
    print(
        f"3. Automated Q1-Q6 smoke tests           : "
        f"{passed_count}/{completed_count} completed cases passed"
        f"{'' if not automated_smoke_failures else f' ({len(automated_smoke_failures)} eval failure(s))'}"
    )
    print(
        f"4. Groq rate-limited / blocked cases     : "
        f"{'None' if not rate_limited_queries else [q for q, _ in rate_limited_queries]}"
    )
    print(f"5. Q5 local chart retrieval              : {'PASS' if q5_local_chart_ok else 'FAIL / NOT COMPLETED'}")
    print(f"6. Q5 external-guideline verification    : {q5_external_verification}")
    print(
        f"7. Q6 autonomous decomposition routing   : "
        f"{'INVOKED (verified in trace)' if q6_autonomous_decomp else 'NOT INVOKED (answered via direct KB calls or rate-limited)'}"
    )
    print(f"8. Trace artifacts written to            : {OUTPUT_DIR.resolve()}")
    print("9. Manual factual review                 : PENDING (inspect final_response vs retrieved chunks below)")
    print(SEP_DASH)
    print(f"MANUAL FACTUAL-REVIEW CHECKLIST (inspect {OUTPUT_DIR}/*.json before updating reports):")
    print("  [ ] Q1: Verify food groups, <10% added sugars, and <2,300 mg sodium match retrieved DGA passages.")
    print("  [ ] Q2: Verify vitamin D physiological role, RDAs by age, sources, and deficiency risks match NIH PDF.")
    print("  [ ] Q3: Verify recommended ORS/fluids, avoided drinks, and fever guidance match hydration_and_fever_faq.txt.")
    print("  [ ] Q4: Verify BMI=32.6, Class I Obesity (30.0-34.9) from CDC chart, and protein=110.4 g/day.")
    print("  [ ] Q5: Verify AHA BP categories match chart OCR; verify external guideline claims against [W#] URLs.")
    print("  [ ] Q6: Verify comparison contrasts DGA sodium limit against WHO ORS sodium concentration with both citations.")
    print(SEP_EQ)

    if automated_smoke_failures:
        raise SystemExit(1)
    if rate_limited_queries:
        print(
            "[INCOMPLETE] Some tests were blocked by external "
            "LLM limits. Full verification is pending."
        )
        raise SystemExit(2)


if __name__ == "__main__":
    main()
