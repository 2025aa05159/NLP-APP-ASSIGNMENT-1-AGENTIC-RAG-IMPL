# Healthcare & Wellness Agentic RAG (`nlp_app_wellness_rag`)

**BITS Pilani — WILP | Course:** `S1-26_AIMLCZG519` (NLP Applications)  
**Assignment:** Assignment 1 (GS-3) — Part A  
**Group:** Group 117 | **Domain:** Healthcare & Wellness

---

## 1. What This Project Does (In Simple English)

Most basic chatbots only search one plain-text folder and guess the rest. This project builds an **autonomous AI assistant** for Healthcare & Wellness that **plans before it answers** and selects the right tool for each question:

1. **Reads 4 Different File Types:** Processes long PDF manuals, short PDF fact sheets, plain-text FAQs (`.txt`), and images of medical charts (`.png` / `.jpg` using grayscale Tesseract OCR) into a deduplicated ChromaDB vector store (`BAAI/bge-small-en-v1.5`, 890 chunks, 0 duplicates).
2. **Picks the Right Tool Automatically:**
   - **Searches Local Documents (`search_wellness_kb`):** Retrieves grounded passages with exact source filenames and page numbers, supporting `file_type` metadata filtering (`long_pdf`, `short_pdf`, `text_faq`, `image_ocr`) with automatic unfiltered fallback (`RETRIEVAL_NOTICE`) when filtered scores fall below threshold.
   - **Splits Complex Questions (`decompose_complex_query`):** Breaks compound multi-document questions into 2–3 focused sub-questions.
   - **Does Exact Health Math (`calculate_health_metric`):** Computes BMI, protein targets, and sodium conversions via a safe Python AST math evaluator rather than LLM mental arithmetic.
   - **Searches Live Medical Literature (`web_search_fallback`):** When local documents lack recent or external guidelines, executes a 4-tier external fallback chain (**DuckDuckGo → NCBI PubMed E-utilities → Europe PMC → Wikipedia Search API**) with explicit status reporting (`WEB_SEARCH_SUCCESS`, `WEB_SEARCH_NO_RESULTS`, `WEB_SEARCH_UNAVAILABLE`).
3. **Shows Its Step-by-Step Execution Trace:** The Streamlit UI displays the grounded answer and validated citations on the left, and the live **Thought -> Action -> Observation** trace on the right—separating measured per-tool latency from observed LLM/orchestration latency—with one-click `.JSON` and `.CSV` exports.

---

## 2. Repository Folder & File Structure

```text
NLP-APP-ASSIGNMENT-1-AGENTIC-RAG-IMPL/
├── app.py                     # Streamlit two-column UI, auto-ingestion, trace viewer & JSON/CSV export
├── ingestion.py               # Multi-format parser (PDF/TXT/OCR), cached BGE embedder, safe replace-then-delete ChromaDB dedup
├── wellness_agent.py          # LangGraph ReAct agent (Groq), 4 tools, retry/loop guardrails, citation validator & exporters
├── requirements.txt           # Pinned Python dependencies
├── .gitignore                 # Keeps API keys (.env), virtual environments (.venv), and local DB cache out of Git
├── assets/
│   └── bits_pilani_logo.png   # BITS Pilani WILP logo displayed in the app sidebar
├── wellness_corpus/           # Pre-curated 4-format Healthcare & Wellness dataset
│   ├── Dietary_Guidelines_for_Americans-2020-2025-compressed.pdf  # Long PDF (164 pages)
│   ├── NIH_VitaminD_FactSheet.pdf                                 # Short PDF (4 pages)
│   ├── hydration_and_fever_faq.txt                                # Plain-text FAQ (.txt)
│   ├── cdc_bmi_classification_chart.png                           # BMI chart image (read via OCR)
│   └── aha_blood_pressure_chart.png                               # Blood pressure chart image (read via OCR)
└── results/                   # Verified evaluation traces (JSON & CSV) for benchmark queries Q1 to Q6
    ├── q1_trace.json & q1_trace.csv
    ├── q2_trace.json & q2_trace.csv
    ├── q3_trace.json & q3_trace.csv
    ├── q4_trace.json & q4_trace.csv
    ├── q5_trace.json & q5_trace.csv
    └── q6_decomp_trace.json & q6_decomp_trace.csv
```

---

## 3. How to Set Up and Run on Your Machine / VM / Colab

### Step 1: Clone the Repository
```bash
git clone https://github.com/2025aa05159/NLP-APP-ASSIGNMENT-1-AGENTIC-RAG-IMPL.git
cd NLP-APP-ASSIGNMENT-1-AGENTIC-RAG-IMPL
```

### Step 2: Install Tesseract OCR (Needed to Read PNG/JPG Charts)
- **On Ubuntu / Colab / BITS Prayogshala Linux VM:**
  ```bash
  sudo apt-get update -qq && sudo apt-get install -y -qq tesseract-ocr
  ```
- **On macOS:** `brew install tesseract`
- **On Windows:** Install Tesseract OCR from UB-Mannheim and add its folder to your system `PATH`.

### Step 3: Create a Python Virtual Environment & Install Packages
```bash
python3 -m venv .venv
source .venv/bin/activate        # On Windows PowerShell: .venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### Step 4: Add Your Groq API Key
Create a `.env` file in the root folder and paste your Groq API key:
```bash
echo 'OPENAI_API_KEY=gsk_your_groq_api_key_here' > .env
```

### Step 5: Start the Web App
```bash
streamlit run app.py --server.port 8501
```
Open **`http://localhost:8501`** in your browser. On first launch, the app automatically indexes all 5 files inside `wellness_corpus/` into a local `chroma_wellness_db/` folder. You can also upload any new PDF, TXT, PNG, or JPG file from the left sidebar.

---

## 4. Ready-to-Test Sample Questions (Q1 – Q6)

Once the UI opens at `http://localhost:8501`, try these 6 queries to exercise all 4 file formats and all 4 tools:

1. **Q1 (`long_pdf` — Dietary Guidelines):**  
   `What are the core food groups and nutrient-dense dietary patterns emphasized across life stages in the Dietary Guidelines for Americans, and what are the daily limits for added sugars and sodium?`
2. **Q2 (`short_pdf` — NIH Vitamin D Fact Sheet):**  
   `According to the NIH Vitamin D fact sheet, what is the primary physiological role of vitamin D, what are the recommended daily intakes (RDAs) across age groups, and what are the main dietary or supplemental sources and deficiency risks?`
3. **Q3 (`text_faq` — Hydration & Fever FAQ):**  
   `According to the hydration and fever FAQ, what fluids or oral rehydration solutions are recommended to prevent dehydration, what beverages should be avoided, and what fever care guidance is given?`
4. **Q4 (`image_ocr` BMI Chart + Calculator):**  
   `Calculate the BMI for someone who weighs 92 kg and is 1.68 m tall, classify their obesity tier from the BMI chart, and calculate a daily protein target at 1.2 g per kg of body weight.`
5. **Q5 (Local Chart + Live Web Fallback):**  
   `Compare the blood pressure categories in our local chart with the latest global hypertension guidelines and summarize recent clinical blood pressure targets.`
6. **Q6 (Cross-Document Comparison — Dietary Guidelines + Hydration FAQ):**  
   `Compare the daily sodium limit in the Dietary Guidelines for Americans with the standard WHO Oral Rehydration Salts sodium concentration in our hydration FAQ.`

---

## 5. Key Safety, Grounding & Reliability Features Built In

- **Loop Prevention & Granular Tool Telemetry:** Strict per-query tool caps (`MAX_KB_SEARCHES_PER_QUERY = 2`, `MAX_WEB_SEARCHES_PER_QUERY = 2`, `MAX_DECOMPOSE_PER_QUERY = 1`) prevent infinite loops, and traces record `attempted`, `executed`, `succeeded`, `failed`, and `blocked` counts per tool.
- **Single-Layer Bounded Retry & Clean State Isolation:** `ChatOpenAI` disables hidden SDK retries (`max_retries=0`) while `run_query()` performs at most one bounded retry on transient Groq `429` rate limits, resetting all per-attempt tool counters, citation maps, and trace buffers. `app.py` instantiates a fresh `WellnessAgentRunner()` per query.
- **Safe Math Evaluation:** Uses Python's `ast` parser with a strict arithmetic allowlist (no unsafe `eval()`).
- **4-Tier External Web/Biomedical Fallback:** Cascades across **DuckDuckGo → NCBI PubMed E-utilities → Europe PMC → Wikipedia Search API** so external lookups remain resilient on cloud/university networks.
- **Honest Citation Validation:** Validates all `[S#]` / `[W#]` (including full-width `【S#】`) citation IDs against retrieved tool observations, flags any unsupported IDs, counts uncited statements, and explicitly notes that claim-level semantic grounding is not automatically verified.
- **Safe Deduplication & Corpus-Agnostic Uploads:** Re-ingesting a file inserts updated chunks first and then removes prior chunks by `source_file` (surfacing warnings if cleanup fails), allowing teammates to upload any new PDF, TXT, PNG, or JPG file without code changes.

---

## 6. Stage 1 Verified Evaluation Summary

Evaluated in an isolated ChromaDB instance (`890` chunks, `0` duplicates on re-ingest) using Groq **`openai/gpt-oss-120b`** and **`BAAI/bge-small-en-v1.5`**:

| Query | Format / Scenario | Tools Succeeded | Total Latency | Validated Citations | Manual Grounding Verification |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **Q1** | `long_pdf` (Dietary Guidelines) | `search_wellness_kb` (2) | 3,647.0 ms | `[S1]` DGA p.13, `[S2]` p.43, `[S4]` p.30 | Verified: 5 food groups, nutrient-dense pattern, ≤10% added sugars, ≤2,300 mg sodium |
| **Q2** | `short_pdf` (NIH Vitamin D, 4 pp.) | `search_wellness_kb` (2) | 4,086.1 ms | `[S2]` NIH Vitamin D p.1, `[S3]` p.2 | Verified: calcium/bone/immune role, RDAs (400–800 IU), sources & deficiency risks |
| **Q3** | `text_faq` (Hydration & Fever) | `search_wellness_kb` (1) | 2,190.8 ms | `[S1]` `hydration_and_fever_faq.txt` p.1 | Verified: water/broth/WHO ORS, avoided drinks, fever red flags (>39.4 °C / >3 days) |
| **Q4** | `image_ocr` + Calculator | `search_wellness_kb` (1), `calculate_health_metric` (2) | 2,618.9 ms | `[S1]` `cdc_bmi_classification_chart.png` p.1 | Verified: BMI 32.6 (Class 1 Obesity, 30.0–34.9) & 110.4 g/day protein |
| **Q5** | `image_ocr` + Web Fallback | `search_wellness_kb` (1), `web_search_fallback` (2) | 4,780.0 ms | `[S1]` `aha_blood_pressure_chart.png` p.1 | Verified: 5 AHA BP categories + `WEB_SEARCH_SUCCESS` + honest WHO evidence-gap disclosure |
| **Q6** | Cross-Document Comparison | `search_wellness_kb` (2), `calculate_health_metric` (1) | 3,455.2 ms | `[S1]` DGA p.59, `[S5]` `hydration_and_fever_faq.txt` p.1 | Verified: DGA 2,300 mg/day vs. WHO ORS 75 mmol/L (1,725 mg/L); `decompose_complex_query` passed controlled verification (3 sub-questions) |

---

Working Screen shots :
<img width="959" height="505" alt="image" src="https://github.com/user-attachments/assets/e81608a2-60ba-4317-9d06-cf3ad43adf25" />
<img width="959" height="499" alt="image" src="https://github.com/user-attachments/assets/f6ea7496-2e72-4cb4-b728-1c6d23dc03c5" />
<img width="959" height="493" alt="image" src="https://github.com/user-attachments/assets/4993ea0c-fb10-435f-a1de-020cb9e36700" />
<img width="959" height="506" alt="image" src="https://github.com/user-attachments/assets/fe9da538-6135-4ba3-b116-23fbb64822fa" />
<img width="959" height="507" alt="image" src="https://github.com/user-attachments/assets/33c8e80e-6807-4ffb-bbce-3407c46f4253" />
<img width="959" height="498" alt="image" src="https://github.com/user-attachments/assets/9ca709aa-066b-48e6-a54b-31882fc005c7" />
