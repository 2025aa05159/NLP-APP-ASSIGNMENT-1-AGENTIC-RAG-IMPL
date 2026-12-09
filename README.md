# Healthcare & Wellness Agentic RAG (`nlp_app_wellness_rag`)

**BITS Pilani — WILP | Course:** `S1-26_AIMLCZG519` (NLP Applications)  
**Assignment:** Assignment 1 (GS-3) — Part A  
**Group:** Group 117 | **Domain:** Healthcare & Wellness

---

## 1. What This Project Does (In Simple English)

Most basic chatbots only search one plain-text folder and guess the rest. This project builds an **autonomous AI assistant** for Healthcare & Wellness that **thinks before it answers** and picks the right tool for each question:

1. **Reads 4 Different File Types:** It reads long PDF manuals, short PDF fact sheets, plain-text FAQs (`.txt`), and images of medical charts (`.png` / `.jpg` using Tesseract OCR).
2. **Picks the Right Tool Automatically:**
   - **Searches Local Documents (`search_wellness_kb`):** Finds exact facts and page numbers from our Healthcare & Wellness knowledge base (filtered by document type).
   - **Splits Complex Questions (`decompose_complex_query`):** Breaks big multi-part questions into smaller, focused sub-questions.
   - **Does Exact Health Math (`calculate_health_metric`):** Calculates BMI, protein targets, or calorie/sodium numbers using Python math instead of letting the LLM guess.
   - **Searches Live Medical Literature (`web_search_fallback`):** If an answer is not in our local files (such as recent global guidelines), it searches DuckDuckGo and the Europe PMC biomedical database automatically.
3. **Shows Its Step-by-Step Thinking:** The web app displays the grounded answer with page citations on the left and the agent's live **Action -> Observation** trace on the right, with one-click `.JSON` and `.CSV` trace downloads.

---

## 2. Repository Folder & File Structure

```text
NLP-APP-ASSIGNMENT-1-AGENTIC-RAG-IMPL/
├── app.py                     # Streamlit web interface (two-column UI, file uploader, trace viewer & export)
├── ingestion.py               # Reads PDF, TXT, and PNG/JPG (via OCR), splits text into chunks, and saves to ChromaDB
├── wellness_agent.py          # LangGraph ReAct agent brain, 4 tools, loop-prevention guards, and JSON/CSV exporters
├── requirements.txt           # List of Python libraries required to run the app
├── .gitignore                 # Keeps secret API keys (.env), virtual environments (.venv), and local DB cache out of Git
├── assets/
│   └── bits_pilani_logo.png   # BITS Pilani WILP logo displayed in the app sidebar
├── wellness_corpus/           # Pre-curated 4-format Healthcare & Wellness dataset
│   ├── Dietary_Guidelines_for_Americans-2020-2025-compressed.pdf  # Long PDF (164 pages)
│   ├── NIH_VitaminD_FactSheet.pdf                                 # Short PDF (3 pages)
│   ├── hydration_and_fever_faq.txt                                # Plain-text FAQ (.txt)
│   ├── cdc_bmi_classification_chart.png                           # BMI chart image (read via OCR)
│   └── aha_blood_pressure_chart.png                               # Blood pressure chart image (read via OCR)
└── results/                   # Saved evaluation traces (JSON & CSV) for benchmark queries Q1 to Q5
    ├── q1_trace.json & q1_trace.csv
    ├── q2_trace.json & q2_trace.csv
    ├── q3_trace.json & q3_trace.csv
    ├── q4_trace.json & q4_trace.csv
    └── q5_trace.json & q5_trace.csv
```

---

## 3. How to Set Up and Run on Your Machine / VM

### Step 1: Clone the Repository
```bash
git clone https://github.com/2025aa05159/NLP-APP-ASSIGNMENT-1-AGENTIC-RAG-IMPL.git
cd NLP-APP-ASSIGNMENT-1-AGENTIC-RAG-IMPL
```

### Step 2: Install Tesseract OCR (Needed to Read PNG/JPG Charts)
* **On Ubuntu / BITS Prayogshala Linux VM:**
  ```bash
  sudo apt-get update -qq && sudo apt-get install -y -qq tesseract-ocr
  ```
* **On macOS:** `brew install tesseract`
* **On Windows:** Install Tesseract OCR from UB-Mannheim and add its folder to your system `PATH`.

### Step 3: Create a Python Virtual Environment & Install Packages
```bash
python3 -m venv .venv
source .venv/bin/activate        # On Windows PowerShell: .venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### Step 4: Add Your Groq API Key
Create a `.env` file in the root folder and paste your free Groq API key:
```bash
echo 'OPENAI_API_KEY=gsk_your_groq_api_key_here' > .env
```

### Step 5: Start the Web App
```bash
streamlit run app.py --server.port 8501
```
Open **`http://localhost:8501`** in your browser. On first launch, the app automatically indexes all 5 files inside `wellness_corpus/` into a local `chroma_wellness_db/` folder. You can also upload any new PDF, TXT, PNG, or JPG file from the left sidebar.

---

## 4. Ready-to-Test Sample Questions (Q1 – Q5)

Once the UI opens at `http://localhost:8501`, try these 5 queries to see all 4 file formats and all 4 tools in action:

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

---

## 5. Key Safety & Reliability Features Built In

* **Loop Prevention:** Each tool has a strict per-question call limit (`MAX_KB_SEARCHES_PER_QUERY = 2`, `MAX_WEB_SEARCHES_PER_QUERY = 2`, `MAX_DECOMPOSE_PER_QUERY = 1`) so the agent never gets stuck in an infinite loop.
* **Safe Math Evaluation:** Uses Python's `ast` parser with a strict math-only allowlist (no unsafe `eval()`).
* **Reliable Biomedical Web Fallback:** Automatically falls back to the open **Europe PMC API** if DuckDuckGo is rate-limited on shared university networks.
* **Corpus-Agnostic Uploads:** Teammates can upload any new PDF, TXT, PNG, or JPG file in the sidebar without changing a single line of code.

Working Screen shots :
<img width="959" height="505" alt="image" src="https://github.com/user-attachments/assets/e81608a2-60ba-4317-9d06-cf3ad43adf25" />
<img width="959" height="499" alt="image" src="https://github.com/user-attachments/assets/f6ea7496-2e72-4cb4-b728-1c6d23dc03c5" />
<img width="959" height="493" alt="image" src="https://github.com/user-attachments/assets/4993ea0c-fb10-435f-a1de-020cb9e36700" />
<img width="959" height="506" alt="image" src="https://github.com/user-attachments/assets/fe9da538-6135-4ba3-b116-23fbb64822fa" />
<img width="959" height="507" alt="image" src="https://github.com/user-attachments/assets/33c8e80e-6807-4ffb-bbce-3407c46f4253" />
<img width="959" height="498" alt="image" src="https://github.com/user-attachments/assets/9ca709aa-066b-48e6-a54b-31882fc005c7" />






