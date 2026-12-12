"""
ingestion.py — Corpus-Agnostic Multi-Format Ingestion & ChromaDB Indexing (Group 117)

Handles parsing, chunking, embedding, and deduplicated persistence for all four
required document formats in `nlp_app_wellness_rag`:
  - `long_pdf`  : Multi-page clinical/dietary guidelines (>= 10 pages).
  - `short_pdf` : Concise clinical fact sheets (< 10 pages).
  - `text_faq`  : Plain-text triage guides and nutrition FAQs (.txt).
  - `image_ocr` : Rasterized reference charts (.png, .jpg, .jpeg) via grayscale Tesseract OCR.

Uses a process-cached `BAAI/bge-small-en-v1.5` embedding model and safe
insert-then-delete replacement deduplication keyed by `source_file`.
"""

from functools import lru_cache
import os
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import pytesseract
from PIL import Image
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# ---------------------------------------------------------------------------
# Chunking, Format Classification & Persistent Vector Store Configuration
# ---------------------------------------------------------------------------
CLINICAL_CHUNK_SIZE = 600               # Compact chunk size keeps retrieved clinical tables focused
CLINICAL_CHUNK_OVERLAP = 90             # 15% overlap preserves threshold values spanning chunk boundaries
LONG_PDF_PAGE_THRESHOLD = 10            # Page cutoff separating long_pdf guidelines from short_pdf fact sheets
SUPPORTED_TYPES = {".pdf", ".txt", ".png", ".jpg", ".jpeg"}
DEFAULT_PERSIST_DIR = "./chroma_wellness_db"
COLLECTION_NAME = "nlp_app_wellness_rag_kb"

# Auto-detect the local Tesseract OCR binary across Windows, Linux VMs, Colab, and Streamlit Cloud.
if os.name == "nt":
    win_tesseract = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if Path(win_tesseract).exists():
        pytesseract.pytesseract.tesseract_cmd = win_tesseract
elif shutil.which("tesseract"):
    pytesseract.pytesseract.tesseract_cmd = shutil.which("tesseract")


# ---------------------------------------------------------------------------
# Embedding Loader & Multi-Format File Parsers
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def get_embedding_model() -> HuggingFaceEmbeddings:
    """Loads BAAI/bge-small-en-v1.5 once per process to avoid repeated reloads."""
    return HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")


def extract_text_from_image(img_path: Path) -> str:
    """Converts health charts/tables to grayscale and runs local Tesseract OCR."""
    try:
        with Image.open(img_path) as loaded_img:
            # Grayscale conversion reduces background color noise on clinical tables before OCR.
            grayscale_img = loaded_img.convert("L")
            return pytesseract.image_to_string(grayscale_img).strip()
    except Exception as ocr_err:
        print(f"[OCR Warning] Failed to parse {img_path.name}: {ocr_err}")
        return ""


def parse_uploaded_file(file_path: Path) -> Tuple[List[Document], str]:
    """Parses supported files and attaches source_file, file_type, and page_number metadata."""
    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_TYPES:
        raise ValueError(f"Unsupported file format: {suffix}")

    extracted_docs: List[Document] = []

    # 1. PDF documents: parse page-by-page to preserve exact page_number citations.
    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        doc_category = "long_pdf" if len(reader.pages) >= LONG_PDF_PAGE_THRESHOLD else "short_pdf"
        for page_idx, page_obj in enumerate(reader.pages, start=1):
            page_text = (page_obj.extract_text() or "").strip()
            if not page_text:
                # Skip blank or image-only PDF pages that yield no selectable text.
                continue
            extracted_docs.append(
                Document(
                    page_content=page_text,
                    metadata={
                        "source_file": file_path.name,
                        "file_type": doc_category,
                        "page_number": page_idx,
                    },
                )
            )
        return extracted_docs, doc_category

    # 2. Plain-text FAQs / triage protocols: read UTF-8 cleanly and tag as page 1.
    if suffix == ".txt":
        raw_text = file_path.read_text(encoding="utf-8", errors="ignore").strip()
        if raw_text:
            extracted_docs.append(
                Document(
                    page_content=raw_text,
                    metadata={
                        "source_file": file_path.name,
                        "file_type": "text_faq",
                        "page_number": 1,
                    },
                )
            )
        return extracted_docs, "text_faq"

    # 3. Raster clinical charts (.png, .jpg, .jpeg): extract text via Tesseract OCR.
    ocr_content = extract_text_from_image(file_path)
    if not ocr_content:
        raise RuntimeError("Image skipped: No text could be extracted.")

    extracted_docs.append(
        Document(
            page_content=ocr_content,
            metadata={
                "source_file": file_path.name,
                "file_type": "image_ocr",
                "page_number": 1,
            },
        )
    )
    return extracted_docs, "image_ocr"


# ---------------------------------------------------------------------------
# ChromaDB Collection Lifecycle & Deduplicated Bulk Indexing
# ---------------------------------------------------------------------------
def get_wellness_vectorstore(persist_dir: str = DEFAULT_PERSIST_DIR) -> Chroma:
    """Loads or initializes the persistent ChromaDB store using the cached embedder."""
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embedding_model(),
        persist_directory=persist_dir,
    )


def reset_wellness_vectorstore(persist_dir: str = DEFAULT_PERSIST_DIR) -> Chroma:
    """Deletes only the target ChromaDB collection and returns a fresh collection handle."""
    store = get_wellness_vectorstore(persist_dir)
    store.delete_collection()
    return get_wellness_vectorstore(persist_dir)


def _get_existing_source_ids(store: Chroma, source_filename: str) -> List[str]:
    """Returns existing chunk IDs for a filename so old entries are removed after replacement insertion."""
    try:
        existing = store._collection.get(where={"source_file": source_filename})
        return list(existing.get("ids") or []) if existing else []
    except Exception as lookup_err:
        print(f"[Dedup Warning] Could not inspect existing chunks for {source_filename}: {lookup_err}")
        return []


def index_documents_into_chroma(
    file_paths: List[Path],
    persist_dir: str = DEFAULT_PERSIST_DIR,
) -> Dict:
    """Bulk-ingests mixed files, replaces prior chunks by source_file (best-effort), and reports cleanup warnings."""
    # Split hierarchically on paragraphs -> lines -> sentences -> words to preserve clinical table structure.
    dietary_chunker = RecursiveCharacterTextSplitter(
        chunk_size=CLINICAL_CHUNK_SIZE,
        chunk_overlap=CLINICAL_CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    wellness_store = get_wellness_vectorstore(persist_dir)
    ingestion_summary = {
        "files_processed": 0,
        "chunks_added": 0,
        "by_type": {},
        "skipped": [],
        "warnings": [],
    }

    for path_item in file_paths:
        try:
            parsed_docs, category_tag = parse_uploaded_file(path_item)
            if not parsed_docs:
                ingestion_summary["skipped"].append(f"{path_item.name} (no extractable text)")
                continue

            split_chunks = dietary_chunker.split_documents(parsed_docs)
            if not split_chunks:
                ingestion_summary["skipped"].append(f"{path_item.name} (no chunks produced)")
                continue

            # Safe replace-then-delete: insert new chunks first so a write failure never wipes existing data.
            old_ids = _get_existing_source_ids(wellness_store, path_item.name)
            wellness_store.add_documents(split_chunks)
            if old_ids:
                try:
                    wellness_store._collection.delete(ids=old_ids)
                except Exception as cleanup_err:
                    ingestion_summary["warnings"].append(
                        f"{path_item.name}: new chunks added, but failed to delete {len(old_ids)} prior chunk(s) "
                        f"({cleanup_err}); duplicates may remain."
                    )

            ingestion_summary["files_processed"] += 1
            ingestion_summary["chunks_added"] += len(split_chunks)
            ingestion_summary["by_type"][category_tag] = (
                ingestion_summary["by_type"].get(category_tag, 0) + len(split_chunks)
            )
        except Exception as err:
            ingestion_summary["skipped"].append(f"{path_item.name}: {err}")

    return ingestion_summary
