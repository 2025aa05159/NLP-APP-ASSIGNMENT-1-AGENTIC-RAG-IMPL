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

CLINICAL_CHUNK_SIZE = 600
CLINICAL_CHUNK_OVERLAP = 90
LONG_PDF_PAGE_THRESHOLD = 10
SUPPORTED_TYPES = {".pdf", ".txt", ".png", ".jpg", ".jpeg"}
DEFAULT_PERSIST_DIR = "./chroma_wellness_db"
COLLECTION_NAME = "nlp_app_wellness_rag_kb"

if os.name == "nt":
    win_tesseract = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if Path(win_tesseract).exists():
        pytesseract.pytesseract.tesseract_cmd = win_tesseract
elif shutil.which("tesseract"):
    pytesseract.pytesseract.tesseract_cmd = shutil.which("tesseract")


def extract_text_from_image(img_path: Path) -> str:
    """Converts health charts/tables to grayscale and runs local Tesseract OCR."""
    try:
        with Image.open(img_path) as loaded_img:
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

    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        doc_category = "long_pdf" if len(reader.pages) >= LONG_PDF_PAGE_THRESHOLD else "short_pdf"

        for page_idx, page_obj in enumerate(reader.pages, start=1):
            page_text = (page_obj.extract_text() or "").strip()
            if not page_text:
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

    ocr_content = extract_text_from_image(file_path)
    if ocr_content:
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


def get_wellness_vectorstore(persist_dir: str = DEFAULT_PERSIST_DIR) -> Chroma:
    """Loads or initializes the persistent ChromaDB store with BAAI/bge-small-en-v1.5."""
    embedder = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embedder,
        persist_directory=persist_dir,
    )


def reset_wellness_vectorstore(persist_dir: str = DEFAULT_PERSIST_DIR) -> None:
    """Clears the persisted ChromaDB directory so the knowledge base can be rebuilt cleanly."""
    db_path = Path(persist_dir)
    if db_path.exists():
        shutil.rmtree(db_path)


def _purge_existing_source(store: Chroma, source_filename: str) -> None:
    """Deletes prior chunks for the same filename so re-uploads never create duplicates."""
    try:
        existing = store._collection.get(where={"source_file": source_filename})
        if existing and existing.get("ids"):
            store._collection.delete(ids=existing["ids"])
    except Exception as purge_err:
        print(f"[Dedup Warning] Could not purge {source_filename}: {purge_err}")


def index_documents_into_chroma(
    file_paths: List[Path],
    persist_dir: str = DEFAULT_PERSIST_DIR,
) -> Dict:
    """Bulk-ingests mixed files, deduplicates by source_file, chunks, and indexes into Chroma."""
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
    }

    all_chunks: List[Document] = []
    for path_item in file_paths:
        try:
            parsed_docs, category_tag = parse_uploaded_file(path_item)
            if not parsed_docs:
                ingestion_summary["skipped"].append(f"{path_item.name} (no extractable text)")
                continue

            _purge_existing_source(wellness_store, path_item.name)
            split_chunks = dietary_chunker.split_documents(parsed_docs)
            all_chunks.extend(split_chunks)

            ingestion_summary["files_processed"] += 1
            ingestion_summary["by_type"][category_tag] = (
                ingestion_summary["by_type"].get(category_tag, 0) + len(split_chunks)
            )
        except Exception as err:
            ingestion_summary["skipped"].append(f"{path_item.name} ({err})")

    if all_chunks:
        wellness_store.add_documents(all_chunks)
        ingestion_summary["chunks_added"] = len(all_chunks)

    return ingestion_summary
