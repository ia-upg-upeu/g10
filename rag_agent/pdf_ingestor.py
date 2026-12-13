"""Ingestor dinámico y local de PDFs normativos (CE.010, Manual MCV MTC u otros manuales viales)."""
from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from pypdf import PdfReader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BUNDLED_NORMATIVA_PDFS_DIR = PROJECT_ROOT / "data" / "normativa" / "pdfs"


def clean_pdf_text(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text or "")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text_with_overlap(text: str, chunk_chars: int = 1600, overlap_chars: int = 260) -> List[str]:
    """Fragmenta texto respetando límites de párrafos/oraciones con solapamiento controlado."""
    if not text:
        return []
    chunks: List[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + chunk_chars)
        if end < n:
            split_pos = max(
                text.rfind("\n", start + chunk_chars // 2, end),
                text.rfind(". ", start + chunk_chars // 2, end),
            )
            if split_pos != -1:
                end = split_pos + 1
        piece = text[start:end].strip()
        if len(piece) >= 80:
            chunks.append(piece)
        if end >= n:
            break
        start = max(end - overlap_chars, start + 1)
    return chunks


def discover_bundled_normative_pdfs(pdfs_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Lista los documentos PDF oficiales incluidos en data/normativa/pdfs/."""
    target = Path(pdfs_dir) if pdfs_dir else BUNDLED_NORMATIVA_PDFS_DIR
    if not target.exists():
        return []
    found: List[Dict[str, Any]] = []
    for pdf_path in sorted(target.glob("*.pdf")):
        pages = None
        try:
            pages = len(PdfReader(str(pdf_path)).pages)
        except Exception:
            pages = None
        found.append({
            "filename": pdf_path.name,
            "path": str(pdf_path.resolve()),
            "size_mb": round(pdf_path.stat().st_size / (1024 * 1024), 2),
            "pages": pages,
        })
    return found


def ingest_pdf_to_chunks(
    source: Union[str, Path, bytes, io.BytesIO],
    doc_name: str,
    max_pages: int = 180,
    chunk_chars: int = 1600,
    overlap_chars: int = 260,
) -> List[Dict[str, Any]]:
    """Extrae texto página por página de un PDF normativo y genera chunks trazables con número de página."""
    if isinstance(source, bytes):
        reader = PdfReader(io.BytesIO(source))
    elif isinstance(source, io.BytesIO):
        reader = PdfReader(source)
    else:
        reader = PdfReader(str(source))

    total_pages = len(reader.pages) if max_pages <= 0 else min(len(reader.pages), max_pages)
    results: List[Dict[str, Any]] = []
    safe_prefix = re.sub(r"[^A-Za-z0-9]+", "-", doc_name).strip("-")[:18].upper() or "PDF"

    for p_idx in range(total_pages):
        try:
            raw_text = reader.pages[p_idx].extract_text() or ""
        except Exception:
            continue
        cleaned = clean_pdf_text(raw_text)
        if len(cleaned) < 90:
            continue

        sec_match = re.search(
            r"(CAP[IÍ]TULO\s+[0-9IVX]+[^\n]{0,60}|SECCI[OÓ]N\s+[0-9]+[^\n]{0,60}|TABLA\s+[0-9A-Z.-]+[^\n]{0,50})",
            cleaned,
            re.IGNORECASE,
        )
        sec_label = sec_match.group(1).strip() if sec_match else f"Extracto normativo (pág. {p_idx + 1})"

        sub_chunks = chunk_text_with_overlap(cleaned, chunk_chars=chunk_chars, overlap_chars=overlap_chars)
        for s_idx, piece in enumerate(sub_chunks):
            results.append({
                "chunk_id": f"{safe_prefix}-P{p_idx + 1:03d}-{s_idx + 1}",
                "document": doc_name,
                "chapter": "Documento PDF Oficial Indexado",
                "section": sec_label,
                "page": f"p. {p_idx + 1}",
                "keywords": [],
                "text": piece,
            })
    return results
