"""License-safe PDF backend for text extraction and page rendering.

Uses pypdfium2/PDFium (BSD-3-Clause and Apache-2.0 family licenses)
instead of PyMuPDF so PDF rendering remains under a permissive dependency license.
Page indexes are zero-based.
"""
from __future__ import annotations

import io
from pathlib import Path

import pypdfium2 as pdfium


class PdfDocument:
    def __init__(self, path: str | Path):
        self.path = str(path)
        self._doc = pdfium.PdfDocument(self.path)

    @property
    def page_count(self) -> int:
        self._require_open()
        return len(self._doc)

    def _require_open(self):
        if self._doc is None:
            raise RuntimeError("PDF document is closed")

    def _check_index(self, index: int):
        self._require_open()
        if not 0 <= int(index) < self.page_count:
            raise IndexError(f"PDF page index out of range: {index}")

    def page_text(self, index: int) -> str:
        self._check_index(index)
        page = self._doc[int(index)]
        try:
            text_page = page.get_textpage()
            try:
                text = text_page.get_text_range() or ""
                return text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
            finally:
                text_page.close()
        finally:
            page.close()

    def page_png(self, index: int, dpi: int = 130) -> bytes:
        self._check_index(index)
        page = self._doc[int(index)]
        try:
            bitmap = page.render(scale=max(float(dpi), 1.0) / 72.0)
            try:
                image = bitmap.to_pil()
                output = io.BytesIO()
                image.save(output, format="PNG")
                return output.getvalue()
            finally:
                bitmap.close()
        finally:
            page.close()

    def close(self):
        if self._doc is not None:
            self._doc.close()
            self._doc = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
