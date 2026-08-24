import tempfile
import unittest
from pathlib import Path

from pdf_backend import PdfDocument


def _write_minimal_text_pdf(path: Path):
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length 49 >>\nstream\nBT /F1 18 Tf 72 720 Td (Hello PRISM 123) Tj ET\nendstream",
    ]
    data = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for index, obj in enumerate(objects, 1):
        offsets.append(len(data))
        data.extend(f"{index} 0 obj\n".encode())
        data.extend(obj)
        data.extend(b"\nendobj\n")
    xref = len(data)
    data.extend(f"xref\n0 {len(objects) + 1}\n".encode())
    data.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        data.extend(f"{offset:010d} 00000 n \n".encode())
    data.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    path.write_bytes(data)


class PdfBackendTests(unittest.TestCase):
    def test_extracts_text_and_renders_png(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.pdf"
            _write_minimal_text_pdf(path)
            with PdfDocument(path) as doc:
                self.assertEqual(doc.page_count, 1)
                self.assertIn("Hello PRISM 123", doc.page_text(0))
                png = doc.page_png(0, dpi=72)
            self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertGreater(len(png), 100)

    def test_rejects_page_out_of_range(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.pdf"
            _write_minimal_text_pdf(path)
            with PdfDocument(path) as doc:
                with self.assertRaises(IndexError):
                    doc.page_text(1)


if __name__ == "__main__":
    unittest.main()
