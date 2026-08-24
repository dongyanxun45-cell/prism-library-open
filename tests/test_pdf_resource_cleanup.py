import unittest
from unittest.mock import patch

import native_bridge
import upload_processor


class _FailingPdfDocument:
    instances = []

    def __init__(self, path):
        self.page_count = 1
        self.closed = False
        self.__class__.instances.append(self)

    def page_text(self, index):
        raise RuntimeError("fixture extraction failure")

    def close(self):
        self.closed = True


class PdfResourceCleanupTests(unittest.TestCase):
    def setUp(self):
        _FailingPdfDocument.instances.clear()

    def test_detect_text_layer_closes_document_on_extraction_error(self):
        with patch.object(upload_processor, "PdfDocument", _FailingPdfDocument):
            with self.assertRaisesRegex(RuntimeError, "fixture extraction failure"):
                upload_processor.detect_text_layer("fixture.pdf")
        self.assertTrue(_FailingPdfDocument.instances[0].closed)

    def test_extract_chunks_closes_document_on_extraction_error(self):
        with patch.object(upload_processor, "PdfDocument", _FailingPdfDocument):
            with self.assertRaisesRegex(RuntimeError, "fixture extraction failure"):
                upload_processor.extract_chunks("fixture.pdf")
        self.assertTrue(_FailingPdfDocument.instances[0].closed)

    def test_reader_cache_closes_oldest_document_when_limit_is_reached(self):
        class Library:
            def book_detail(self, user_id, book_id):
                return {"source_name": f"book-{book_id}.pdf"}

        class CachedDocument:
            instances = []

            def __init__(self, path):
                self.path = path
                self.closed = False
                self.__class__.instances.append(self)

            def close(self):
                self.closed = True

        api = native_bridge.Api.__new__(native_bridge.Api)
        api.lib = Library()
        api._pdf_docs = {}
        with patch.object(native_bridge, "PdfDocument", CachedDocument):
            for book_id in range(1, 6):
                api._open_pdf_doc(book_id)

        self.assertTrue(CachedDocument.instances[0].closed)
        self.assertEqual(list(api._pdf_docs), [2, 3, 4, 5])


if __name__ == "__main__":
    unittest.main()
