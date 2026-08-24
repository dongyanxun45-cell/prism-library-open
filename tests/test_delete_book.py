import json
import sqlite3
import stat
import tempfile
import threading
import unittest
from pathlib import Path

import native_bridge
import upload_processor
from upload_processor import PrivateLibrary


class DeleteBookSafetyTests(unittest.TestCase):
    def test_library_connection_is_closed_after_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            lib = PrivateLibrary(str(Path(tmp) / "library.sqlite3"))
            with lib._connect() as conn:
                conn.execute("SELECT 1").fetchone()
            with self.assertRaises(sqlite3.ProgrammingError):
                conn.execute("SELECT 1")

    def test_deletes_only_owned_book_and_its_archived_pdf(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdfs = root / "pdfs"
            pdfs.mkdir()
            old_pdfs_dir = upload_processor.PDFS_DIR
            upload_processor.PDFS_DIR = pdfs
            try:
                lib = PrivateLibrary(str(root / "library.sqlite3"))
                with lib._connect() as conn:
                    first = conn.execute(
                        "INSERT INTO documents(user_id, book_title, source_name) VALUES (?,?,?)",
                        ("alice", "First", "first.pdf"),
                    ).lastrowid
                    second = conn.execute(
                        "INSERT INTO documents(user_id, book_title, source_name) VALUES (?,?,?)",
                        ("bob", "Second", "second.pdf"),
                    ).lastrowid
                    conn.execute(
                        "INSERT INTO chunks(user_id, document_id, book_title, source_name, page_start, page_end, text) "
                        "VALUES (?,?,?,?,?,?,?)",
                        ("alice", first, "First", "first.pdf", 1, 1, "fixture text"),
                    )
                (pdfs / "first.pdf").write_bytes(b"first")
                (pdfs / "second.pdf").write_bytes(b"second")
                (pdfs / "unrelated.txt").write_bytes(b"keep")

                denied = lib.delete_book("alice", second)
                self.assertFalse(denied["ok"])
                self.assertTrue((pdfs / "second.pdf").exists())

                result = lib.delete_book("alice", first)
                self.assertTrue(result["ok"])
                self.assertFalse((pdfs / "first.pdf").exists())
                self.assertTrue((pdfs / "second.pdf").exists())
                self.assertTrue((pdfs / "unrelated.txt").exists())
                with lib._connect() as conn:
                    self.assertEqual(
                        conn.execute("SELECT count(*) FROM documents WHERE id=?", (first,)).fetchone()[0],
                        0,
                    )
                    self.assertEqual(
                        conn.execute("SELECT count(*) FROM chunks WHERE document_id=?", (first,)).fetchone()[0],
                        0,
                    )
                    self.assertEqual(
                        conn.execute("SELECT count(*) FROM documents WHERE id=?", (second,)).fetchone()[0],
                        1,
                    )
            finally:
                upload_processor.PDFS_DIR = old_pdfs_dir

    def test_bridge_closes_pdf_cache_and_removes_only_target_marks(self):
        class CachedDocument:
            closed = False

            def close(self):
                self.closed = True

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdfs = root / "pdfs"
            pdfs.mkdir()
            old_data_dir = native_bridge.DATA_DIR
            old_pdfs_dir = upload_processor.PDFS_DIR
            native_bridge.DATA_DIR = root
            upload_processor.PDFS_DIR = pdfs
            try:
                lib = PrivateLibrary(str(root / "library.sqlite3"))
                with lib._connect() as conn:
                    book_id = conn.execute(
                        "INSERT INTO documents(user_id, book_title, source_name) VALUES (?,?,?)",
                        ("local", "First", "first.pdf"),
                    ).lastrowid
                (pdfs / "first.pdf").write_bytes(b"first")
                marks_path = root / "marks.json"
                marks_path.write_text(
                    json.dumps({str(book_id): {"1": {"md_hl": ["quote"]}}, "999": {"2": {}}}),
                    encoding="utf-8",
                )
                cached = CachedDocument()
                api = native_bridge.Api.__new__(native_bridge.Api)
                api.lib = lib
                api._pdf_docs = {book_id: cached}
                api._pdf_lock = threading.RLock()
                api._view_book_id = book_id
                api._view_target = {"page": 1}

                result = api.delete_book(book_id)

                self.assertTrue(result["ok"])
                self.assertTrue(cached.closed)
                self.assertNotIn(book_id, api._pdf_docs)
                saved = json.loads(marks_path.read_text(encoding="utf-8"))
                self.assertNotIn(str(book_id), saved)
                self.assertIn("999", saved)
                self.assertEqual(stat.S_IMODE(marks_path.stat().st_mode), 0o600)
                self.assertIsNone(api._view_book_id)
                self.assertIsNone(api._view_target)
            finally:
                native_bridge.DATA_DIR = old_data_dir
                upload_processor.PDFS_DIR = old_pdfs_dir


if __name__ == "__main__":
    unittest.main()
