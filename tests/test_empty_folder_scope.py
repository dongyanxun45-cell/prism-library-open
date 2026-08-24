"""搜索范围边界：空文件夹不能退化为全局向量搜索。"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import upload_processor
from upload_processor import PrivateLibrary


class EmptyFolderScopeTests(unittest.TestCase):
    def test_empty_folder_returns_no_results_instead_of_global_vector_hits(self):
        with tempfile.TemporaryDirectory() as tmp:
            lib = PrivateLibrary(str(Path(tmp) / "library.sqlite3"))
            with lib._connect() as conn:
                folder_id = conn.execute(
                    "INSERT INTO folders(user_id, name) VALUES (?, ?)",
                    ("local", "空文件夹"),
                ).lastrowid
                doc_id = conn.execute(
                    "INSERT INTO documents(user_id, book_title, source_name, pages) "
                    "VALUES (?, ?, ?, ?)",
                    ("local", "全局书", "global.pdf", 1),
                ).lastrowid
                chunk_id = conn.execute(
                    "INSERT INTO chunks(user_id, document_id, book_title, source_name, "
                    "page_start, page_end, section, text, text_seg, section_seg, metadata_json) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    ("local", doc_id, "全局书", "global.pdf", 1, 1,
                     "全局章节", "全局命中词正文", "全局 命中词 正文", "全局 章节", "{}"),
                ).lastrowid

            with (
                patch.object(upload_processor.embed_engine, "engine_available", return_value=True),
                patch.object(upload_processor.embed_engine, "has_vectors", return_value=True),
                patch.object(upload_processor.embed_engine, "embed_texts", return_value=[[1.0]]),
                patch.object(
                    upload_processor.embed_engine,
                    "vector_search",
                    return_value=[(int(chunk_id), 1.0)],
                ) as vector_search,
            ):
                results = lib.search(
                    "local",
                    "全局命中词",
                    limit=8,
                    scope={"type": "folder", "id": int(folder_id)},
                )

            self.assertEqual(results, [], "空文件夹不能通过向量检索泄漏全局书籍结果")
            vector_search.assert_not_called()

            malformed_scopes = [
                {"type": "bogus", "id": 999},
                {"id": 999},
                {"type": "folder", "id": "not-an-int"},
                {"type": "folder", "id": 1.9},
                {"type": "folder", "id": float("inf")},
                {"type": "folder", "id": 1 << 63},
                "folder:1",
            ]
            for bad_scope in malformed_scopes:
                with self.subTest(scope=bad_scope):
                    with patch.object(
                        upload_processor.embed_engine,
                        "engine_available",
                        return_value=False,
                    ):
                        leaked = lib.search("local", "全局命中词", 8, bad_scope)
                    self.assertEqual(leaked, [], "非法 scope 不能 fail-open 为全局搜索")

            with patch.object(upload_processor.embed_engine, "engine_available", return_value=False):
                no_vector_results = lib.search(
                    "local", "全局命中词", 8,
                    {"type": "folder", "id": int(folder_id)},
                )
            self.assertEqual(no_vector_results, [], "无向量引擎时空文件夹也必须返回空")

            with patch.object(upload_processor.embed_engine, "engine_available", return_value=False):
                global_results = lib.search("local", "全局命中词", 8, None)
                book_results = lib.search(
                    "local", "全局命中词", 8,
                    {"type": "book", "id": str(doc_id)},
                )
            self.assertEqual([r["id"] for r in global_results], [int(chunk_id)])
            self.assertEqual([r["id"] for r in book_results], [int(chunk_id)])


if __name__ == "__main__":
    unittest.main()
