"""向量孤儿清理测试（第三批）。

守护：删书/重拆必须同步删向量；启动自清理删存量孤儿。
孤儿向量参与 RRF 融合会污染排序（2026-08-19 实测 18k 向量里 13k 孤儿）。
"""
import sqlite3
import tempfile
import unittest
from pathlib import Path

import numpy as np

import embed_engine


def _make_vec_db(tmp: Path) -> Path:
    """建 chunks + chunk_vectors 两表的最小库（同文件，与生产一致）。"""
    db = tmp / "lib.sqlite3"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE chunks (id INTEGER PRIMARY KEY, text TEXT)")
        for cid, text in [(1, "aaa"), (2, "bbb"), (3, "ccc")]:
            conn.execute("INSERT INTO chunks(id, text) VALUES (?,?)", (cid, text))
    embed_engine.ensure_table(db)
    mat = np.eye(3, dtype=np.float32)
    embed_engine.save_vectors(db, [1, 2, 3], mat, mat)
    return db


class VectorCleanupTests(unittest.TestCase):
    def test_delete_vectors_removes_only_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = _make_vec_db(Path(tmp))
            embed_engine.delete_vectors(db, [2])
            with sqlite3.connect(db) as conn:
                ids = sorted(r[0] for r in conn.execute(
                    "SELECT chunk_id FROM chunk_vectors"))
            self.assertEqual(ids, [1, 3])

    def test_delete_vectors_empty_is_noop(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = _make_vec_db(Path(tmp))
            embed_engine.delete_vectors(db, [])
            self.assertTrue(embed_engine.has_vectors(db))

    def test_purge_orphan_vectors_removes_dangling(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = _make_vec_db(Path(tmp))
            # 删 chunk 2 但不清向量 → 孤儿
            with sqlite3.connect(db) as conn:
                conn.execute("DELETE FROM chunks WHERE id=2")
            removed = embed_engine.purge_orphan_vectors(db)
            self.assertEqual(removed, 1)
            with sqlite3.connect(db) as conn:
                ids = sorted(r[0] for r in conn.execute(
                    "SELECT chunk_id FROM chunk_vectors"))
            self.assertEqual(ids, [1, 3])
            # 幂等：再清一次删 0 条
            self.assertEqual(embed_engine.purge_orphan_vectors(db), 0)

    def test_purge_without_chunks_table_is_safe(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "vec_only.sqlite3"
            embed_engine.ensure_table(db)
            mat = np.eye(1, dtype=np.float32)
            embed_engine.save_vectors(db, [99], mat)
            self.assertEqual(embed_engine.purge_orphan_vectors(db), 0)

    def test_no_orphans_means_no_purge(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = _make_vec_db(Path(tmp))
            self.assertEqual(embed_engine.purge_orphan_vectors(db), 0)


if __name__ == "__main__":
    unittest.main()
