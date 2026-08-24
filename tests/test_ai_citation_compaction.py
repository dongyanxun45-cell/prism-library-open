"""引用收敛：最终只返回答案真正使用的教材 chunk。"""
from __future__ import annotations

import unittest


class CitationCompactionTests(unittest.TestCase):
    def test_only_cited_chunks_remain_and_duplicate_chunk_is_renumbered_once(self):
        from ai_common import _compact_cited_references

        refs = [
            {"chunk_id": 10, "book": "医学遗传学", "quote": "句子一"},
            {"chunk_id": 99, "book": "医学遗传学", "quote": "无关候选"},
            {"chunk_id": 10, "book": "医学遗传学", "quote": "句子二"},
        ]
        text, compact = _compact_cited_references("特征一[1]，特征二[3]。", refs)

        self.assertEqual(text, "特征一[1]，特征二[1]。")
        self.assertEqual(len(compact), 1)
        self.assertEqual(compact[0]["chunk_id"], 10)
        self.assertNotIn("[3]", text)

    def test_uncited_candidates_are_not_exposed(self):
        from ai_common import _compact_cited_references

        text, compact = _compact_cited_references(
            "结论[2]。",
            [{"chunk_id": 1}, {"chunk_id": 2}, {"chunk_id": 3}],
        )
        self.assertEqual(text, "结论[1]。")
        self.assertEqual(compact, [{"chunk_id": 2}])


if __name__ == "__main__":
    unittest.main()
