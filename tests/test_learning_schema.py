"""Task 1：自适应伴学数据层与稳定知识点主键。"""
from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from upload_processor import PrivateLibrary


class ConceptKeyTests(unittest.TestCase):
    def test_same_source_and_title_path_share_concept_key(self):
        from learning_agent import concept_key

        title_path = [
            {"title": "第一章 细菌的形态与结构", "level": 1},
            {"title": "第四节 细菌的特殊结构", "level": 2},
            {"title": "（四）芽胞", "level": 3},
        ]

        first = concept_key("医学微生物学.pdf", title_path)
        second = concept_key("医学微生物学.pdf", title_path)

        self.assertEqual(first, second)
        self.assertEqual(len(first), 24)

    def test_formatting_variants_normalize_to_same_concept_key(self):
        from learning_agent import concept_key

        clean = [
            {"title": "第一章 细菌的形态与结构", "level": 1},
            {"title": "（四）芽胞", "level": 3},
        ]
        noisy = [
            {"title": "  第一章   细菌的形态与结构  ", "level": 1},
            {"title": "(四)芽胞", "level": 3},
        ]

        self.assertEqual(
            concept_key(" 医学微生物学.pdf ", clean),
            concept_key("医学微生物学.pdf", noisy),
        )

    def test_same_section_in_different_sources_does_not_collide(self):
        from learning_agent import concept_key

        path = [{"title": "第一章 绪论", "level": 1}]
        self.assertNotEqual(
            concept_key("医学微生物学.pdf", path),
            concept_key("医学遗传学.pdf", path),
        )

    def test_extra_chunk_metadata_does_not_change_concept_key(self):
        from learning_agent import concept_key

        plain = [{"title": "第一章 绪论", "level": 1}]
        enriched = [
            {"title": "第一章 绪论", "level": 1, "page": 18, "ocr": "mineru"}
        ]
        self.assertEqual(
            concept_key("医学微生物学.pdf", plain),
            concept_key("医学微生物学.pdf", enriched),
        )


class LearningSchemaTests(unittest.TestCase):
    def test_private_library_creates_learning_tables_and_index(self):
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "library.sqlite3"
            PrivateLibrary(str(db_path))

            with sqlite3.connect(db_path) as conn:
                tables = {
                    row[0]
                    for row in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                }
                indexes = {
                    row[0]
                    for row in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='index'"
                    ).fetchall()
                }

            self.assertTrue(
                {"learning_events", "learning_quizzes", "study_plan_items"}
                <= tables
            )
            self.assertIn("learning_events_user_concept", indexes)

    def test_reinitializing_library_preserves_learning_history(self):
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "library.sqlite3"
            PrivateLibrary(str(db_path))
            with sqlite3.connect(db_path) as conn:
                conn.execute(
                    """INSERT INTO learning_events(
                           user_id, source_name, document_id, concept_key, section,
                           event_type, question_text
                       ) VALUES (?,?,?,?,?,?,?)""",
                    (
                        "local", "医学微生物学.pdf", 1, "concept-1",
                        "第一章 > 芽胞", "questioned", "芽胞是什么？",
                    ),
                )
                conn.commit()

            PrivateLibrary(str(db_path))

            with sqlite3.connect(db_path) as conn:
                count = conn.execute(
                    "SELECT COUNT(*) FROM learning_events"
                ).fetchone()[0]
            self.assertEqual(count, 1)


if __name__ == "__main__":
    unittest.main()
