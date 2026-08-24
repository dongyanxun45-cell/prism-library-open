"""Task 6：脚手架辅导状态机与长期恢复。"""
from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from learning_agent import submit_learning_quiz
from upload_processor import PrivateLibrary


OPTIONS = {
    "A": "繁殖结构",
    "B": "抵抗不良环境的休眠结构",
    "C": "运动结构",
    "D": "黏附结构",
}
REFERENCES = [{
    "chunk_id": 1,
    "book_id": 1,
    "book": "医学微生物学",
    "section": "第一章 > 芽胞",
    "page": 40,
    "pdf_page": 40,
    "quote": "芽胞是细菌抵抗不良环境的休眠结构。",
}]


def _seed_quiz(lib: PrivateLibrary) -> int:
    with lib._connect() as conn:
        conn.execute(
            """INSERT INTO learning_quizzes(
                   user_id,source_name,document_id,concept_key,section,question,
                   options_json,answer,explanation,hint1,hint2,references_json
               ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                "local", "microbiology.pdf", 1, "concept-bud", "第一章 > 芽胞",
                "芽胞的主要意义是什么？",
                json.dumps(OPTIONS, ensure_ascii=False), "B",
                "芽胞用于抵抗不良环境。[1]",
                "想想它在环境不利时的作用。",
                "它与生存有关，而不是运动或黏附。",
                json.dumps(REFERENCES, ensure_ascii=False),
            ),
        )
        return int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])


class TutorSchemaMigrationTests(unittest.TestCase):
    def test_old_quiz_table_gains_state_columns_without_losing_rows(self):
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "library.sqlite3"
            with sqlite3.connect(db_path) as conn:
                conn.execute("""CREATE TABLE learning_quizzes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    source_name TEXT NOT NULL,
                    document_id INTEGER,
                    concept_key TEXT NOT NULL,
                    section TEXT NOT NULL,
                    question TEXT NOT NULL,
                    options_json TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    explanation TEXT NOT NULL,
                    hint1 TEXT NOT NULL,
                    hint2 TEXT NOT NULL,
                    references_json TEXT NOT NULL,
                    created_at TEXT,
                    attempted_at TEXT
                )""")
                conn.execute(
                    """INSERT INTO learning_quizzes(
                           user_id,source_name,concept_key,section,question,
                           options_json,answer,explanation,hint1,hint2,references_json
                       ) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        "local", "book.pdf", "concept", "第一章", "问题",
                        json.dumps(OPTIONS, ensure_ascii=False), "B", "解释[1]",
                        "提示一", "提示二", json.dumps(REFERENCES, ensure_ascii=False),
                    ),
                )
                conn.commit()

            PrivateLibrary(str(db_path))

            with sqlite3.connect(db_path) as conn:
                columns = {row[1] for row in conn.execute(
                    "PRAGMA table_info(learning_quizzes)"
                ).fetchall()}
                row = conn.execute(
                    "SELECT question,state,attempt_count,hint_count FROM learning_quizzes"
                ).fetchone()
            self.assertTrue(
                {"state", "attempt_count", "hint_count", "completed_at"} <= columns
            )
            self.assertEqual(row, ("问题", "question", 0, 0))


class TutorStateMachineTests(unittest.TestCase):
    def test_correct_first_answer_completes_once_without_hint(self):
        from learning_agent import get_learning_profile

        with tempfile.TemporaryDirectory() as td:
            lib = PrivateLibrary(str(Path(td) / "library.sqlite3"))
            quiz_id = _seed_quiz(lib)
            result = submit_learning_quiz(lib, "local", quiz_id, "B")
            repeated = submit_learning_quiz(lib, "local", quiz_id, "B")

            self.assertEqual(result["state"], "complete")
            self.assertTrue(result["correct"])
            self.assertEqual(result["answer"], "B")
            self.assertTrue(repeated["already_completed"])
            with sqlite3.connect(lib.db_path) as conn:
                count = conn.execute("SELECT COUNT(*) FROM learning_events").fetchone()[0]
            self.assertEqual(count, 1)
            concept = get_learning_profile(lib, "local")["concepts"][0]
            self.assertEqual(concept["correct"], 1)
            self.assertEqual(concept["hint_count"], 0)

    def test_correct_after_first_hint_records_hint_dependency(self):
        from learning_agent import get_learning_profile

        with tempfile.TemporaryDirectory() as td:
            lib = PrivateLibrary(str(Path(td) / "library.sqlite3"))
            quiz_id = _seed_quiz(lib)
            submit_learning_quiz(lib, "local", quiz_id, "A")
            result = submit_learning_quiz(lib, "local", quiz_id, "B")

            self.assertTrue(result["correct"])
            self.assertEqual(result["state"], "complete")
            with sqlite3.connect(lib.db_path) as conn:
                hints = conn.execute(
                    "SELECT hint_count FROM learning_events "
                    "WHERE event_type='quiz_correct'"
                ).fetchone()[0]
            self.assertEqual(hints, 1)
            concept = get_learning_profile(lib, "local")["concepts"][0]
            self.assertEqual(concept["attempts"], 2)
            self.assertEqual(concept["hint_count"], 1)

    def test_active_quiz_restores_current_hint_after_restart(self):
        from learning_agent import get_active_learning_quiz

        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "library.sqlite3"
            lib = PrivateLibrary(str(db_path))
            quiz_id = _seed_quiz(lib)
            submit_learning_quiz(lib, "local", quiz_id, "A")

            restarted = PrivateLibrary(str(db_path))
            active = get_active_learning_quiz(restarted, "local")

            self.assertTrue(active["ok"])
            self.assertEqual(active["quiz"]["quiz_id"], quiz_id)
            self.assertEqual(active["quiz"]["state"], "hint1")
            self.assertEqual(active["quiz"]["hint"], "想想它在环境不利时的作用。")
            self.assertTrue(
                {"answer", "explanation", "references"}.isdisjoint(active["quiz"])
            )

    def test_invalid_answer_does_not_advance_or_write_event(self):
        with tempfile.TemporaryDirectory() as td:
            lib = PrivateLibrary(str(Path(td) / "library.sqlite3"))
            quiz_id = _seed_quiz(lib)
            result = submit_learning_quiz(lib, "local", quiz_id, "E")
            self.assertFalse(result["ok"])
            self.assertEqual(result["reason"], "invalid_answer")
            with sqlite3.connect(lib.db_path) as conn:
                state = conn.execute(
                    "SELECT state,attempt_count FROM learning_quizzes WHERE id=?",
                    (quiz_id,),
                ).fetchone()
                events = conn.execute("SELECT COUNT(*) FROM learning_events").fetchone()[0]
            self.assertEqual(state, ("question", 0))
            self.assertEqual(events, 0)

    def test_three_wrong_answers_reveal_hints_then_complete_explanation(self):
        with tempfile.TemporaryDirectory() as td:
            lib = PrivateLibrary(str(Path(td) / "library.sqlite3"))
            quiz_id = _seed_quiz(lib)

            first = submit_learning_quiz(lib, "local", quiz_id, "A")
            self.assertEqual(first["state"], "hint1")
            self.assertEqual(first["hint"], "想想它在环境不利时的作用。")
            self.assertFalse(first["correct"])
            self.assertTrue({"answer", "explanation", "references"}.isdisjoint(first))

            second = submit_learning_quiz(lib, "local", quiz_id, "C")
            self.assertEqual(second["state"], "hint2")
            self.assertEqual(second["hint"], "它与生存有关，而不是运动或黏附。")
            self.assertTrue({"answer", "explanation", "references"}.isdisjoint(second))

            third = submit_learning_quiz(lib, "local", quiz_id, "D")
            self.assertEqual(third["state"], "complete")
            self.assertFalse(third["correct"])
            self.assertEqual(third["answer"], "B")
            self.assertEqual(third["explanation"], "芽胞用于抵抗不良环境。[1]")
            self.assertEqual(third["references"], REFERENCES)

            with sqlite3.connect(lib.db_path) as conn:
                row = conn.execute(
                    "SELECT state,attempt_count,hint_count,completed_at "
                    "FROM learning_quizzes WHERE id=?",
                    (quiz_id,),
                ).fetchone()
                wrong_events = conn.execute(
                    "SELECT COUNT(*) FROM learning_events "
                    "WHERE event_type='quiz_wrong'"
                ).fetchone()[0]
            self.assertEqual(row[:3], ("complete", 3, 2))
            self.assertIsNotNone(row[3])
            self.assertEqual(wrong_events, 3)
            from learning_agent import get_learning_profile
            concept = get_learning_profile(lib, "local")["concepts"][0]
            self.assertEqual(concept["hint_count"], 2)


if __name__ == "__main__":
    unittest.main()
