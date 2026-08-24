"""Task 2：成功问答映射为章节级 questioned 事件。"""
from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from upload_processor import PrivateLibrary


def _seed_two_chunks_same_concept(lib: PrivateLibrary) -> tuple[int, int]:
    title_path = [
        {"title": "第一章 细菌的形态与结构", "level": 1},
        {"title": "第四节 细菌的特殊结构", "level": 2},
        {"title": "（四）芽胞", "level": 3},
    ]
    with lib._connect() as conn:
        conn.execute(
            """INSERT INTO documents(
                   user_id, book_title, source_name, pages
               ) VALUES (?,?,?,?)""",
            ("local", "医学微生物学", "microbiology.pdf", 300),
        )
        document_id = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
        ids = []
        for page, text in ((41, "芽胞是休眠体。"), (42, "芽胞抵抗力强。")):
            conn.execute(
                """INSERT INTO chunks(
                       user_id, document_id, book_title, source_name,
                       page_start, page_end, section, text, text_seg,
                       section_seg, metadata_json
                   ) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    "local", document_id, "医学微生物学", "microbiology.pdf",
                    page, page, "第一章 > 第四节 > （四）芽胞", text,
                    text, "芽胞", json.dumps({"title_path": title_path}, ensure_ascii=False),
                ),
            )
            ids.append(int(conn.execute("SELECT last_insert_rowid()").fetchone()[0]))
    return ids[0], ids[1]


def _insert_learning_event(
    lib: PrivateLibrary,
    *,
    event_type: str,
    outcome: str | None = None,
    score: float | None = None,
    max_score: float | None = None,
    hint_count: int = 0,
) -> None:
    with lib._connect() as conn:
        base = conn.execute(
            "SELECT source_name, document_id, concept_key, section "
            "FROM learning_events ORDER BY id LIMIT 1"
        ).fetchone()
        if base is None:
            raise AssertionError("seed a questioned event first")
        conn.execute(
            """INSERT INTO learning_events(
                   user_id, source_name, document_id, concept_key, section,
                   event_type, outcome, score, max_score, hint_count
               ) VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (
                "local", base["source_name"], base["document_id"],
                base["concept_key"], base["section"], event_type, outcome,
                score, max_score, hint_count,
            ),
        )


class LearningProfileTests(unittest.TestCase):
    def test_unknown_book_returns_complete_empty_profile(self):
        from learning_agent import get_learning_profile

        with tempfile.TemporaryDirectory() as td:
            lib = PrivateLibrary(str(Path(td) / "library.sqlite3"))
            profile = get_learning_profile(lib, "local", book_id=999)
        self.assertEqual(profile["concepts"], [])
        self.assertEqual(profile["summary"], {
            "concept_count": 0,
            "unassessed_count": 0,
            "needs_review_count": 0,
            "learning_count": 0,
            "strong_count": 0,
        })

    def test_profile_survives_document_reingest_with_new_id(self):
        from learning_agent import get_learning_profile, record_answer_event

        with tempfile.TemporaryDirectory() as td:
            lib = PrivateLibrary(str(Path(td) / "library.sqlite3"))
            first_id, _ = _seed_two_chunks_same_concept(lib)
            record_answer_event(
                lib, "local", "芽胞是什么？",
                {"ok": True, "strict": True, "references": [{"chunk_id": first_id}]},
            )
            with lib._connect() as conn:
                old_id = int(conn.execute(
                    "SELECT id FROM documents WHERE source_name='microbiology.pdf'"
                ).fetchone()[0])
                conn.execute("DELETE FROM chunks WHERE document_id=?", (old_id,))
                conn.execute("DELETE FROM documents WHERE id=?", (old_id,))
                conn.execute(
                    "INSERT INTO documents(user_id, book_title, source_name, pages) "
                    "VALUES (?,?,?,?)",
                    ("local", "医学微生物学（重拆）", "microbiology.pdf", 301),
                )
                new_id = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])

            profile = get_learning_profile(lib, "local", book_id=new_id)

            self.assertEqual(profile["summary"]["concept_count"], 1)
            self.assertEqual(profile["concepts"][0]["attention_count"], 1)
            self.assertEqual(profile["concepts"][0]["book_id"], new_id)
            self.assertEqual(profile["concepts"][0]["book"], "医学微生物学（重拆）")

    def test_only_cited_references_create_questioned_events(self):
        from learning_agent import get_learning_profile, record_answer_event

        with tempfile.TemporaryDirectory() as td:
            lib = PrivateLibrary(str(Path(td) / "library.sqlite3"))
            first_id, other_id = _seed_two_chunks_same_concept(lib)
            with lib._connect() as conn:
                conn.execute(
                    "UPDATE chunks SET section=?, metadata_json=? WHERE id=?",
                    (
                        "第一章 > 另一节",
                        json.dumps({"title_path": [{"title": "第一章"}, {"title": "另一节"}]}),
                        other_id,
                    ),
                )
            count = record_answer_event(
                lib, "local", "芽胞是什么？",
                {
                    "ok": True,
                    "strict": True,
                    "conclusion": "芽胞是休眠结构[1]。",
                    "references": [{"chunk_id": first_id}, {"chunk_id": other_id}],
                },
            )
            self.assertEqual(count, 1)
            profile = get_learning_profile(lib, "local")
            self.assertEqual(profile["summary"]["concept_count"], 1)
            self.assertNotIn("另一节", profile["concepts"][0]["section"])

    def test_primary_cited_concept_wins_unassessed_path_tie(self):
        from learning_agent import get_learning_profile, record_answer_event

        with tempfile.TemporaryDirectory() as td:
            lib = PrivateLibrary(str(Path(td) / "library.sqlite3"))
            first_id, second_id = _seed_two_chunks_same_concept(lib)
            with lib._connect() as conn:
                conn.execute(
                    "UPDATE chunks SET section=?, metadata_json=? WHERE id=?",
                    ("第一章 > Z主知识点", json.dumps({"title_path": [{"title": "第一章"}, {"title": "Z主知识点"}]}), first_id),
                )
                conn.execute(
                    "UPDATE chunks SET section=?, metadata_json=? WHERE id=?",
                    ("第一章 > A补充知识点", json.dumps({"title_path": [{"title": "第一章"}, {"title": "A补充知识点"}]}), second_id),
                )
            record_answer_event(
                lib, "local", "问题",
                {
                    "ok": True, "strict": True, "conclusion": "主结论[1]，补充[2]。",
                    "references": [{"chunk_id": first_id}, {"chunk_id": second_id}],
                },
            )
            profile = get_learning_profile(lib, "local")
            self.assertEqual(profile["concepts"][0]["section"], "第一章 > Z主知识点")
            from learning_agent import get_learning_path
            path = get_learning_path(lib, "local")
            self.assertEqual(path["target_concept_key"], profile["concepts"][0]["concept_key"])

    def test_questions_without_quiz_stay_unassessed(self):
        from learning_agent import get_learning_profile, record_answer_event

        with tempfile.TemporaryDirectory() as td:
            lib = PrivateLibrary(str(Path(td) / "library.sqlite3"))
            first_id, second_id = _seed_two_chunks_same_concept(lib)
            result = {
                "ok": True,
                "strict": True,
                "references": [
                    {"chunk_id": first_id},
                    {"chunk_id": second_id},
                ],
            }
            record_answer_event(lib, "local", "芽胞是什么？", result)
            record_answer_event(lib, "local", "芽胞有什么作用？", result)

            profile = get_learning_profile(lib, "local")

            self.assertEqual(profile["summary"]["concept_count"], 1)
            self.assertEqual(profile["summary"]["unassessed_count"], 1)
            concept = profile["concepts"][0]
            self.assertEqual(concept["attention_count"], 2)
            self.assertEqual(concept["attempts"], 0)
            self.assertIsNone(concept["mastery"])
            self.assertEqual(concept["confidence"], 0.0)
            self.assertEqual(concept["status"], "unassessed")

    def test_one_correct_and_one_wrong_is_learning_with_auditable_scores(self):
        from learning_agent import get_learning_profile, record_answer_event

        with tempfile.TemporaryDirectory() as td:
            lib = PrivateLibrary(str(Path(td) / "library.sqlite3"))
            first_id, _ = _seed_two_chunks_same_concept(lib)
            record_answer_event(
                lib, "local", "芽胞是什么？",
                {"ok": True, "strict": True, "references": [{"chunk_id": first_id}]},
            )
            _insert_learning_event(
                lib, event_type="quiz_wrong", outcome="wrong", score=0, max_score=1,
            )
            _insert_learning_event(
                lib, event_type="quiz_correct", outcome="correct", score=1, max_score=1,
            )

            concept = get_learning_profile(lib, "local")["concepts"][0]

            self.assertEqual(concept["attempts"], 2)
            self.assertEqual(concept["correct"], 1)
            self.assertEqual(concept["wrong"], 1)
            self.assertAlmostEqual(concept["mastery"], 0.5)
            self.assertAlmostEqual(concept["confidence"], 0.5)
            self.assertEqual(concept["status"], "learning")

    def test_single_wrong_attempt_needs_review(self):
        from learning_agent import get_learning_profile, record_answer_event

        with tempfile.TemporaryDirectory() as td:
            lib = PrivateLibrary(str(Path(td) / "library.sqlite3"))
            first_id, _ = _seed_two_chunks_same_concept(lib)
            record_answer_event(
                lib, "local", "芽胞是什么？",
                {"ok": True, "strict": True, "references": [{"chunk_id": first_id}]},
            )
            _insert_learning_event(
                lib, event_type="quiz_wrong", outcome="wrong", score=0, max_score=1,
            )
            concept = get_learning_profile(lib, "local")["concepts"][0]
            self.assertEqual(concept["status"], "needs_review")

    def test_three_unassisted_correct_attempts_are_strong(self):
        from learning_agent import get_learning_profile, record_answer_event

        with tempfile.TemporaryDirectory() as td:
            lib = PrivateLibrary(str(Path(td) / "library.sqlite3"))
            first_id, _ = _seed_two_chunks_same_concept(lib)
            record_answer_event(
                lib, "local", "芽胞是什么？",
                {"ok": True, "strict": True, "references": [{"chunk_id": first_id}]},
            )
            for _ in range(3):
                _insert_learning_event(
                    lib, event_type="quiz_correct", outcome="correct",
                    score=1, max_score=1,
                )
            concept = get_learning_profile(lib, "local")["concepts"][0]
            self.assertEqual(concept["status"], "strong")
            self.assertAlmostEqual(concept["mastery"], 0.8)
            self.assertAlmostEqual(concept["confidence"], 0.6)

    def test_hint_assisted_correct_has_less_mastery_evidence(self):
        from learning_agent import get_learning_profile, record_answer_event

        mastery = []
        for hints in (0, 1):
            with tempfile.TemporaryDirectory() as td:
                lib = PrivateLibrary(str(Path(td) / "library.sqlite3"))
                first_id, _ = _seed_two_chunks_same_concept(lib)
                record_answer_event(
                    lib, "local", "芽胞是什么？",
                    {"ok": True, "strict": True, "references": [{"chunk_id": first_id}]},
                )
                _insert_learning_event(
                    lib, event_type="quiz_correct", outcome="correct",
                    score=1, max_score=1, hint_count=hints,
                )
                mastery.append(get_learning_profile(lib, "local")["concepts"][0]["mastery"])
        self.assertAlmostEqual(mastery[0], 0.6667)
        self.assertAlmostEqual(mastery[1], 0.6)
        self.assertLess(mastery[1], mastery[0])


class AnswerEntrypointTests(unittest.TestCase):
    def test_desktop_and_web_answers_use_shared_learning_wrapper(self):
        root = Path(__file__).resolve().parent.parent
        for filename in ("native_bridge.py", "web_server.py"):
            text = (root / filename).read_text(encoding="utf-8")
            self.assertIn("build_answer_and_record", text)
            self.assertIn("return build_answer_and_record(", text)


class AnswerEventTests(unittest.TestCase):
    def test_duplicate_references_in_same_concept_record_one_questioned_event(self):
        from learning_agent import record_answer_event

        with tempfile.TemporaryDirectory() as td:
            lib = PrivateLibrary(str(Path(td) / "library.sqlite3"))
            first_id, second_id = _seed_two_chunks_same_concept(lib)
            result = {
                "ok": True,
                "strict": True,
                "references": [
                    {"chunk_id": first_id, "quote": "芽胞是休眠体。"},
                    {"chunk_id": second_id, "quote": "芽胞抵抗力强。"},
                ],
            }

            inserted = record_answer_event(
                lib, "local", "芽胞是什么？", result,
                qtype="knowledge", lang="zh",
            )

            with sqlite3.connect(lib.db_path) as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute("SELECT * FROM learning_events").fetchall()

            self.assertEqual(inserted, 1)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["event_type"], "questioned")
            self.assertIsNone(rows[0]["outcome"])
            self.assertIsNone(rows[0]["score"])
            self.assertEqual(rows[0]["question_text"], "芽胞是什么？")
            payload = json.loads(rows[0]["payload_json"])
            self.assertEqual(payload["reference_ids"], [first_id, second_id])
            self.assertNotIn("quote", payload)

    def test_non_strict_answer_does_not_create_learning_event(self):
        from learning_agent import record_answer_event

        with tempfile.TemporaryDirectory() as td:
            lib = PrivateLibrary(str(Path(td) / "library.sqlite3"))
            first_id, _ = _seed_two_chunks_same_concept(lib)
            inserted = record_answer_event(
                lib, "local", "芽胞是什么？",
                {"ok": True, "strict": False, "references": [{"chunk_id": first_id}]},
            )
            with sqlite3.connect(lib.db_path) as conn:
                count = conn.execute("SELECT COUNT(*) FROM learning_events").fetchone()[0]
            self.assertEqual(inserted, 0)
            self.assertEqual(count, 0)

    def test_answer_wrapper_ignores_learning_log_failure(self):
        from learning_agent import build_answer_and_record

        class BrokenLearningStore:
            def _connect(self):
                raise RuntimeError("learning store unavailable")

        answer = {
            "ok": True,
            "strict": True,
            "conclusion": "教材答案",
            "references": [{"chunk_id": 1}],
        }
        logs = []
        with patch("ai_common.build_answer", return_value=answer):
            returned = build_answer_and_record(
                BrokenLearningStore(), "问题", log_fn=logs.append,
            )
        self.assertIs(returned, answer)
        self.assertTrue(any("learning event record failed" in line for line in logs))

    def test_answer_wrapper_returns_answer_and_records_questioned_event(self):
        from learning_agent import build_answer_and_record

        with tempfile.TemporaryDirectory() as td:
            lib = PrivateLibrary(str(Path(td) / "library.sqlite3"))
            first_id, _ = _seed_two_chunks_same_concept(lib)
            answer = {
                "ok": True,
                "strict": True,
                "conclusion": "芽胞是休眠体。[1]",
                "references": [{"chunk_id": first_id}],
            }
            with patch("ai_common.build_answer", return_value=answer):
                returned = build_answer_and_record(
                    lib, "芽胞是什么？", user_id="local",
                    qtype="knowledge", lang="zh",
                )

            with sqlite3.connect(lib.db_path) as conn:
                count = conn.execute(
                    "SELECT COUNT(*) FROM learning_events"
                ).fetchone()[0]
            self.assertIs(returned, answer)
            self.assertEqual(count, 1)


if __name__ == "__main__":
    unittest.main()
