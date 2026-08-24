"""Task 5：基于教材证据生成可判分练习题。"""
from __future__ import annotations

import copy
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from learning_agent import concept_key
from upload_processor import PrivateLibrary


VALID_QUIZ = {
    "question": "芽胞的主要生物学意义是什么？",
    "options": {
        "A": "繁殖结构",
        "B": "抵抗不良环境的休眠结构",
        "C": "运动结构",
        "D": "黏附结构",
    },
    "answer": "B",
    "explanation": "芽胞是细菌抵抗不良环境的休眠结构。[1]",
    "hint1": "回想细菌在不利条件下如何长期存活。",
    "hint2": "它的作用与生存有关，而不是运动或黏附。",
    "reference_ids": [1],
}


def _seed_quiz_concept(lib: PrivateLibrary) -> str:
    path = [
        {"title": "第一章 细菌学总论", "level": 1},
        {"title": "（四）芽胞", "level": 2},
    ]
    with lib._connect() as conn:
        conn.execute(
            "INSERT INTO documents(user_id,book_title,source_name,pages) VALUES (?,?,?,?)",
            ("local", "医学微生物学", "microbiology.pdf", 300),
        )
        document_id = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
        for page, text in (
            (40, "芽胞是细菌抵抗不良环境的休眠结构。"),
            (41, "芽胞不是繁殖结构，也不具有运动和黏附作用。"),
        ):
            conn.execute(
                """INSERT INTO chunks(
                       user_id,document_id,book_title,source_name,page_start,page_end,
                       section,text,text_seg,section_seg,metadata_json
                   ) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    "local", document_id, "医学微生物学", "microbiology.pdf",
                    page, page, "第一章 细菌学总论 > （四）芽胞",
                    text, text, "芽胞", json.dumps({"title_path": path}, ensure_ascii=False),
                ),
            )
    return concept_key("microbiology.pdf", path)


class QuizGenerationTests(unittest.TestCase):
    def test_valid_model_quiz_is_persisted_but_answer_is_not_exposed(self):
        from learning_agent import generate_learning_quiz

        with tempfile.TemporaryDirectory() as td:
            lib = PrivateLibrary(str(Path(td) / "library.sqlite3"))
            key = _seed_quiz_concept(lib)
            with (
                patch("ai_common.llm_config", return_value={
                    "provider": "deepseek", "base_url": "https://example.test/v1",
                    "model": "test-model", "key": "test-key",
                }),
                patch("ai_common.chat_completion", return_value=json.dumps(
                    VALID_QUIZ, ensure_ascii=False
                )) as call,
            ):
                result = generate_learning_quiz(lib, "local", key, lang="zh")

            self.assertTrue(result["ok"])
            self.assertEqual(result["question"], VALID_QUIZ["question"])
            self.assertEqual(result["options"], VALID_QUIZ["options"])
            for secret in ("answer", "explanation", "hint1", "hint2"):
                self.assertNotIn(secret, result)
            self.assertIn("芽胞是细菌抵抗不良环境的休眠结构", call.call_args.args[4])

            with sqlite3.connect(lib.db_path) as conn:
                conn.row_factory = sqlite3.Row
                saved = conn.execute("SELECT * FROM learning_quizzes").fetchone()
            self.assertIsNotNone(saved)
            self.assertEqual(saved["answer"], "B")
            self.assertEqual(len(json.loads(saved["references_json"])), 2)

    def test_missing_evidence_returns_explicit_failure_without_calling_model(self):
        from learning_agent import generate_learning_quiz

        with tempfile.TemporaryDirectory() as td:
            lib = PrivateLibrary(str(Path(td) / "library.sqlite3"))
            with patch("ai_common.chat_completion") as call:
                result = generate_learning_quiz(lib, "local", "missing", lang="zh")
            self.assertFalse(result["ok"])
            self.assertEqual(result["reason"], "no_evidence")
            call.assert_not_called()

    def test_invalid_model_quiz_is_not_persisted(self):
        from learning_agent import generate_learning_quiz

        invalid = copy.deepcopy(VALID_QUIZ)
        invalid["hint1"] = "答案是 B。"
        with tempfile.TemporaryDirectory() as td:
            lib = PrivateLibrary(str(Path(td) / "library.sqlite3"))
            key = _seed_quiz_concept(lib)
            with (
                patch("ai_common.llm_config", return_value={
                    "provider": "deepseek", "base_url": "https://example.test/v1",
                    "model": "test-model", "key": "test-key",
                }),
                patch("ai_common.chat_completion", return_value=json.dumps(
                    invalid, ensure_ascii=False
                )),
            ):
                result = generate_learning_quiz(lib, "local", key, lang="zh")
            with sqlite3.connect(lib.db_path) as conn:
                count = conn.execute("SELECT COUNT(*) FROM learning_quizzes").fetchone()[0]
            self.assertFalse(result["ok"])
            self.assertEqual(result["reason"], "invalid_quiz")
            self.assertEqual(count, 0)

    def test_json_code_fence_is_accepted(self):
        from learning_agent import generate_learning_quiz

        raw = "```json\n" + json.dumps(VALID_QUIZ, ensure_ascii=False) + "\n```"
        with tempfile.TemporaryDirectory() as td:
            lib = PrivateLibrary(str(Path(td) / "library.sqlite3"))
            key = _seed_quiz_concept(lib)
            with (
                patch("ai_common.llm_config", return_value={
                    "provider": "deepseek", "base_url": "https://example.test/v1",
                    "model": "test-model", "key": "test-key",
                }),
                patch("ai_common.chat_completion", return_value=raw),
            ):
                result = generate_learning_quiz(lib, "local", key, lang="zh")
            self.assertTrue(result["ok"])


class QuizContractTests(unittest.TestCase):
    def test_valid_grounded_quiz_is_normalized(self):
        from learning_agent import validate_quiz_payload

        quiz = validate_quiz_payload(VALID_QUIZ, evidence_count=2)

        self.assertEqual(quiz["answer"], "B")
        self.assertEqual(list(quiz["options"]), ["A", "B", "C", "D"])
        self.assertEqual(quiz["reference_ids"], [1])

    def test_answer_must_name_an_existing_option(self):
        from learning_agent import validate_quiz_payload

        payload = copy.deepcopy(VALID_QUIZ)
        payload["answer"] = "E"
        with self.assertRaisesRegex(ValueError, "answer"):
            validate_quiz_payload(payload, evidence_count=2)

    def test_references_must_be_nonempty_and_in_evidence_range(self):
        from learning_agent import validate_quiz_payload

        for reference_ids in ([], [0], [3]):
            payload = copy.deepcopy(VALID_QUIZ)
            payload["reference_ids"] = reference_ids
            with self.subTest(reference_ids=reference_ids):
                with self.assertRaisesRegex(ValueError, "reference"):
                    validate_quiz_payload(payload, evidence_count=2)

    def test_explanation_must_contain_a_valid_inline_citation(self):
        from learning_agent import validate_quiz_payload

        payload = copy.deepcopy(VALID_QUIZ)
        payload["explanation"] = "芽胞是细菌的休眠结构。"
        with self.assertRaisesRegex(ValueError, "citation"):
            validate_quiz_payload(payload, evidence_count=2)

    def test_hints_must_not_leak_answer_letter_or_correct_option(self):
        from learning_agent import validate_quiz_payload

        for hint in ("答案是 B。", "它是抵抗不良环境的休眠结构。"):
            payload = copy.deepcopy(VALID_QUIZ)
            payload["hint1"] = hint
            with self.subTest(hint=hint):
                with self.assertRaisesRegex(ValueError, "hint"):
                    validate_quiz_payload(payload, evidence_count=2)

    def test_question_options_and_hints_must_be_complete_and_options_unique(self):
        from learning_agent import validate_quiz_payload

        invalid_payloads = []
        blank_question = copy.deepcopy(VALID_QUIZ)
        blank_question["question"] = ""
        invalid_payloads.append(blank_question)
        blank_hint = copy.deepcopy(VALID_QUIZ)
        blank_hint["hint2"] = ""
        invalid_payloads.append(blank_hint)
        duplicate_option = copy.deepcopy(VALID_QUIZ)
        duplicate_option["options"]["D"] = duplicate_option["options"]["C"]
        invalid_payloads.append(duplicate_option)
        for payload in invalid_payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    validate_quiz_payload(payload, evidence_count=2)


if __name__ == "__main__":
    unittest.main()
