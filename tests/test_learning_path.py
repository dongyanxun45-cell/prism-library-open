"""Task 4：从教材章节树和学情画像生成可解释学习路径。"""
from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from typing import Any

from learning_agent import concept_key, get_learning_path
from upload_processor import PrivateLibrary


def _seed_three_sibling_sections(lib: PrivateLibrary) -> dict[str, Any]:
    with lib._connect() as conn:
        conn.execute(
            "INSERT INTO documents(user_id,book_title,source_name,pages) VALUES (?,?,?,?)",
            ("local", "医学微生物学", "microbiology.pdf", 300),
        )
        document_id = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
        ids = {}
        paths = {}
        for page, title in ((10, "第一节 形态"), (20, "第二节 结构"), (30, "第三节 生理")):
            path = [
                {"title": "第一章 细菌学总论", "level": 1},
                {"title": title, "level": 2},
            ]
            conn.execute(
                """INSERT INTO chunks(
                       user_id,document_id,book_title,source_name,page_start,page_end,
                       section,text,text_seg,section_seg,metadata_json
                   ) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    "local", document_id, "医学微生物学", "microbiology.pdf",
                    page, page, " > ".join(x["title"] for x in path),
                    f"{title}正文", title, title,
                    json.dumps({"title_path": path}, ensure_ascii=False),
                ),
            )
            ids[title] = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
            paths[title] = path
    return {"document_id": document_id, "chunk_ids": ids, "paths": paths}


def _record_wrong_target(lib: PrivateLibrary, seeded: dict[str, Any]) -> str:
    title = "第二节 结构"
    path = seeded["paths"][title]
    key = concept_key("microbiology.pdf", path)
    with lib._connect() as conn:
        conn.execute(
            """INSERT INTO learning_events(
                   user_id,source_name,document_id,concept_key,section,event_type,
                   outcome,score,max_score,hint_count,question_text
               ) VALUES (?,?,?,?,?,'questioned',NULL,NULL,NULL,0,?)""",
            (
                "local", "microbiology.pdf", seeded["document_id"], key,
                "第一章 细菌学总论 > 第二节 结构", "细菌结构是什么？",
            ),
        )
        conn.execute(
            """INSERT INTO learning_events(
                   user_id,source_name,document_id,concept_key,section,event_type,
                   outcome,score,max_score,hint_count
               ) VALUES (?,?,?,?,?,'quiz_wrong','wrong',0,1,0)""",
            (
                "local", "microbiology.pdf", seeded["document_id"], key,
                "第一章 细菌学总论 > 第二节 结构",
            ),
        )
    return key


class LearningPathTests(unittest.TestCase):
    def test_target_selection_preserves_profile_order_within_status(self):
        from learning_agent import _select_path_target

        primary = {
            "concept_key": "000-primary", "status": "unassessed",
            "attention_count": 1, "mastery": None,
        }
        secondary = {
            "concept_key": "zzz-secondary", "status": "unassessed",
            "attention_count": 1, "mastery": None,
        }
        selected = _select_path_target({"concepts": [primary, secondary]})
        self.assertIs(selected, primary)

    def test_no_learning_history_returns_empty_path(self):
        with tempfile.TemporaryDirectory() as td:
            lib = PrivateLibrary(str(Path(td) / "library.sqlite3"))
            seeded = _seed_three_sibling_sections(lib)
            result = get_learning_path(lib, "local", book_id=seeded["document_id"])
            self.assertEqual(result, {"target_concept_key": None, "items": []})

    def test_wrong_concept_beats_frequently_questioned_unassessed_concept(self):
        with tempfile.TemporaryDirectory() as td:
            lib = PrivateLibrary(str(Path(td) / "library.sqlite3"))
            seeded = _seed_three_sibling_sections(lib)
            wrong_key = _record_wrong_target(lib, seeded)
            unassessed_path = seeded["paths"]["第三节 生理"]
            unassessed_key = concept_key("microbiology.pdf", unassessed_path)
            with lib._connect() as conn:
                for index in range(5):
                    conn.execute(
                        """INSERT INTO learning_events(
                               user_id,source_name,document_id,concept_key,section,
                               event_type,question_text
                           ) VALUES (?,?,?,?,?,'questioned',?)""",
                        (
                            "local", "microbiology.pdf", seeded["document_id"],
                            unassessed_key, "第一章 细菌学总论 > 第三节 生理",
                            f"生理问题 {index}",
                        ),
                    )
            result = get_learning_path(lib, "local", book_id=seeded["document_id"])
            self.assertEqual(result["target_concept_key"], wrong_key)
            self.assertEqual(result["target_status"], "needs_review")

    def test_highest_attention_unassessed_concept_is_selected(self):
        with tempfile.TemporaryDirectory() as td:
            lib = PrivateLibrary(str(Path(td) / "library.sqlite3"))
            seeded = _seed_three_sibling_sections(lib)
            keys = {}
            with lib._connect() as conn:
                for title, count in (("第一节 形态", 1), ("第三节 生理", 3)):
                    key = concept_key("microbiology.pdf", seeded["paths"][title])
                    keys[title] = key
                    for index in range(count):
                        conn.execute(
                            """INSERT INTO learning_events(
                                   user_id,source_name,document_id,concept_key,section,
                                   event_type,question_text
                               ) VALUES (?,?,?,?,?,'questioned',?)""",
                            (
                                "local", "microbiology.pdf", seeded["document_id"],
                                key, f"第一章 细菌学总论 > {title}", f"问题 {index}",
                            ),
                        )
            result = get_learning_path(lib, "local", book_id=seeded["document_id"])
            self.assertEqual(result["target_concept_key"], keys["第三节 生理"])
            self.assertEqual(result["target_status"], "unassessed")

    def test_wrong_target_builds_and_persists_structural_learning_path(self):
        with tempfile.TemporaryDirectory() as td:
            lib = PrivateLibrary(str(Path(td) / "library.sqlite3"))
            seeded = _seed_three_sibling_sections(lib)
            target_key = _record_wrong_target(lib, seeded)

            result = get_learning_path(
                lib, "local", book_id=int(seeded["document_id"])
            )

            self.assertEqual(result["target_concept_key"], target_key)
            self.assertEqual(
                [item["role"] for item in result["items"]],
                ["overview", "review", "target", "quiz", "next"],
            )
            self.assertEqual(
                [item["title"] for item in result["items"]],
                [
                    "第一章 细菌学总论",
                    "第一节 形态",
                    "第二节 结构",
                    "第二节 结构",
                    "第三节 生理",
                ],
            )
            with sqlite3.connect(lib.db_path) as conn:
                saved = conn.execute(
                    "SELECT position,status,section FROM study_plan_items ORDER BY position"
                ).fetchall()
            self.assertEqual(len(saved), 5)
            self.assertEqual([row[0] for row in saved], [1, 2, 3, 4, 5])
            self.assertTrue(all(row[1] == "pending" for row in saved))
            self.assertTrue(all(isinstance(item.get("item_id"), int) for item in result["items"]))
            self.assertTrue(all("prerequisite" not in item["reason"] for item in result["items"]))

            # 重算路径应替换 pending 项，而不是不断累积重复计划。
            current = get_learning_path(
                lib, "local", book_id=int(seeded["document_id"])
            )
            with sqlite3.connect(lib.db_path) as conn:
                pending_count = conn.execute(
                    "SELECT COUNT(*) FROM study_plan_items WHERE status='pending'"
                ).fetchone()[0]
            self.assertEqual(pending_count, 5)

            from learning_agent import complete_plan_item
            first_item_id = current["items"][0]["item_id"]
            complete_plan_item(lib, "local", first_item_id)
            refreshed = get_learning_path(
                lib, "local", book_id=int(seeded["document_id"])
            )
            self.assertEqual(refreshed["items"][0]["item_id"], first_item_id)
            self.assertEqual(refreshed["items"][0]["status"], "completed")
            with sqlite3.connect(lib.db_path) as conn:
                pending_count = conn.execute(
                    "SELECT COUNT(*) FROM study_plan_items WHERE status='pending'"
                ).fetchone()[0]
            self.assertEqual(pending_count, 4)


if __name__ == "__main__":
    unittest.main()
