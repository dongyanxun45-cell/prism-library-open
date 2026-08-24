"""Task 7：学习智能体桌面桥、Web 桥与 HTTP 路由对齐。"""
from __future__ import annotations

import re
import tempfile
import unittest
from pathlib import Path

from upload_processor import PrivateLibrary


ROOT = Path(__file__).resolve().parent.parent
LEARNING_METHODS = {
    "get_learning_profile",
    "get_learning_path",
    "generate_learning_quiz",
    "submit_learning_quiz",
    "get_active_quiz",
    "complete_plan_item",
}
GET_ROUTES = {
    "/api/learning/profile",
    "/api/learning/path",
    "/api/learning/quiz/active",
}
POST_ROUTES = {
    "/api/learning/quiz/generate",
    "/api/learning/quiz/submit",
    "/api/learning/plan/complete",
}


class LearningBridgeParityTests(unittest.TestCase):
    def test_native_and_web_bridges_expose_all_learning_methods(self):
        native = (ROOT / "native_bridge.py").read_text(encoding="utf-8")
        web = (ROOT / "web_bridge.js").read_text(encoding="utf-8")
        native_methods = set(re.findall(r"\bdef\s+([A-Za-z_]\w*)\s*\(", native))
        web_methods = set(re.findall(r"\basync\s+([A-Za-z_]\w*)\s*\(", web))
        self.assertEqual(LEARNING_METHODS - native_methods, set())
        self.assertEqual(LEARNING_METHODS - web_methods, set())

    def test_web_server_declares_all_learning_routes(self):
        text = (ROOT / "web_server.py").read_text(encoding="utf-8")
        for route in GET_ROUTES | POST_ROUTES:
            with self.subTest(route=route):
                self.assertIn(f'path == "{route}"', text)


class CompletePlanItemTests(unittest.TestCase):
    def test_only_owner_can_complete_pending_plan_item(self):
        from learning_agent import complete_plan_item

        with tempfile.TemporaryDirectory() as td:
            lib = PrivateLibrary(str(Path(td) / "library.sqlite3"))
            with lib._connect() as conn:
                conn.execute(
                    """INSERT INTO study_plan_items(
                           user_id,concept_key,source_name,section,position,status,reason
                       ) VALUES (?,?,?,?,?,'pending',?)""",
                    ("local", "concept", "book.pdf", "第一章", 1, "target_unassessed"),
                )
                item_id = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])

            denied = complete_plan_item(lib, "other", item_id)
            completed = complete_plan_item(lib, "local", item_id)

            self.assertFalse(denied["ok"])
            self.assertEqual(denied["reason"], "not_found")
            self.assertTrue(completed["ok"])
            with lib._connect() as conn:
                row = conn.execute(
                    "SELECT status,completed_at FROM study_plan_items WHERE id=?",
                    (item_id,),
                ).fetchone()
            self.assertEqual(row["status"], "completed")
            self.assertIsNotNone(row["completed_at"])


if __name__ == "__main__":
    unittest.main()
