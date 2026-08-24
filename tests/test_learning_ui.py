"""Task 8：学习教练 UI 结构与桥调用守护。"""
from __future__ import annotations

import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


class LearningCoachUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = (ROOT / "ui.html").read_text(encoding="utf-8")

    def test_sidebar_entry_and_modal_regions_exist(self):
        self.assertIn('id="learningCoachBtn"', self.html)
        self.assertIn('onclick="openLearningCoach()"', self.html)
        for element_id in (
            "learningCoachMask",
            "coachSummary",
            "coachPath",
            "coachProfile",
            "coachQuiz",
        ):
            with self.subTest(element_id=element_id):
                self.assertIn(f'id="{element_id}"', self.html)

    def test_ui_calls_all_learning_bridge_methods(self):
        for method in (
            "get_learning_profile",
            "get_learning_path",
            "generate_learning_quiz",
            "submit_learning_quiz",
            "get_active_quiz",
            "complete_plan_item",
        ):
            with self.subTest(method=method):
                self.assertIn(f"api.{method}(", self.html)

    def test_core_learning_labels_have_both_languages(self):
        for key in (
            "coachTitle",
            "coachEmpty",
            "coachPathTitle",
            "coachProfileTitle",
            "coachGenerateQuiz",
            "coachSubmit",
            "coachNeedsReview",
            "coachUnassessed",
        ):
            with self.subTest(key=key):
                self.assertGreaterEqual(self.html.count(key + ":"), 2)


if __name__ == "__main__":
    unittest.main()
