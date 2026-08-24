import unittest

from upload_processor import pick_search_suggestion


class SearchSuggestionTests(unittest.TestCase):
    def test_prefers_named_chapter_from_selected_book(self):
        sections = [
            {"section": "主　编：某某", "page_start": 2},
            {"section": "第一章", "page_start": 28},
            {"section": "第一章　细菌的形态与结构", "page_start": 30},
            {"section": "第二章　细菌的生理", "page_start": 42},
        ]
        self.assertEqual(pick_search_suggestion(sections, total_pages=386), "细菌的形态与结构")

    def test_falls_back_to_meaningful_section_title(self):
        sections = [
            {"section": "版权所有，侵权必究！", "page_start": 2},
            {"section": "第一节  |  光合作用的基本过程", "page_start": 20},
        ]
        self.assertEqual(pick_search_suggestion(sections, total_pages=120), "光合作用的基本过程")

    def test_returns_empty_when_book_has_no_meaningful_sections(self):
        sections = [
            {"section": "ISBN 978-7-000-00000-0", "page_start": 2},
            {"section": "服务热线：4001234567", "page_start": 3},
        ]
        self.assertEqual(pick_search_suggestion(sections, total_pages=100), "")


if __name__ == "__main__":
    unittest.main()
