"""云端 Markdown 方括号标题层级回归测试。"""
from __future__ import annotations

import unittest

import mineru_engine


class BracketHeadingTests(unittest.TestCase):
    def test_middle_json_rule_treats_bracket_heading_as_level3(self):
        self.assertEqual(mineru_engine._title_level("【生活史】", 2), 3)

    def test_markdown_rule_only_repairs_flattened_level2(self):
        self.assertEqual(mineru_engine._normalize_heading_level("【生活史】", 2), 3)
        self.assertEqual(mineru_engine._normalize_heading_level("【附录】", 1), 1)
        self.assertEqual(mineru_engine._normalize_heading_level("【注意】", 4), 4)

    def test_cloud_markdown_keeps_species_parent_for_bracket_sections(self):
        md = """# 第十一章 原虫
## 第一节 疟原虫
## 【生活史】
生活史正文。
## 【形态】
形态正文。
## 第二节 隐孢子虫
## 【生活史】
另一种虫正文。
"""
        chunks = mineru_engine.parse_markdown_text(md)
        by_body = {
            marker: next(c for c in chunks if marker in c["text"])
            for marker in ("生活史正文。", "形态正文。", "另一种虫正文。")
        }
        self.assertEqual(
            by_body["生活史正文。"]["section"],
            "第十一章 原虫 > 第一节 疟原虫 > 【生活史】",
        )
        self.assertEqual(
            [x["level"] for x in by_body["生活史正文。"]["title_path"]],
            [1, 2, 3],
        )
        self.assertEqual(
            by_body["形态正文。"]["section"],
            "第十一章 原虫 > 第一节 疟原虫 > 【形态】",
        )
        self.assertEqual(
            by_body["另一种虫正文。"]["section"],
            "第十一章 原虫 > 第二节 隐孢子虫 > 【生活史】",
        )

    def test_root_bracket_heading_does_not_attach_to_previous_chapter(self):
        md = """# 第一章 正文
章正文。
# 【附录】
附录正文。
"""
        chunks = mineru_engine.parse_markdown_text(md)
        appendix = next(c for c in chunks if "附录正文。" in c["text"])
        self.assertEqual(appendix["section"], "【附录】")
        self.assertEqual([x["level"] for x in appendix["title_path"]], [1])

    def test_explicit_level4_bracket_heading_keeps_level3_parent(self):
        md = """# 第一章
## 第一节
### 一、主题
#### 【注意】
注意正文。
"""
        chunks = mineru_engine.parse_markdown_text(md)
        note = next(c for c in chunks if "注意正文。" in c["text"])
        self.assertEqual(note["section"], "第一章 > 第一节 > 一、主题 > 【注意】")
        self.assertEqual([x["level"] for x in note["title_path"]], [1, 2, 3, 4])

    def test_lost_number_chapter_promotion_still_works(self):
        md = """## 遗传
## 第一节 基因
正文。
"""
        chunks = mineru_engine.parse_markdown_text(md)
        body = next(c for c in chunks if "正文。" in c["text"])
        self.assertEqual(body["section"], "遗传 > 第一节 基因")
        self.assertEqual([x["level"] for x in body["title_path"]], [1, 2])


if __name__ == "__main__":
    unittest.main()
