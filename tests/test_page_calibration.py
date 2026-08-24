"""页码校准第二批：逆换算 + 负页保护 + chunks_by_page 教材页模式。

覆盖：
- _calc_pdf_page 与 _calc_book_page 互为逆函数（固定偏移 / 线性插值 / 退化）
- chunks_by_page 教材页模式走校准逆换算；无校准退回 display_page
- 负页保护：换算 < 1 时 chunk_by_id / _row 不显示教材页
- calibrate_page 预览 sample 负页显示 None
"""
import json
import tempfile
import unittest
from pathlib import Path

from upload_processor import (
    PrivateLibrary,
    _calc_book_page,
    _calc_pdf_page,
)

USER = "tester"


def _calib(points) -> str:
    return json.dumps({"points": points}, ensure_ascii=False)


class CalcPdfPageTests(unittest.TestCase):
    def test_none_without_calibration(self):
        self.assertIsNone(_calc_pdf_page(10, None))
        self.assertIsNone(_calc_pdf_page(10, ""))
        self.assertIsNone(_calc_pdf_page(10, "not json"))
        self.assertIsNone(_calc_pdf_page(10, _calib([])))

    def test_single_point_fixed_offset_inverse(self):
        calib = _calib([[20, 1]])  # PDF 20 = 教材 1 → offset 19
        for book in (1, 5, 61, 200):
            self.assertEqual(_calc_pdf_page(book, calib), book + 19)

    def test_two_points_linear_inverse(self):
        # PDF 20=教材1, PDF 120=教材51 → 斜率 0.5，逆换算 pdf = 20 + (b-1)*2
        calib = _calib([[20, 1], [120, 51]])
        self.assertEqual(_calc_pdf_page(1, calib), 20)
        self.assertEqual(_calc_pdf_page(26, calib), 70)
        self.assertEqual(_calc_pdf_page(51, calib), 120)

    def test_degenerate_same_book_page_falls_back_to_offset(self):
        calib = _calib([[20, 5], [40, 5]])  # 两点教材页相同 → 退回第一点偏移
        self.assertEqual(_calc_pdf_page(10, calib), 10 + 15)

    def test_round_trip_fixed_offset(self):
        calib = _calib([[20, 1]])
        for pdf in range(20, 221):
            book = _calc_book_page(pdf, calib)
            self.assertEqual(_calc_pdf_page(book, calib), pdf)

    def test_round_trip_linear_clean_slope(self):
        calib = _calib([[20, 1], [120, 51]])
        # 整数斜率场景：正逆换算完全闭合
        for pdf in range(20, 121, 2):
            book = _calc_book_page(pdf, calib)
            self.assertEqual(_calc_pdf_page(book, calib), pdf)


def _make_lib(tmp: Path) -> tuple[PrivateLibrary, int]:
    """建库 + 一本书（pages=200）+ pdf 5/21/22 三个 chunk。"""
    lib = PrivateLibrary(str(tmp / "library.sqlite3"))
    with lib._connect() as conn:
        doc = conn.execute(
            "INSERT INTO documents(user_id, book_title, source_name, pages) "
            "VALUES (?,?,?,?)",
            (USER, "测试书", "test.pdf", 200),
        ).lastrowid
        rows = [
            (5, 5, "封面/前言内容", "{}"),
            (21, 21, "正文第二十一页", "{}"),
            (22, 22, "正文第二十二页", "{}"),
        ]
        for ps, pe, text, meta in rows:
            conn.execute(
                "INSERT INTO chunks(user_id, document_id, book_title, source_name, "
                "page_start, page_end, section, text, metadata_json) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (USER, doc, "测试书", "test.pdf", ps, pe, "第一章", text, meta),
            )
    return lib, doc


class ChunksByPageCalibrationTests(unittest.TestCase):
    def test_book_page_mode_uses_inverse_conversion(self):
        with tempfile.TemporaryDirectory() as tmp:
            lib, doc = _make_lib(Path(tmp))
            r = lib.calibrate_page(USER, doc, 20, 1)  # PDF 20 = 教材 1
            self.assertTrue(r["ok"])
            # 教材第 2 页 → PDF 第 21 页
            hits = lib.chunks_by_page(USER, doc, 2)
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]["pdf_page"], 21)
            self.assertEqual(hits[0]["book_page"], 2)
            # 与 pdf_mode 直查结果一致
            direct = lib.chunks_by_page(USER, doc, 21, pdf_mode=True)
            self.assertEqual([h["id"] for h in direct], [h["id"] for h in hits])

    def test_book_page_mode_linear_interpolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            lib, doc = _make_lib(Path(tmp))
            lib.calibrate_page(USER, doc, 20, 1)
            lib.calibrate_page(USER, doc, 120, 51)  # 斜率 0.5
            hits = lib.chunks_by_page(USER, doc, 2)  # 教材2 → PDF 22
            self.assertEqual([h["pdf_page"] for h in hits], [22])

    def test_no_calibration_falls_back_to_display_page(self):
        with tempfile.TemporaryDirectory() as tmp:
            lib, doc = _make_lib(Path(tmp))
            # 给 pdf 21 的 chunk 写入 display_page=99（模拟 fast 引擎检测）
            with lib._connect() as conn:
                conn.execute(
                    "UPDATE chunks SET metadata_json=? WHERE page_start=21",
                    (json.dumps({"display_page": 99}),),
                )
            hits = lib.chunks_by_page(USER, doc, 99)
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]["pdf_page"], 21)
            self.assertEqual(hits[0]["book_page"], 99)
            # 无校准查教材第 2 页 → 什么都查不到（不走 pdf 页兜底，由调用方决定）
            self.assertEqual(lib.chunks_by_page(USER, doc, 2), [])

    def test_calibration_overrides_display_page(self):
        """有校准时优先用逆换算，不再看 display_page（扫描件没有 display_page）。"""
        with tempfile.TemporaryDirectory() as tmp:
            lib, doc = _make_lib(Path(tmp))
            with lib._connect() as conn:
                conn.execute(
                    "UPDATE chunks SET metadata_json=? WHERE page_start=21",
                    (json.dumps({"display_page": 99}),),
                )
            lib.calibrate_page(USER, doc, 20, 1)
            # 教材第 2 页 → PDF 21（校准生效，即使 display_page=99）
            hits = lib.chunks_by_page(USER, doc, 2)
            self.assertEqual([h["pdf_page"] for h in hits], [21])


class NegativePageGuardTests(unittest.TestCase):
    def test_chunk_by_id_hides_negative_book_page(self):
        with tempfile.TemporaryDirectory() as tmp:
            lib, doc = _make_lib(Path(tmp))
            lib.calibrate_page(USER, doc, 20, 1)  # offset 19
            with lib._connect() as conn:
                cid = conn.execute(
                    "SELECT id FROM chunks WHERE page_start=5"
                ).fetchone()[0]
            c = lib.chunk_by_id(USER, cid)
            # PDF 5 → 教材 -14：不显示
            self.assertIsNone(c["book_page"])
            self.assertEqual(c["pdf_page"], 5)

    def test_search_row_hides_negative_book_page(self):
        with tempfile.TemporaryDirectory() as tmp:
            lib, doc = _make_lib(Path(tmp))
            lib.calibrate_page(USER, doc, 20, 1)
            results = lib.search(USER, "封面", limit=5)
            neg = [r for r in results if r.get("pdf_page") == 5]
            self.assertTrue(neg, "应搜到 pdf 第 5 页的 chunk")
            self.assertIsNone(neg[0]["book_page"])

    def test_positive_book_page_still_shown(self):
        with tempfile.TemporaryDirectory() as tmp:
            lib, doc = _make_lib(Path(tmp))
            lib.calibrate_page(USER, doc, 20, 1)
            with lib._connect() as conn:
                cid = conn.execute(
                    "SELECT id FROM chunks WHERE page_start=21"
                ).fetchone()[0]
            c = lib.chunk_by_id(USER, cid)
            self.assertEqual(c["book_page"], 2)

    def test_calibrate_sample_marks_negative_as_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            lib, doc = _make_lib(Path(tmp))
            r = lib.calibrate_page(USER, doc, 20, 1)
            # sample 首项是 pdf 第 5 页 → 教材页 None（不显示负数）
            first = r["sample"][0]
            self.assertEqual(first["pdf"], 5)
            self.assertIsNone(first["book"])


if __name__ == "__main__":
    unittest.main()
