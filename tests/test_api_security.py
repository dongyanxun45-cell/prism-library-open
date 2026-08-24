import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import api_server
from api_server import Handler
from http.server import ThreadingHTTPServer
import native_bridge
from native_bridge import ensure_api_token


class ApiTokenDefaultsTests(unittest.TestCase):
    def test_generates_token_for_new_install(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            token = ensure_api_token(path)
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(saved["api_token"], token)
            self.assertGreaterEqual(len(token), 32)
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)

    def test_preserves_existing_token(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text('{"api_token":"existing-token"}', encoding="utf-8")
            self.assertEqual(ensure_api_token(path), "existing-token")
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)

    def test_explicit_empty_token_stays_disabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text('{"api_token":""}', encoding="utf-8")
            self.assertEqual(ensure_api_token(path), "")
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertIn("api_token", saved)
            self.assertEqual(saved["api_token"], "")

    def test_status_exposes_token_only_through_local_bridge(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text('{"api_token":"bridge-token"}', encoding="utf-8")
            old_path = native_bridge.CONFIG_FILE
            native_bridge.CONFIG_FILE = path
            try:
                api = native_bridge.Api.__new__(native_bridge.Api)
                api._api_port = 18765
                status = api.get_api_status()
            finally:
                native_bridge.CONFIG_FILE = old_path
            self.assertEqual(status["token"], "bridge-token")
            self.assertTrue(status["token_enabled"])
            self.assertEqual(status["url"], "http://127.0.0.1:18765")


class _EmptyLibrary:
    def list_library(self, user_id):
        return {"root_books": [], "folders": []}

    def book_detail(self, user_id, book_id):
        return None

    def search(self, *args, **kwargs):
        raise AssertionError("非法 scope 不应进入书库搜索")


class ApiHttpAuthTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old_data = os.environ.get("SHUSOU_DATA")
        os.environ["SHUSOU_DATA"] = self.tmp.name
        Path(self.tmp.name, "config.json").write_text(
            json.dumps({"api_token": "test-secret-token"}), encoding="utf-8"
        )
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.lib = _EmptyLibrary()
        self.server.open_viewer_cb = None
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/api/health"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        if self.old_data is None:
            os.environ.pop("SHUSOU_DATA", None)
        else:
            os.environ["SHUSOU_DATA"] = self.old_data
        self.tmp.cleanup()

    def test_rejects_missing_token_with_complete_json_response(self):
        with self.assertRaises(HTTPError) as ctx:
            urlopen(self.url, timeout=2)
        self.assertEqual(ctx.exception.code, 401)
        error = ctx.exception
        try:
            body = error.read()
            self.assertEqual(int(error.headers["Content-Length"]), len(body))
            self.assertEqual(json.loads(body)["reason"], "unauthorized")
        finally:
            error.close()

    def test_accepts_bearer_token(self):
        response = urlopen(
            Request(self.url, headers={"Authorization": "Bearer test-secret-token"}),
            timeout=2,
        )
        self.assertEqual(response.status, 200)
        self.assertTrue(json.load(response)["ok"])

    def test_accepts_query_token_for_pdfjs_compatibility(self):
        response = urlopen(self.url + "?token=test-secret-token", timeout=2)
        self.assertEqual(response.status, 200)

    def test_explicit_empty_token_allows_local_access(self):
        Path(self.tmp.name, "config.json").write_text('{"api_token":""}', encoding="utf-8")
        with urlopen(self.url, timeout=2) as response:
            self.assertEqual(response.status, 200)
            self.assertTrue(json.load(response)["ok"])

    def test_rejects_invalid_search_scope_instead_of_global_fallback(self):
        base = self.url.replace("/api/health", "/api/search?q=needle")
        for suffix in (
            "&folder_id=invalid",
            "&book_id=",
            "&book_id",
            "&book_id=1.9",
            "&book_id=1&book_id=bad",
            "&book_id=&folder_id=2",
            "&book_id=1&folder_id=2",
            f"&folder_id={1 << 63}",
        ):
            with self.subTest(suffix=suffix):
                req = Request(
                    base + suffix,
                    headers={"Authorization": "Bearer test-secret-token"},
                )
                with self.assertRaises(HTTPError) as ctx:
                    urlopen(req, timeout=2)
                try:
                    self.assertEqual(ctx.exception.code, 400)
                    self.assertEqual(json.load(ctx.exception)["reason"], "invalid_scope")
                finally:
                    ctx.exception.close()

    def test_pdf_response_has_exact_content_type_and_length(self):
        class PdfLibrary(_EmptyLibrary):
            def book_detail(self, user_id, book_id):
                return {"source_name": "fixture.pdf"}

        pdf_dir = Path(self.tmp.name) / "pdfs"
        pdf_dir.mkdir()
        expected = b"%PDF-1.4\nfixture\n%%EOF\n"
        (pdf_dir / "fixture.pdf").write_bytes(expected)
        old_pdf_dir = api_server.PDFS_DIR
        api_server.PDFS_DIR = pdf_dir
        self.server.lib = PdfLibrary()
        try:
            url = self.url.replace("/api/health", "/api/pdf/1")
            request = Request(url, headers={"Authorization": "Bearer test-secret-token"})
            with urlopen(request, timeout=2) as response:
                body = response.read()
                self.assertEqual(response.status, 200)
                self.assertEqual(response.headers["Content-Type"], "application/pdf")
                self.assertEqual(int(response.headers["Content-Length"]), len(expected))
                self.assertEqual(body, expected)
        finally:
            api_server.PDFS_DIR = old_pdf_dir

    def test_pdf_open_failure_returns_single_structured_500(self):
        class PdfLibrary(_EmptyLibrary):
            def book_detail(self, user_id, book_id):
                return {"source_name": "blocked.pdf"}

        pdf_dir = Path(self.tmp.name) / "pdfs"
        pdf_dir.mkdir()
        (pdf_dir / "blocked.pdf").write_bytes(b"data")
        old_pdf_dir = api_server.PDFS_DIR
        api_server.PDFS_DIR = pdf_dir
        self.server.lib = PdfLibrary()
        try:
            url = self.url.replace("/api/health", "/api/pdf/1")
            request = Request(url, headers={"Authorization": "Bearer test-secret-token"})
            with self.assertLogs("shushou.api", level="ERROR"):
                with patch.object(api_server, "open", side_effect=PermissionError("blocked"), create=True):
                    with self.assertRaises(HTTPError) as ctx:
                        urlopen(request, timeout=2)
            try:
                self.assertEqual(ctx.exception.code, 500)
                body = ctx.exception.read()
                self.assertEqual(json.loads(body)["reason"], "server_error")
                self.assertEqual(int(ctx.exception.headers["Content-Length"]), len(body))
                self.assertNotIn(b"HTTP/1.1", body)
            finally:
                ctx.exception.close()
        finally:
            api_server.PDFS_DIR = old_pdf_dir

    def test_missing_config_fails_closed(self):
        Path(self.tmp.name, "config.json").unlink()
        with self.assertRaises(HTTPError) as ctx:
            urlopen(self.url, timeout=2)
        try:
            self.assertEqual(ctx.exception.code, 503)
            self.assertEqual(json.load(ctx.exception)["reason"], "auth_config_error")
        finally:
            ctx.exception.close()

    def test_malformed_config_fails_closed(self):
        Path(self.tmp.name, "config.json").write_text("{broken", encoding="utf-8")
        with self.assertRaises(HTTPError) as ctx:
            urlopen(self.url, timeout=2)
        try:
            self.assertEqual(ctx.exception.code, 503)
            self.assertEqual(json.load(ctx.exception)["reason"], "auth_config_error")
        finally:
            ctx.exception.close()

    def test_missing_pdf_book_returns_structured_404(self):
        url = self.url.replace("/api/health", "/api/pdf/999")
        request = Request(url, headers={"Authorization": "Bearer test-secret-token"})
        with self.assertRaises(HTTPError) as ctx:
            urlopen(request, timeout=2)
        try:
            self.assertEqual(ctx.exception.code, 404)
            body = ctx.exception.read()
            self.assertEqual(json.loads(body)["reason"], "not_found")
            self.assertEqual(int(ctx.exception.headers["Content-Length"]), len(body))
        finally:
            ctx.exception.close()


if __name__ == "__main__":
    unittest.main()
