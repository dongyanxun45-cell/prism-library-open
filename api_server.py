"""拆书搜书 — 本地 HTTP API 服务器（零依赖，供 AI Agent 接入）。

监听 127.0.0.1（仅本机可访问），随 App 启动。
端点：
  GET /api/health              健康检查 + 书库概览
  GET /api/books               书库树（文件夹/书本/页数）
  GET /api/books/{id}          单本书元信息 + 章节结构
  GET /api/sections?book_id=   章节列表
  GET /api/search?q=&book_id=&folder_id=&limit=
                                搜索（返回页码/章节/内容片段）
  GET /api/chunk/{id}          完整片段内容
  GET /api/page?book_id=&page= 某教材页码的片段
  全部返回 JSON，支持 CORS。
"""
import json
import logging
import os
import re
import secrets
import shutil
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

from upload_processor import _normalize_scope, _sanitize_filename

log = logging.getLogger("shushou.api")

USER_ID = "local"
PDFS_DIR = Path(os.getenv("SHUSOU_DATA", str(Path.home() / ".shusou"))) / "pdfs"


def _json(data: dict, status: int = 200) -> tuple[bytes, int]:
    body = json.dumps(data, ensure_ascii=False).encode("utf-8")
    return body, status


def _api_token() -> str | None:
    """读取 Token；仅显式空字符串关闭鉴权，配置异常返回 None。"""
    try:
        cfg_path = Path(os.getenv("SHUSOU_DATA", str(Path.home() / ".shusou"))) / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(cfg, dict) or "api_token" not in cfg:
            return None
        token = cfg["api_token"]
        return token if isinstance(token, str) else None
    except Exception:
        return None


def _bad(reason: str, msg: str, status: int = 400) -> tuple[bytes, int]:
    return _json({"ok": False, "reason": reason, "message": msg}, status)


def _int(v, default=None):
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


class Handler(BaseHTTPRequestHandler):
    server_version = "ShuShouAPI/1.0"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # 静默访问日志，出错才记
        pass

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def _route(self, path: str, qs: dict):
        lib = self.server.lib  # type: ignore[attr-defined]
        m = re.fullmatch(r"/api/health", path)
        if m:
            books = lib.list_library(USER_ID)
            total_books = len(books["root_books"]) + sum(len(f["books"]) for f in books["folders"])
            return _json({
                "ok": True,
                "app": "棱镜书库",
                "version": "0.2.0",
                "api": "shushou/v1",
                "books": total_books,
            })

        m = re.fullmatch(r"/api/books", path)
        if m:
            return _json({"ok": True, "data": lib.list_library(USER_ID)})

        m = re.fullmatch(r"/api/books/(\d+)", path)
        if m:
            book_id = int(m.group(1))
            detail = lib.book_detail(USER_ID, book_id)
            if detail is None:
                return _bad("not_found", "书本不存在", 404)
            return _json({"ok": True, "data": detail})

        m = re.fullmatch(r"/api/sections", path)
        if m:
            book_id = _int(qs.get("book_id", [None])[0])
            if book_id is None:
                return _bad("missing_param", "需要 book_id")
            sections = lib.sections_by_book(USER_ID, book_id)
            return _json({"ok": True, "data": sections})

        m = re.fullmatch(r"/api/search", path)
        if m:
            q = (qs.get("q", [""])[0] or "").strip()
            if not q:
                return _bad("missing_param", "需要 q（查询词）")
            limit = _int(qs.get("limit", ["8"])[0], 8) or 8
            scope = None
            has_book = "book_id" in qs
            has_folder = "folder_id" in qs
            if has_book and has_folder:
                return _bad("invalid_scope", "book_id 与 folder_id 只能提供一个")
            if has_book or has_folder:
                scope_type = "book" if has_book else "folder"
                key = "book_id" if has_book else "folder_id"
                values = qs.get(key, [])
                if len(values) != 1:
                    return _bad("invalid_scope", f"{key} 只能提供一个值")
                raw_id = values[0]
                try:
                    scope = _normalize_scope({"type": scope_type, "id": raw_id})
                except ValueError:
                    return _bad("invalid_scope", f"{key} 必须是有效正整数")
            results = lib.search(USER_ID, q, limit=min(limit, 30), scope=scope)
            return _json({"ok": True, "query": q, "count": len(results), "data": results})

        m = re.fullmatch(r"/api/chunk/(\d+)", path)
        if m:
            chunk = lib.chunk_by_id(USER_ID, int(m.group(1)))
            if chunk is None:
                return _bad("not_found", "片段不存在", 404)
            return _json({"ok": True, "data": chunk})

        m = re.fullmatch(r"/api/pdf/(\d+)", path)
        if m:
            book_id = int(m.group(1))
            detail = lib.book_detail(USER_ID, book_id)
            if detail is None:
                return _bad("not_found", "书本不存在", 404)
            pdf = PDFS_DIR / _sanitize_filename(detail["source_name"])
            if not pdf.exists():
                return _bad("not_found", "PDF 存档不存在", 404)
            try:
                size = pdf.stat().st_size
                pdf_file = open(pdf, "rb")
            except Exception as e:
                log.error("PDF open failed: %s", e)
                return _bad("server_error", "无法读取 PDF 存档", 500)
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/pdf")
                self.send_header("Content-Length", str(size))
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                # 分块流式发送，避免 34MB PDF 整本读入内存。
                # 响应头提交后发生错误时只能终止连接，不能追加第二个 HTTP 响应。
                shutil.copyfileobj(pdf_file, self.wfile, 64 * 1024)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:
                log.error("PDF stream failed after headers: %s", e)
                self.close_connection = True
            finally:
                pdf_file.close()
            return None

        m = re.fullmatch(r"/api/open", path)
        if m:
            book_id = _int(qs.get("book_id", [None])[0])
            if book_id is None:
                return _bad("bad_request", "缺少 book_id 参数")
            cb = getattr(self.server, "open_viewer_cb", None)
            if cb is None:
                return _bad("unavailable", "查看器回调未就绪", 503)
            target = {}
            page = _int(qs.get("page", [None])[0])
            if page:
                target["page"] = page
            mode = (qs.get("mode", [""])[0] or "").strip()
            if mode in ("pdf", "md"):
                target["mode"] = mode
            detail = lib.book_detail(USER_ID, book_id)
            try:
                cb(int(book_id), target)
            except Exception as e:
                log.error("open_viewer via api error: %s", e)
                return _bad("server_error", f"打开查看器失败：{e}", 500)
            return _json({"ok": True,
                          "message": f"已打开查看器：{detail['title'] if detail else book_id}"
                                     + (f" → 第 {page} 页" if page else "")})

        m = re.fullmatch(r"/api/page", path)
        if m:
            book_id = _int(qs.get("book_id", [None])[0])
            page = _int(qs.get("page", [None])[0])
            if book_id is None or page is None:
                return _bad("missing_param", "需要 book_id 和 page")
            pdf_mode = (qs.get("pdf_mode", ["0"])[0] or "0").lower() in ("1", "true")
            used = "pdf" if pdf_mode else "book"
            chunks = lib.chunks_by_page(USER_ID, book_id, page, pdf_mode=pdf_mode)
            if not pdf_mode and not chunks:
                # 教材页码没命中 → 按 PDF 页兜底（旧库没有书页号时）
                chunks = lib.chunks_by_page(USER_ID, book_id, page, pdf_mode=True)
                used = "pdf-fallback"
            return _json({
                "ok": True, "book_id": book_id, "page": page, "mode": used,
                "count": len(chunks), "data": chunks,
            })

        return _bad("not_found", "接口不存在", 404)

    def do_GET(self):
        # 仅显式空 Token 关闭鉴权；配置缺失或损坏必须 fail closed。
        token = _api_token()
        if token is None:
            body, status = _bad("auth_config_error", "API 鉴权配置不可用", 503)
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self._cors()
            self.end_headers()
            self.wfile.write(body)
            return
        if token:
            q = parse_qs(urlparse(self.path).query)
            auth = self.headers.get("Authorization", "")
            header_token = auth[7:] if auth.startswith("Bearer ") else ""
            query_token = q.get("token", [""])[0]
            if not (secrets.compare_digest(header_token, token)
                    or secrets.compare_digest(query_token, token)):
                body = json.dumps(
                    {"ok": False, "reason": "unauthorized", "message": "缺少或无效的 API token"},
                    ensure_ascii=False).encode("utf-8")
                self.send_response(401)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(body)
                return
        try:
            parsed = urlparse(self.path)
            result = self._route(parsed.path, parse_qs(parsed.query, keep_blank_values=True))
            if result is None:
                return  # 路由已直接写出响应（如 /api/pdf/{id}）
            body, status = result
        except Exception:
            log.error("api error:\n%s", traceback.format_exc())
            body, status = _json({"ok": False, "reason": "server_error", "message": "服务器内部错误"}, 500)
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._cors()
        self.end_headers()
        self.wfile.write(body)


def start_api_server(lib, port: int = 8765, open_viewer_cb=None) -> tuple[int, threading.Thread]:
    """启动 API 服务器（后台线程）。返回 (实际端口, 线程)。端口被占用时自动 +1。"""
    for p in range(port, port + 20):
        try:
            httpd = ThreadingHTTPServer(("127.0.0.1", p), Handler)
            httpd.lib = lib
            httpd.open_viewer_cb = open_viewer_cb
            break
        except OSError:
            continue
    else:
        raise RuntimeError("找不到可用端口")
    t = threading.Thread(target=httpd.serve_forever, daemon=True, name="shushou-api")
    t.start()
    log.info("API server on http://127.0.0.1:%d", p)
    return p, t
