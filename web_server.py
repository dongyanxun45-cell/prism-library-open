"""棱镜书库 Web 版 — 独立 HTTP 服务（手机/浏览器访问）。

架构：复用 PrivateLibrary（SQLite FTS5）+ pdf_backend（PDFium），
不依赖 pywebview；监听 0.0.0.0 供局域网/隧道访问。

认证：首次启动生成 Web 密码（config.json 的 web_password），
浏览器 POST /api/web/login 换会话 token，后续请求带 Authorization: Bearer <token>。

用法：
  python web_server.py [port]
"""
from __future__ import annotations

import json
import logging
import os
import re
import secrets
import shutil
import socket
import tempfile
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

from upload_processor import (
    PDFS_DIR,
    PrivateLibrary,
    _sanitize_filename,
    pick_search_suggestion,
)
from pdf_backend import PdfDocument
from ai_common import (
    get_settings as _get_settings,
    load_config as _load_config,
    save_config as _save_config,
    save_llm_settings as _save_llm_settings,
    save_api_key as _save_api_key,
    write_private_json as _write_private_json,
)

from learning_agent import (
    build_answer_and_record,
    complete_plan_item as _complete_plan_item,
    generate_learning_quiz as _generate_learning_quiz,
    get_active_learning_quiz as _get_active_learning_quiz,
    get_learning_path as _get_learning_path,
    get_learning_profile as _get_learning_profile,
    submit_learning_quiz as _submit_learning_quiz,
)

log = logging.getLogger("prism.web")

DATA_DIR = Path(os.getenv("SHUSOU_DATA", str(Path.home() / ".shusou"))).expanduser()
BASE_DIR = Path(__file__).resolve().parent
USER_ID = "local"  # Web 版初期仍是单用户（自己的书库），登录只是防止别人访问

CONFIG_FILE = DATA_DIR / "config.json"
MARKS_FILE = DATA_DIR / "marks.json"
DB_FILE = DATA_DIR / "private_library.sqlite3"
UPLOAD_TMP = DATA_DIR / "web_uploads"

_marks_lock = threading.Lock()
# Web 上传串行锁：与桌面版一致，防止两本书同时拆书（MinerU 重、进度混乱）
_upload_lock = threading.Lock()

# 静态文件白名单（只服务项目内已知资源，不做目录遍历）
STATIC_FILES = {
    "/ui.html": ("ui.html", "text/html; charset=utf-8"),
    "/viewer.html": ("viewer.html", "text/html; charset=utf-8"),
    "/renderer.js": ("renderer.js", "text/javascript; charset=utf-8"),
    "/web_bridge.js": ("web_bridge.js", "text/javascript; charset=utf-8"),
    "/pdfjs/pdf.min.js": ("pdfjs/pdf.min.js", "text/javascript; charset=utf-8"),
    "/pdfjs/pdf.worker.min.js": ("pdfjs/pdf.worker.min.js", "text/javascript; charset=utf-8"),
}


def _get_engine_status() -> dict:
    """拆书引擎状态：与桌面版一致（fast 总是就绪；云端按已填 key）。"""
    import mineru_engine
    import parse_engine
    cfg = _load_config()
    keys = cfg.get("parse_keys") or {}
    engine_list = []
    for eid, meta in parse_engine.ENGINES.items():
        if meta["type"] == "local":
            installed = True if eid == "fast" else mineru_engine.engine_available()
            engine_list.append({"id": eid, "label": meta["label"], "type": "local", "ready": installed})
        else:
            engine_list.append({"id": eid, "label": meta["label"], "type": "cloud", "ready": bool(keys.get(eid))})
    return {
        "ok": True,
        "installed": mineru_engine.engine_available(),
        "install_cmds": mineru_engine.install_commands(),
        "engine_dir": str(mineru_engine.ENGINE_DIR),
        "current": cfg.get("parse_engine") or "fast",
        "engines": engine_list,
        "cloud_keys": {k: bool(v) for k, v in keys.items()},
    }


def _save_parse_settings(engine: str = "fast", vendor: str = "", api_key: str = "") -> dict:
    import parse_engine
    cfg = _load_config()
    engine = (engine or "").strip()
    # 空 engine = 「不修改当前引擎」（只存 key 场景），避免静默重置为 fast
    if engine:
        if engine not in parse_engine.ENGINES:
            return {"ok": False, "message": f"未知引擎：{engine}"}
        cfg["parse_engine"] = engine
    key = (api_key or "").strip()
    if vendor:
        keys = cfg.setdefault("parse_keys", {})
        if key:
            keys[vendor] = key
        else:
            keys.pop(vendor, None)
    _save_config(cfg)
    return {"ok": True}


def ensure_web_password() -> str:
    """首次启动生成 Web 密码。返回当前密码。"""
    cfg = _load_config()
    if not cfg.get("web_password"):
        cfg["web_password"] = secrets.token_urlsafe(9)  # 12 字符左右，方便手机输入
        _save_config(cfg)
    return str(cfg["web_password"])


def _log(msg: str):
    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        with open(DATA_DIR / "web.log", "a") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")
    except Exception:
        pass


def _parse_multipart(content_type: str, raw: bytes) -> dict:
    """极简 multipart/form-data 解析（Python 3.13+ 移除 cgi 后自实现）。
    返回 {field_name: value} 或 {field_name: (bytes, filename)}。
    仅支持单文件场景；大文件会整体读入内存（测试版可接受）。
    """
    boundary = None
    for part in content_type.split(";"):
        part = part.strip()
        if part.startswith("boundary="):
            boundary = part[len("boundary="):].strip('"')
            break
    if not boundary:
        return {}
    from email import message_from_bytes
    headers = "Content-Type: " + content_type + "\r\n"
    msg = message_from_bytes(headers.encode("utf-8") + b"\r\n\r\n" + raw)
    result: dict = {}
    if not msg.is_multipart():
        return {}
    for part in msg.get_payload():
        if part.get_content_disposition() != "form-data":
            continue
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        filename = part.get_filename()
        if filename:
            result[name] = (part.get_payload(decode=True) or b"", filename)
        else:
            result[name] = (part.get_payload(decode=True) or b"").decode("utf-8", errors="replace")
    return result


# ── 标注（与桌面版 marks.json 同一格式，同一文件）────────────
def _get_marks(book_id: int | None = None) -> dict:
    if not MARKS_FILE.exists():
        return {}
    try:
        data = json.loads(MARKS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if book_id is not None:
        return data.get(str(int(book_id)), {})
    return data


def _save_marks(book_id: int, page: int, key: str, rects: list) -> dict:
    with _marks_lock:
        marks = _get_marks()
        bid = str(int(book_id))
        pg = str(int(page))
        marks.setdefault(bid, {}).setdefault(pg, {})
        target = marks[bid][pg].setdefault(key, [])
        for rt in rects or []:
            if isinstance(rt, dict):
                target.append({k: float(rt.get(k, 0)) for k in ("x0", "y0", "x1", "y1")})
            else:
                target.append(rt)
        _write_private_json(MARKS_FILE, marks)
    return {"ok": True}


# ── 会话 token ─────────────────────────────────────────────
_sessions: set[str] = set()


def _login(password: str) -> bool:
    return secrets.compare_digest(password or "", ensure_web_password())


def _make_session() -> str:
    token = secrets.token_urlsafe(32)
    _sessions.add(token)
    return token


def _check_session(header: str, query: dict) -> bool:
    token = ""
    if header.startswith("Bearer "):
        token = header[7:]
    if not token:
        q = query.get("token", [""])
        token = q[0] if q else ""
    return token in _sessions


# ── PDF 文档缓存（复用桌面版 LRU 思路）────────────────────
class _PdfCache:
    """共享 PDF 句柄缓存（线程安全，防 use-after-close）。

    并发模型：
    - acquire(book_id)：取句柄并标记占用；LRU 淘汰只挑未被占用的句柄。
    - release(book_id)：释放占用；若该书已被 invalidate（删书）则延迟关闭。
    - invalidate(book_id)：删书时调用——无人占用立即关闭，有人占用则
      标记 pending，最后一个 release 时才关闭。
    旧实现把句柄交给调用方后仍可能被另一线程淘汰/关闭（use-after-close），
    导致「翻页时 PDF 流断裂」。
    """
    LIMIT = 4

    def __init__(self):
        self._docs: dict[int, PdfDocument] = {}
        self._busy: set[int] = set()
        self._pending_close: set[int] = set()
        self._lock = threading.RLock()

    def acquire(self, lib: PrivateLibrary, book_id: int) -> PdfDocument:
        with self._lock:
            doc = self._docs.pop(book_id, None)
            if doc is None:
                detail = lib.book_detail(USER_ID, book_id)
                if detail is None:
                    raise FileNotFoundError(f"book {book_id} not found")
                pdf = PDFS_DIR / _sanitize_filename(detail["source_name"])
                doc = PdfDocument(pdf)
            self._docs[book_id] = doc
            self._busy.add(book_id)
            return doc

    def release(self, book_id: int) -> None:
        with self._lock:
            self._busy.discard(book_id)
            if book_id in self._pending_close:
                self._pending_close.discard(book_id)
                doc = self._docs.pop(book_id, None)
                if doc is not None:
                    try:
                        doc.close()
                    except Exception:
                        pass
                return
            # 淘汰：只关无人占用的句柄，保持 LRU 顺序（dict 插入序）
            unused = [k for k in self._docs if k not in self._busy]
            while len(unused) > self.LIMIT:
                victim = unused.pop(0)
                doc = self._docs.pop(victim, None)
                if doc is not None:
                    try:
                        doc.close()
                    except Exception:
                        pass

    def invalidate(self, book_id: int) -> None:
        """删书时废弃缓存句柄（占用中则延迟到 release 关闭）。"""
        with self._lock:
            if book_id in self._busy:
                self._pending_close.add(book_id)
                return
            doc = self._docs.pop(book_id, None)
            if doc is not None:
                try:
                    doc.close()
                except Exception:
                    pass

    def close_all(self):
        with self._lock:
            for doc in self._docs.values():
                try:
                    doc.close()
                except Exception:
                    pass
            self._docs.clear()
            self._busy.clear()
            self._pending_close.clear()


class Handler(BaseHTTPRequestHandler):
    server_version = "PrismWeb/0.1"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

    def _send_json(self, data: dict, status: int = 200):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._cors()
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def _auth_ok(self) -> bool:
        parsed = urlparse(self.path)
        return _check_session(self.headers.get("Authorization", ""), parse_qs(parsed.query))

    def _serve_static(self, path: str):
        entry = STATIC_FILES.get(path)
        if entry is None:
            return False
        rel, ctype = entry
        file = BASE_DIR / rel
        if not file.exists():
            return False
        data = file.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        # 开发期禁止缓存，避免浏览器沿用旧版 web_bridge.js / ui.html
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self._cors()
        self.end_headers()
        self.wfile.write(data)
        return True

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        # 登录页永远可访问
        if path in ("/login", "/login.html"):
            html = _LOGIN_PAGE
            body = html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        # 静态资源：UI 骨架不含书库数据（数据全部走鉴权 API）。
        # viewer.html 以新标签页打开，浏览器导航不会携带 Authorization header，
        # 因此静态资源不能要求 header 鉴权。
        if path in STATIC_FILES:
            if self._serve_static(path):
                return

        # 根路径：直接返回 UI 骨架（不含书库数据）。
        # 登录后浏览器导航不带 Authorization header，若在这里强制鉴权会
        # 302 回 /login 形成死循环；未登录用户由前端调 API 收到 401 后跳登录页。
        if path == "/":
            self._serve_static("/ui.html")
            return

        # 以下全部需要鉴权
        if not self._auth_ok():
            self._send_json({"ok": False, "reason": "unauthorized", "message": "需要登录"}, 401)
            return

        lib: PrivateLibrary = self.server.lib
        cache: _PdfCache = self.server.cache

        try:
            if path == "/api/web/status":
                self._send_json({
                    "ok": True,
                    "app": "棱镜书库",
                    "version": "0.2.0-web",
                    "platform": "web",
                })
            elif path == "/api/books":
                self._send_json({"ok": True, "data": lib.list_library(USER_ID)})
            elif (m := re.fullmatch(r"/api/books/(\d+)", path)):
                d = lib.book_detail(USER_ID, int(m.group(1)))
                if d is None:
                    self._send_json({"ok": False, "reason": "not_found", "message": "书本不存在"}, 404)
                else:
                    self._send_json({"ok": True, "data": d})
            elif path == "/api/search":
                q = (qs.get("q", [""])[0] or "").strip()
                if not q:
                    self._send_json({"ok": False, "reason": "missing_param", "message": "需要 q"}, 400)
                    return
                limit = min(int(qs.get("limit", ["8"])[0] or 8), 30)
                scope = None
                book_id = qs.get("book_id", [None])[0]
                folder_id = qs.get("folder_id", [None])[0]
                if book_id:
                    scope = {"type": "book", "id": int(book_id)}
                elif folder_id:
                    scope = {"type": "folder", "id": int(folder_id)}
                results = lib.search(USER_ID, q, limit=limit, scope=scope)
                self._send_json({"ok": True, "query": q, "count": len(results), "data": results})
            elif path == "/api/suggestion":
                book_id = qs.get("book_id", [None])[0]
                if book_id:
                    sections = lib.sections_by_book(USER_ID, int(book_id))
                    detail = lib.book_detail(USER_ID, int(book_id))
                    pages = (detail or {}).get("pages") or 0
                    self._send_json({"ok": True, "suggestion": pick_search_suggestion(sections, pages)})
                else:
                    self._send_json({"ok": True, "suggestion": ""})
            elif path == "/api/learning/profile":
                raw_book_id = qs.get("book_id", [None])[0]
                if raw_book_id and not str(raw_book_id).isdigit():
                    self._send_json({"ok": False, "reason": "invalid_book_id", "message": "book_id 无效"}, 400)
                    return
                book_id = int(raw_book_id) if raw_book_id else None
                self._send_json(_get_learning_profile(lib, USER_ID, book_id=book_id))
            elif path == "/api/learning/path":
                raw_book_id = qs.get("book_id", [None])[0]
                if raw_book_id and not str(raw_book_id).isdigit():
                    self._send_json({"ok": False, "reason": "invalid_book_id", "message": "book_id 无效"}, 400)
                    return
                book_id = int(raw_book_id) if raw_book_id else None
                self._send_json(_get_learning_path(lib, USER_ID, book_id=book_id))
            elif path == "/api/learning/quiz/active":
                self._send_json(_get_active_learning_quiz(lib, USER_ID))
            elif path == "/api/settings":
                self._send_json({"ok": True, **_get_settings()})
            elif path == "/api/engine-status":
                self._send_json(_get_engine_status())
            elif path == "/api/mineru/status":
                import mineru_engine
                self._send_json(mineru_engine.install_status_full())
            elif path == "/api/mineru/model-update":
                import mineru_engine
                self._send_json(mineru_engine.check_model_update())
            elif path == "/api/sections":
                book_id = int(qs.get("book_id", ["0"])[0] or 0)
                if not book_id:
                    self._send_json({"ok": False, "reason": "missing_param", "message": "需要 book_id"}, 400)
                else:
                    self._send_json({"ok": True, "data": lib.sections_by_book(USER_ID, book_id)})
            elif (m := re.fullmatch(r"/api/pdf/(\d+)", path)):
                self._serve_pdf(lib, int(m.group(1)))
            elif path == "/api/pages-text":
                book_id = int(qs.get("book_id", ["0"])[0] or 0)
                from_page = int(qs.get("from", ["1"])[0] or 1)
                count = int(qs.get("count", ["8"])[0] or 8)
                doc = cache.acquire(lib, book_id)
                try:
                    total = doc.page_count
                    start = max(1, from_page)
                    end = min(total, start + count - 1)
                    pages = []
                    for i in range(start, end + 1):
                        pages.append({"page": i, "text": doc.page_text(i - 1).strip()})
                finally:
                    cache.release(book_id)
                self._send_json({"ok": True, "total": total, "pages": pages})
            elif (m := re.fullmatch(r"/api/chunk/(\d+)", path)):
                c = lib.chunk_by_id(USER_ID, int(m.group(1)))
                if c is None:
                    self._send_json({"ok": False, "reason": "not_found", "message": "片段不存在"}, 404)
                else:
                    self._send_json({"ok": True, "data": c})
            elif path == "/api/marks":
                book_id = qs.get("book_id", [None])[0]
                data = _get_marks(int(book_id) if book_id else None)
                self._send_json({"ok": True, "data": data})
            else:
                self._send_json({"ok": False, "reason": "not_found", "message": "接口不存在"}, 404)
        except Exception:
            log.error("web api error:\n%s", traceback.format_exc())
            self._send_json({"ok": False, "reason": "server_error", "message": "服务器内部错误"}, 500)

    def _serve_pdf(self, lib: PrivateLibrary, book_id: int):
        detail = lib.book_detail(USER_ID, book_id)
        if detail is None:
            self._send_json({"ok": False, "reason": "not_found", "message": "书本不存在"}, 404)
            return
        pdf = PDFS_DIR / _sanitize_filename(detail["source_name"])
        if not pdf.exists():
            self._send_json({"ok": False, "reason": "not_found", "message": "PDF 存档不存在"}, 404)
            return
        try:
            size = pdf.stat().st_size
            f = open(pdf, "rb")
        except Exception as e:
            log.error("PDF open failed: %s", e)
            self._send_json({"ok": False, "reason": "server_error", "message": "无法读取 PDF 存档"}, 500)
            return
        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/pdf")
            self.send_header("Content-Length", str(size))
            self.send_header("Content-Disposition", f'inline; filename="{_sanitize_filename(detail["source_name"])}"')
            self._cors()
            self.end_headers()
            shutil.copyfileobj(f, self.wfile, 64 * 1024)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            log.error("PDF stream failed after headers: %s", e)
            self.close_connection = True
        finally:
            f.close()

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path == "/api/web/login":
            length = int(self.headers.get("Content-Length", "0") or 0)
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            except Exception:
                self._send_json({"ok": False, "reason": "bad_request", "message": "无法解析请求"}, 400)
                return
            if _login(payload.get("password") or ""):
                token = _make_session()
                self._send_json({"ok": True, "token": token})
            else:
                self._send_json({"ok": False, "reason": "unauthorized", "message": "密码错误"}, 401)
            return

        if not self._auth_ok():
            self._send_json({"ok": False, "reason": "unauthorized", "message": "需要登录"}, 401)
            return

        lib: PrivateLibrary = self.server.lib
        cache: _PdfCache = self.server.cache

        try:
            if path == "/api/web/upload":
                self._handle_upload(lib)
            elif path == "/api/books":
                # JSON 创建文件夹：{name}
                length = int(self.headers.get("Content-Length", "0") or 0)
                try:
                    payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
                except Exception:
                    self._send_json({"ok": False, "reason": "bad_request", "message": "无法解析请求"}, 400)
                    return
                r = lib.create_folder(USER_ID, payload.get("name") or "")
                self._send_json(r, 200 if r.get("ok") else 400)
            elif (m := re.fullmatch(r"/api/folders/(\d+)/rename", path)):
                length = int(self.headers.get("Content-Length", "0") or 0)
                payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
                r = lib.rename_folder(USER_ID, int(m.group(1)), payload.get("name") or "")
                self._send_json(r, 200 if r.get("ok") else 400)
            elif (m := re.fullmatch(r"/api/books/(\d+)/rename", path)):
                length = int(self.headers.get("Content-Length", "0") or 0)
                payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
                r = lib.rename_book(USER_ID, int(m.group(1)), payload.get("name") or "")
                self._send_json(r, 200 if r.get("ok") else 400)
            elif (m := re.fullmatch(r"/api/books/(\d+)/move", path)):
                length = int(self.headers.get("Content-Length", "0") or 0)
                payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
                folder_id = payload.get("folder_id")
                r = lib.move_book(USER_ID, int(m.group(1)), int(folder_id) if folder_id else None)
                self._send_json(r, 200 if r.get("ok") else 400)
            elif (m := re.fullmatch(r"/api/books/(\d+)/delete", path)):
                book_id = int(m.group(1))
                cache.invalidate(book_id)
                r = lib.delete_book(USER_ID, book_id)
                self._send_json(r, 200 if r.get("ok") else 400)
            elif path == "/api/marks":
                length = int(self.headers.get("Content-Length", "0") or 0)
                payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
                r = _save_marks(
                    int(payload.get("book_id") or 0),
                    int(payload.get("page") or 1),
                    payload.get("key") or "",
                    payload.get("rects") or [],
                )
                self._send_json(r)
            elif path == "/api/settings":
                length = int(self.headers.get("Content-Length", "0") or 0)
                payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
                r = _save_llm_settings(
                    payload.get("api_key") or "",
                    payload.get("system_prompt") or "",
                    payload.get("provider") or "deepseek",
                    payload.get("base_url") or "",
                    payload.get("model") or "",
                )
                self._send_json(r)
            elif path == "/api/save-api-key":
                length = int(self.headers.get("Content-Length", "0") or 0)
                payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
                self._send_json(_save_api_key(payload.get("key") or ""))
            elif path == "/api/parse-settings":
                length = int(self.headers.get("Content-Length", "0") or 0)
                payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
                r = _save_parse_settings(
                    payload.get("engine") or "fast",
                    payload.get("vendor") or "",
                    payload.get("api_key") or "",
                )
                self._send_json(r, 200 if r.get("ok") else 400)
            elif path == "/api/answer":
                length = int(self.headers.get("Content-Length", "0") or 0)
                payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
                self._send_json(self._handle_answer(lib, payload))
            elif path == "/api/learning/quiz/generate":
                length = int(self.headers.get("Content-Length", "0") or 0)
                payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
                concept_key = str(payload.get("concept_key") or "").strip()
                if not concept_key:
                    self._send_json({"ok": False, "reason": "missing_param", "message": "缺少 concept_key"}, 400)
                    return
                result = _generate_learning_quiz(
                    lib, USER_ID, concept_key, lang=payload.get("lang") or "zh",
                )
                self._send_json(result, 200 if result.get("ok") else 400)
            elif path == "/api/learning/quiz/submit":
                length = int(self.headers.get("Content-Length", "0") or 0)
                payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
                try:
                    quiz_id = int(payload.get("quiz_id"))
                except (TypeError, ValueError):
                    self._send_json({"ok": False, "reason": "invalid_quiz_id", "message": "quiz_id 无效"}, 400)
                    return
                result = _submit_learning_quiz(
                    lib, USER_ID, quiz_id, str(payload.get("answer") or ""),
                )
                status = 404 if result.get("reason") == "not_found" else (200 if result.get("ok") else 400)
                self._send_json(result, status)
            elif path == "/api/learning/plan/complete":
                length = int(self.headers.get("Content-Length", "0") or 0)
                payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
                try:
                    item_id = int(payload.get("item_id"))
                except (TypeError, ValueError):
                    self._send_json({"ok": False, "reason": "invalid_item_id", "message": "item_id 无效"}, 400)
                    return
                result = _complete_plan_item(lib, USER_ID, item_id)
                status = 404 if result.get("reason") == "not_found" else (200 if result.get("ok") else 400)
                self._send_json(result, status)
            elif path == "/api/calibrate":
                length = int(self.headers.get("Content-Length", "0") or 0)
                payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
                if payload.get("clear"):
                    r = lib.clear_calibration(USER_ID, int(payload.get("document_id") or 0))
                else:
                    r = lib.calibrate_page(USER_ID, int(payload.get("document_id") or 0),
                                           int(payload.get("pdf_page") or 0),
                                           int(payload.get("book_page") or 0))
                self._send_json(r, 200 if r.get("ok") else 400)
            elif path == "/api/mineru/install":
                import mineru_engine
                self._send_json(mineru_engine.start_engine_install(update_models=False))
            elif path == "/api/mineru/update-models":
                import mineru_engine
                self._send_json(mineru_engine.start_engine_install(update_models=True))
            elif path == "/api/mineru/model-baseline":
                import mineru_engine
                commit = mineru_engine.record_model_meta_from_remote()
                if commit:
                    self._send_json({"ok": True, "commit": commit,
                                     "message": "已记录当前模型版本为最新基准"})
                else:
                    self._send_json({"ok": False, "message": "记录失败：无法连接 ModelScope"})
            elif path == "/api/mineru/uninstall":
                length = int(self.headers.get("Content-Length", "0") or 0)
                payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
                import mineru_engine
                if not mineru_engine.engine_available():
                    r = {"ok": False, "reason": "not_installed", "message": "MinerU 未安装"}
                elif not _upload_lock.acquire(blocking=False):
                    r = {"ok": False, "reason": "busy", "message": "正在拆书，请稍后再卸载"}
                else:
                    try:
                        r = mineru_engine.uninstall(purge_python=bool(payload.get("purge_python")))
                    finally:
                        _upload_lock.release()
                self._send_json(r, 200 if r.get("ok") else 400)
            elif path == "/api/engines/selfcheck":
                import selfcheck
                cfg = _load_config()
                result = selfcheck.run_selfcheck(cfg.get("parse_keys") or {})
                self._send_json(result)
            elif path == "/api/language":
                length = int(self.headers.get("Content-Length", "0") or 0)
                payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
                if payload.get("action") == "save":
                    lang = payload.get("lang")
                    lang = lang if lang in ("zh", "en") else "zh"
                    cfg = _load_config()
                    cfg["ui_lang"] = lang
                    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
                        json.dump(cfg, f, ensure_ascii=False, indent=2)
                    self._send_json({"ok": True, "lang": lang})
                else:
                    cfg = _load_config()
                    lang = cfg.get("ui_lang")
                    self._send_json({"ok": True,
                                     "lang": lang if lang in ("zh", "en") else "zh"})
            else:
                self._send_json({"ok": False, "reason": "not_found", "message": "接口不存在"}, 404)
        except Exception:
            log.error("web api error:\n%s", traceback.format_exc())
            self._send_json({"ok": False, "reason": "server_error", "message": "服务器内部错误"}, 500)

    def _handle_answer(self, lib: PrivateLibrary, payload: dict) -> dict:
        """搜索 → 证据抽取 → 严格按书作答（三段式逻辑在 ai_common.build_answer）。"""
        q = (payload.get("q") or "").strip()
        scope = payload.get("scope")
        limit = int(payload.get("limit") or 6)
        qtype = payload.get("qtype") or "knowledge"
        lang = payload.get("lang") or "zh"
        if lang not in ("zh", "en"):
            lang = "zh"
        return build_answer_and_record(
            lib, q, limit, scope, user_id=USER_ID, log_fn=log.info,
            qtype=qtype, lang=lang,
        )

    def _handle_upload(self, lib: PrivateLibrary):
        """multipart/form-data 上传 PDF。字段：file（二进制）、folder_id、engine（可选）。"""
        if not _upload_lock.acquire(blocking=False):
            self._send_json({"ok": False, "reason": "busy", "message": "正在拆书，请等当前这本完成再上传"}, 409)
            return
        try:
            self._handle_upload_locked(lib)
        finally:
            _upload_lock.release()

    def _handle_upload_locked(self, lib: PrivateLibrary):
        ctype = self.headers.get("Content-Type", "")
        if "multipart/form-data" not in ctype:
            self._send_json({"ok": False, "reason": "bad_request", "message": "需要 multipart/form-data"}, 400)
            return
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0:
            self._send_json({"ok": False, "reason": "bad_request", "message": "请求体为空"}, 400)
            return
        raw = self.rfile.read(length)
        parsed = _parse_multipart(ctype, raw)
        file_item = parsed.get("file")
        if file_item is None:
            self._send_json({"ok": False, "reason": "missing_param", "message": "缺少 PDF 文件"}, 400)
            return
        file_bytes, filename = file_item
        if not filename.lower().endswith(".pdf"):
            self._send_json({"ok": False, "reason": "bad_request", "message": "仅支持 PDF 文件"}, 400)
            return
        folder_id = None
        try:
            folder_id = int(parsed.get("folder_id", "") or 0) or None
        except (TypeError, ValueError):
            folder_id = None
        engine = (parsed.get("engine", "") or "fast").strip() or "fast"

        UPLOAD_TMP.mkdir(parents=True, exist_ok=True)
        tmp_path = UPLOAD_TMP / f"{secrets.token_hex(8)}_{_sanitize_filename(filename)}"
        try:
            tmp_path.write_bytes(file_bytes)
            if len(file_bytes) == 0:
                self._send_json({"ok": False, "reason": "bad_request", "message": "PDF 文件为空"}, 400)
                return
            title = Path(filename).stem
            progress_cb = lambda done, total, message="": None  # noqa: E731 手机端进度先简化
            result = lib.add_book(
                USER_ID,
                str(tmp_path),
                book_title=title,
                folder_id=folder_id,
                progress_cb=progress_cb,
                engine=engine,
                engine_key=str((_load_config().get("parse_keys") or {}).get(engine, "")),
            )
            if result.get("ok"):
                self._send_json({"ok": True, "message": result.get("message", "入库成功")})
            else:
                self._send_json(result, 400)
        except Exception as e:
            log.error("upload failed: %s", traceback.format_exc())
            self._send_json({"ok": False, "reason": "server_error", "message": f"解析失败：{e}"}, 500)
        finally:
            try:
                tmp_path.unlink()
            except OSError:
                pass


_LOGIN_PAGE = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>棱镜书库 · 登录</title>
<style>
body{font-family:-apple-system,"PingFang SC",sans-serif;background:#f7f2ea;display:flex;align-items:center;justify-content:center;min-height:100vh;margin:0}
.card{background:#fff;border-radius:16px;box-shadow:0 8px 30px rgba(0,0,0,.08);padding:40px 32px;width:min(360px,88vw)}
h1{font-size:20px;margin:0 0 4px;color:#1a1a1a} p{color:#888;margin:0 0 24px;font-size:13px}
input{width:100%;box-sizing:border-box;padding:12px 14px;border:1px solid #ddd;border-radius:10px;font-size:16px;margin-bottom:14px}
button{width:100%;padding:12px;border:0;border-radius:10px;background:#1a1a1a;color:#f2c14e;font-size:16px;font-weight:600;cursor:pointer}
#err{color:#c0392b;font-size:13px;min-height:18px;margin-bottom:8px}
</style></head><body>
<div class="card"><h1>棱镜书库</h1><p>输入访问密码</p>
<input type="password" id="pw" placeholder="访问密码" autocomplete="current-password">
<div id="err"></div>
<button onclick="login()">进入</button></div>
<script>
const STORAGE_KEY='prism_web_token';
function login(){
  const pw=document.getElementById('pw').value;
  fetch('/api/web/login',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({password:pw})})
  .then(r=>r.json()).then(j=>{
    if(j.ok){localStorage.setItem(STORAGE_KEY,j.token);location.href='/';}
    else{document.getElementById('err').textContent=j.message||'密码错误';}
  }).catch(()=>{document.getElementById('err').textContent='无法连接服务器';});
}
if(localStorage.getItem(STORAGE_KEY)){location.href='/';}
</script></body></html>"""


def start_web_server(lib: PrivateLibrary, port: int = 8766, host: str = "::") -> tuple[int, threading.Thread]:
    """启动双栈 HTTP 服务（IPv6 + IPv4）。

    绑定 "::" 让 macOS 上 localhost 的 IPv6（::1）与 IPv4（127.0.0.1）都能访问，
    避免浏览器把 localhost 解析成 ::1 后连不上（这是本机打不开的常见原因）。
    也继续监听局域网地址。
    """
    cache = _PdfCache()
    if host == "::":
        # 双栈：设 AF_INET6 后绑定 ::（macOS 默认 IPV6_V6ONLY=0，IPv4 也会映射进来）
        ThreadingHTTPServer.address_family = socket.AF_INET6
        httpd = ThreadingHTTPServer(("::", port), Handler)
    else:
        ThreadingHTTPServer.address_family = socket.AF_INET
        httpd = ThreadingHTTPServer((host, port), Handler)
    httpd.lib = lib
    httpd.cache = cache
    t = threading.Thread(target=httpd.serve_forever, daemon=True, name="prism-web")
    t.start()
    return httpd.server_port, t


def main():
    logging.basicConfig(level=logging.INFO)
    port = 8766
    import sys
    if len(sys.argv) > 1:
        port = int(sys.argv[1])
    password = ensure_web_password()
    lib = PrivateLibrary(str(DB_FILE))
    p, _t = start_web_server(lib, port)
    print(f"[棱镜书库 Web] http://0.0.0.0:{p}")
    print(f"[棱镜书库 Web] 访问密码: {password}")
    print("[棱镜书库 Web] 手机在同一局域网访问 http://<本机IP>:" + str(p) + " （外网需 Tailscale/隧道）")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        print("退出")


if __name__ == "__main__":
    main()
