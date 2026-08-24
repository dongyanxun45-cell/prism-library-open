"""拆书搜书 — 原生桥接层（pywebview js_api）。

桌面 App 是单机单用户：无 user_id 概念，库就是本机一个人的。
暴露给前端的方法：
- choose_and_upload(): 弹原生文件选择框 → 检测 → 拆 chunk → 入库
- search(q, limit): 私有检索
- list_books(): 我的书库
"""
from __future__ import annotations

import json
import os
import secrets
import sys
import time
import traceback
import threading
from pathlib import Path

import webview

from pdf_backend import PdfDocument
from upload_processor import (
    PrivateLibrary,
    _sanitize_filename,
    pick_search_suggestion,
)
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

DATA_DIR = Path(os.getenv("SHUSOU_DATA", str(Path.home() / ".shusou"))).expanduser()
USER_ID = "local"  # 单机单用户
LOG_FILE = DATA_DIR / "bridge.log"
CONFIG_FILE = DATA_DIR / "config.json"


def _log(msg: str):
    try:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG_FILE, "a") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")
    except Exception:
        pass


def _load_config() -> dict:
    try:
        if CONFIG_FILE.exists():
            return json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {}


def _write_private_json(path: Path, data: dict):
    """以 0600 临时文件原子替换，避免凭据短暂以宽权限出现。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(8)}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        os.chmod(path, 0o600)
    except Exception:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def _save_config(cfg: dict):
    _write_private_json(CONFIG_FILE, cfg)


def ensure_api_token(config_file: str | Path | None = None) -> str:
    """首次安装生成随机 API Token；显式空值表示用户主动关闭鉴权。"""
    path = Path(config_file) if config_file is not None else CONFIG_FILE
    try:
        cfg = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except Exception:
        cfg = {}
    if "api_token" not in cfg:
        cfg["api_token"] = secrets.token_urlsafe(32)
        _write_private_json(path, cfg)
    else:
        os.chmod(path, 0o600)
    return str(cfg.get("api_token") or "")


class Api:
    def __init__(self):
        self.lib = PrivateLibrary(str(DATA_DIR / "private_library.sqlite3"))
        self._window: webview.Window | None = None
        self._api_port: int | None = None
        self._view_book_id: int | None = None
        self._view_target: dict | None = None
        self._viewer_window: webview.Window | None = None
        self._pdf_docs: dict[int, PdfDocument] = {}
        self._pdf_lock = threading.RLock()
        self._upload_lock = threading.Lock()  # 防止拖拽与按钮上传并发

    # ── 标注持久化（marks.json，跨窗口/跨启动） ──────────────
    _marks_lock = threading.Lock()

    def _marks_path(self) -> Path:
        return DATA_DIR / "marks.json"

    def save_marks(self, book_id: int, page: int, key: str, rects: list) -> dict:
        """保存某页标注。key: pdf_hl_rects / pdf_ul_rects / md_hl / md_ul。"""
        path = self._marks_path()
        # 读改写加锁，避免连续标注时并发覆盖丢失
        with self._marks_lock:
            marks = {}
            if path.exists():
                try:
                    marks = json.loads(path.read_text(encoding="utf-8"))
                except Exception:
                    marks = {}
            bid = str(int(book_id))
            pg = str(int(page))
            marks.setdefault(bid, {}).setdefault(pg, {})
            target = marks[bid][pg].setdefault(key, [])
            if isinstance(rects, list):
                for rt in rects:
                    if isinstance(rt, dict):
                        target.append({k: float(rt.get(k, 0)) for k in ("x0", "y0", "x1", "y1")})
                    else:
                        target.append(rt)
            try:
                _write_private_json(path, marks)
            except Exception as e:
                _log(f"save_marks error: {e}")
                return {"ok": False, "message": str(e)}
        return {"ok": True}

    def get_marks(self, book_id: int | None = None) -> dict:
        """读取标注。book_id 为空返回全部，否则返回该书的 {page: {...}}。"""
        path = self._marks_path()
        if not path.exists():
            return {"ok": True, "data": {}}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            data = {}
        if book_id is not None:
            data = data.get(str(int(book_id)), {})
        return {"ok": True, "data": data}

    def _delete_marks_for_book(self, book_id: int):
        """删除一本书时同步清理其标注，不影响其他书。"""
        path = self._marks_path()
        if not path.exists():
            return
        with self._marks_lock:
            try:
                marks = json.loads(path.read_text(encoding="utf-8"))
                if marks.pop(str(int(book_id)), None) is None:
                    return
                _write_private_json(path, marks)
            except Exception as e:
                _log(f"delete marks error: {e}")

    def _progress(self, done: int, total: int, message: str = ""):
        if self._window is not None:
            try:
                pct = int(done * 100 / total) if total else 100
                self._window.evaluate_js(f"window.onUploadProgress && onUploadProgress({pct})")
                if message:
                    self._window.evaluate_js(
                        "(function(){const el=document.getElementById('uploadLabel');"
                        "if(el) el.textContent=" + json.dumps("⏳ 拆书中 · " + message) + ";})()")
            except Exception:
                pass

    # ── PDF 文本/文档缓存（PDFium doc 读取必须加锁） ─────────────
    _PDF_CACHE_LIMIT = 4

    def _open_pdf_doc(self, book_id: int):
        """打开（并缓存）PDF 文档对象。调用方需持有 _pdf_lock。"""
        doc = self._pdf_docs.pop(book_id, None)
        if doc is not None:
            self._pdf_docs[book_id] = doc
            return doc
        if len(self._pdf_docs) >= self._PDF_CACHE_LIMIT:
            oldest_key = next(iter(self._pdf_docs))
            oldest = self._pdf_docs.pop(oldest_key)
            oldest.close()
        detail = self.lib.book_detail(USER_ID, book_id)
        pdf = DATA_DIR / "pdfs" / _sanitize_filename(detail["source_name"])
        doc = PdfDocument(pdf)
        self._pdf_docs[book_id] = doc
        return doc

    def get_pages_text(self, book_id: int, from_page: int = 1, count: int = 8) -> dict:
        """按页提取 PDF 文本（markdown 一页一页排版的数据源）。"""
        try:
            with self._pdf_lock:
                doc = self._open_pdf_doc(int(book_id))
                total = doc.page_count
                start = max(1, int(from_page))
                end = min(total, start + int(count) - 1)
                pages = []
                for i in range(start, end + 1):
                    text = doc.page_text(i - 1).strip()
                    pages.append({"page": i, "text": text})
                return {"ok": True, "total": total, "pages": pages}
        except Exception as e:
            _log(f"get_pages_text error: {e}")
            return {"ok": False, "message": str(e)}

    def set_viewer_window(self, window):
        self._viewer_window = window

    def _make_viewer_window(self) -> webview.Window:
        """创建查看器窗口（或复用）；绑定关闭事件，关闭后置空以便重建。"""
        if self._viewer_window is not None:
            return self._viewer_window
        viewer_file = Path(__file__).resolve().parent / "viewer.html"
        if getattr(sys, "frozen", False):
            viewer_file = Path(sys._MEIPASS) / "viewer.html"
        win = webview.create_window(
            "棱镜书库 · 阅读器",
            url=str(viewer_file),
            js_api=self,
            width=1150,
            height=780,
            min_size=(900, 620),
        )
        try:
            win.events.closed += lambda: setattr(self, "_viewer_window", None)
        except Exception:
            pass
        self._viewer_window = win
        return win

    def open_viewer(self, book_id: int, target: dict | None = None) -> dict:
        """显示查看器窗口并加载指定书；target 可指定跳转（chunk_id / page）。"""
        self._view_book_id = int(book_id)
        self._view_target = target or None
        _log(f"open_viewer called book={book_id} target={target}")
        try:
            win = self._make_viewer_window()
            if win is None:
                _log("open_viewer FAIL: viewer window create failed")
                return {"ok": False, "message": "查看器创建失败"}
            viewer_file = Path(__file__).resolve().parent / "viewer.html"
            if getattr(sys, "frozen", False):
                viewer_file = Path(sys._MEIPASS) / "viewer.html"
            _log(f"open_viewer show viewer_file={viewer_file}")
            win.show()
            win.load_url(str(viewer_file))
            _log("open_viewer done")
            return {"ok": True}
        except Exception as e:
            _log(f"open_viewer error: {e}")
            return {"ok": False, "message": str(e)}

    def get_viewer_data(self) -> dict:
        """查看器数据：书信息 + PDF 路径 + 章节树。"""
        if self._view_book_id is None:
            return {"ok": False, "message": "no book"}
        book_id = self._view_book_id
        detail = self.lib.book_detail(USER_ID, book_id)
        if detail is None:
            return {"ok": False, "message": "书本不存在"}
        pdf = DATA_DIR / "pdfs" / _sanitize_filename(detail["source_name"])
        return {
            "ok": True,
            "book_id": book_id,
            "title": detail["title"],
            "pages": detail["pages"],
            "chunks": detail["chunks"],
            "pdf_url": ("file://" + str(pdf)) if pdf.exists() else None,
            "pdf_exists": pdf.exists(),
            "sections": self.lib.sections_by_book(USER_ID, book_id),
            "target": self._view_target,
            "api_url": f"http://127.0.0.1:{self._api_port}" if self._api_port else "http://127.0.0.1:8765",
            "api_token": str((_load_config().get("api_token") or "")),
        }

    def delete_book(self, document_id: int) -> dict:
        document_id = int(document_id)
        # 先释放 PDFium 文档句柄，再删除磁盘归档。
        with self._pdf_lock:
            doc = self._pdf_docs.pop(document_id, None)
            if doc is not None:
                try:
                    doc.close()
                except Exception:
                    pass
        result = self.lib.delete_book(USER_ID, document_id)
        if result.get("ok"):
            self._delete_marks_for_book(document_id)
            if self._view_book_id == document_id:
                self._view_book_id = None
                self._view_target = None
        return result

    def set_window(self, window):
        self._window = window

    # ── 前端调用 ──────────────────────────────────────────────

    def set_api_port(self, port: int):
        self._api_port = port

    def get_api_status(self) -> dict:
        """本地 API 状态（供 AI Agent 接入）。"""
        cfg = _load_config()
        configured = cfg.get("api_port")
        return {
            "enabled": self._api_port is not None,
            "url": f"http://127.0.0.1:{self._api_port}" if self._api_port else "",
            "port": self._api_port,
            "configured_port": configured,
            "hint": "修改端口后需重启 App 生效" if configured and configured != self._api_port else "",
            "token_enabled": bool(cfg.get("api_token")),
            # 仅通过本地 pywebview 桥接返回，供用户在设置页复制给自己的 Agent。
            "token": str(cfg.get("api_token") or ""),
        }

    def save_api_port(self, port: int | str) -> dict:
        """保存 API 端口配置（下次启动生效）。"""
        try:
            p = int(str(port).strip())
        except (TypeError, ValueError):
            return {"ok": False, "message": "端口必须是数字"}
        if not (1024 <= p <= 65535):
            return {"ok": False, "message": "端口范围 1024-65535"}
        cfg = _load_config()
        cfg["api_port"] = p
        _save_config(cfg)
        _log(f"save_api_port: {p}")
        return {"ok": True, "configured_port": p}

    def save_api_token(self, token: str = ""):
        """开启/关闭本地 API token 鉴权（留空 = 关闭）。"""
        t = (token or "").strip()
        cfg = _load_config()
        if t:
            cfg["api_token"] = t
        else:
            # 保留显式空值：表示用户主动关闭鉴权，重启时不自动生成。
            cfg["api_token"] = ""
        _save_config(cfg)
        _log(f"save_api_token: {'set' if t else 'cleared'}")
        return {"ok": True, "enabled": bool(t)}

    # ── 外部文件拖放（拖 PDF 直接拆书入库） ─────────────────
    def bind_dnd(self, window: "webview.Window"):
        """注册窗口级 drop 监听。macOS 上 WKWebView 不给 File 对象暴露路径，
        但 pywebview 会在 drop 事件里注入文件完整路径（pywebviewFullPath）。"""
        try:
            from webview.dom import DOMEventHandler

            def on_drop(event: dict):
                try:
                    files = ((event or {}).get("dataTransfer") or {}).get("files") or []
                    _log(f"dnd drop event: type={event.get('type') if event else None} files={len(files)}")
                    for p in self._collect_drop_pdfs(event):
                        _log(f"dnd drop pdf: {p}")
                        self._upload_dropped(window, p)
                except Exception:
                    _log(f"dnd on_drop error: {traceback.format_exc()}")

            window.dom.document.events.drop += DOMEventHandler(
                on_drop, prevent_default=True, stop_propagation=True
            )
            _log("dnd bound: drop listener registered")
        except Exception:
            _log(f"dnd bind failed: {traceback.format_exc()}")

    @staticmethod
    def _collect_drop_pdfs(event: dict) -> list[str]:
        """从 pywebview 的 drop 事件里提取 PDF 完整路径列表。"""
        files = ((event or {}).get("dataTransfer") or {}).get("files") or []
        pdfs = []
        for f in files:
            path = (f or {}).get("pywebviewFullPath") or ""
            if path.lower().endswith(".pdf"):
                pdfs.append(path)
        return pdfs

    def _upload_dropped(self, window, path: str):
        """处理拖入的 PDF：入库并刷新 UI（pywebview 的 dom 回调已在后台线程执行）。"""
        if not self._upload_lock.acquire(blocking=False):
            try:
                window.evaluate_js("showToast && showToast('正在处理上一本书，请稍候', 'err')")
            except Exception:
                pass
            return
        try:
            engine = "fast"
            try:
                engine = (window.evaluate_js(
                    "(document.getElementById('parseMode') && document.getElementById('parseMode').value) || 'fast'"
                ) or "fast")
            except Exception:
                pass
            try:
                window.evaluate_js("setUploadEngine && setUploadEngine(" + json.dumps(str(engine)) + ")")
                window.evaluate_js(
                    "document.getElementById('btnUpload') && (document.getElementById('btnUpload').disabled = true)"
                )
                window.evaluate_js("showUploadProgress && showUploadProgress(0)")
            except Exception:
                pass
            result = self.upload_by_path(path, None, engine)
            msg = str(result.get("message") or "处理失败")
            reason = result.get("reason")
            ok = bool(result.get("ok"))
            try:
                if ok:
                    window.evaluate_js("refreshBooks && refreshBooks()")
                    window.evaluate_js("showToast && showToast(" + json.dumps("✅ " + msg, ensure_ascii=False) + ")")
                elif reason == "scan" and result.get("path"):
                    window.evaluate_js("showScanConfirm && showScanConfirm(" + json.dumps(str(result["path"]), ensure_ascii=False) + ")")
                elif reason != "cancel":
                    window.evaluate_js("showToast && showToast(" + json.dumps("❌ " + msg, ensure_ascii=False) + ", 'err')")
            except Exception:
                _log(f"dnd ui refresh error: {traceback.format_exc()}")
        finally:
            self._upload_lock.release()
            try:
                window.evaluate_js(
                    "document.getElementById('btnUpload') && (document.getElementById('btnUpload').disabled = false)"
                )
                # 无论成功失败都收起进度条（拖拽路径不走 JS 的 uploadByPath）
                window.evaluate_js("hideUploadProgress && hideUploadProgress()")
            except Exception:
                pass

    def upload_by_path(self, path: str, folder_id: int | None = None,
                       engine: str = "fast") -> dict:
        """外部拖入的 PDF 直接拆书入库（默认根目录）。engine: fast/mineru/glm/qwen/mistral。"""
        p = Path(path)
        if not p.exists():
            return {"ok": False, "reason": "error", "message": "文件不存在"}
        if p.suffix.lower() != ".pdf":
            return {"ok": False, "reason": "not_pdf", "message": "只支持 PDF 文件"}
        if p.stat().st_size > 200 * 1024 * 1024:
            return {"ok": False, "reason": "too_big", "message": "文件超过 200MB 限制"}
        # 云端引擎的 key 从 config 按供应商读（用户设置里填过）
        engine = (engine or "fast").strip()
        engine_key = ""
        if engine in ("glm", "qwen", "mistral"):
            cfg = _load_config()
            engine_key = str((cfg.get("parse_keys") or {}).get(engine, ""))
        try:
            result = self.lib.add_book(USER_ID, str(p), book_title=p.stem,
                                       folder_id=folder_id, progress_cb=self._progress,
                                       engine=engine, engine_key=engine_key)
            result["path"] = str(p)
            _log(f"upload_by_path ok={result.get('ok')} reason={result.get('reason')} msg={result.get('message')}")
        except Exception as e:
            _log(f"upload_by_path error: {e}\n{traceback.format_exc()}")
            return {"ok": False, "reason": "error", "message": f"处理失败：{e}"}
        return result

    def install_mineru(self) -> dict:
        """应用内一键安装 MinerU（后台进程，进度轮询 get_mineru_install_status）。"""
        import mineru_engine
        r = mineru_engine.start_engine_install(update_models=False)
        if r.get("ok"):
            _log(f"install_mineru started")
        else:
            _log(f"install_mineru blocked: {r.get('reason')}")
        return r

    def get_mineru_install_status(self) -> dict:
        """安装进度：{phase, pct, message, log_tail, running, done, error}。"""
        import mineru_engine
        return mineru_engine.install_status_full()

    def update_mineru_models(self) -> dict:
        """检查并更新 MinerU 模型：删旧缓存强制重下 ModelScope 最新版。"""
        import mineru_engine
        r = mineru_engine.start_engine_install(update_models=True)
        if r.get("ok"):
            _log("update_mineru_models started")
        return r

    def check_mineru_model_update(self) -> dict:
        """对比本地模型版本与远程 ModelScope master 最新 commit（不下载）。"""
        import mineru_engine
        return mineru_engine.check_model_update()

    def record_mineru_model_baseline(self) -> dict:
        """无版本记录时建立基准：把远程 commit 记为当前版本（用户确认后调用）。"""
        import mineru_engine
        commit = mineru_engine.record_model_meta_from_remote()
        if commit:
            return {"ok": True, "commit": commit, "message": "已记录当前模型版本为最新基准"}
        return {"ok": False, "message": "记录失败：无法连接 ModelScope"}

    def selfcheck_engines(self) -> dict:
        """引擎自检：真实调用各引擎处理内置样本，验证输出格式仍与预期对齐。"""
        import selfcheck
        from ai_common import load_config as _lc
        cfg = _lc()
        cloud_keys = cfg.get("parse_keys") or {}
        result = selfcheck.run_selfcheck(cloud_keys)
        _log(f"selfcheck_engines ok={result.get('ok')} summary={result.get('summary')}")
        return result

    def uninstall_mineru(self, purge_python: bool = False) -> dict:
        """一键卸载 MinerU：删除 venv + 模型 + 配置（不碰书库数据）。
        purge_python=True 时连带卸载 Homebrew 安装的 python@3.12。"""
        import mineru_engine
        if not mineru_engine.engine_available():
            return {"ok": False, "reason": "not_installed", "message": "MinerU 未安装"}
        if not self._upload_lock.acquire(blocking=False):
            return {"ok": False, "reason": "busy", "message": "正在拆书，请稍后再卸载"}
        try:
            result = mineru_engine.uninstall(purge_python=bool(purge_python))
            _log(f"uninstall_mineru purge_python={purge_python} ok={result.get('ok')} msg={result.get('message')}")
            return result
        finally:
            self._upload_lock.release()

    # ── MinerU 引擎状态 ──────────────────────────────────────
    def get_engine_status(self) -> dict:
        """拆书引擎状态：本地引擎安装情况 + 云端引擎列表 + 已填 key 情况。"""
        import mineru_engine
        import parse_engine
        cfg = _load_config()
        keys = cfg.get("parse_keys") or {}
        engine_list = []
        for eid, meta in parse_engine.ENGINES.items():
            if meta["type"] == "local":
                installed = True if eid == "fast" else mineru_engine.engine_available()
                engine_list.append({"id": eid, "label": meta["label"], "type": meta["type"],
                                    "ready": installed})
            else:
                engine_list.append({"id": eid, "label": meta["label"], "type": "cloud",
                                    "ready": bool(keys.get(eid))})
        return {
            "ok": True,
            "installed": mineru_engine.engine_available(),
            "install_cmds": mineru_engine.install_commands(),
            "engine_dir": str(mineru_engine.ENGINE_DIR),
            "current": cfg.get("parse_engine") or "fast",
            "engines": engine_list,
            "cloud_keys": {k: bool(v) for k, v in keys.items()},
        }

    def save_parse_settings(self, engine: str = "fast", vendor: str = "", api_key: str = "") -> dict:
        """保存拆书引擎配置：默认引擎 + 云端供应商 key（按供应商分存）。

        空 engine 表示「不修改当前引擎」（只存 key 的场景）——此前会把
        空值落成 fast，静默重置用户已选的 MinerU/云端引擎（2026-08-19 审查实锤）。
        """
        import parse_engine
        cfg = _load_config()
        engine = (engine or "").strip()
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
        _log(f"save_parse_settings engine={engine or '(unchanged)'} vendor={vendor} key_set={bool(key)}")
        return {"ok": True}

    def choose_and_upload(self, folder_id: int | None = None, engine: str = "fast") -> dict:
        """弹原生文件选择框 → 上传处理（可指定放入文件夹）。返回结果或拒绝原因。"""
        _log(f"choose_and_upload called folder={folder_id}")
        if self._window is None:
            _log("window is None")
            return {"ok": False, "reason": "error", "message": "窗口未就绪"}
        try:
            files = self._window.create_file_dialog(
                webview.FileDialog.OPEN,
                allow_multiple=False,
                file_types=("PDF 文件 (*.pdf)",),
            )
            _log(f"dialog returned: {files}")
        except Exception as e:
            _log(f"dialog error: {e}\n{traceback.format_exc()}")
            return {"ok": False, "reason": "error", "message": f"文件选择失败：{e}"}
        if not files:
            return {"ok": False, "reason": "cancel", "message": "已取消"}
        path = Path(files[0])
        _log(f"selected: {path} exists={path.exists()} size={path.stat().st_size if path.exists() else '?'}")
        if path.suffix.lower() != ".pdf":
            return {"ok": False, "reason": "not_pdf", "message": "只支持 PDF 文件"}
        if path.stat().st_size > 200 * 1024 * 1024:
            return {"ok": False, "reason": "too_big", "message": "文件超过 200MB 限制"}
        try:
            engine = (engine or "fast").strip()
            engine_key = ""
            if engine in ("glm", "qwen", "mistral"):
                cfg = _load_config()
                engine_key = str((cfg.get("parse_keys") or {}).get(engine, ""))
            result = self.lib.add_book(USER_ID, str(path), book_title=path.stem,
                                       folder_id=folder_id, progress_cb=self._progress,
                                       engine=engine, engine_key=engine_key)
            _log(f"add_book result ok={result.get('ok')} reason={result.get('reason')} msg={result.get('message')}")
        except Exception as e:
            _log(f"add_book error: {e}\n{traceback.format_exc()}")
            return {"ok": False, "reason": "error", "message": f"处理失败：{e}"}
        # 返回路径：前端在扫描件被拒时可一键改用高质量引擎重试
        result["path"] = str(path)
        return result

    def search(self, q: str, limit: int = 8, scope: dict | None = None) -> dict:
        if not q or not q.strip():
            return {"query": q, "count": 0, "results": []}
        results = self.lib.search(USER_ID, q, limit=limit, scope=scope)
        return {"query": q, "count": len(results), "results": results}

    def list_library(self) -> dict:
        return self.lib.list_library(USER_ID)

    def get_search_suggestion(self, book_id: int) -> dict:
        """从选中书本的真实章节中返回一个搜索示例；无有效章节时返回空。"""
        detail = self.lib.book_detail(USER_ID, int(book_id))
        if not detail:
            return {"ok": False, "suggestion": ""}
        sections = self.lib.sections_by_book(USER_ID, int(book_id))
        suggestion = pick_search_suggestion(sections, int(detail.get("pages") or 0))
        return {"ok": True, "suggestion": suggestion}

    def calibrate_page(self, document_id: int, pdf_page: int, book_page: int) -> dict:
        """页码校准：「PDF 第 X 页 = 教材第 Y 页」（最多两点，双点互验）。"""
        _log(f"calibrate_page called: doc={document_id} pdf={pdf_page} book={book_page}")
        return self.lib.calibrate_page(USER_ID, int(document_id), int(pdf_page), int(book_page))

    def book_detail(self, document_id: int) -> dict:
        """单本书元信息（含页码校准点）。"""
        d = self.lib.book_detail(USER_ID, int(document_id))
        return d or {"ok": False, "reason": "not_found", "message": "书本不存在"}

    def clear_calibration(self, document_id: int) -> dict:
        """清除该书的页码校准点。"""
        return self.lib.clear_calibration(USER_ID, int(document_id))

    def create_folder(self, name: str) -> dict:
        return self.lib.create_folder(USER_ID, name)

    def rename_folder(self, folder_id: int, name: str) -> dict:
        return self.lib.rename_folder(USER_ID, folder_id, name)

    def rename_book(self, document_id: int, name: str) -> dict:
        return self.lib.rename_book(USER_ID, document_id, name)

    def move_book(self, document_id: int, folder_id: int | None) -> dict:
        return self.lib.move_book(USER_ID, document_id, folder_id)

    # ── 设置 ──────────────────────────────────────────────────

    def save_settings(self, api_key: str = "", system_prompt: str = "",
                      provider: str = "deepseek", base_url: str = "", model: str = "") -> dict:
        r = _save_llm_settings(api_key, system_prompt, provider, base_url, model)
        _log(f"save_settings: provider={provider} has_key={r.get('has_key')}")
        return r

    def save_api_key(self, key: str) -> dict:
        r = _save_api_key(key)
        _log(f"save_api_key: {'set' if (key or '').strip() else 'cleared'}")
        return r

    def get_settings(self) -> dict:
        return _get_settings()

    # ── 自适应伴学 ────────────────────────────────────────────

    def get_learning_profile(self, book_id: int | None = None) -> dict:
        bid = int(book_id) if book_id not in (None, "") else None
        return _get_learning_profile(self.lib, USER_ID, book_id=bid)

    def get_learning_path(self, book_id: int | None = None) -> dict:
        bid = int(book_id) if book_id not in (None, "") else None
        return _get_learning_path(self.lib, USER_ID, book_id=bid)

    def generate_learning_quiz(self, concept_key: str, lang: str = "zh") -> dict:
        return _generate_learning_quiz(
            self.lib, USER_ID, str(concept_key or ""), lang=lang,
        )

    def submit_learning_quiz(self, quiz_id: int, answer: str) -> dict:
        try:
            qid = int(quiz_id)
        except (TypeError, ValueError):
            return {"ok": False, "reason": "invalid_quiz_id", "message": "Invalid quiz id."}
        return _submit_learning_quiz(self.lib, USER_ID, qid, answer)

    def get_active_quiz(self) -> dict:
        return _get_active_learning_quiz(self.lib, USER_ID)

    def complete_plan_item(self, item_id: int) -> dict:
        try:
            iid = int(item_id)
        except (TypeError, ValueError):
            return {"ok": False, "reason": "invalid_item_id", "message": "Invalid plan item id."}
        return _complete_plan_item(self.lib, USER_ID, iid)

    # ── AI 总结 ───────────────────────────────────────────────

    def get_language(self) -> dict:
        """读取持久化的界面语言（config.json ui_lang）。WKWebView 的 localStorage
        不跨启动持久，语言选择必须存后端（与 parse_engine 持久化同模式）。"""
        cfg = _load_config()
        lang = cfg.get("ui_lang")
        return {"ok": True, "lang": lang if lang in ("zh", "en") else "zh"}

    def save_language(self, lang: str = "zh") -> dict:
        """保存界面语言到 config.json（白名单校验 zh/en）。"""
        lang = lang if lang in ("zh", "en") else "zh"
        cfg = _load_config()
        cfg["ui_lang"] = lang
        _save_config(cfg)
        _log(f"save_language lang={lang}")
        return {"ok": True, "lang": lang}

    def answer(self, q: str, limit: int = 6, scope: dict | None = None,
               qtype: str = "knowledge", lang: str = "zh") -> dict:
        """搜索 → 证据抽取 → 严格按书作答（三段式逻辑在 ai_common.build_answer）。"""
        _log(f"answer called: {q} scope={scope} qtype={qtype} lang={lang}")
        return build_answer_and_record(
            self.lib, q, limit, scope, user_id=USER_ID, log_fn=_log,
            qtype=qtype, lang=lang,
        )
