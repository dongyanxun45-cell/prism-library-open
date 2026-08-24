"""拆书解析引擎注册表 + 云端 OCR 适配（BYOK，用户自己填 key）。

引擎分层：
  fast     本地 PDFium 快速提取（仅电子版文本层，免费）
  mineru   本地 MinerU 高质量解析（独立 venv，免费，需安装）
  glm      云端 智谱 GLM-4V-Flash（中文 markdown 结构化，国内免费额度大）
  qwen     云端 通义 qwen-vl-ocr（中文 OCR 特化，返回纯文本）
  mistral  云端 Mistral pixtral（英文/多语言视觉，质量高）

云端统一采用"逐页渲染图片 + 视觉模型"模式：
  - 不依赖供应商的 PDF 文件上传能力（本地文件无需公网 URL）
  - 每页独立返回 → 天然带页码（优于 MinerU 的整本无页码）
"""
import base64
import json
import tempfile
import traceback
from pathlib import Path

import httpx
import time

ENGINES = {
    "fast": {"label": "⚡ 快速（本地）", "type": "local"},
    "mineru": {"label": "🧠 MinerU（本地）", "type": "local"},
    "glm": {"label": "智谱 GLM-4V-Flash（云端）", "type": "cloud", "vendor": "glm"},
    "qwen": {"label": "通义 qwen3.5-ocr（云端）", "type": "cloud", "vendor": "qwen"},
    "mistral": {"label": "Mistral OCR（云端）", "type": "cloud", "vendor": "mistral"},
}

# 云端引擎名（数据驱动：从 ENGINES 的 type=cloud 派生，新增云端引擎无需改别处）
CLOUD_ENGINES = frozenset(name for name, cfg in ENGINES.items() if cfg.get("type") == "cloud")

# 云端视觉模型配置（OpenAI 兼容 chat/completions，逐页图片）
CLOUD_CFG = {
    "glm": {
        "base_url": "https://open.bigmodel.cn/api/paas/v4/chat/completions",
        "model": "glm-4v-flash",
        "prompt": "请把这张图片中的全部文字内容转换为 Markdown 格式输出。要求：保留标题层级、列表、表格结构；忽略页眉页脚页码；公式用 LaTeX；只输出 Markdown 正文，不要任何解释。",
    },
    "qwen": {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1/responses",
        "model": "qwen3.5-ocr",
        "prompt": "",
    },
    "mistral": {
        "base_url": "https://api.mistral.ai/v1/ocr",
        "model": "mistral-ocr-latest",
        "prompt": "",
    },
}


def cloud_provider(vendor: str) -> dict | None:
    return CLOUD_CFG.get(vendor)


def _page_to_png(pdf_path: str, page_idx: int, dpi: int = 130) -> bytes:
    """渲染 PDF 单页为 PNG 字节（PDFium，线程内独立打开避免锁竞争）。"""
    from pdf_backend import PdfDocument
    with PdfDocument(pdf_path) as doc:
        return doc.page_png(page_idx, dpi=dpi)


# ── 瞬时错误重试（云端 API 抖动：429/500/502/503/504 + 网络/超时，指数退避） ──
_RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})
_RETRY_ATTEMPTS = 3
_RETRY_BASE_DELAY = 2.0


def _retry_sleep(attempt: int) -> None:
    time.sleep(_RETRY_BASE_DELAY * (2 ** attempt))


def _close_files(files: dict | None) -> None:
    """关闭 multipart files 里携带的文件对象（支持 (name, fobj[, ctype]) / fobj 形式）。"""
    if not files:
        return
    for v in files.values():
        if isinstance(v, tuple) and len(v) >= 2:
            fobj = v[1]
        else:
            fobj = v
        if hasattr(fobj, "close"):
            try:
                fobj.close()
            except Exception:
                pass


def _post_retry(client, url, *, headers=None, json=None, files=None, open_files=None,
                data=None, timeout=None, attempts: int = _RETRY_ATTEMPTS):
    """POST：对可重试的瞬时错误指数退避重试；耗尽仍失败则返回该响应/抛原异常。

    带文件上传时必须传 open_files（每次尝试重新打开文件的工厂函数）：
    httpx 发送后文件句柄已到 EOF，复用同一句柄重试会上传空文件
    （2026-08-19 全项目审查实锤：Mistral /v1/files 重试 [6,0,0] 字节）。
    """
    last = None
    for i in range(attempts):
        req_files = open_files() if open_files else files
        try:
            r = client.post(url, headers=headers, json=json, files=req_files, data=data,
                            timeout=timeout)
        except httpx.TransportError as e:
            last = e
            if i < attempts - 1:
                _retry_sleep(i)
                continue
            raise
        finally:
            if open_files:
                _close_files(req_files)
        if _is_retryable_response(r) and i < attempts - 1:
            last = RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
            _retry_sleep(i)
            continue
        return r
    raise last


def _get_retry(client, url, *, headers=None, timeout=None, attempts: int = _RETRY_ATTEMPTS):
    """GET：同上。"""
    last = None
    for i in range(attempts):
        try:
            r = client.get(url, headers=headers, timeout=timeout)
        except httpx.TransportError as e:
            last = e
            if i < attempts - 1:
                _retry_sleep(i)
                continue
            raise
        if _is_retryable_response(r) and i < attempts - 1:
            last = RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
            _retry_sleep(i)
            continue
        return r
    raise last


def _call_vision(provider: dict, api_key: str, png: bytes, timeout: int = 90) -> str:
    """调用云端视觉模型 OCR 单页 → markdown/文本（OpenAI 兼容 chat/completions）。"""
    b64 = base64.b64encode(png).decode("ascii")
    payload = {
        "model": provider["model"],
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text", "text": provider["prompt"]},
                ],
            }
        ],
        "temperature": 0.1,
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    with httpx.Client(timeout=timeout) as client:
        r = _post_retry(client, provider["base_url"], json=payload, headers=headers, timeout=timeout)
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
        data = r.json()
        return (data.get("choices") or [{}])[0].get("message", {}).get("content", "").strip()


def _mistral_submit(client, headers, payload, timeout: int = 900) -> dict:
    """提交 Mistral OCR 任务并取回结果（图片/文档通常同步；大文件走任务轮询）。"""
    r = _post_retry(client, "https://api.mistral.ai/v1/ocr", json=payload, headers=headers,
                    timeout=timeout)
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    data = r.json() or {}
    if data.get("pages"):
        return data  # 同步完成
    ocr_id = data.get("id")
    if not ocr_id:
        raise RuntimeError("OCR 任务提交失败：响应中没有结果")
    for _ in range(300):  # 异步轮询，最长 ~10 分钟
        time.sleep(2)
        rr = _get_retry(client, f"https://api.mistral.ai/v1/ocr/{ocr_id}", headers=headers,
                        timeout=timeout)
        if rr.status_code != 200:
            raise RuntimeError(f"HTTP {rr.status_code}: {rr.text[:300]}")
        d = rr.json() or {}
        status = d.get("status")
        if status == "DONE":
            return d
        if status in ("FAILED", "ERROR"):
            raise RuntimeError(f"OCR 任务失败：{status}")
    raise RuntimeError("OCR 轮询超时（10 分钟无结果）")


def _is_retryable_response(r) -> bool:
    """可重试判定：5xx/429，或 Mistral 用 4xx 包装的服务端内部错误（code 1000/3700 等）。"""
    if r.status_code in _RETRYABLE_STATUS:
        return True
    if r.status_code == 400:
        try:
            body = r.json() or {}
            typ = str(body.get("type") or "")
            code = str(body.get("code") or "")
            if ("internal_server_error" in typ or "unavailable" in typ
                    or code in ("1000", "3700")):
                return True
        except Exception:
            pass
    return False


_MISTRAL_CLEAN_RE = __import__("re").compile(r"!\[[^\]]*\]\([^)]*\)")


def _qwen_ocr_batch(api_key: str, pdf_path: str, start: int, end: int,
                    timeout: int = 600) -> list[dict]:
    """通义 qwen3.5-ocr 整批 PDF 解析（data URL 传入，50 页内一批）。

    返回按 pageNum 分组的 pages 列表；figure 块（纯图片）跳过。
    """
    import pypdfium2 as pdfium
    with tempfile.TemporaryDirectory(prefix="shushou_qwen_") as tmp:
        part = Path(tmp) / f"part-{start + 1}-{end}.pdf"
        src = pdfium.PdfDocument(pdf_path)
        dst = pdfium.PdfDocument.new()
        dst.import_pages(src, list(range(start, end)))
        dst.save(str(part))
        src.close()
        dst.close()

        b64 = base64.b64encode(part.read_bytes()).decode("ascii")
        payload = {
            "model": "qwen3.5-ocr",
            "ocr_options": {"task": "document_parsing"},
            "input": [{"role": "user", "content": [
                {"type": "input_file", "file_url": f"data:application/pdf;base64,{b64}"}
            ]}],
        }
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        with httpx.Client(timeout=timeout) as client:
            r = _post_retry(client, "https://dashscope.aliyuncs.com/compatible-mode/v1/responses",
                            json=payload, headers=headers, timeout=timeout)
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
        data = r.json() or {}

    ocr = ((((data.get("output") or [{}])[0]).get("content") or [{}])[0]).get("ocr_result") or {}
    by_page: dict[int, list[str]] = {}
    for block in ocr.get("layouts") or []:
        if block.get("type") == "figure":  # 纯图片块，拆书用不上
            continue
        md = (block.get("markdownContent") or "").strip()
        if not md:
            continue
        md = _MISTRAL_CLEAN_RE.sub("", md).strip()
        if not md:
            continue
        pg = int(block.get("pageNum", 0))
        by_page.setdefault(pg, []).append(md)
    return [{"page": pg + 1 + start, "text": "\n\n".join(pieces)}
            for pg, pieces in sorted(by_page.items())]


def _mistral_ocr_batch(api_key: str, pdf_path: str, start: int, end: int,
                       timeout: int = 900) -> list[dict]:
    """上传 [start, end) 页范围的 PDF 副本 → 一次 OCR 全批 → 带页码的 pages 列表。

    Mistral OCR 整本一次提交（服务端并行处理），比逐页快一个数量级；
    50 页一批绕开 files 上传大小/页数限制，页号用 page.index + 偏移修正。
    """
    import pypdfium2 as pdfium
    with tempfile.TemporaryDirectory(prefix="shushou_mistral_") as tmp:
        part = Path(tmp) / f"part-{start + 1}-{end}.pdf"
        src = pdfium.PdfDocument(pdf_path)
        dst = pdfium.PdfDocument.new()
        dst.import_pages(src, list(range(start, end)))
        dst.save(str(part))
        src.close()
        dst.close()

        headers = {"Authorization": f"Bearer {api_key}"}
        with httpx.Client(timeout=timeout) as client:
            # open_files 工厂：每次（重）尝试都重新打开文件，避免重试时上传空文件
            def _open_part():
                return {"file": (part.name, part.open("rb"), "application/pdf")}
            r = _post_retry(client, "https://api.mistral.ai/v1/files", headers=headers,
                            open_files=_open_part,
                            data={"purpose": "ocr"}, timeout=timeout)
            if r.status_code != 200:
                raise RuntimeError(f"上传失败 HTTP {r.status_code}: {r.text[:300]}")
            file_id = (r.json() or {}).get("id")
            if not file_id:
                raise RuntimeError("上传失败：响应中没有文件 ID")
            r = _get_retry(client, f"https://api.mistral.ai/v1/files/{file_id}/url", headers=headers, timeout=timeout)
            if r.status_code != 200:
                raise RuntimeError(f"取签名 URL 失败 HTTP {r.status_code}: {r.text[:300]}")
            url = (r.json() or {}).get("url") or (r.json() or {}).get("signed_url")
            if not url:
                raise RuntimeError("未获得签名 URL")
            data = _mistral_submit(client, headers, {
                "model": "mistral-ocr-latest",
                "document": {"type": "document_url", "document_url": url},
            })
    pages = data.get("pages") or []
    out = []
    for i, page in enumerate(pages):
        md = (page.get("markdown") or page.get("text") or "").strip()
        md = _MISTRAL_CLEAN_RE.sub("", md).strip()
        if md:
            out.append({"page": int(page.get("index", i)) + 1 + start, "text": md})
    return out


_MISTRAL_BATCH_PAGES = 50

# 页覆盖率校验阈值：单页补偿是主修复手段；补偿后仍缺页在容忍范围内视为
# 空白/插图页（警告上报，写空占位页保持页号连续），超容忍或连续缺页视为
# API 漏页 → 显式失败（宁可报错，不静默缺页入库）。
MISSING_TOLERANCE = 2
MAX_CONSECUTIVE_MISSING = 3


def _max_consecutive(nums: list[int]) -> int:
    """最长连续整数段长度（判「连续缺页」用）。"""
    if not nums:
        return 0
    s = sorted(nums)
    best = cur = 1
    for a, b in zip(s, s[1:]):
        cur = cur + 1 if b == a + 1 else 1
        best = max(best, cur)
    return best


def _repair_missing_pages(pages: list[dict], total: int, pdf_path: str, api_key: str,
                          vendor: str, batch_fn, provider) -> tuple[list[dict], list[int]]:
    """页覆盖率校验 + 单页补偿：整批成功但漏页时，逐页重取修复。

    返回（修复后 pages, 仍缺页码列表）。缺页不补 = 整本静默缺页入库，
    比显式失败更危险（2026-08-19 全项目审查实锤）。
    """
    got = {int(p["page"]) for p in pages}
    missing = [p for p in range(1, total + 1) if p not in got]
    for p in missing[:]:
        try:
            if vendor in ("mistral", "qwen"):
                rep = batch_fn(api_key, pdf_path, p - 1, p)
            else:  # glm 等逐页视觉模式
                png = _page_to_png(pdf_path, p - 1, dpi=130)
                text = _call_vision(provider, api_key, png)
                rep = [{"page": p, "text": text}] if text else []
            if rep:
                pages.extend(rep)
                missing.remove(p)
        except Exception:
            traceback.print_exc()
            continue
    return pages, missing


def parse_cloud_pdf(pdf_path: str, vendor: str, api_key: str,
                    progress_cb=None) -> dict:
    """云端 OCR → 每页 markdown（带页码）。

    返回 {"ok": True, "pages": [{"page": 1, "text": "..."}, ...]}
    mistral 走整本批次模式（快）；glm/qwen 逐页视觉模式。
    成功前做页覆盖率校验：漏页先单页补偿，仍缺且在容忍内 → 空占位页 + warning；
    超容忍/连续缺页 → 显式失败（不静默缺页入库）。
    """
    from pdf_backend import PdfDocument
    provider = cloud_provider(vendor)
    if provider is None:
        return {"ok": False, "reason": "engine", "message": f"未知云端引擎：{vendor}"}
    try:
        with PdfDocument(pdf_path) as doc:
            total = doc.page_count
    except Exception as e:
        return {"ok": False, "reason": "engine", "message": f"打开 PDF 失败：{e}"}

    pages = []
    if vendor in ("mistral", "qwen"):
        batch_fn = _mistral_ocr_batch if vendor == "mistral" else _qwen_ocr_batch
        start = 0
        try:
            for start in range(0, total, _MISTRAL_BATCH_PAGES):
                end = min(start + _MISTRAL_BATCH_PAGES, total)
                # 批级重试：单批失败（如某页解析抖动）退避重试，别整本作废
                batch_err = None
                for attempt in range(_RETRY_ATTEMPTS):
                    try:
                        pages.extend(batch_fn(api_key, pdf_path, start, end))
                        batch_err = None
                        break
                    except Exception as e:
                        batch_err = e
                        if attempt < _RETRY_ATTEMPTS - 1:
                            _retry_sleep(attempt)
                if batch_err is not None:
                    raise batch_err
                if progress_cb:
                    progress_cb(end, total)
        except Exception as e:
            traceback.print_exc()
            return {
                "ok": False,
                "reason": "engine",
                "message": f"第 {start + 1} 页批次解析失败：{e}（检查 API Key / 网络 / 余额）",
            }
        if not pages:
            return {"ok": False, "reason": "engine", "message": "云端解析未返回任何内容"}
    else:
        for i in range(total):
            try:
                png = _page_to_png(pdf_path, i, dpi=130)
                text = _call_vision(provider, api_key, png)
                if text:
                    pages.append({"page": i + 1, "text": text})
                if progress_cb:
                    progress_cb(i + 1, total)
            except Exception as e:
                traceback.print_exc()
                return {
                    "ok": False,
                    "reason": "engine",
                    "message": f"第 {i + 1} 页解析失败：{e}（检查 API Key / 网络 / 余额）",
                }
        if not pages:
            return {"ok": False, "reason": "engine", "message": "云端解析未返回任何内容"}

    # ── 页覆盖率校验 + 单页补偿（mistral/qwen/glm 共用）──
    batch_fn = _mistral_ocr_batch if vendor == "mistral" else _qwen_ocr_batch
    pages, missing = _repair_missing_pages(pages, total, pdf_path, api_key,
                                           vendor, batch_fn, provider)
    if missing:
        if len(missing) > MISSING_TOLERANCE or _max_consecutive(missing) >= MAX_CONSECUTIVE_MISSING:
            show = missing[:10]
            return {"ok": False, "reason": "missing_pages",
                    "message": f"云端 OCR 缺页过多（{len(missing)} 页：第 {show} 页{'…' if len(missing) > 10 else ''}），"
                               f"疑似服务端漏页，请重试"}
        # 容忍范围内：视为空白/插图页，写空占位页（不生成 chunk，只保页号连续）+ 警告
        for p in missing:
            pages.append({"page": p, "text": ""})
        pages.sort(key=lambda x: int(x["page"]))
        return {"ok": True, "pages": pages,
                "warning": f"第 {missing} 页未解析出内容（可能是空白页/插图页）"}
    return {"ok": True, "pages": pages}
