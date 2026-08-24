"""引擎自检：验证各拆书引擎的真实输出格式仍与本应用预期对齐。

当云端 OCR API 或 MinerU 上游更新后，响应格式可能变化导致拆书悄悄失效。
自检用内置样本（真实教材页）真实调用各引擎，断言输出结构符合预期：
  - fast：文本层检测 + 标题树切块产出非空 chunk
  - mineru：转换产出 markdown 且 parse_markdown_chunks 可切块
  - mistral/qwen/glm：适配函数真实调用 1 页，提取出非空文本
"""
import json
import sys
import tempfile
import traceback
import time
from pathlib import Path

if getattr(sys, "frozen", False):
    BASE = Path(sys._MEIPASS)  # noqa: SLF001
else:
    BASE = Path(__file__).resolve().parent

SAMPLE_PDF = BASE / "assets" / "selfcheck_sample.pdf"

SELFCHECK_TIMEOUT = 600  # 单引擎超时（秒）


def _sample_path() -> Path:
    return SAMPLE_PDF


def check_fast() -> dict:
    """fast 引擎：文本层 + 拆书切块。"""
    from upload_processor import detect_text_layer, extract_chunks
    t0 = time.time()
    p = _sample_path()
    if not p.exists():
        return {"engine": "fast", "ok": False, "detail": "自检样本缺失"}
    detect = detect_text_layer(str(p))
    if not detect.get("ok"):
        return {"engine": "fast", "ok": False,
                "detail": f"文本层检测异常：{detect.get('text_page_ratio')}"}
    chunks = extract_chunks(str(p))
    if not chunks:
        return {"engine": "fast", "ok": False, "detail": "切块结果为空"}
    return {"engine": "fast", "ok": True,
            "detail": f"{detect['pages']} 页文本层正常，切出 {len(chunks)} 块",
            "seconds": round(time.time() - t0, 1)}


def check_mineru() -> dict:
    """MinerU：真实转换内置样本 → markdown 切块。"""
    import mineru_engine
    t0 = time.time()
    if not mineru_engine.engine_available():
        return {"engine": "mineru", "ok": False, "detail": "未安装（跳过）"}
    p = _sample_path()
    if not p.exists():
        return {"engine": "mineru", "ok": False, "detail": "自检样本缺失"}
    try:
        with tempfile.TemporaryDirectory(prefix="shushou_selfcheck_") as tmp:
            res = mineru_engine.convert_pdf(str(p), tmp)
            if not res.get("ok"):
                return {"engine": "mineru", "ok": False,
                        "detail": res.get("message", "转换失败")}
            chunks = mineru_engine.parse_markdown_chunks(res["md_path"])
            if not chunks:
                return {"engine": "mineru", "ok": False,
                        "detail": "转换成功但切块为空（输出格式可能已变）"}
            has_heading = any(c["text"].lstrip().startswith("#") for c in chunks)
            return {"engine": "mineru", "ok": True,
                    "detail": f"转换成功，切出 {len(chunks)} 块"
                              + ("，含标题结构" if has_heading else "（无标题，格式存疑）"),
                    "seconds": round(time.time() - t0, 1)}
    except Exception as e:
        traceback.print_exc()
        return {"engine": "mineru", "ok": False, "detail": f"异常：{e}"}


def check_cloud(vendor: str, api_key: str) -> dict:
    """云端引擎：真实调用 1 页样本，断言适配函数能提取非空文本。"""
    import parse_engine
    t0 = time.time()
    p = _sample_path()
    if not p.exists():
        return {"engine": vendor, "ok": False, "detail": "自检样本缺失"}
    try:
        if vendor == "mistral":
            pages = parse_engine._mistral_ocr_batch(api_key, str(p), 0, 1)
        elif vendor == "qwen":
            pages = parse_engine._qwen_ocr_batch(api_key, str(p), 0, 1)
        else:  # glm：逐页视觉
            provider = parse_engine.cloud_provider(vendor)
            if provider is None:
                return {"engine": vendor, "ok": False, "detail": "未知引擎"}
            png = parse_engine._page_to_png(str(p), 0)
            text = parse_engine._call_vision(provider, api_key, png)
            pages = [{"page": 1, "text": text}]
        texts = [pg.get("text", "").strip() for pg in pages]
        texts = [t for t in texts if t]
        if not texts:
            return {"engine": vendor, "ok": False,
                    "detail": "接口返回成功但未提取到文本（响应结构可能已变）"}
        return {"engine": vendor, "ok": True,
                "detail": f"返回 {len(texts)} 页文本，首段 {len(texts[0])} 字",
                "seconds": round(time.time() - t0, 1)}
    except Exception as e:
        return {"engine": vendor, "ok": False, "detail": f"异常：{str(e)[:200]}"}


def run_selfcheck(cloud_keys: dict | None = None) -> dict:
    """跑全量自检。cloud_keys = {vendor: key}（只测已配 key 的）。"""
    results = [check_fast()]
    results.append(check_mineru())
    for vendor, key in (cloud_keys or {}).items():
        if key:
            results.append(check_cloud(vendor, str(key)))
    ok_all = all(r["ok"] for r in results)
    return {"ok": ok_all, "results": results,
            "summary": f"{sum(1 for r in results if r['ok'])}/{len(results)} 项通过"}


if __name__ == "__main__":
    # 命令行调试：run_selfcheck.py 直接跑（不含云端）
    print(json.dumps(run_selfcheck(), ensure_ascii=False, indent=2))
