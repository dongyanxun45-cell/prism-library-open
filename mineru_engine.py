"""MinerU 本地解析引擎封装（独立进程 subprocess 调用）。

设计：MinerU 依赖 torch（~2GB）+ 模型（~1GB），不适合打包进 App。
采用"独立引擎"方案：引擎装在 ~/.shusou/mineru-venv/，App 通过 subprocess 调用。
首次使用需安装（前端提供引导），安装后拆书可选"高质量解析"。

MinerU CLI 用法：
    mineru -p book.pdf -o out_dir [--pages "1-10"] [-b pipeline|hybrid-engine]
输出：out_dir/<书名>/auto/<书名>.md （整本 markdown）
"""
import json
import re
import shutil
import subprocess
import tempfile
import time
import traceback
from pathlib import Path

HOME = Path.home()
ENGINE_DIR = HOME / ".shusou" / "mineru-venv"
ENGINE_BIN = ENGINE_DIR / "bin" / "mineru"
MODEL_DIR = HOME / ".cache" / "huggingface"

INSTALL_CMDS = [
    "brew install python@3.12",
    "/opt/homebrew/opt/python@3.12/bin/python3.12 -m venv ~/.shusou/mineru-venv",
    "~/.shusou/mineru-venv/bin/pip install -U 'mineru[core]' -i https://mirrors.aliyun.com/pypi/simple",
    "~/.shusou/mineru-venv/bin/mineru-models-download -s modelscope -m pipeline",
    "~/.shusou/mineru-venv/bin/mineru --version",
]


def engine_available() -> bool:
    return ENGINE_BIN.exists() and ENGINE_BIN.is_file()


MODEL_META_FILE = HOME / ".shusou" / "mineru-model-meta.json"
MODELSCOPE_GIT_URL = "https://modelscope.cn/OpenDataLab/PDF-Extract-Kit-1.0.git"


def check_model_update() -> dict:
    """对比本地记录的模型版本与远程 ModelScope master 最新 commit。

    返回 {ok, status: up_to_date|outdated|unknown|error, local, remote, message}
    """
    if not engine_available():
        return {"ok": False, "status": "error", "local": "", "remote": "",
                "message": "MinerU 未安装"}
    local = ""
    try:
        if MODEL_META_FILE.exists():
            local = str(json.loads(MODEL_META_FILE.read_text(encoding="utf-8")).get("commit", ""))
    except Exception:
        local = ""
    # 远程最新 commit（git ls-remote；无 git 时退回 http）
    remote = ""
    try:
        git = shutil.which("git")
        if git:
            out = subprocess.run(
                [git, "ls-remote", MODELSCOPE_GIT_URL, "refs/heads/master"],
                capture_output=True, text=True, timeout=60).stdout.strip()
            remote = out.split("\t")[0].strip() if "\t" in out else ""
        if not remote:
            import urllib.request
            with urllib.request.urlopen(
                    "https://modelscope.cn/api/v1/models/OpenDataLab/PDF-Extract-Kit-1.0/revisions",
                    timeout=15) as r:
                pass  # 详情 API 不含 commit，仅作连通性检查
    except Exception:
        remote = ""
    if not remote:
        return {"ok": False, "status": "error", "local": local, "remote": "",
                "message": "无法连接 ModelScope 获取最新版本信息"}
    if not local or local == "unknown":
        return {"ok": True, "status": "unknown", "local": local, "remote": remote,
                "message": "本机未记录模型版本，无法对比"}
    if local != remote:
        return {"ok": True, "status": "outdated", "local": local, "remote": remote,
                "message": f"模型仓库有新版本（本地 {local[:10]}… → 最新 {remote[:10]}…）"}
    return {"ok": True, "status": "up_to_date", "local": local, "remote": remote,
            "message": "已是最新版本"}


def record_model_meta_from_remote() -> str:
    """无记录时建立版本基准：把远程 commit 记为本地版本。返回 commit（空=失败）。"""
    remote = ""
    try:
        git = shutil.which("git")
        if git:
            out = subprocess.run(
                [git, "ls-remote", MODELSCOPE_GIT_URL, "refs/heads/master"],
                capture_output=True, text=True, timeout=60).stdout.strip()
            remote = out.split("\t")[0].strip() if "\t" in out else ""
    except Exception:
        remote = ""
    try:
        MODEL_META_FILE.parent.mkdir(parents=True, exist_ok=True)
        MODEL_META_FILE.write_text(json.dumps({
            "commit": remote or "unknown",
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }, ensure_ascii=False), encoding="utf-8")
    except Exception:
        return ""
    return remote


def install_commands() -> list[str]:
    return INSTALL_CMDS


# ── 应用内一键安装 ──────────────────────────────────────────
INSTALL_STATUS_FILE = Path.home() / ".shusou" / "mineru-install-status.json"
INSTALL_LOG_FILE = Path.home() / ".shusou" / "mineru-install.log"


def read_install_status() -> dict:
    """读安装状态文件。无文件/损坏时返回空状态。"""
    try:
        if INSTALL_STATUS_FILE.exists():
            return json.loads(INSTALL_STATUS_FILE.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {"running": False, "done": False, "pct": 0, "phase": "",
            "message": "", "log_tail": "", "error": ""}


def install_script_path() -> Path | None:
    """安装脚本位置：打包后从 _MEIPASS 读，开发时在项目目录。"""
    import sys
    if getattr(sys, "frozen", False):
        p = Path(sys._MEIPASS) / "install_mineru.py"  # noqa: SLF001
        return p if p.exists() else None
    return Path(__file__).resolve().parent / "install_mineru.py"


def find_python() -> str | None:
    """找可用的 Python 3.10+ 解释器（MineraU 官方支持 3.10-3.13）。"""
    candidates: list[str] = []
    for minor in (13, 12, 11, 10):
        candidates.append(f"/opt/homebrew/bin/python3.{minor}")
        candidates.append(f"/usr/local/bin/python3.{minor}")
    candidates.append("/opt/homebrew/bin/python3")
    candidates.append("/usr/local/bin/python3")
    # 系统 python3 最后兜底（可能是 3.9，不满足则继续找）
    for cand in candidates:
        p = Path(cand)
        if not p.exists():
            continue
        try:
            out = subprocess.run([cand, "-c",
                                  "import sys;print(sys.version_info[:2])"],
                                 capture_output=True, text=True, timeout=10).stdout.strip()
            major, minor = (int(x) for x in out.strip("()").split(","))
            if (major, minor) >= (3, 10):
                return cand
        except Exception:
            continue
    # 扫描 PATH 里的 python3.x
    for cmd in ("python3.13", "python3.12", "python3.11", "python3.10", "python3"):
        p = shutil.which(cmd)
        if not p:
            continue
        try:
            out = subprocess.run([p, "-c",
                                  "import sys;print(sys.version_info[:2])"],
                                 capture_output=True, text=True, timeout=10).stdout.strip()
            major, minor = (int(x) for x in out.strip("()").split(","))
            if (major, minor) >= (3, 10):
                return p
        except Exception:
            continue
    return None


def uninstall(purge_python: bool = False) -> dict:
    """删除 MinerU 引擎及安装带来的全部痕迹。

    删除：venv + 解析模型 + MinerU 配置 + 安装状态 + pip 下载缓存 + Homebrew 缓存。
    purge_python=True 时额外卸载 Homebrew 安装的 python@3.12。
    返回 {ok, message, freed}（freed = 释放字节数）。
    """
    import shutil as _shutil
    targets: list[Path] = [
        ENGINE_DIR,
        HOME / ".shusou" / "mineru-install-status.json",
        HOME / ".shusou" / "mineru-install.log",
        HOME / "mineru.json",
        # ModelScope 缓存的 MinerU pipeline 模型
        HOME / ".cache" / "modelscope" / "models" / "OpenDataLab--PDF-Extract-Kit-1.0",
        # HuggingFace 缓存的 MinerU 模型（若从 HF 下载过）
        HOME / ".cache" / "huggingface" / "hub" / "models--opendatalab--PDF-Extract-Kit-1.0",
        HOME / ".cache" / "huggingface" / "hub" / "models--OpenDataLab--PDF-Extract-Kit-1.0",
        # pip 下载缓存（可再生资源：删除只影响下次装包重新下载，不影响任何已安装环境）
        HOME / "Library" / "Caches" / "pip",
    ]
    freed = 0
    for t in targets:
        if not t.exists():
            continue
        try:
            if t.is_dir():
                for f in t.rglob("*"):
                    try:
                        if f.is_file():
                            freed += f.stat().st_size
                    except OSError:
                        pass
            else:
                freed += t.stat().st_size
            if t.is_dir():
                _shutil.rmtree(t, ignore_errors=True)
            else:
                t.unlink(missing_ok=True)
        except Exception as e:
            traceback.print_exc()
            return {"ok": False, "reason": "error",
                    "message": f"删除失败：{t}：{e}",
                    "freed": freed}
    # Homebrew 缓存（官方清理命令，只删过期下载缓存；释放量按前后差值精确统计）
    brew = shutil.which("brew")
    if brew:
        try:
            cache_dir = HOME / "Library" / "Caches" / "Homebrew"

            def _dir_size(p: Path) -> int:
                total = 0
                for f in p.rglob("*"):
                    try:
                        if f.is_file():
                            total += f.stat().st_size
                    except OSError:
                        pass
                return total

            if cache_dir.is_dir():
                before = _dir_size(cache_dir)
                subprocess.run([brew, "cleanup", "--prune=all"],
                               capture_output=True, text=True, timeout=300)
                after = _dir_size(cache_dir) if cache_dir.is_dir() else 0
                freed += max(0, before - after)
            # 可选：连带卸载 Homebrew 的 Python 3.12（默认保留，通用软件）
            if purge_python:
                for formula in ("python@3.12",):
                    cellar = Path("/opt/homebrew") / "Cellar" / formula
                    before = _dir_size(cellar) if cellar.is_dir() else 0
                    proc = subprocess.run([brew, "uninstall", formula],
                                          capture_output=True, text=True, timeout=600)
                    after = _dir_size(cellar) if cellar.is_dir() else 0
                    freed += max(0, before - after)
                    if proc.returncode != 0:
                        try:
                            with open(INSTALL_LOG_FILE, "a", encoding="utf-8") as f:
                                f.write(f"brew uninstall {formula} 失败：{proc.stderr[-300:]}\n")
                        except Exception:
                            pass
        except Exception:
            traceback.print_exc()
    return {"ok": True, "message": f"MinerU 已卸载，释放约 {freed / 1024 ** 3:.2f} GB",
            "freed": freed}


def start_install(python_bin: str, script: Path, extra_args: list[str] | None = None) -> None:
    """后台启动安装/更新脚本（脱离 App 进程，App 退出继续）。"""
    STATUS_FILE_ = INSTALL_STATUS_FILE
    # 初始化状态文件为「即将开始」
    STATUS_FILE_.parent.mkdir(parents=True, exist_ok=True)
    STATUS_FILE_.write_text(json.dumps({
        "phase": "venv", "pct": 0, "message": "正在启动…",
        "log_tail": "", "running": True, "done": False, "error": "",
        "ts": int(time.time()),
    }, ensure_ascii=False), encoding="utf-8")
    cmd = [python_bin, str(script), "--venv", str(ENGINE_DIR)] + (extra_args or [])
    subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        start_new_session=True, close_fds=True,
    )


def start_engine_install(update_models: bool = False) -> dict:
    """一键安装 / 更新 MinerU 模型的完整编排（桌面桥与 Web API 共用）。

    update_models=False：安装引擎（已安装则直接返回 installed）；
    update_models=True：删旧缓存强制重下 ModelScope 最新版模型。
    返回结构与 native_bridge 对应方法一致。
    """
    if update_models:
        if not engine_available():
            return {"ok": False, "reason": "not_installed", "message": "MinerU 未安装"}
    else:
        if engine_available():
            return {"ok": True, "message": "MinerU 已安装", "installed": True}
    st = read_install_status()
    if st.get("running"):
        return {"ok": False, "reason": "busy",
                "message": "安装/更新已在进行中"}
    python_bin = find_python()
    if not python_bin:
        # 没有 3.10+ 也没关系：安装脚本是纯标准库，任意 python3 都能跑，
        # 脚本内部会检测并自动用 Homebrew 安装 Python 3.12。
        python_bin = shutil.which("python3") or "/usr/bin/python3"
        if not Path(python_bin).exists():
            return {"ok": False, "reason": "no_python",
                    "message": "未找到任何 Python 解释器"}
    script = install_script_path()
    if script is None:
        return {"ok": False, "reason": "no_script", "message": "安装脚本缺失"}
    try:
        start_install(python_bin, script,
                      ["--update-models"] if update_models else None)
        return {"ok": True,
                "message": "模型更新已开始" if update_models else "安装已开始"}
    except Exception as e:
        return {"ok": False, "reason": "error",
                "message": f"启动{'更新' if update_models else '安装'}失败：{e}"}


def install_status_full() -> dict:
    """安装进度 + 是否已装好（进度轮询用，桌面桥与 Web API 共用）。"""
    st = read_install_status()
    st["installed"] = engine_available()
    return st


BATCH_PAGES = 20  # 大书分批：超过该页数每批单独调 MinerU（大文档内部服务易在收尾阶段断连）


def _pdf_page_count(pdf_path: str) -> int:
    try:
        import pypdfium2 as pdfium
        doc = pdfium.PdfDocument(pdf_path)
        n = len(doc)
        doc.close()
        return n
    except Exception:
        return 0


def convert_pdf(pdf_path: str, out_dir: str, pages: str | None = None,
                progress_cb=None) -> dict:
    """调用 MinerU 转换 PDF → markdown。返回 {"ok": True, "md_path": ...}。

    progress_cb(done, total, message)：流式解析 MinerU 输出的 tqdm 进度，
    在 2~60 区间实时推进，并附「已运行 mm:ss / 预计还需」倒计时，避免长解析像卡死。
    大书（>BATCH_PAGES 页）自动分批转换后合并，避免 MinerU 内部服务断连。
    """
    if not engine_available():
        return {"ok": False, "reason": "no_engine",
                "message": "MinerU 解析引擎未安装，请先在设置中安装（需约 4GB 磁盘）"}
    total = _pdf_page_count(pdf_path)
    if total > BATCH_PAGES and not pages:
        return _convert_batched(pdf_path, out_dir, total, progress_cb)
    return _convert_range(pdf_path, out_dir, None, None, progress_cb, None)


def _convert_batched(pdf_path: str, out_dir: str, total: int, progress_cb=None) -> dict:
    """大书分批转换：每批 BATCH_PAGES 页，逐批调 MinerU 后合并 markdown。

    - 断点续跑：成功批次缓存到 ~/.shusou/mineru_cache/<key>/，重跑直接跳过。
    - 自动重试：批次失败（MinerU 内部服务随机断连）自动重试至多 3 次，间隔冷却。
    """
    import hashlib
    import math
    import shutil as _shutil
    n_batches = math.ceil(total / BATCH_PAGES)
    key = hashlib.sha1(f"{pdf_path}:{Path(pdf_path).stat().st_size}".encode()).hexdigest()[:12]
    cache_root = HOME / ".shusou" / "mineru_cache" / key
    cache_root.mkdir(parents=True, exist_ok=True)
    parts: list[str] = []
    paged_parts: list[str] = []
    for i in range(n_batches):
        s = i * BATCH_PAGES
        e = min(total - 1, (i + 1) * BATCH_PAGES - 1)
        cached = cache_root / f"batch_{i:02d}.md"
        paged_cache = cache_root / f"batch_{i:02d}.paged.md"
        # 断点续跑：必须 md + paged 成对存在才算该批完成。
        # 只有 md（上次在写 paged 前崩溃/旧缓存）时重跑该批——否则合并出的
        # _merged_paged.md 静默缺整批页面（2026-08-19 全项目审查实锤）。
        if cached.exists() and paged_cache.exists():
            parts.append(cached.read_text(encoding="utf-8", errors="ignore"))
            paged_parts.append(paged_cache.read_text(encoding="utf-8", errors="ignore"))
            if progress_cb:
                try:
                    overall = 2 + int((i + 1) * 58.0 / n_batches)
                    progress_cb(overall, 100,
                                f"[第 {i + 1}/{n_batches} 批] 已缓存，跳过（断点续跑）")
                except Exception:
                    pass
            continue
        sub = cache_root / f"batch_{i:02d}_work"
        res: dict | None = None
        for attempt in range(3):
            _shutil.rmtree(sub, ignore_errors=True)
            sub.mkdir(parents=True, exist_ok=True)
            try_note = f"（自动重试 {attempt + 1}/3）" if attempt else ""

            def wrapped(done: int, _total: int, message: str = ""):
                # 批内进度（0-100）线性映射到全局区间，批间连续不跳
                if progress_cb:
                    overall = 2 + int((i * 100 + max(0, min(100, done))) * (58.0 / n_batches) / 100)
                    import re as _re
                    message = _re.sub(r"总进度 \d+%", f"总进度 {overall}%", message)
                    progress_cb(min(overall, 60), _total,
                                f"[第 {i + 1}/{n_batches} 批 · 第 {s + 1}-{e + 1} 页]{try_note} {message}")

            res = _convert_range(pdf_path, str(sub), s, e, wrapped, None)
            if res.get("ok"):
                break
            time.sleep(6)  # 内部服务崩溃后冷却再试
        if not res or not res.get("ok"):
            msg = f"第 {i + 1}/{n_batches} 批（第 {s + 1}-{e + 1} 页）重试 3 次仍失败：{res.get('message', '') if res else ''}"
            return {"ok": False, "reason": "engine_error", "message": msg}
        md_text = Path(res["md_path"]).read_text(encoding="utf-8", errors="ignore")
        cached.write_text(md_text, encoding="utf-8")
        # 带页码的 md：写缓存（供断点续跑复用）
        paged_src = res.get("paged_md_path")
        if paged_src:
            paged_text = Path(paged_src).read_text(encoding="utf-8", errors="ignore")
            paged_cache = cache_root / f"batch_{i:02d}.paged.md"
            paged_cache.write_text(paged_text, encoding="utf-8")
            paged_parts.append(paged_text)
        _shutil.rmtree(sub, ignore_errors=True)
        parts.append(md_text)
    # 完整性断言：每批都必须有 paged md（成对缓存/本批产出），否则合并结果
    # 会静默缺页——显式失败让用户重跑（断点缓存会跳过已完成批）。
    if len(paged_parts) != n_batches:
        return {"ok": False, "reason": "engine_error",
                "message": f"MinerU 分批结果不完整（{len(paged_parts)}/{n_batches} 批带页码），"
                           f"请重新拆书（已完成批次会自动续跑）"}
    merged = Path(out_dir) / "_merged.md"
    merged.write_text("\n\n".join(parts), encoding="utf-8")
    result: dict = {"ok": True, "md_path": str(merged)}
    if paged_parts:
        paged_merged = Path(out_dir) / "_merged_paged.md"
        paged_merged.write_text("\n\n".join(paged_parts), encoding="utf-8")
        result["paged_md_path"] = str(paged_merged)
    if progress_cb:
        try:
            progress_cb(100, 100, "解析完成")
        except Exception:
            pass
    # 全部成功：清理断点缓存
    import shutil as _shutil
    _shutil.rmtree(cache_root, ignore_errors=True)
    return result


def _convert_range(pdf_path: str, out_dir: str, start: int | None, end: int | None,
                   progress_cb=None, batch: tuple[int, int] | None = None) -> dict:
    """转换单段页码范围（start/end 为 0 基页索引，None=全书）。"""
    cmd = [str(ENGINE_BIN), "-p", pdf_path, "-o", out_dir, "-b", "pipeline",
           "-m", "ocr"]  # 扫描件明确走 OCR 方法，跳过 auto 检测
    if start is not None and end is not None:
        cmd += ["-s", str(start), "-e", str(end)]
    t0 = time.time()

    def _emit(done: int, message: str):
        if progress_cb:
            try:
                progress_cb(done, 100, message)
            except Exception:
                pass

    def _fmt(seconds: float) -> str:
        mm, ss = divmod(int(seconds), 60)
        hh, mm = divmod(mm, 60)
        return f"{hh}:{mm:02d}:{ss:02d}" if hh else f"{mm:02d}:{ss:02d}"

    def _stage_cn(st: str) -> str:
        # 子阶段归并到大类：OCR det/rec 是流水线交替输出的，显示成同一名称避免文字来回跳
        if st.startswith("Layout"):
            return "版面识别"
        if st.startswith("MFR"):
            return "公式识别"
        if st.startswith("Table"):
            return "表格处理"
        if st.startswith("OCR"):
            return "文字识别"
        if st.startswith("Seal"):
            return "印章识别"
        if st.startswith("Processing pages"):
            return "页面处理"
        return st

    prefix = f"[批次 {batch[0]}/{batch[1]}] " if batch else ""

    try:
        _emit(2, "正在启动 MinerU 引擎（模型加载较慢，请耐心等待）…")
        env = {"PATH": str(ENGINE_DIR / "bin") + ":" + _default_path(),
               "HOME": str(HOME),
               "HF_HOME": str(HOME / ".cache" / "huggingface"),
               "PYTHONUNBUFFERED": "1"}
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                bufsize=0, env=env)
    except Exception as e:
        traceback.print_exc()
        return {"ok": False, "reason": "engine_error", "message": f"MinerU 启动失败：{e}"}

    total_pages = 0
    parsed_pct = 0          # tqdm 输出的最大百分比
    stage = ""              # 当前阶段名（Layout/OCR/Processing…）
    pp_cur = 0              # 「Processing pages」的当前页（算 ETA 用）
    last_emit_ts = time.time()
    last_hb_ts = time.time()
    err_tail: list[str] = []
    rc: int | None = None
    try:
        assert proc.stdout is not None
        import select

        def _handle_seg(seg: str):
            nonlocal total_pages, parsed_pct, stage, pp_cur, last_emit_ts, err_tail
            err_tail.append(seg)
            if len(err_tail) > 40:
                err_tail = err_tail[-40:]
            m_total = re.search(r"(\d+)\s+pages total", seg)
            if m_total and not total_pages:
                total_pages = int(m_total.group(1))
            # tqdm 段：「阶段名:  34%|████  | 12/35 …」（进度块夹在两个 | 之间）
            m_tq = re.match(r"^([A-Za-z][\w\- ]{0,40}?):\s+(\d{1,3})%\|\s*[^|]*\|\s*(\d+)/(\d+)", seg)
            if m_tq:
                stage = m_tq.group(1).strip()
                pct = int(m_tq.group(2))
                cur = int(m_tq.group(3))
                parsed_pct = max(parsed_pct, pct)
                if stage == "Processing pages":
                    pp_cur = cur
                now = time.time()
                if now - last_emit_ts >= 2.0:  # 阶段节流：每 2 秒最多一次
                    last_emit_ts = now
                    elapsed = now - t0
                    overall = 2 + int(parsed_pct * 0.58)
                    # 只显示全局总进度（阶段内百分比会回跳，不展示）
                    msg = (f"MinerU 解析中 · {_stage_cn(stage)}"
                           f" · 总进度 {overall}% · 已运行 {_fmt(elapsed)}")
                    if total_pages:
                        msg += f" · 共 {total_pages} 页"
                    # 「Processing pages」阶段有页进度 → 动态预计剩余
                    if stage == "Processing pages" and cur > 0 and total_pages:
                        per_page = elapsed / cur
                        eta = max(0, per_page * (total_pages - cur))
                        msg += f" · 预计还需约 {_fmt(eta)}"
                    _emit(overall, msg)
            if "DocAnalysis init" in seg:
                stage = "加载模型中"

        buf = ""
        while True:
            # select 0.5s 轮询：read(1) 不会长期阻塞，保证秒表心跳严格每 1 秒走
            try:
                readable, _, _ = select.select([proc.stdout], [], [], 0.5)
            except (ValueError, OSError):
                break
            if readable:
                # FileIO(buffering=0) 的 read() 立即返回可用字节（与 select 兼容，不阻塞等满）
                data = proc.stdout.read(4096)
                if not data:
                    break  # EOF：管道已关闭
                buf += data.decode("utf-8", errors="replace")
                while True:
                    ir = buf.find("\r")
                    inl = buf.find("\n")
                    if ir < 0 and inl < 0:
                        break
                    idx = min(i for i in (ir, inl) if i >= 0)
                    seg, buf = buf[:idx], buf[idx + 1:]
                    seg = seg.strip()
                    if seg:
                        _handle_seg(seg)
            elif proc.poll() is not None:
                break
            # 秒表心跳：每 1 秒更新一次「已运行」，让倒计时逐秒走
            now = time.time()
            if now - last_hb_ts >= 1.0:
                last_hb_ts = now
                overall = 2 + int(parsed_pct * 0.58)
                msg = (f"MinerU 解析中 · {_stage_cn(stage) or '加载模型'}"
                       f" · 总进度 {overall}% · 已运行 {_fmt(now - t0)}")
                if total_pages:
                    msg += f" · 共 {total_pages} 页"
                _emit(overall, msg)
            if now - t0 > 1800:
                proc.kill()
                proc.wait()
                return {"ok": False, "reason": "engine_error",
                        "message": "MinerU 解析超时（30 分钟）"}
        # 收尾：清空剩余 buf 中最后一段
        tail_seg = buf.strip()
        if tail_seg:
            _handle_seg(tail_seg)
        rc = proc.wait()
        if rc != 0:
            err = "\n".join(err_tail)[-800:]
            return {"ok": False, "reason": "engine_error", "message": f"MinerU 解析失败：{err}"}
        _emit(60, "MinerU 解析完成，正在整理 Markdown…")
        md = _find_md(Path(out_dir))
        if md is None:
            return {"ok": False, "reason": "engine_error", "message": "MinerU 未生成 Markdown 输出"}
        # 生成带页码的 markdown（middle.json → 每页 <!-- PAGE:N -->）
        paged_md = _write_paged_md(Path(out_dir), base_page=start or 0)
        _emit(100, "解析完成")
        return {"ok": True, "md_path": str(md), "paged_md_path": paged_md}
    except Exception as e:
        traceback.print_exc()
        return {"ok": False, "reason": "engine_error", "message": f"MinerU 调用失败：{e}"}


def _default_path() -> str:
    return "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin"


def _find_md(out_dir: Path) -> Path | None:
    """在 MinerU 输出目录递归查找 .md 文件。"""
    if not out_dir.exists():
        return None
    for p in out_dir.rglob("*.md"):
        return p
    return None


def _find_middle(out_dir: Path) -> Path | None:
    """在 MinerU 输出目录递归查找 _middle.json（带页码的中间结果）。"""
    if not out_dir.exists():
        return None
    for p in out_dir.rglob("*_middle.json"):
        return p
    return None


def _title_level(title_text: str, ocr_level: int) -> int:
    """中文教材标题层级（篇>章>节>小节）重判。

    OCR 的 title level 常把「第一节疟原虫」与「【生活史】」判为同级，导致标题栈
    互相截断、路径丢掉节级（第十一章 > 【生活史】——疟原虫与同章的隐孢子虫分不清）。
    「第X章/节」是中文教材通用编号惯例（语言层模式，非领域知识）。
    """
    if re.match(r"^第[一二三四五六七八九十百\d]+[篇章]", title_text):
        return 1
    if re.match(r"^第[一二三四五六七八九十百\d]+节", title_text):
        return 2
    if re.match(r"^【|^[（(][一二三四五六七八九十\d]+[）)]|^\d+[.、]", title_text):
        return 3
    return max(int(ocr_level or 0), 2)


def _normalize_heading_level(title_text: str, h: int) -> int:
    """按中文教材编号惯例重判标题层级（mistral 云端 OCR 的 # 常全标 ## 失真）。

    与 _title_level 同思路，但给 parse_markdown_text 用（其输入是已带 # 的 markdown，
    fast/MinerU 的 # 已正确、重判幂等；mistral 的 # 全 ##、靠编号惯例修正）。
    「第X章/篇」=1、「第X节」=2、「【小节】/一、」=3、「（一）」=4；无编号保持原 # 级数。
    """
    if re.match(r"^第[一二三四五六七八九十百\d]+[篇章]", title_text):
        return 1
    if re.match(r"^第[一二三四五六七八九十百\d]+节", title_text):
        return 2
    if h == 2 and re.match(r"^【", title_text):
        # 只修云端 OCR 常见的「全部标题被压成 ##」场景。显式 # 【附录】或
        # #### 【注意】保留原层级，避免把根标题挂进上一章、或抬高深层提示标题。
        return 3
    if re.match(r"^[（(][一二三四五六七八九十\d]+[）)]", title_text):
        return 4
    if re.match(r"^[一二三四五六七八九十\d]+[、.．]", title_text):
        return 3
    return h


def middle_to_paged_md(middle_path: str | Path, base_page: int = 0) -> str:
    """把 MinerU 的 middle.json 转成带页码标记的 markdown。

    - 每页开头插入 <!-- PAGE:N -->（N 为 1 基绝对页码 = base_page + page_idx + 1）
    - title 块按 _title_level 重建 # 标题层级（OCR level 失真时按编号惯例修正），
      让 parse_markdown_chunks 的标题栈产出「篇 > 章 > 节 > 小节」完整路径
    - 文本按 block.index 排序（MinerU 的阅读顺序）
    """
    import json as _json
    data = _json.loads(Path(middle_path).read_text(encoding="utf-8", errors="ignore"))
    out: list[str] = []
    for page in data.get("pdf_info", []):
        pid = base_page + int(page.get("page_idx", 0)) + 1
        out.append(f"<!-- PAGE:{pid} -->")
        blocks = sorted(page.get("para_blocks", []) or [],
                        key=lambda b: b.get("index", 0))
        for blk in blocks:
            lines: list[str] = []
            for ln in blk.get("lines", []) or []:
                text = "".join(s.get("content", "") for s in (ln.get("spans") or []))
                if text.strip():
                    lines.append(text.strip())
            if not lines:
                continue
            btype = blk.get("type", "text")
            if btype == "title":
                joined = " ".join(lines)
                level = _title_level(joined, int(blk.get("level", 1)))
                out.append(f"{'#' * min(level, 6)} {joined}")
            elif btype in ("table_body", "table_header", "table_caption"):
                # 表格行：用 | 连接保持可读
                out.append("| " + " | ".join(lines) + " |")
            else:
                out.append(" ".join(lines))
    return "\n".join(out)


def _write_paged_md(out_dir: Path, base_page: int) -> str | None:
    """在批次输出目录生成带页码的 md 文件，返回路径（无 middle.json 时 None）。"""
    mid = _find_middle(out_dir)
    if mid is None:
        return None
    paged = Path(out_dir) / "_paged.md"
    paged.write_text(middle_to_paged_md(mid, base_page), encoding="utf-8")
    return str(paged)


def parse_markdown_text(text: str, target_chars: int = 900, max_chars: int | None = None,
                        sentence_flush: bool = False) -> list[dict]:
    """把 markdown 文本按标题切分为 chunk（fast / MinerU / 云端 OCR 统一切块核心）。

    规则：以 # ~ ##### 标题为章节锚点；连续段落累积到目标长度切块。
    支持 <!-- PAGE:N --> 页码标记：chunk 的 page 取起始页。
    target_chars: 切块目标字符数；max_chars: 切块上限（默认=target，单一阈值）。
    sentence_flush: True 时在 target~max 之间遇句末标点提前 flush（fast 精细切块）。
    返回 [{"section": ..., "title_path": ..., "page": N, "text": ...}]。
    """
    max_chars = max_chars or target_chars
    lines = text.split("\n")
    chunks: list[dict] = []
    path_stack: list[tuple[int, str]] = []  # 当前标题栈 (level, title)，用于生成全路径 section
    buf: list[str] = []
    buf_len = 0
    cur_page = 0
    buf_page = 0
    last_content_page = 0  # 最后一行正文/标题实际所在的页（page_end 以此为准）

    def flush():
        nonlocal buf, buf_len, buf_page, last_content_page
        content = "\n".join(buf).strip()
        if content:
            chunks.append({
                "section": " > ".join(t for _, t in path_stack) or "全书",
                "title_path": [{"title": t, "level": lv} for lv, t in path_stack],
                "page": buf_page or cur_page,
                # page_end = 最后写入正文的页：不能用 cur_page——「PAGE:N 标记后
                # 紧跟新标题」时 cur_page 已是新页，但上一块内容全在旧页（多算一页）
                "page_end": last_content_page or cur_page,
                "text": content,
            })
        buf = []
        buf_len = 0
        buf_page = 0
        last_content_page = 0

    for line in lines:
        # 页码标记：<!-- PAGE:N --> → 更新当前页（此时还未写入任何内容，不更新 last_content_page）
        pm = re.match(r"^<!--\s*PAGE:(\d+)\s*-->$", line.strip())
        if pm:
            cur_page = int(pm.group(1))
            if not buf:
                buf_page = cur_page
            continue
        m = re.match(r"^(#{1,5})\s+(.*)$", line.strip())
        if m:
            flush()
            h = len(m.group(1))
            title_text = m.group(2).strip()
            # 编号惯例重判层级（mistral 云端 OCR 的 # 全标 ##，靠编号惯例修正）
            h = _normalize_heading_level(title_text, h)
            # 「第X节」标题：若栈顶是无编号标题（非第X章/篇/节、非一、/（一）编号、非【】小节），
            # 它其实是章标题（mistral 丢了「第七章」编号），提升为 level 1，让节继承章父标题。
            # 「【分类】【生活史】」这类方括号标题是教材的结构性小节，不是丢编号的章标题，
            # 不能提升——否则被误提为 level 1 与「第X篇/章」同级，标题栈错乱（2026-08-19 疟原虫 case）。
            if h == 2 and path_stack and path_stack[-1][0] >= 2:
                top_lv, top_t = path_stack[-1]
                numbered = (
                    re.match(r"^第[一二三四五六七八九十百\d]+[篇章节]", top_t)
                    or re.match(r"^[（(][一二三四五六七八九十\d]+[）)]", top_t)
                    or re.match(r"^[一二三四五六七八九十\d]+[、.．]", top_t)
                    or re.match(r"^【", top_t)
                )
                if not numbered:
                    path_stack[-1] = (1, top_t)
            # 标题栈：截断比当前层级更深/相等的，压入本层
            path_stack = [(lv, t) for lv, t in path_stack if lv < h] + [(h, title_text)]
            buf.append(f"## {title_text}")
            buf_len += len(title_text) + 4
            buf_page = cur_page
            last_content_page = cur_page
            continue
        # 跳过纯目录行（含 … 点线 + 页码）
        if re.match(r"^[^\n]*\.{3,}[^\n]*\d+\s*$", line.strip()) and "…" in line or re.match(r"^[\s.…]+\d{1,4}\s*$", line.strip()):
            continue
        if not line.strip():
            continue
        if not buf and cur_page:
            buf_page = cur_page
        buf.append(line.rstrip())
        buf_len += len(line)
        last_content_page = cur_page
        if sentence_flush:
            if buf_len >= target_chars and len(buf) >= 2:
                if buf_len >= max_chars:
                    flush()
                elif re.search(r"[。！？.!?]$", buf[-1]):
                    flush()
        else:
            if buf_len >= target_chars:
                flush()
    flush()
    return chunks


def parse_markdown_chunks(md_path: str, target_chars: int = 900, max_chars: int | None = None,
                          sentence_flush: bool = False) -> list[dict]:
    """读 markdown 文件 → parse_markdown_text 切块。"""
    text = Path(md_path).read_text(encoding="utf-8", errors="ignore")
    return parse_markdown_text(text, target_chars, max_chars, sentence_flush)
