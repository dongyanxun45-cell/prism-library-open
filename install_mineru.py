"""MinerU 引擎安装脚本（棱镜书库 App 调用，独立进程后台运行）。

进度通过状态文件上报：~/.shusou/mineru-install-status.json
  {"phase": str, "pct": int, "message": str, "log_tail": str,
   "running": bool, "done": bool, "error": str, "ts": int}
完整日志：~/.shusou/mineru-install.log

用法：python3 install_mineru.py --venv ~/.shusou/mineru-venv [--mirror URL]
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HOME = Path.home()
STATUS_FILE = HOME / ".shusou" / "mineru-install-status.json"
LOG_FILE = HOME / ".shusou" / "mineru-install.log"
DEFAULT_MIRROR = "https://mirrors.aliyun.com/pypi/simple"

# 阶段定义：(key, 阶段完成时 pct, 描述)
PHASES = [
    ("python", 5, "准备 Python 3.12（缺失时自动用 Homebrew 安装）"),
    ("venv", 10, "创建独立 Python 环境"),
    ("deps", 35, "安装 MinerU 及其依赖（2-4GB，最耗时）"),
    ("models", 88, "下载解析模型（1-2GB，走国内 ModelScope 源）"),
    ("verify", 100, "验证安装"),
]

_LOG_TAIL_CAP = 4000  # 状态文件里的日志尾部字符数上限


def _find_good_python() -> str | None:
    """找 Python 3.10-3.13（MinerU 不支持 3.14+，依赖 Requires-Python <3.14）。"""
    bases: list[Path] = []
    for minor in (13, 12, 11, 10):
        for prefix in (Path("/opt/homebrew"), Path("/usr/local")):
            bases.append(prefix / "opt" / f"python@3.{minor}" / "bin")
            bases.append(prefix / "bin")
    for base in bases:
        for minor in (13, 12, 11, 10):
            p = base / f"python3.{minor}"
            if p.exists():
                return str(p)
    for cmd in ("python3.13", "python3.12", "python3.11", "python3.10"):
        p = shutil.which(cmd)
        if p:
            return p
    return None


def _remote_model_commit() -> str:
    """远程 ModelScope master 最新 commit（空串 = 获取失败）。"""
    git = shutil.which("git")
    if not git:
        return ""
    try:
        out = subprocess.run(
            [git, "ls-remote",
             "https://modelscope.cn/OpenDataLab/PDF-Extract-Kit-1.0.git",
             "refs/heads/master"],
            capture_output=True, text=True, timeout=60).stdout.strip()
        return out.split("\t")[0].strip() if "\t" in out else ""
    except Exception:
        return ""


def _record_model_meta() -> str:
    """把远程 master commit 记为本机模型版本，返回记录的 commit（空=失败）。"""
    try:
        commit = _remote_model_commit()
        meta = HOME / ".shusou" / "mineru-model-meta.json"
        meta.parent.mkdir(parents=True, exist_ok=True)
        meta.write_text(json.dumps({
            "commit": commit or "unknown",
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }, ensure_ascii=False), encoding="utf-8")
        _log(f"模型版本已记录：{commit or 'unknown'}")
        return commit
    except Exception:
        _log("模型版本记录失败（不影响使用）")
        return ""


def _log(msg: str):
    try:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(msg.rstrip() + "\n")
    except Exception:
        pass
    print(msg.rstrip(), flush=True)


def _write_status(phase: str, pct: int, message: str, log_tail: str = "",
                  running: bool = True, done: bool = False, error: str = ""):
    data = {
        "phase": phase, "pct": int(pct), "message": message,
        "log_tail": log_tail[-_LOG_TAIL_CAP:],
        "running": running, "done": done, "error": error,
        "ts": int(time.time()),
    }
    try:
        STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = STATUS_FILE.with_name(f".{STATUS_FILE.name}.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        tmp.replace(STATUS_FILE)
    except Exception:
        pass


def _init_log():
    try:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG_FILE, "w", encoding="utf-8"):
            pass
    except Exception:
        pass


def _run_streaming(cmd: list[str], phase_key: str, pct_from: int, pct_to: int,
                   message: str, env: dict | None = None,
                   timeout: int | None = None) -> tuple[int, str]:
    """运行子进程，逐行读输出：完整写日志 + 更新状态文件（含百分比解析）。"""
    _log("$ " + " ".join(cmd))
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1, env=env, errors="replace",
    )
    tail: list[str] = []
    start = time.time()
    assert proc.stdout is not None
    for raw in proc.stdout:
        if timeout and time.time() - start > timeout:
            proc.kill()
            return 124, "\n".join(tail)
        line = raw.rstrip()
        _log(line)
        tail.append(line)
        if len(tail) > 40:
            tail = tail[-40:]
        pct = pct_from
        m = re.search(r"(\d{1,3})\s*%", line)
        if m:
            inner = max(0, min(100, int(m.group(1))))
            pct = pct_from + int((pct_to - pct_from) * inner / 100)
        _write_status(phase_key, pct, message, log_tail="\n".join(tail))
    proc.wait()
    return proc.returncode, "\n".join(tail)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--venv", required=True)
    ap.add_argument("--mirror", default=DEFAULT_MIRROR)
    ap.add_argument("--update-models", action="store_true",
                    help="只更新模型：删除旧模型缓存后重新下载最新版")
    args = ap.parse_args()

    venv = Path(args.venv)
    venv_bin = venv / "bin"
    pip = venv_bin / "pip"
    mineru = venv_bin / "mineru"
    models_dl = venv_bin / "mineru-models-download"
    env = dict(os.environ)
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    env["NO_PROXY"] = env.get("NO_PROXY", "")  # 保留代理设置给 pip/模型下载

    _init_log()

    # ── 模型更新模式：删旧缓存 → 强制重下最新 → 验证 ──
    if args.update_models:
        _write_status("models", 1, "准备更新模型…", running=True)
        _log(f"MinerU 模型更新开始 venv={venv}")
        if not models_dl.exists():
            _write_status("models", 100, "更新失败", running=False, done=True,
                          error="引擎未安装或缺少 mineru-models-download")
            return
        model_dir = HOME / ".cache" / "modelscope" / "models" / "OpenDataLab--PDF-Extract-Kit-1.0"
        _write_status("models", 3, "删除旧模型缓存…")
        if model_dir.exists():
            import shutil as _shutil
            _shutil.rmtree(model_dir, ignore_errors=True)
            _log("旧模型缓存已删除")
        rc, tail = _run_streaming(
            [str(models_dl), "-s", "modelscope", "-m", "pipeline"],
            "models", 5, 90, "下载最新模型（ModelScope master）…",
            env=env, timeout=3600)
        if rc != 0:
            _write_status("models", 90, "模型下载失败", log_tail=tail,
                          running=False, done=True, error=f"模型下载失败（退出码 {rc}）")
            return
        # 记录当前模型版本（远程 master commit），供「检查更新」对比
        _record_model_meta()
        _write_status("models", 92, "验证更新…")
        rc, tail = _run_streaming(
            [str(mineru), "--version"], "models", 92, 100, "验证…",
            env=env, timeout=300)
        if rc != 0:
            _write_status("models", 100, "验证失败", log_tail=tail,
                          running=False, done=True,
                          error=f"mineru --version 失败（退出码 {rc}）")
            return
        _write_status("models", 100, "模型已更新到最新版 ✓", log_tail=tail,
                      running=False, done=True)
        _log("MinerU 模型更新完成")
        return

    _write_status("python", 0, "准备安装…", running=True)
    _log(f"MinerU 安装开始 venv={venv} mirror={args.mirror}")

    # ── 阶段 0：准备 Python 3.10-3.13 ──
    py = _find_good_python()
    if not py:
        brew = shutil.which("brew")
        if not brew:
            _write_status("python", 5, "缺少 Python 3.10-3.13",
                          running=False, done=True,
                          error="未找到 Python 3.10~3.13，且系统没有 Homebrew。"
                                "请先安装 Homebrew（brew.sh）后重试。")
            return
        _write_status("python", 1, "通过 Homebrew 安装 Python 3.12…")
        rc, tail = _run_streaming(
            [brew, "install", "python@3.12"],
            "python", 1, 5, "通过 Homebrew 安装 Python 3.12…",
            env=env, timeout=1800)
        if rc != 0:
            _write_status("python", 5, "Python 3.12 安装失败", log_tail=tail,
                          running=False, done=True,
                          error=f"brew install python@3.12 失败（退出码 {rc}）")
            return
        py = _find_good_python()
        if not py:
            _write_status("python", 5, "找不到 Python", running=False, done=True,
                          error="Homebrew 安装完成但找不到 python3.12")
            return
    _write_status("python", 5, f"使用 {py}")

    # ── 阶段 1：创建 venv ──
    _write_status("venv", 6, "创建独立 Python 环境（venv）…")
    if not venv.exists():
        rc, tail = _run_streaming(
            [py, "-m", "venv", str(venv)],
            "venv", 6, 10, "创建独立 Python 环境…", env=env, timeout=300)
        if rc != 0:
            _write_status("venv", 10, "创建虚拟环境失败", log_tail=tail,
                          running=False, done=True, error=f"venv 创建失败（退出码 {rc}）")
            return
    _write_status("venv", 10, "Python 环境就绪")

    # ── 阶段 2：安装依赖 ──
    _write_status("deps", 11, "升级 pip…")
    rc, tail = _run_streaming(
        [str(pip), "install", "-U", "pip", "-i", args.mirror, "--quiet"],
        "deps", 11, 14, "升级 pip…", env=env, timeout=600)
    if rc != 0:
        _write_status("deps", 14, "pip 升级失败", log_tail=tail,
                      running=False, done=True, error=f"pip 升级失败（退出码 {rc}）")
        return

    _write_status("deps", 14, "安装 MinerU 及依赖（2-4GB，请耐心等待）…")
    rc, tail = _run_streaming(
        [str(pip), "install", "mineru[core]", "-i", args.mirror],
        "deps", 14, 35, "安装 MinerU 及依赖（2-4GB，最耗时）…",
        env=env, timeout=3600)
    if rc != 0:
        _write_status("deps", 35, "依赖安装失败", log_tail=tail,
                      running=False, done=True, error=f"pip install 失败（退出码 {rc}）")
        return

    # ── 阶段 3：下载模型（ModelScope 国内源，失败则回退默认源） ──
    _write_status("models", 36, "下载解析模型（ModelScope 国内源）…")
    rc = 1
    tail = ""
    if models_dl.exists():
        rc, tail = _run_streaming(
            [str(models_dl), "-s", "modelscope", "-m", "pipeline"],
            "models", 36, 87, "下载解析模型（ModelScope）…", env=env, timeout=3600)
    if rc != 0:
        _log("ModelScope 模型下载失败/不可用，改为首次拆书时自动下载（HuggingFace）")
        _write_status("models", 87, "模型下载跳过（首次拆书时自动下载）",
                      log_tail=tail, running=True)
    else:
        _record_model_meta()
        _write_status("models", 87, "模型就绪", log_tail=tail)

    # ── 阶段 4：验证 ──
    _write_status("verify", 88, "验证安装…")
    rc, tail = _run_streaming(
        [str(mineru), "--version"], "verify", 88, 100, "验证安装…",
        env=env, timeout=300)
    if rc != 0:
        _write_status("verify", 100, "验证失败", log_tail=tail,
                      running=False, done=True,
                      error=f"mineru --version 失败（退出码 {rc}）")
        return
    _write_status("verify", 100, "MinerU 安装完成 ✓", log_tail=tail,
                  running=False, done=True)
    _log("MinerU 安装完成")


if __name__ == "__main__":
    main()
