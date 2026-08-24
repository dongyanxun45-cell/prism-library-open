"""拆书搜书 — 桌面 App 启动器（pywebview 原生窗口，不跳浏览器）。"""
import os
import sys
import time
from pathlib import Path

import webview

# 打包后（PyInstaller）代码在 _MEIPASS，开发时在项目目录
if getattr(sys, "frozen", False):
    BASE = Path(sys._MEIPASS)
else:
    BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

import traceback  # noqa: E402

try:
    from native_bridge import Api, DATA_DIR, ensure_api_token  # noqa: E402 （静态导入，确保 PyInstaller 打包）
    from api_server import start_api_server  # noqa: E402
except Exception:  # noqa: BLE001
    try:
        with open(Path.home() / ".shusou" / "launcher.log", "a") as f:
            f.write("\n=== IMPORT FAIL ===\n" + traceback.format_exc() + "\n")
    except Exception:  # noqa: BLE001
        pass
    raise
WINDOW_TITLE = "棱镜书库"
UI_FILE = BASE / "ui.html"


def main():
    import webview

    from native_bridge import Api as _Api  # noqa: F401

    # 日志（windowed 模式下 stdout 不可见）
    log_file = DATA_DIR / "launcher.log"
    try:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with open(log_file, "a") as f:
            f.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} start ===\n")
            f.write(f"frozen={getattr(sys, 'frozen', False)} base={BASE} ui={UI_FILE} exists={UI_FILE.exists()}\n")

        api = _Api()
        ensure_api_token()  # 默认保护本地书库；设置中可明确关闭。
        # 启动本地 HTTP API（供 AI Agent 接入，端口可在设置中配置）
        try:
            import json as _json
            cfg_path = DATA_DIR / "config.json"
            api_cfg_port = 8765
            if cfg_path.exists():
                try:
                    api_cfg_port = int(_json.loads(cfg_path.read_text(encoding="utf-8")).get("api_port") or 8765)
                except Exception:
                    pass
            api_port, api_thread = start_api_server(api.lib, api_cfg_port, open_viewer_cb=api.open_viewer)
            api.set_api_port(api_port)
            with open(log_file, "a") as f:
                f.write(f"API server on http://127.0.0.1:{api_port}\n")
        except Exception:
            with open(log_file, "a") as f:
                import traceback
                f.write("API server start failed:\n" + traceback.format_exc())
        window = webview.create_window(
            WINDOW_TITLE,
            url=str(UI_FILE),
            js_api=api,
            width=1040,
            height=720,
            min_size=(860, 600),
            background_color="#f7f2ea",
        )
        api.set_window(window)
        # 查看器窗口（预创建，默认隐藏；open_viewer 时显示并加载）
        try:
            viewer_file = BASE / "viewer.html"
            viewer_window = webview.create_window(
                "棱镜书库 · 阅读器",
                url=str(viewer_file),
                js_api=api,
                width=1150,
                height=780,
                min_size=(900, 620),
                hidden=True,
            )
            try:
                viewer_window.events.closed += lambda: setattr(api, "_viewer_window", None)
            except Exception:
                pass
            api.set_viewer_window(viewer_window)
        except Exception:
            with open(log_file, "a") as f:
                import traceback
                f.write("viewer window create failed:\n" + traceback.format_exc())
        def _bind_main(window):
            # 窗口加载完成后注册外部文件拖放（拖 PDF 直接拆书入库）
            try:
                api.bind_dnd(window)
            except Exception:
                with open(log_file, "a") as f:
                    import traceback
                    f.write("bind_dnd failed:\n" + traceback.format_exc())

        webview.start(_bind_main, window)
    except Exception:
        with open(log_file, "a") as f:
            import traceback

            f.write(traceback.format_exc())


if __name__ == "__main__":
    main()
