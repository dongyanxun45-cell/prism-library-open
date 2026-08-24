"""Web 桥接口对齐自动测试（第二批）。

守护约束：ui.html / viewer.html 里出现的每个 `api.<method>` 调用，
web_bridge.js（Web 桥）与 native_bridge.py（桌面桥）都必须实现同名方法，
否则 Web 版会「按钮点了没反应」。

同时校验两个易回归点：
- web_bridge.choose_and_upload 必须把 engine 追加进 multipart（透传用户选的引擎）
- web_bridge.save_parse_settings 不得把空 engine 强制成 'fast'（空=不修改）
"""
import re
import unittest
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent


def _frontend_api_calls() -> set[str]:
    """扫描 ui.html + viewer.html，收集所有 api.<method>( 调用名。"""
    names: set[str] = set()
    pattern = re.compile(r"\bapi\.([a-zA-Z_][a-zA-Z0-9_]*)\s*\(")
    for fname in ("ui.html", "viewer.html"):
        text = (BASE / fname).read_text(encoding="utf-8")
        for m in pattern.finditer(text):
            names.add(m.group(1))
    return names


def _web_bridge_methods() -> set[str]:
    text = (BASE / "web_bridge.js").read_text(encoding="utf-8")
    return set(re.findall(r"\basync\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", text))


def _native_bridge_methods() -> set[str]:
    text = (BASE / "native_bridge.py").read_text(encoding="utf-8")
    # Api 类内的 def（含非 async 的同步方法）
    return set(re.findall(r"\bdef\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", text))


class BridgeParityTests(unittest.TestCase):
    def test_every_frontend_call_has_web_bridge_impl(self):
        frontend = _frontend_api_calls()
        web = _web_bridge_methods()
        missing = sorted(frontend - web)
        self.assertEqual(
            missing, [],
            f"web_bridge.js 缺少前端调用的方法：{missing}",
        )

    def test_every_frontend_call_has_native_bridge_impl(self):
        frontend = _frontend_api_calls()
        native = _native_bridge_methods()
        missing = sorted(frontend - native)
        self.assertEqual(
            missing, [],
            f"native_bridge.py 缺少前端调用的方法：{missing}",
        )

    def test_choose_and_upload_passes_engine(self):
        """上传必须把用户选的 engine 放进 multipart，否则后端永远用默认 fast。"""
        text = (BASE / "web_bridge.js").read_text(encoding="utf-8")
        m = re.search(r"async\s+choose_and_upload\s*\(.*?\)\s*\{(.*?)\n    \}", text, re.S)
        self.assertIsNotNone(m, "choose_and_upload 未找到")
        body = m.group(1)
        self.assertIn("form.append('engine'", body,
                      "choose_and_upload 未把 engine 追加进 multipart")

    def test_save_parse_settings_keeps_empty_engine(self):
        """空 engine 表示「不修改引擎，只存 key」，不得强制成 'fast'。"""
        text = (BASE / "web_bridge.js").read_text(encoding="utf-8")
        m = re.search(r"async\s+save_parse_settings\s*\(.*?\)\s*\{(.*?)\n    \}", text, re.S)
        self.assertIsNotNone(m, "save_parse_settings 未找到")
        body = m.group(1)
        self.assertNotIn("engine || 'fast'", body,
                         "save_parse_settings 把空 engine 强制成 fast，会静默重置引擎")

    def test_upload_by_path_signature_matches_frontend(self):
        """前端调 api.upload_by_path(path, folder_id, engine)；桥必须按此顺序接参。"""
        text = (BASE / "web_bridge.js").read_text(encoding="utf-8")
        m = re.search(r"async\s+upload_by_path\s*\(([^)]*)\)", text)
        self.assertIsNotNone(m)
        params = [p.strip().lstrip("_") for p in m.group(1).split(",")]
        # 期望：path, folder_id, engine（第一位是 path）
        self.assertEqual(params[:1], ["path"],
                         f"upload_by_path 第一位应为 path，实际 {params}")


if __name__ == "__main__":
    unittest.main()
