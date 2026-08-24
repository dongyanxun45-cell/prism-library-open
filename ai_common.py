"""AI 作答公共层（单一来源，避免 native_bridge / web_server 双实现漂移）。

职责：供应商表、严格按书 prompt 常量、配置读写、答案缓存、LLM 调用、
设置读写、三段式作答 pipeline（证据抽取 → 草稿 → 质检 → 补充）。
"""
from __future__ import annotations

import json
import os
import secrets
import sqlite3
import traceback
from pathlib import Path
from typing import Any

import httpx
import re

from upload_processor import _extract_evidence, _subject_term, _uncovered_terms, RETRIEVAL_PARAMS, EVIDENCE_PARAMS

DATA_DIR = Path(os.getenv("SHUSOU_DATA", str(Path.home() / ".shusou"))).expanduser()
CONFIG_FILE = DATA_DIR / "config.json"
CACHE_DB = DATA_DIR / "answer_cache.sqlite3"

DEFAULT_PROVIDERS = {
    "deepseek": {"label": "DeepSeek", "base_url": "https://api.deepseek.com/v1", "model": "deepseek-chat"},
    "openai": {"label": "OpenAI", "base_url": "https://api.openai.com/v1", "model": "gpt-4o-mini"},
    "moonshot": {"label": "Kimi（月之暗面）", "base_url": "https://api.moonshot.cn/v1", "model": "moonshot-v1-8k"},
    "zhipu": {"label": "智谱 GLM", "base_url": "https://open.bigmodel.cn/api/paas/v4", "model": "glm-4-flash"},
    "qwen": {"label": "通义千问", "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1", "model": "qwen-turbo"},
    "ollama": {"label": "Ollama（本地免费）", "base_url": "http://localhost:11434/v1", "model": "qwen2.5:7b"},
    "custom": {"label": "自定义供应商", "base_url": "", "model": ""},
}

DS_URL = "https://api.deepseek.com/v1"
DS_MODEL = "deepseek-chat"

# 答案缓存版本：改提示词/检索链必须 +1，否则旧缓存命中掩盖改动
ANSWER_CACHE_VERSION = 33

# LLM 调用约定（确定性作答）：温度 0 保证可复现，非检索/证据调参
LLM_TEMPERATURE = 0.0
LLM_MAX_TOKENS = 3000
LLM_TIMEOUT = 30.0

# ── 严格按书作答 · 架构层（代码保证，不受设置 prompt 影响） ─────────
# 核心机制：证据抽取（规则层）→ 教材部分 LLM 只按证据生成 → 未覆盖声明（代码生成）
# → AI 补充（独立调用，代码插入 📌 标注）。设置里的 system_prompt 只影响
# 教材部分的「回答格式」，改不掉证据约束、未覆盖声明、补充标注这三条硬规则。

STRICT_CORE_PREFIX = (
    "你是一个医学教材检索助手。「教材原句证据」是你唯一的事实来源，"
    "答案中的所有事实必须来自证据原句（可以调整语序、合并句子），"
    "不得新增任何证据中没有的信息；每个要点标注引用序号 [n]。"
)

STRICT_CORE_PREFIX_EN = (
    "You are a textbook retrieval assistant. The 'textbook evidence' below is "
    "your only source of facts. Every fact in your answer must come from the "
    "evidence sentences (you may reorder or merge them); you must not add any "
    "information not present in the evidence. Mark each point with its "
    "citation number [n]."
)

STRICT_FORMAT_PROMPT = """
## 回答格式（知识点）

- 分节讲解：### 小标题 + **加粗**关键术语，必要时用表格
- 内联引用：每个要点/句子末尾紧跟引用序号 [n]，如「L型细菌是细胞壁缺陷型[1][2]」；引用来自证据块编号
- 末尾：🎯 考点速记（每点一行，来自证据）
- 结尾不要提问或互动，回答完直接结束
"""

STRICT_FORMAT_PROMPT_EN = """
## Answer format (knowledge points)

- Organize by sections: ### subheading + **bold** key terms; use a table when appropriate
- Inline citations: end each point/sentence with citation numbers [n], e.g. "L-form bacteria are cell wall deficient[1][2]"; citations refer to the evidence block numbers
- End with: 🎯 Key points (one per line, from the evidence)
- Do not ask questions or invite interaction; end when done
"""

SHORT_FORMAT_PROMPT = """
## 回答格式（简答题）

- 分点作答：按 1. 2. 3. 逐点列出，每个要点独立成段
- 每个要点**加粗**关键术语，要点末尾紧跟引用序号 [n]，如「L型细菌是细胞壁缺陷型[1][2]」；引用来自证据块编号
- 末尾：🎯 考点速记（每点一行，来自证据）
- 结尾不要提问或互动，回答完直接结束
"""

SHORT_FORMAT_PROMPT_EN = """
## Answer format (short answer)

- Answer point by point: list as 1. 2. 3., each point its own paragraph
- **Bold** key terms in each point; end each point with citation numbers [n], e.g. "L-form bacteria are cell wall deficient[1][2]"; citations refer to the evidence block numbers
- End with: 🎯 Key points (one per line, from the evidence)
- Do not ask questions or invite interaction; end when done
"""

JUDGE_CORE = "这是一道判断题。请先明确判断「正确」或「错误」，再基于教材证据逐条说明判断理由。"
JUDGE_CORE_EN = ("This is a true/false question. First state clearly whether it is "
                 "\"Correct\" or \"Incorrect\", then explain your judgment point by "
                 "point based on the textbook evidence.")

JUDGE_FORMAT_PROMPT = """
## 回答格式（判断题）

- 开头第一行单独给出结论：**正确** 或 **错误**（加粗）
- 然后逐条说明判断理由，引用教材原句 [n]（如「教材 p.X 明确…[1]」）
- 若教材未覆盖该判断，先说明「教材未覆盖」，再给 AI 补充判断并标注
- 结尾不要提问或互动，回答完直接结束
"""

JUDGE_FORMAT_PROMPT_EN = """
## Answer format (true/false)

- First line alone: the conclusion **Correct** or **Incorrect** (bold)
- Then explain point by point, citing textbook sentences [n] (e.g. "the textbook states on p.X that ...[1]")
- If the textbook does not cover this judgment, first state "Not covered by the textbook", then give an AI supplement judgment with a label
- Do not ask questions or invite interaction; end when done
"""

VERIFY_PROMPT = """你是一个严格的答案质检员。下面是「教材原句证据」和一份 AI 答案草稿，你的任务是对照证据产出最终答案。

## 检查规则

1. 逐条对照证据：草稿遗漏了与问题直接相关的要点（关键数字、分类、机制、代表菌/例）→ 补进最终答案，标注引用序号 [n]
2. 草稿中有证据不支持的内容 → 删除
3. 与问题不直接相关的旁证（泛匹配的举例、无关章节内容）→ 不要纳入最终答案
4. 证据未覆盖的方面 → 保留「教材未覆盖：……」声明
5. 最终答案只保留内容，不要写检查过程说明
"""

VERIFY_PROMPT_EN = """You are a strict answer quality checker. Below are "textbook evidence sentences" and an AI answer draft; your task is to produce the final answer by checking the draft against the evidence.

## Checking rules

1. Check point by point: if the draft misses key points directly relevant to the question (key numbers, classifications, mechanisms, representative examples) -> add them to the final answer with citation numbers [n]
2. Content in the draft not supported by the evidence -> delete it
3. Peripheral evidence not directly related to the question (loose matches, unrelated chapters) -> do not include in the final answer
4. Aspects not covered by the evidence -> keep the "Not covered by the textbook: ..." statement
5. Output only the final answer content; do not describe your checking process
"""

SUPPLEMENT_SYSTEM_PROMPT = """你是一个医学学习助手。请基于你自己的医学知识回答下面的问题，帮助提问者理解。

## 要求

1. 直接给出补充内容，不要写「教材未覆盖」等声明（这由系统处理）
2. 内容要准确、有条理，用 Markdown 组织
3. 不确定的地方明确说明「不确定」
4. 结尾不要提问或互动"""

SUPPLEMENT_SYSTEM_PROMPT_EN = """You are a study assistant. Answer the question below from your own knowledge to help the reader understand.

## Requirements

1. Give the supplementary content directly; do not write statements like "not covered by the textbook" (the system handles that)
2. Be accurate and organized, using Markdown
3. Where you are unsure, clearly say "unsure"
4. Do not ask questions or invite interaction"""


RERANK_SYSTEM_PROMPT = """你是一个检索相关性判定器。用户问了一个问题，下面列出了候选标题（每行「[编号] 标题」，是章节树里最细的小节/子标题）。

你的任务：找出「直接回答了用户问题」的标题，排除「标题里碰巧含有关键词、但实际主题不同」的标题。

判定时看标题的「实际主题」，不要只看关键词字面是否出现。例如用户问「细菌的形态」，回答应是「球菌」「杆菌」「螺形菌」这些形态小节，而「染色法」「显微镜观察法」讲的是检查方法，不算直接回答——这只是举例，请你自己判断每个标题与问题的真实关系。

只输出一个 JSON，格式：{"relevant": [编号, ...]}，编号按相关度从高到低排列，包含所有你认为直接回答问题的标题。不要输出 JSON 以外的内容。"""

RERANK_SYSTEM_PROMPT_EN = """You are a retrieval relevance judge. The user asked a question; below is a list of candidate headings (each line "[id] heading", the finest subsection/subheading in the chapter tree).

Your task: find the headings that "directly answer the user's question", and exclude headings that "happen to contain a keyword but are actually about a different topic".

Judge by the heading's actual topic, not by keyword appearance. For example, if the user asks about "bacterial morphology", the answers should be subsections like "cocci", "bacilli", "spiral bacteria", while "staining methods" and "microscopy" are about examination methods, not direct answers — this is only an example; judge each heading's real relationship to the question yourself.

Output only one JSON in the format: {"relevant": [ids, ...]}, ids ordered by relevance from high to low, containing all headings you consider to directly answer the question. Output nothing besides the JSON."""


def _pick(lang: str, zh: str, en: str) -> str:
    """双语选择器：lang=='en' 取英文，否则取中文（默认 zh 保持既有行为）。"""
    return en if lang == "en" else zh


# ── 配置读写 ────────────────────────────────────────────────

def load_config() -> dict:
    try:
        if CONFIG_FILE.exists():
            return json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {}


def write_private_json(path: Path, data: dict):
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


def save_config(cfg: dict):
    write_private_json(CONFIG_FILE, cfg)


# ── LLM 配置 ────────────────────────────────────────────────

def llm_config() -> dict:
    """读取当前 LLM 配置（key 按供应商分存，兼容老版 deepseek_key）。"""
    cfg = load_config()
    llm = cfg.get("llm") or {}
    if not llm and cfg.get("deepseek_key"):
        llm = {"provider": "deepseek"}
        keys = cfg.setdefault("llm_keys", {})
        keys.setdefault("deepseek", cfg["deepseek_key"])
        save_config(cfg)
    provider = llm.get("provider") or "deepseek"
    base_url = (llm.get("base_url") or "").strip() or DEFAULT_PROVIDERS.get(provider, {}).get("base_url", "")
    model = (llm.get("model") or "").strip() or DEFAULT_PROVIDERS.get(provider, {}).get("model", "")
    keys = cfg.get("llm_keys") or {}
    return {"provider": provider, "base_url": base_url, "model": model, "key": keys.get(provider, "")}


def save_llm_settings(api_key: str = "", system_prompt: str = "",
                      provider: str = "deepseek", base_url: str = "", model: str = "") -> dict:
    """保存 AI 设置：供应商 + API Key（按供应商分存）+ 自定义回答模板。

    不填 key 时保留该供应商已保存的 key（切换供应商不丢失）。
    """
    cfg = load_config()
    provider = (provider or "deepseek").strip()
    cfg["llm"] = {"provider": provider, "base_url": (base_url or "").strip(), "model": (model or "").strip()}
    key = (api_key or "").strip()
    keys = cfg.setdefault("llm_keys", {})
    if key:
        keys[provider] = key
    prompt = (system_prompt or "").strip()
    if prompt:
        cfg["system_prompt"] = prompt
    else:
        cfg.pop("system_prompt", None)
    save_config(cfg)
    label = DEFAULT_PROVIDERS.get(provider, {}).get("label", provider)
    return {"ok": True, "has_key": bool(keys.get(provider)), "provider_label": label}


def save_api_key(key: str) -> dict:
    """清除/设置当前供应商的 key。"""
    key = (key or "").strip()
    cfg = load_config()
    provider = (cfg.get("llm") or {}).get("provider", "deepseek")
    keys = cfg.setdefault("llm_keys", {})
    if key:
        keys[provider] = key
    else:
        keys.pop(provider, None)
    save_config(cfg)
    return {"ok": True, "has_key": bool(key)}


def get_settings() -> dict:
    llm = llm_config()
    cfg = load_config()
    keys = cfg.get("llm_keys") or {}
    return {
        "has_api_key": bool(llm["key"]) or llm["provider"] == "ollama",
        "key_status": {p: bool(keys.get(p)) for p in DEFAULT_PROVIDERS},
        "system_prompt": cfg.get("system_prompt", ""),
        "provider": llm["provider"],
        "base_url": llm["base_url"],
        "model": llm["model"],
        "providers": DEFAULT_PROVIDERS,
    }


# ── LLM 调用 ────────────────────────────────────────────────

def chat_completion(api_url: str, model: str, key: str, system_prompt: str,
                    user_msg: str, json_mode: bool = False) -> str:
    """调用 OpenAI 兼容 /chat/completions（temperature 0，确定性）。失败抛异常。"""
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ],
        "temperature": LLM_TEMPERATURE,
        "max_tokens": LLM_MAX_TOKENS,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    with httpx.Client(timeout=LLM_TIMEOUT) as client:
        resp = client.post(api_url, headers=headers, json=payload)
    if resp.status_code != 200:
        raise RuntimeError(f"AI 接口错误（{resp.status_code}）")
    return resp.json()["choices"][0]["message"]["content"].strip()


# ── 答案缓存（同一问题重复生成返回缓存，保证确定性） ──────────

def library_revision(db_path) -> str:
    """书库内容版本：books/chunks 数量哈希（入库/重拆/删书后变化 → 旧缓存自动失效）。"""
    try:
        db = sqlite3.connect(str(db_path))
        row = db.execute("SELECT COUNT(*) AS d, COALESCE(SUM(c.n), 0) AS k FROM documents d "
                         "LEFT JOIN (SELECT document_id, COUNT(*) AS n FROM chunks "
                         "GROUP BY document_id) c ON c.document_id = d.id").fetchone()
        db.close()
        return f"{row[0]}:{row[1]}"
    except Exception:
        return ""


def cache_get(key: str) -> dict | None:
    try:
        db = sqlite3.connect(CACHE_DB)
        row = db.execute("SELECT value FROM cache WHERE key=?", (key,)).fetchone()
        db.close()
        return json.loads(row[0]) if row else None
    except Exception:
        return None


def cache_set(key: str, value: dict) -> None:
    try:
        db = sqlite3.connect(CACHE_DB)
        db.execute(
            "CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value TEXT, "
            "created_at TEXT DEFAULT (datetime('now','localtime')))"
        )
        db.execute("INSERT OR REPLACE INTO cache(key, value) VALUES (?,?)",
                   (key, json.dumps(value, ensure_ascii=False)))
        db.commit()
        db.close()
    except Exception:
        pass


# ── 三段式作答 pipeline（native_bridge / web_server 共用） ────

def _split_query(q: str) -> list[str]:
    """并列查询拆解：「细菌的形态与结构」→「细菌的形态」+「细菌的结构」。

    只拆最外层「与/和/及」，右半自动补「的」前主题前缀，保证子查询可检索。
    """
    for sep in ("与", "和", "及"):
        if sep in q:
            left, right = q.split(sep, 1)
            left = left.strip()
            right = right.strip()
            prefix = left.split("的")[0].strip() if "的" in left else ""
            if prefix and len(right) >= RETRIEVAL_PARAMS["split_query_min_len"]:
                return [left, f"{prefix}的{right}"]
    return [q]


def _search_merged(lib, user_id: str, q: str, limit: int, scope: dict | None) -> list[dict]:
    """检索（支持并列查询拆解）：拆成子查询分别检索再合并，保证每个子概念都覆盖。

    例：「细菌的形态与结构」→ 形态内容（球菌/杆菌/螺形菌）与结构内容都进结果，
    不会因「结构」chunk 数量多而挤掉「形态」。

    关键：每个子查询都召回 limit 条（不减半）。若用 limit//子查询数，子查询内部
    pool=limit*3 太小，会把弱相关 chunk（如「球菌」score 仅 2.0，靠 section 字面匹配）
    在 RRF 融合阶段就截断，导致组合查询漏召回。再 round-robin 交错合并，保证每个
    子概念都有代表进 top-k（而非第一个子查询占满）。
    """
    subqs = _split_query(q)
    if len(subqs) == 1:
        return _subject_boost(lib.search(user_id, q, limit=limit, scope=scope), q)
    per_q = [lib.search(user_id, sq, limit=limit, scope=scope) for sq in subqs]
    merged: list[dict] = []
    seen: set[int] = set()
    max_len = max((len(r) for r in per_q), default=0)
    for i in range(max_len):
        for qres in per_q:
            if i < len(qres):
                r = qres[i]
                rid = r.get("id")
                if rid is not None and rid not in seen:
                    seen.add(rid)
                    merged.append(r)
        if len(merged) >= limit:
            break
    return _subject_boost(merged[:limit], q)


def _subject_boost(results: list[dict], q: str) -> list[dict]:
    """「X的Y」问题：含主体词的结果提至最前；含主体词 ≥3 条时只保留它们。

    让「疟原虫的生活史」的搜索结果列表只出现疟原虫章节，而不是各种虫的「生活史」。
    数据驱动（无领域词表）：与 _extract_evidence 的主体词过滤同一判定。
    """
    subject = _subject_term(q)
    if not subject or not results:
        return results
    with_subj = [r for r in results
                 if subject in (r.get("section") or "") or subject in (r.get("text") or "")]
    if len(with_subj) >= RETRIEVAL_PARAMS["subject_boost_min"]:
        return with_subj
    if with_subj:
        rest = [r for r in results if r not in with_subj]
        return with_subj + rest
    return results


def _parse_rerank(raw: str, n: int) -> list[int] | None:
    """从 LLM 输出解析相关编号列表；失败返回 None。"""
    if not raw:
        return None
    data = None
    try:
        data = json.loads(raw)
    except Exception:
        m = re.search(r"\{[^{}]*\}", raw, re.DOTALL)
        if m:
            try:
                data = json.loads(m.group(0))
            except Exception:
                data = None
    if not isinstance(data, dict):
        return None
    rel = data.get("relevant")
    if not isinstance(rel, list):
        return None
    out: list[int] = []
    for x in rel:
        try:
            v = int(x)
        except (TypeError, ValueError):
            continue
        if 0 <= v < n and v not in out:
            out.append(v)
    return out or None


def _last_level(section: str) -> str:
    """取 section 路径的末级标题（最细语义单元：小节/子细节，如「一、球菌」「（一）细胞壁」）。"""
    parts = [p for p in (section or "").split(" > ") if p]
    return parts[-1] if parts else ""


def _rerank_title(section: str, generic_last: set[str] | None = None) -> str:
    """rerank 候选标题的展示形式。

    - 编号子标题（（N）/N.）附两级父标题，补足语义上下文。
    - 泛节名（同一末级标题在 ≥2 个不同父标题下出现，如「【生活史】」每种虫都有）：
      数据驱动判定（generic_last 集合），附一级父标题，否则 LLM 分不清是哪一种病原体。
    只附一级父不够：跨章同名的编号子标题（很多病原菌都有「1.形态与染色」「2.结构」），
    一级父是泛词「（一）生物学性状」，LLM 分不清「耶尔森菌的形态」和「第一章总论的形态」。
    """
    parts = [p for p in (section or "").split(" > ") if p]
    if not parts:
        return ""
    last = parts[-1]
    if len(parts) >= 2 and re.match(r"^[（(]?\d", last):
        if len(parts) >= 3:
            return f"{parts[-3]} > {parts[-2]} > {last}"
        return f"{parts[-2]} > {last}"
    if generic_last and last in generic_last and len(parts) >= 2:
        if len(parts) >= 3:
            return f"{parts[-3]} > {parts[-2]} > {last}"
        return f"{parts[-2]} > {last}"
    return last


def _ai_rerank(q: str, results: list[dict], api_url: str, model: str, key: str,
               log, lang: str = "zh") -> list[dict]:
    """LLM 相关性重排（末级标题）：判断哪些「末级标题」直接回答 query，过滤假阳性。

    替换已失效的词法 boost（「形态」字面出现在「检查法」标题被误判为形态内容）。
    在末级标题粒度判断（「球菌」vs「检查法」vs「细胞壁」），比节级更精确，
    对节级 query（形态/结构）和具体概念 query（细胞壁/荚膜）都能精确锁定。
    通用（任何书/任何 query）。失败降级为原顺序，不影响主流程。
    """
    if len(results) <= 1:
        return results
    # 数据驱动判定泛节名：同一末级标题出现在 ≥2 个不同的「祖先路径」下
    # （如「【生活史】」的父标题「形态与生活史」也相同，要到祖父级「第一节 XX原虫」才区分）
    ancestors_of_last: dict[str, set[str]] = {}
    for r in results:
        parts = [p for p in (r.get("section") or "").split(" > ") if p]
        if len(parts) >= 3:
            ancestors_of_last.setdefault(parts[-1], set()).add(f"{parts[-3]}>{parts[-2]}")
        elif len(parts) == 2:
            ancestors_of_last.setdefault(parts[-1], set()).add(parts[-2])
    generic_last = {last for last, ps in ancestors_of_last.items() if len(ps) >= 2}
    # 提取去重的候选标题（编号子标题附父标题，补足语义上下文）。
    # result_titles 与 results 平行：每条结果的展示标题。候选列表与过滤/排序
    # 必须用同一份标题（同一 generic_last），否则 LLM 选中的「带父标题」形式
    # 映射不回「裸末级标题」，kept 恒空、rerank 静默失效（同名小节场景）。
    titles: list[str] = []
    seen: set[str] = set()
    result_titles: list[str] = []
    for r in results:
        t = _rerank_title(r.get("section") or "", generic_last)
        result_titles.append(t)
        if t and t not in seen:
            seen.add(t)
            titles.append(t)
    if len(titles) <= 1:
        return results
    listing = "\n".join(f"[{i}] {t}" for i, t in enumerate(titles))
    user_msg = _pick(lang,
                     f"用户问题：{q}\n\n候选标题：\n{listing}\n\n请选出直接回答该问题的标题编号。",
                     f"User question: {q}\n\nCandidate headings:\n{listing}\n\nSelect the numbers of the headings that directly answer the question.")
    try:
        raw = chat_completion(api_url, model, key,
                              _pick(lang, RERANK_SYSTEM_PROMPT, RERANK_SYSTEM_PROMPT_EN), user_msg)
        relevant = _parse_rerank(raw, len(titles))
    except Exception as e:  # noqa: BLE001
        log(f"rerank fallback (llm error): {e}")
        return results
    if relevant is None:
        log("rerank fallback (parse fail)")
        return results
    kept_titles = {titles[i] for i in relevant}
    rank = {titles[i]: i for i in relevant}  # 标题 -> 相关度排名（relevant 数组顺序即 LLM 判定的相关度）
    kept_pairs = [(i, t) for i, t in enumerate(result_titles) if t in kept_titles]
    # 按 LLM 相关度重排，让最相关的 chunk 优先进入证据抽取（否则证据按原检索顺序，
    # 大 chunk 占满预算、短而核心的 chunk 被挤掉）
    kept_pairs.sort(key=lambda p: rank[p[1]])
    kept = [results[i] for i, _ in kept_pairs]
    # 保守兜底：判相关太少说明判断可能失真，回退原顺序避免漏召回
    if len(kept) < RETRIEVAL_PARAMS["rerank_min_kept"]:
        log(f"rerank fallback (too few={len(kept)})")
        return results
    log(f"rerank kept {len(kept)}/{len(results)} (标题: {', '.join(titles[i] for i in relevant)})")
    return kept


# ── 题目模式：检测 + 选项提取 + 逐选项作答 ──────────────────────
_OPTION_LETTER_RE = re.compile(r"([A-ZＡ-Ｚ])[.．、:：]\s*")
_OPTION_SPLIT_RE = re.compile(
    r"([A-ZＡ-Ｚ])[.．、:：]\s*([^A-ZＡ-Ｚ]+?)(?=\s*[A-ZＡ-Ｚ][.．、:：]|\s*$)")
_QUESTION_MARKER_RE = re.compile(
    r"(下列关于|以下关于|关于|下列说法|下列哪项|下列叙述|下列表述|正确的是|错误的是|"
    r"不正确的是|正确的是|除外|不属于|错误的是|错误的是)")

# 多选题措辞信号：显式「多选/不定项」 > 「哪些/哪几项」 > 「…的有」（正确的有/属于…的有）
_MULTI_RE = re.compile(
    r"多选|不定项|哪些|哪几项|哪几个|"
    r"(?:正确|错误|属于|包括|符合|不属于|不包括)[^。；;，,\n]{0,12}的[^。；;，,\n]{0,6}有")


def _detect_multi(text: str) -> bool:
    """检测题目是否多选题（题干措辞 → 题型）。

    显式「单选」强制单选；无任何信号默认单选（医学单选占多数）。
    """
    if re.search(r"单选", text):
        return False
    return bool(_MULTI_RE.search(text))


def detect_question(q: str) -> dict | None:
    """检测题目并提取题干+选项。返回 {stem, options:[(letter, text)], pick_wrong, multi} 或 None。"""
    matches = list(_OPTION_SPLIT_RE.finditer(q))
    if len(matches) < 2:
        return None
    options = [(m.group(1), m.group(2).strip()) for m in matches]
    texts = " ".join(t for _, t in options)
    if len(texts.strip()) < 4:
        return None
    raw_stem = q[:matches[0].start()].strip()
    # 题型检测（单选/多选）：用清洗前的原始题干，避免题型词被洗掉
    multi = _detect_multi(raw_stem)
    stem = raw_stem
    # 题干清洗：题号 → 题型套话（下列关于/错误的是…）→ 尾部标点 → 题型词尾巴
    stem = re.sub(r"^\s*\d+[.．、]\s*", "", stem)
    stem = _QUESTION_MARKER_RE.sub(" ", stem).strip()
    # 题型标注清洗：去掉 (多选题)/(单选)/【不定项选择】等括号标注（避免混进检索词）
    stem = re.sub(r"[\(（【\[][^）\)】\]\n]{0,12}(?:多选|单选|不定项)[^）\)】\]\n]{0,12}[\)）】\]]", " ", stem).strip()
    stem = re.sub(r"[，。、；：:？！?!\s]+$", "", stem)
    stem = re.sub(r"(的?叙述|的?描述|的?表述|的?说法)\s*$", "", stem)
    stem = re.sub(r"[，。、；：:？！?!\s]+$", "", stem)
    pick_wrong = any(w in stem or w in raw_stem
                     for w in ("错误", "不正确", "除外", "不是", "不属于"))
    if not stem:
        stem = raw_stem or "以下题目"
    return {"stem": stem, "options": options, "pick_wrong": pick_wrong, "multi": multi}


QUESTION_SYSTEM_PROMPT = """你是严谨的医学教材答疑助手。用户提供一道选择题（题干+选项）以及教材中与各选项相关的原文证据（带 [编号] 和页码）。
任务：逐选项判断并解释，并给出答案。只输出 JSON，格式：
{"answer": "答案字母（单选题给 1 个字母如 A；多选题给所有符合要求项的字母连写如 ABD，按字母顺序；题干要求选错误/不正确项时给错误项字母；无法确定给 null）",
 "answer_note": "一句话说明答案依据",
 "options": [{"letter": "A", "verdict": "对|错|教材未覆盖",
   "explanation": "基于证据的解释；引用教材处标 [编号]（如 [1][3]）；该选项无证据时 verdict 用「教材未覆盖」，先说明教材没有对应内容，再给常识参考判断并标注「AI 补充」",
   "ref_ids": [1, 3]}]}
规则：
1. 只依据给出的教材证据判断选项对错，不编造教材内容。
2. 选项在证据中完全找不到对应内容 → verdict=「教材未覆盖」。
3. explanation 必须覆盖该选项的判断理由；引用教材原句处标注 [编号]。
4. ref_ids 必须包含 explanation 里出现的每一个 [编号]，不能遗漏。
5. 题干要求选「错误/不正确/除外」项时，answer 给错误项的字母。
6. answer 字母个数必须匹配题型：题干标注「多选题」时给所有正确项（或所有错误项，若要求选错误项）的字母；单选题只给 1 个字母。
"""

QUESTION_SYSTEM_PROMPT_EN = """You are a rigorous textbook Q&A assistant. The user provides a multiple-choice question (stem + options) plus textbook evidence related to each option (with [id] and page numbers).
Task: judge and explain each option, and give the answer. Output only JSON, in the format:
{"answer": "answer letter(s): single-choice = one letter like A; multiple-choice = all letters concatenated like ABD in alphabetical order; if the stem asks for the wrong/incorrect option, give the wrong one(s); null if undeterminable",
 "answer_note": "one sentence explaining the answer basis",
 "options": [{"letter": "A", "verdict": "right|wrong|not_covered",
   "explanation": "explanation based on the evidence; cite the textbook with [id] (e.g. [1][3]); if the option has no evidence, use verdict 'not_covered', first state the textbook has no corresponding content, then give a common-sense reference judgment labeled 'AI supplement'",
   "ref_ids": [1, 3]}]}
Rules:
1. Judge options only by the given textbook evidence; do not fabricate textbook content.
2. If an option has no corresponding content in the evidence -> verdict = 'not_covered'.
3. explanation must cover the reason for the judgment; mark textbook citations with [id].
4. ref_ids must include every [id] that appears in explanation, no omissions.
5. If the stem asks for the 'wrong/incorrect/except' option, answer gives the wrong option's letter(s).
6. The number of answer letters must match the question type: 'multiple choice' -> all correct letters (or all wrong letters if asked); single choice -> exactly one letter.
"""


def _parse_llm_json(raw: str) -> dict | None:
    """容错解析 LLM 返回的 JSON（剥离 ```json 围栏）。"""
    raw = raw.strip()
    if raw.startswith("```"):
        lines = raw.split("\n")
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        raw = "\n".join(lines).strip()
    try:
        return json.loads(raw)
    except Exception:
        m = re.search(r"\{.*\}", raw, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                return None
    return None


_CITE_RE = re.compile(r"\[(\d+)\]")


def _validate_citations(text: str, n_refs: int) -> tuple[str, int]:
    """代码级引用校验（硬规则，不依赖提示词）：删除越界的 [n] 引用标记。

    引用编号全链路 1-based（证据块 [1]...[n] ↔ refs[0..n-1]）。
    返回（清理后文本, 有效引用数）；有效引用为 0 时调用方必须降级，
    不得标记 strict=True。
    """
    if not text:
        return text or "", 0
    valid = 0

    def _sub(m):
        nonlocal valid
        if 1 <= int(m.group(1)) <= n_refs:
            valid += 1
            return m.group(0)
        return ""

    return _CITE_RE.sub(_sub, text), valid


def _compact_cited_references(
    text: str,
    refs: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]]]:
    """仅保留正文实际引用的 chunk，并将引用重新编号为紧凑 1-based 序列。

    证据抽取按句子工作，同一 chunk 可能产生多个证据编号；公开答案按
    chunk 去重，避免几十条重复引用污染 UI 和学习画像。
    """
    if not text or not refs:
        return text or "", []
    old_to_new: dict[int, int] = {}
    key_to_new: dict[tuple[Any, ...], int] = {}
    compact: list[dict[str, Any]] = []

    for match in _CITE_RE.finditer(text):
        old_index = int(match.group(1))
        if old_index in old_to_new or not (1 <= old_index <= len(refs)):
            continue
        ref = refs[old_index - 1]
        chunk_id = ref.get("chunk_id")
        key = (("chunk", int(chunk_id)) if chunk_id is not None else (
            "source", ref.get("book_id"), ref.get("book"),
            ref.get("section"), ref.get("pdf_page"), ref.get("page"),
        ))
        new_index = key_to_new.get(key)
        if new_index is None:
            compact.append(dict(ref))
            new_index = len(compact)
            key_to_new[key] = new_index
        old_to_new[old_index] = new_index

    def _renumber(match: re.Match[str]) -> str:
        new_index = old_to_new.get(int(match.group(1)))
        return f"[{new_index}]" if new_index is not None else ""

    return _CITE_RE.sub(_renumber, text), compact


def _normalize_verdict(v: str, lang: str) -> tuple[str, str]:
    """归一化 LLM verdict → (code, 展示文本)。

    code ∈ right | wrong | uncovered | unknown。
    前端按 code 判定徽章（不依赖中文字符），展示文本跟随 lang。
    LLM 可能返回中文（对/错/教材未覆盖/教材有据）或英文（right/wrong/not_covered），
    两种语言都归一化到同一 code 空间。
    """
    v = (v or "").strip()
    low = v.lower()
    en = lang == "en"
    if low in ("对", "正确", "教材有据", "right", "correct", "true", "yes"):
        return "right", ("Correct" if en else "正确")
    if low in ("错", "错误", "wrong", "incorrect", "false", "no"):
        return "wrong", ("Wrong" if en else "错误")
    if low in ("教材未覆盖", "未覆盖", "not_covered", "not covered", "uncovered"):
        return "uncovered", ("Not covered" if en else "教材未覆盖")
    return "unknown", v


def _build_question_answer(lib, q: str, qinfo: dict, api_url: str, model: str,
                           key: str, user_id: str, log, scope: dict | None = None,
                           lang: str = "zh") -> dict:
    """题目模式：逐选项检索教材证据 → LLM 逐选项判断解释（带引用编号）。

    引用编号全链路 1-based：证据块 [1]...[n] ↔ refs[0..n-1]（与普通问答一致）。
    scope 原样传入每个选项的检索（仅当前书作答时必须限定在当前书）。
    lang: zh/en —— 决定题目模式的 prompt、消息模板与 verdict 展示语言。
    """
    stem = qinfo["stem"]
    options = qinfo["options"]
    pick_wrong = qinfo["pick_wrong"]
    multi = qinfo.get("multi")
    en = lang == "en"
    # 1) 逐选项检索 + 证据抽取（选项内容单独搜，命中各自考点）
    evidence_block: list[str] = []
    refs: list[dict] = []
    per_option: list[dict] = []
    for letter, text in options:
        sub_q = f"{stem} {text}".strip()
        results = _search_merged(lib, user_id, sub_q, 8, scope)
        if results:
            try:
                results = _ai_rerank(sub_q, results, api_url, model, key, log, lang)
            except Exception:
                pass
        ev = _extract_evidence(sub_q, results, max_sentences=EVIDENCE_PARAMS["max_sentences_question"])
        ref_ids: list[int] = []
        for e in ev:
            idx = len(evidence_block) + 1  # 1-based，与前端 refs[i-1] 对应
            book_ref = f"{e['book']}" if en else f"《{e['book']}》"
            section_ref = e.get("section") or ("no section" if en else "无章节")
            evidence_block.append(
                f"[{idx}] {book_ref} p.{e['page']}（{section_ref}）\n{e['text']}")
            refs.append({"book": e["book"], "page": e["page"], "section": e.get("section"),
                         "quote": e["text"], "book_id": e.get("book_id"),
                         "chunk_id": e.get("chunk_id"), "pdf_page": e.get("pdf_page")})
            ref_ids.append(idx)
        per_option.append({"letter": letter, "text": text, "ref_ids": ref_ids})
    if not evidence_block:
        return {"ok": False, "reason": "no_hits", "mode": "question",
                "message": "No textbook content found for this question's options"
                if en else "教材中没有检索到与本题选项相关的内容"}
    # 2) LLM 单次调用：逐选项判断 + 解释 + 答案（JSON 模式）
    options_block = "\n".join(f"{letter}. {text}" for letter, text in options)
    if en:
        type_label = "Multiple choice (select all that apply)" if multi else "Single choice (select one)"
        user_msg = (
            f"Stem: {stem}\n"
            f"Question type: {type_label}\n"
            f"Requirement: {'select the WRONG option(s)' if pick_wrong else 'select the correct option(s)'}\n\n"
            f"Options:\n{options_block}\n\n"
            f"Textbook evidence:\n\n" + "\n\n".join(evidence_block) +
            "\n\nJudge and explain each option, output JSON in the specified format."
        )
    else:
        type_label = "多选题（可选择多个选项）" if multi else "单选题（只选一个选项）"
        user_msg = (
            f"题干：{stem}\n"
            f"题型：{type_label}\n"
            f"题目要求：{'选出错误的选项' if pick_wrong else '选出正确的选项'}\n\n"
            f"选项：\n{options_block}\n\n"
            f"教材原文证据：\n\n" + "\n\n".join(evidence_block) +
            "\n\n请逐选项判断并解释，输出指定格式的 JSON。"
        )
    log(f"question mode: stem={stem[:30]} options={len(options)} evidence={len(evidence_block)}")
    raw = chat_completion(api_url, model, key,
                          _pick(lang, QUESTION_SYSTEM_PROMPT, QUESTION_SYSTEM_PROMPT_EN),
                          user_msg, json_mode=True)
    parsed = _parse_llm_json(raw)
    if not parsed or not isinstance(parsed.get("options"), list):
        log(f"question mode json parse failed, fallback: {raw[:200]}")
        return {"ok": False, "reason": "parse_error", "mode": "question",
                "message": "Question parsing failed, please retry"
                if en else "题目解析失败，请重试"}
    # 3) 组装：每个选项的解释 + 该选项的教材引用位置
    #    引用编号以 LLM 返回的 ref_ids 为准（LLM 知道解释里引用了哪些证据），
    #    检索到的 ref_ids 仅作 LLM 漏给时的兜底。编号全链路 1-based，代码层过滤越界值。
    opt_list: list[dict] = []
    any_valid_cite = False
    by_letter = {str(o.get("letter", "")).upper(): o for o in parsed.get("options", [])}
    for item in per_option:
        letter = item["letter"]
        parsed_opt = by_letter.get(letter.upper()) or {}
        explanation = str(parsed_opt.get("explanation") or "").strip()
        verdict = str(parsed_opt.get("verdict") or "").strip()
        llm_ref_ids = parsed_opt.get("ref_ids")
        if not isinstance(llm_ref_ids, list):
            llm_ref_ids = None
        use_ids = llm_ref_ids if llm_ref_ids is not None else item["ref_ids"]
        use_ids = [int(i) for i in use_ids
                   if isinstance(i, (int, float)) and 1 <= int(i) <= len(refs)]
        # 代码级引用校验：explanation 里越界的 [n] 标记直接删除
        explanation, n_valid = _validate_citations(explanation, len(refs))
        if n_valid:
            any_valid_cite = True
        if not explanation:
            # LLM 漏掉的选项：按有无证据兜底
            if use_ids:
                verdict = verdict or ("教材有据" if not en else "covered")
                explanation = ("Textbook passage cited in references" if en
                               else "（教材相关原文见引用）")
            else:
                verdict = verdict or ("教材未覆盖" if not en else "not_covered")
                explanation = ("No textbook content found for this option." if en
                               else "教材未检索到该选项的相关内容。")
        verdict_code, verdict_label = _normalize_verdict(verdict, lang)
        opt_list.append({
            "letter": letter,
            "text": item["text"],
            "verdict": verdict_label,
            "verdict_code": verdict_code,
            "explanation": explanation,
            "refs": [refs[i - 1] for i in use_ids],
        })
    answer = str(parsed.get("answer") or "").strip()
    answer_note = str(parsed.get("answer_note") or "").strip()
    if en:
        conclusion = f"Answer: {answer}" + (f" ({answer_note})" if answer_note else "")
    else:
        conclusion = f"答案：{answer}" + (f"（{answer_note}）" if answer_note else "")
    uncovered = ("Some options are not covered by the textbook; the corresponding "
                 "judgments are AI supplements (marked)." if en else
                 "部分选项教材未覆盖，对应判断为 AI 补充（已标注）。") \
        if any(o["verdict_code"] == "uncovered" for o in opt_list) else ""
    return {
        "ok": True,
        "mode": "question",
        "stem": stem,
        "pick_wrong": pick_wrong,
        "multi": multi,
        "conclusion": conclusion,
        "options": opt_list,
        "references": refs,
        "uncovered": uncovered,
        "supplement": None,
        # strict 仅在存在通过代码校验的有效引用时成立（无任何有效引用=未按书作答）
        "strict": bool(any_valid_cite),
    }


def build_answer(lib, q: str, limit: int = 6, scope: dict | None = None,
                 user_id: str = "local", log_fn=None, qtype: str = "knowledge",
                 lang: str = "zh") -> dict:
    """搜索 → 证据抽取 → 草稿 → 质检 → 补充，严格按书作答（BYOK）。

    qtype: knowledge=知识点 | single=单选 | multi=多选 | short=简答（分点） | judge=判断（对错）。
    lang: zh/en —— 决定 AI 作答语言（prompt、消息模板、声明串）。默认 zh 保持既有行为。
    """
    def log(m):
        if log_fn:
            log_fn(m)

    en = lang == "en"
    q = (q or "").strip()
    if not q:
        return {"ok": False, "reason": "no_query",
                "message": "Please enter a question" if en else "请输入问题"}
    # 题目模式：带选项的题目 → 逐选项解释 + 每选项的教材位置
    qinfo = detect_question(q)
    llm_cfg = llm_config()
    key_cfg = llm_cfg["key"]
    # 题型（single/multi/short/judge，无自动检测）：
    # single/multi 期望题目模式（无选项时降级简答）；short/judge 走普通问答
    if qtype in ("single", "multi") and qinfo is not None:
        qinfo["multi"] = (qtype == "multi")
    elif qtype in ("knowledge", "short", "judge"):
        qinfo = None
    # 缓存维度：问题 + scope + 题型 + prompt + 模型三件套 + 书库内容版本 + 语言。
    # 书库版本变化（入库/重拆/删书）→ 旧缓存自动失效，不再指向已删 chunk。
    lib_rev = library_revision(lib.db_path)

    def _cache_key(extra: dict) -> str:
        base = {"v": ANSWER_CACHE_VERSION, "q": q, "scope": scope, "qtype": qtype,
                "prompt": load_config().get("system_prompt", ""),
                "provider": llm_cfg["provider"], "model": llm_cfg["model"],
                "base_url": llm_cfg["base_url"], "lib_rev": lib_rev, "lang": lang}
        base.update(extra)
        return json.dumps(base, ensure_ascii=False)

    if qinfo and (key_cfg or llm_cfg["provider"] == "ollama"):
        base_url = (llm_cfg["base_url"] or DS_URL).rstrip("/")
        model_cfg = llm_cfg["model"] or DS_MODEL
        api_url_cfg = f"{base_url}/chat/completions"
        cache_key_q = _cache_key({})
        hit_q = cache_get(cache_key_q)
        if hit_q is not None and hit_q.get("ok"):
            log(f"question cache hit: {q[:30]}")
            return hit_q
        result_q = _build_question_answer(lib, q, qinfo, api_url_cfg, model_cfg,
                                          key_cfg, user_id, log, scope, lang)
        if result_q.get("ok"):
            cache_set(cache_key_q, result_q)
        return result_q
    limit = max(int(limit or 6), RETRIEVAL_PARAMS["answer_recall_min"])  # 扩大召回，保证跨页完整度
    # 缓存检查前置：命中时跳过检索 + AI rerank（rerank 是最贵的 LLM 调用）
    cache_key = _cache_key({"limit": limit})
    hit = cache_get(cache_key)
    if hit is not None and hit.get("ok"):
        log(f"answer cache hit: {q[:30]}")
        return hit
    results = _search_merged(lib, user_id, q, limit, scope)
    if not results:
        return {"ok": False, "reason": "no_hits",
                "message": "No relevant content found, try another keyword"
                if en else "没有检索到相关内容，换个关键词试试"}
    llm = llm_config()
    key = llm["key"]
    if not key and llm["provider"] != "ollama":
        return {"ok": False, "reason": "no_key",
                "message": "No AI key configured: add an API key in Settings"
                if en else "还没有配置 AI 密钥：请在「设置」中填写 API Key"}
    base_url = (llm["base_url"] or DS_URL).rstrip("/")
    model = llm["model"] or DS_MODEL
    api_url = f"{base_url}/chat/completions"
    # AI rerank：LLM 相关性判定，过滤「标题含关键词但内容不相关」的假阳性
    results = _ai_rerank(q, results, api_url, model, key, log, lang)
    # 邻居扩展：top 命中的相邻 chunk 补入，让跨页连续内容（生活史、致病过程等）完整
    try:
        neighbors = lib.expand_neighbors(user_id, results, top=4, after=1)
        if neighbors:
            results = results + [n for n in neighbors if n not in results]
    except Exception as e:  # noqa: BLE001
        log(f"expand_neighbors skip: {e}")
    evidence = _extract_evidence(q, results[:limit], max_sentences=EVIDENCE_PARAMS["max_sentences_answer"])
    uncovered_terms = _uncovered_terms(q, evidence)
    custom_prompt = load_config().get("system_prompt", "")
    refs = [{"book": ev["book"], "page": ev["page"], "section": ev["section"], "quote": ev["text"],
             "book_id": ev.get("book_id"), "chunk_id": ev.get("chunk_id"), "pdf_page": ev.get("pdf_page")}
            for ev in evidence]
    try:
        if evidence:
            core = _pick(lang, STRICT_CORE_PREFIX, STRICT_CORE_PREFIX_EN)
            if qtype == "judge":
                system_prompt = core + _pick(lang, JUDGE_CORE, JUDGE_CORE_EN) + " " \
                    + (custom_prompt or _pick(lang, JUDGE_FORMAT_PROMPT, JUDGE_FORMAT_PROMPT_EN))
            elif qtype == "short":
                system_prompt = core + (custom_prompt or _pick(lang, SHORT_FORMAT_PROMPT, SHORT_FORMAT_PROMPT_EN))
            else:
                system_prompt = core + (custom_prompt or _pick(lang, STRICT_FORMAT_PROMPT, STRICT_FORMAT_PROMPT_EN))
            if en:
                evidence_block = "\n\n".join(
                    f"[{i}] {ev['book']} p.{ev['page']} ({ev['section'] or 'no section'})\n{ev['text']}"
                    for i, ev in enumerate(evidence, 1)
                )
                user_msg = "Textbook evidence:\n\n" + evidence_block \
                    + f"\n\nUser question: {q}\n\nOrganize the answer per the format requirements."
            else:
                evidence_block = "\n\n".join(
                    f"[{i}] 《{ev['book']}》 p.{ev['page']}（{ev['section'] or '无章节'}）\n{ev['text']}"
                    for i, ev in enumerate(evidence, 1)
                )
                user_msg = "教材原句证据：\n\n" + evidence_block + f"\n\n用户问题：{q}\n\n请按格式要求组织答案。"
            log(f"calling {api_url} model={model} (draft, evidence={len(evidence)})")
            draft = chat_completion(api_url, model, key, system_prompt, user_msg)
            log("verify pass")
            if en:
                verify_msg = (
                    "Textbook evidence:\n\n" + evidence_block +
                    f"\n\nUser question: {q}\n\nAI answer draft:\n{draft}\n\n"
                    "Check the draft against the evidence item by item: fill in missing "
                    "relevant points, remove content not supported by the evidence, and "
                    "output the final complete answer."
                )
            else:
                verify_msg = (
                    "教材原句证据：\n\n" + evidence_block +
                    f"\n\n用户问题：{q}\n\nAI 答案草稿：\n{draft}\n\n"
                    "请对照证据逐条检查草稿，补齐遗漏的相关要点，删除证据不支持的内容，输出最终完整答案。"
                )
            evidence_part = chat_completion(
                api_url, model, key,
                core + _pick(lang, VERIFY_PROMPT, VERIFY_PROMPT_EN), verify_msg)
            # 代码级引用校验：删除越界 [n]；最终答案无任何有效引用 → 不配标 strict，
            # 降级为「教材未覆盖」+ AI 补充（宁可明示不确定，不冒充按书作答）
            evidence_part, n_valid = _validate_citations(evidence_part, len(refs))
            if n_valid:
                evidence_part, refs = _compact_cited_references(evidence_part, refs)
            if n_valid == 0:
                log("verify: final answer has no valid citations → downgrade to uncovered")
                evidence_part = None
        else:
            evidence_part = None
        if uncovered_terms or not evidence or evidence_part is None:
            supplement_part = chat_completion(
                api_url, model, key,
                _pick(lang, SUPPLEMENT_SYSTEM_PROMPT, SUPPLEMENT_SYSTEM_PROMPT_EN),
                f"User question: {q}\n\nProvide your supplementary answer."
                if en else f"用户问题：{q}\n\n请给出你的补充回答。",
            )
        else:
            supplement_part = None
    except Exception as e:  # noqa: BLE001
        log(f"answer llm error: {e}\n{traceback.format_exc()}")
        return {"ok": False, "reason": "api_error",
                "message": f"AI call failed: {e}" if en else f"AI 调用失败：{e}"}
    if not evidence or evidence_part is None:
        uncovered = ("The textbook does not cover this question "
                     "(no relevant passage found)."
                     if en else "教材未覆盖该问题（未检索到相关原文）。")
    elif uncovered_terms:
        uncovered = (("Not covered by the textbook: " + ", ".join(uncovered_terms)
                      + " (the following is AI supplement, not from the textbook).")
                     if en else
                     "教材未覆盖：" + "、".join(uncovered_terms) + "（以下为 AI 补充内容，非教材来源）。")
    else:
        uncovered = ""
    log(f"answer ok, evidence_part={len(evidence_part or '')}, supplement={bool(supplement_part)}, "
        f"uncovered={uncovered_terms}")
    result = {
        "ok": True,
        "conclusion": evidence_part,
        "uncovered": uncovered,
        "supplement": supplement_part,
        "references": refs,
        "raw_count": len(results),
        # strict 仅在最终答案带有效引用（经代码校验）时成立
        "strict": bool(evidence_part),
    }
    cache_set(cache_key, result)
    return result
