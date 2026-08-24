"""PDF 上传处理：文本层检测 → 拆分 chunk → 个人私有库入库。

流程（对应言讯 2026-08-11 设计）：
1. 检测 PDF 是否有文本层（PDFium 逐页统计）
   - 有 → 继续拆分入库
   - 无（纯扫描件）→ 拒绝，提示「扫描件扫不了」
2. 按页 + 章节标题启发式拆 chunk（简化版 medical-rag 逻辑）
3. 写入 SQLite FTS5，按 user_id 隔离（每人只能搜自己的库）
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import tempfile
import threading
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from pdf_backend import PdfDocument
import embed_engine

try:
    import jieba as _jieba
    _jieba.setLogLevel(60)
    _HAS_JIEBA = True
except ImportError:  # 无 jieba 依赖时降级 n-gram（检索质量退回现状，不报错）
    _jieba = None
    _HAS_JIEBA = False

MIN_TEXT_CHARS = 50          # 一页字符数超过此值视为“有文本层”
TEXT_PAGE_RATIO = 0.5        # 有文本层的页占比 ≥ 此值才算可处理
CHUNK_TARGET_CHARS = 800     # chunk 目标字符数
CHUNK_MAX_CHARS = 1600
# 词法重排判泛词阈值：某词出现在 ≥50% 候选 section 中即视为无区分度泛词
# （数据驱动，非领域词表——医学书里的「细菌」、药理书里的「药物」都靠它自动剔除）
_GENERIC_TERM_RATIO = 0.5
_SQLITE_ROWID_MAX = (1 << 63) - 1


def _normalize_scope(scope) -> dict | None:
    """规范化搜索范围；None 才代表全局，任何显式非法值都抛 ValueError。"""
    if scope is None:
        return None
    if not isinstance(scope, dict):
        raise ValueError("scope 必须是对象")
    scope_type = scope.get("type")
    raw_id = scope.get("id")
    if scope_type not in ("book", "folder") or isinstance(raw_id, bool):
        raise ValueError("scope 类型或 id 非法")
    if isinstance(raw_id, int):
        scope_id = raw_id
    elif isinstance(raw_id, str) and re.fullmatch(r"[1-9]\d*", raw_id):
        scope_id = int(raw_id)
    else:
        # 拒绝 float（含 1.0/1.9/NaN/inf），避免有损转换或异常。
        raise ValueError("scope id 必须是精确正整数")
    if not 1 <= scope_id <= _SQLITE_ROWID_MAX:
        raise ValueError("scope id 超出 SQLite rowid 范围")
    return {"type": scope_type, "id": scope_id}


# ── 检索参数（单一 source of truth；eval_search.py 可 --set 临时覆盖）────
# 这些是检索/rerank 链路的调参值，多数由 eval_search.py 评测钉出。
# 改任何值 → 跑 `python eval_search.py` 对账（通过率/召回变化），有据可依再保留。
RETRIEVAL_PARAMS = {
    "terms_limit": 8,          # 查询切词后取前 N 个术语
    "fts_factor": 6,           # FTS5 候选池 = limit × 此系数
    "fts_section_weight": 5.0,  # FTS5 bm25 中 section_seg 列权重（标题命中 > 正文命中，修杆菌/球菌召回排序）
    "like_factor": 4,          # LIKE fallback 候选池 = limit × 此系数
    "pool_factor": 5,          # 词法重排前候选池 = limit × 此系数（3→5 修召回，评测 7→9）
    "fts_score_base": 10.0,    # FTS 分数 = max(0, base - bm25 rank)
    "like_score_base": 1.0,    # LIKE 分数 = base + Σ(词在正文出现次数)
    "vec_top_k_min": 12,       # 向量检索 top_k 下限 max(pool, 此值)
    "rff_k": 60,               # RRF 融合常数 k
    "title_weight": 1.5,       # 标题向量权重（> 内容权重，用户明确要求）
    "content_weight": 1.0,     # 内容向量权重
    "embed_text_limit": 512,   # 内容嵌入截断（bge-small 上限）
    "embed_title_limit": 256,  # 标题嵌入截断
    "embed_batch": 64,         # 批量嵌入的 chunk 数
    "rerank_min_kept": 3,      # rerank 保留 < 此值则回退原顺序（保守兜底）
    "subject_boost_min": 3,    # 主体词命中 ≥ 此值则只保留含主体词的
    "split_query_min_len": 2,  # 并列查询右半最小长度
    "answer_recall_min": 40,   # 作答召回下限 limit = max(limit, 此值)
    "generic_term_df": 0.25,      # 泛词：子串 DF ≥ 此值视为无区分度（领域主题词「遗传」30%「细菌」29%）
    "distinctive_term_df": 0.03,  # 强区分词：子串 DF ≤ 此值能独立定位（已注册术语「单基因」2%「咨询」2%）
}

# ── 证据抽取参数（单一 source of truth）─────────────────────────────────
# _extract_evidence 的采句/过滤规则。多数是中文句子常识 + 评测钉出的预算。
EVIDENCE_PARAMS = {
    "min_sent_len": 8,          # 有效证据句最短长度
    "max_sent_len": 260,        # 有效证据句最长长度
    "dedup_key_len": 44,        # 证据去重 key 前缀长度
    "max_sentences_default": 12,  # _extract_evidence 默认预算
    "max_sentences_answer": 48,   # 作答模式预算
    "max_sentences_question": 10, # 题目模式预算
    "uncovered_min_len": 3,     # 未覆盖术语最短长度（< 此值不报告，避免 n-gram 噪音）
    "pick_count_brackets": [(4, 1), (15, 3), (30, 5), (None, 6)],  # 句数分段 → 采句数
}

# PDF 存档目录（供查看器打开原始 PDF）
PDFS_DIR = Path(os.getenv("SHUSOU_DATA", str(Path.home() / ".shusou"))) / "pdfs"


def _sanitize_filename(name: str) -> str:
    """文件名安全化（保留中文，替换路径分隔符等）。"""
    return re.sub(r'[\\/:*?"<>|]', "_", name)


# ── 中文切词（无依赖 n-gram）──────────────────────────────────────
# 完整中文句子没有空格，直接喂 FTS5 会整句匹配失败。
# 这里把常见停用词当分隔符粗切后，对剩余连续中文串取 2-4 字窗口片段，
# 得到「革兰染色」「限速酶」这类有信息量的术语供检索/证据抽取使用。

_QUERY_SPLIT_WORDS = "|".join([
    "的", "和", "与", "及", "以及", "或", "是", "有", "在", "不", "了", "就", "都", "而", "对", "为",
    "什么", "怎么", "怎样", "为什么", "哪些", "哪个", "多少", "如何", "是否", "属于", "包括", "影响",
    "作用", "特点", "特征", "有哪些", "有什么", "是什么", "什么是", "说法", "叙述", "描述", "表述",
    "下列", "以下", "关于", "请", "第几页", "哪一页", "哪页", "答案", "教材", "课本", "页码",
    "正确", "错误", "以及", "或者", "并且", "然后", "接着", "最后", "首先", "其次",
])
_QUERY_STOP_CHARS = set(
    "的了是有和就都而及与或对为等个种从被将以用于可能但却所要也这那其之者更很最只才又再还便则让把向往到给跟同比如何哪"
    "请可以应该必须需要能够属于包括影响作用特点特征什么怎么怎样为什么哪些哪个多少是否答案教材课本页码说法正确错误"
    "叙述描述表述关于以下下列以及或者并且然后接着最后首先其次三"
)


def _clean_query(query: str) -> str:
    """查询清洗：题号/选项字母剥离、标点统一为空格、题型套话剥离。

    从 _query_terms 抽出，供 jieba 查询侧（_fts_query_terms）复用同一套清洗。
    """
    q = re.sub(r"(^|\s)\d+[.．、]\s*", " ", query)
    q = re.sub(r"([A-ZＡ-Ｚ])[.．、]\s*", r" \1 ", q)
    norm = re.sub(r"[，。、“”‘’：:；;？！?（）()\[\]{}<>《》/\\|,.、．\n\t\s]", " ", q)
    norm = re.sub(
        r"(医学专业模式|专业医学模式|严格教材模式|解题|以下关于|下列关于|关于|"
        r"的?说法(?:不正确|错误|正确)?的是|说法(?:不正确|错误|正确)?的是|"
        r"叙述(?:不正确|错误|正确)?的是|描述(?:不正确|错误|正确)?的是|"
        r"表述(?:不正确|错误|正确)?的是|不正确的是|错误的是|正确的是|"
        r"是什么|什么是|有哪些|有什么|如何|怎样|怎么|请|根据|资料库|开启|只根据|"
        r"回答|说明|解释|总结|汇总|表格|教材|告诉我|带我|式|下列哪项|哪项|"
        r"特性|答案|复习|回忆|考我|提问|问题|按照|按)",
        " ", norm)
    return norm


def _seg_text(text: str) -> str:
    """索引侧中文分词：jieba 分词后空格连接，供 FTS5 索引。

    unicode61 不切中文（整句当单 token），所以这里用 jieba 切成词后空格连接，
    unicode61 就能按空格把每个中文词当独立 token 索引。「形态」这类词由此可检索。

    过滤单字（虚词「的/与」、标点、页码数字），保留 ≥2 字的信息量词。
    无 jieba 时降级返回原文（退化为 unicode61 整句 token 现状）。
    """
    if not _HAS_JIEBA or not text:
        return text or ""
    kept = [w for w in _jieba.lcut(text) if len(w.strip()) >= 2]
    return " ".join(kept)


# 数据驱动术语发现：从 section 标题统计「单字+词」相邻对，紧密度高者合并为术语。
# 解决「单基因遗传」vs「多基因遗传」——「单/多」单字前缀被 jieba 拆散后 _seg_text
# 过滤单字，两者都退化成「基因 遗传」无法区分。这里自动发现「单基因」「多基因」
# 「常染色体」等复合术语（紧密度 = 单字 a 后面跟词 b 的比例），jieba.add_word 合并。
# 数据驱动（频次+紧密度统计），非硬编码领域词表。
_REGISTERED_TERMS: set[str] = set()


def _discover_terms(sections: list[str], min_freq: int = 3,
                    min_tightness: float = 0.8) -> list[str]:
    """从 section 标题发现「单字前缀复合术语」（如 单基因/多基因/常染色体）。

    紧密度 = count(单字 a, 词 b) / count(单字 a)：a 后面跟 b 的比例。
    「单」94% 跟着「基因」（真术语），「性」只 44% 跟着「真菌」（虚词），
    用 min_tightness 阈值区分。b 必须 ≥2 字（单字 b 如「目+录」「中+的」是噪声）。
    min_freq 只过滤偶然共现（cnt<3 的罕见术语/偶然），不卡正常术语（频次随书厚薄浮动）。
    """
    if not _HAS_JIEBA:
        return []
    # 术语发现的单字过滤：停用字里「多/少」是实义字（多基因/少量），临时移除以发现「多基因」
    stop = _QUERY_STOP_CHARS - {"多", "少"}

    def _is_cjk(c: str) -> bool:
        return "\u4e00" <= c <= "\u9fff"

    unigram = Counter()
    bigram = Counter()
    for sec in sections:
        toks = [t.strip() for t in _jieba.lcut(sec) if t.strip()]
        for t in toks:
            if len(t) == 1 and _is_cjk(t):
                unigram[t] += 1
        for i in range(len(toks) - 1):
            a, b = toks[i], toks[i + 1]
            # b 必须 ≥2 字：单字 b（「目+录」「中+的」）是噪声，不是「单字前缀+词」术语
            if (len(a) == 1 and _is_cjk(a) and a not in stop
                    and len(b) >= 2 and _is_cjk(b[0])):
                bigram[(a, b)] += 1
    terms: list[str] = []
    for (a, b), cnt in bigram.items():
        if cnt >= min_freq and unigram.get(a, 0) > 0:
            if cnt / unigram[a] >= min_tightness:
                terms.append(a + b)
    return terms


def _register_discovered_terms(sections: list[str]) -> int:
    """发现并注册新术语到 jieba（幂等），返回新注册数。"""
    if not _HAS_JIEBA:
        return 0
    new = [t for t in _discover_terms(sections) if t not in _REGISTERED_TERMS]
    for t in new:
        _jieba.add_word(t)
    _REGISTERED_TERMS.update(new)
    return len(new)


def _register_discovered_terms_by_book(conn) -> int:
    """按书分组发现术语并注册（幂等），返回累计新注册数。

    术语是语境性的：「多基因」是遗传学术语、「多细胞」是生物学术语，
    全库混在一起统计会把「多」字后面跟不同词的紧密度互相稀释
    （「多基因」全库 68% < 80% 漏注册，书内 90% 正常发现）。按书统计让每个
    「单字前缀」在自己的学科语境里判紧密度。section 用 DISTINCT 去重（多 chunk
    共享同一标题，不去重会重复计数虚高频次）。
    """
    total = 0
    for (doc_id,) in conn.execute("SELECT DISTINCT document_id FROM chunks").fetchall():
        sections = [r[0] or "" for r in conn.execute(
            "SELECT DISTINCT section FROM chunks WHERE document_id=? AND section IS NOT NULL",
            (doc_id,)).fetchall()]
        total += _register_discovered_terms(sections)
    return total


def _fts_query_terms(query: str, max_terms: int = 10) -> list[str]:
    """查询侧中文分词：jieba 词级切分（供 FTS5 MATCH，与索引侧 _seg_text 对称）。

    复用 _clean_query 的清洗，但用 jieba 词级切分替代 _query_terms 的 n-gram 碎片。
    无 jieba 时降级返回 _query_terms（n-gram）。
    英文停用词（the/of/in/is…）过滤：否则 FTS5 噪声命中占满候选池，
    把真正相关的章节挤出 top-k（2026-08-21 英文书实测）。
    """
    if not _HAS_JIEBA:
        return _query_terms(query, max_terms)
    cleaned = _clean_query(query)
    words = [w.strip() for w in _jieba.lcut(cleaned) if len(w.strip()) >= 2]
    seen: set[str] = set()
    out: list[str] = []
    for w in words:
        if w.isascii() and w.lower() in _EN_STOPWORDS:
            continue
        if w not in seen:
            seen.add(w)
            out.append(w)
    return out[:max_terms]


def _query_terms(query: str, max_terms: int = 10) -> list[str]:
    """中文问题/查询切词：返回 2-4 字信息量术语（有信息量的 n-gram）。

    题目专项清洗（学自 medical-rag store._query_terms）：剥离题号/选项字母标记、
    题型套话（下列关于…正确的是/错误的是）、指令词（是什么/如何/请…），
    避免「下列」「正确的是」「A B C D」这类噪声词污染检索。
    """
    # 题号/选项字母/标点/题型套话清洗（抽为 _clean_query，供 jieba 查询侧复用）
    norm = _clean_query(query)
    pieces = [p for p in re.split(r"\s+|\|" + _QUERY_SPLIT_WORDS, norm) if p and p.strip()]
    terms: list[str] = []
    seen: set[str] = set()

    def add(term: str):
        term = term.strip()
        # 英文停用词过滤（与 _fts_query_terms 对称）：
        # "the/of/in/is" 进 terms 会让证据抽取的 require_term 过滤失效（几乎每个英文句都含 the）
        if term.isascii() and term.lower() in _EN_STOPWORDS:
            return
        # 前缀剥离：解题/题目/问题、以下/下列/有关/关于
        term = re.sub(r"^(解题|题目|问题)", "", term)
        term = re.sub(r"^(以下|下列|有关|关于)", "", term)
        # 后缀剥离：题型词 + 章节性泛词
        term = re.sub(r"(说法|叙述|描述|表述)$", "", term)
        term = re.sub(r"(特点|特征|机制|原则|表现|分类|诊断|治疗|要点|重点|概述|过程)$", "", term)
        # 尾随选项字母（如「细菌A」）
        term = re.sub(r"(?<=[\u4e00-\u9fff])[A-ZＡ-Ｚ]$", "", term)
        term = term.strip()
        if len(term) < 2:
            return
        if term in seen:
            return
        seen.add(term)
        terms.append(term)

    def ngram_segs(piece: str, limit: int = 5) -> list[str]:
        """长中文串的滑窗 n-gram（4/3/2 字），避开停用字，每个 piece 限量。"""
        segs: list[str] = []
        for n in (4, 3, 2):
            for i in range(len(piece) - n + 1):
                seg = piece[i:i + n]
                if any(c in _QUERY_STOP_CHARS for c in seg):
                    continue
                if seg not in seen and seg not in segs:
                    segs.append(seg)
                if len(segs) >= limit:
                    return segs
        return segs

    first_pass: list[str] = []   # 每个词块的首个代表词（保证题干和每个选项都进检索）
    rest: list[str] = []         # 其余候选
    for piece in pieces:
        # 实验 ↔ 试验 同义互换
        for variant in ({piece.replace("实验", "试验"), piece.replace("试验", "实验")} - {piece}):
            add(variant)
        if len(piece) > 4 and re.fullmatch(r"[\u4e00-\u9fff]+", piece):
            segs = ngram_segs(piece)
            if segs:
                first_pass.append(segs[0])
                rest.extend(segs[1:])
                continue
        add(piece)
        if len(first_pass) + len(terms) >= max_terms:
            break
    # 排序：代表词 > 完整词块（add 的）> n-gram 碎片。完整词质量高于碎片。
    merged: list[str] = []
    for t in first_pass:
        if t not in merged:
            merged.append(t)
    for t in terms:
        if t not in merged:
            merged.append(t)
    for t in rest:
        if t not in merged:
            merged.append(t)
    return merged[:max_terms]


# ── 证据抽取（严格按书作答的规则层，medical-rag 机制）────────────
# 只保留「包含问题关键词的教材原句」作为证据喂给 LLM，
# LLM 只能组织/合并原句，不得新增事实；证据不足时由上层显式声明未覆盖。

def _split_sentences(text: str) -> list[str]:
    """按中文句末标点切句。"""
    pieces = re.split(r"(?<=[。！？；\n])", text)
    return [p.strip() for p in pieces if p and p.strip()]


def _subject_term(question: str) -> str:
    """提取「X的Y」问题的主体词（如「疟原虫的生活史」→ 疟原虫）。提取不到返回空。

    不含任何领域词表：主体词过滤逻辑（_extract_evidence 里）是
    「命中里存在含主体词的 chunk → 只保留它们；一个都没有 → 全部保留」，
    因此泛主体词（寄生虫/细菌…）天然安全，无需维护名单。
    """
    m = re.search(r"^(.{2,12}?)的", question)
    if not m:
        return ""
    subj = re.sub(r"^(下列关于|以下关于|关于|简述|试述|请|什么是|何谓|名词解释)", "", m.group(1)).strip()
    if len(subj) < 3 or re.search(r"[，。？?]", subj):
        return ""
    return subj


def _extract_evidence(question: str, hits: list[dict], max_sentences: int | None = None) -> list[dict]:
    """从检索命中片段中抽取直接支撑句（规则层，杜绝 LLM 自由发挥）。

    按 chunk 粒度去重：同一个小节可能被拆成多个 chunk（如「细胞壁」拆成肽聚糖/磷壁酸/LPS
    等多个 chunk，section 字符串相同但内容不同），不能用 section 去重把它们合并漏采。
    每个 chunk 按长度自适应采句数（短 chunk 采 1 句、长 chunk 采 3~4 句），第二轮补满。
    关键词过滤：仅对「section 标题不含关键词」的 chunk 严格过滤（排除噪声）；
    对 section 标题命中关键词的 chunk（如「第一节 大小与形态 > 球菌」），整块内容
    都相关，取句时不必逐句含关键词（否则「球菌的具体分类」这种不含「形态」
    二字的内容会被误删）。
    """
    if max_sentences is None:
        max_sentences = EVIDENCE_PARAMS["max_sentences_default"]
    terms = _query_terms(question)
    if not terms:
        terms = _query_terms(question + " 是什么")
        if not terms:
            return [{"text": r["text"][:300], "book": r["book_title"], "page": r["page"], "section": r["section"],
                     "book_id": r.get("book_id"), "chunk_id": r.get("id") or r.get("chunk_id"),
                     "pdf_page": r.get("pdf_page")} for r in hits[:2]]
    evidence: list[dict] = []
    seen: set[str] = set()
    seen_chunks: set = set()

    def term_match(t: str, text: str) -> bool:
        """词条在文本中的宽松匹配：英文连字符双向归一化
        （backpropagation ↔ back-propagation 互认），中文原样子串匹配。"""
        if t in text:
            return True
        return t.isascii() and t.replace("-", "") in text.replace("-", "")

    def sec_hit(r: dict) -> bool:
        return any(term_match(t, r.get("section") or "") for t in terms)

    def is_noise(sent: str) -> bool:
        """垃圾句：页码（.indd）、markdown 标题、图注/表注。"""
        s = sent.strip()
        return bool(re.search(r"\.indd|^#{1,6}\s|^图\s?\d|^表\s?\d", s))

    def pick_count(n: int) -> int:
        """按 chunk 句数自适应采句数：短 chunk 少采、长 chunk 多采。"""
        for cap, k in EVIDENCE_PARAMS["pick_count_brackets"]:
            if cap is None or n <= cap:
                return k
        return EVIDENCE_PARAMS["pick_count_brackets"][-1][1]  # 兜底（末尾 (None, k) 保证）

    def even_indices(n: int, k: int) -> list[int]:
        """从 n 句均匀抽 k 个索引（含首尾），覆盖 chunk 开头/中间/结尾。"""
        if k <= 0 or n <= 0:
            return []
        if k >= n:
            return list(range(n))
        if k == 1:
            return [0]
        step = (n - 1) / (k - 1)
        return sorted({int(round(i * step)) for i in range(k)})

    def pick_indices(cands: list[str], k: int, term_first: bool = False) -> list[int]:
        """采样索引：短 chunk 顺序采（核心句在前部），长 chunk 均匀采（term_first=False）
        或术语定义句优先 + 均匀补足（term_first=True，用于深度补句）。

        术语句（含英文注释括号，如「五肽交联桥（peptide cross-bridge）」）是术语定义句、
        信息密度高，均匀采样的固定间隔容易把恰好落在采样点之间的术语句漏掉。
        """
        n = len(cands)
        if n <= 8:
            return list(range(min(k, n)))
        if term_first:
            term_idx = [i for i, s in enumerate(cands) if re.search(r"[（(][A-Za-z]", s)]
            idxs = term_idx[:k]
            for i in even_indices(n, k):
                if i not in idxs and len(idxs) < k:
                    idxs.append(i)
            return sorted(idxs)
        return even_indices(n, k)

    def add_sentence(r: dict, sent: str, require_term: bool = True) -> bool:
        if len(sent) < EVIDENCE_PARAMS["min_sent_len"] or len(sent) > EVIDENCE_PARAMS["max_sent_len"]:
            return False
        if require_term and not any(term_match(t, sent) for t in terms):
            return False
        key = sent[:EVIDENCE_PARAMS["dedup_key_len"]]
        if key in seen:
            return False
        seen.add(key)
        evidence.append({
            "text": sent,
            "book": r["book_title"],
            "page": r["page"],
            "section": r["section"],
            "book_id": r.get("book_id"),
            "chunk_id": r.get("id") or r.get("chunk_id"),
            "pdf_page": r.get("pdf_page"),
        })
        return True

    # 主体词过滤（数据驱动）：「疟原虫的生活史」这类问题——
    # 若命中里存在章节或正文含主体词的 chunk，则只保留它们（排除别的病原体的同名节）；
    # 若一个含主体词的 chunk 都没有，则全部保留（泛主体词问题不会误杀）。
    subject = _subject_term(question)
    if subject:
        with_subject = [r for r in hits
                        if subject in (r.get("section") or "") or subject in (r.get("text") or "")]
        if with_subject:
            hits = with_subject
    chunks_cands: list[tuple[dict, list[str], bool]] = []
    for r in hits:
        cid = r.get("id") or r.get("chunk_id")
        if cid is not None and cid in seen_chunks:
            continue
        valid = [s for s in _split_sentences(r["text"])
                 if EVIDENCE_PARAMS["min_sent_len"] <= len(s) <= EVIDENCE_PARAMS["max_sent_len"] and not is_noise(s)]
        if not valid:
            continue
        if cid is not None:
            seen_chunks.add(cid)
        sh = sec_hit(r)
        cands = valid if sh else [s for s in valid if any(term_match(t, s) for t in terms)]
        if cands:
            chunks_cands.append((r, cands, sh))
    # 两层采句：兼顾广度（每个 chunk 有代表）与深度（长 chunk 覆盖中部核心）。
    # 第一层：每个 chunk 采 pick_indices(n,2) —— 短 chunk 顺序前 2 句（含渗透压这类核心句），
    #   长 chunk 均匀采首尾 2 点；保证所有相关 chunk 都有代表、不被长 chunk 挤掉。
    # 第二层：按 chunk 长度降序补到 pick_count —— 长 chunk 均匀采样覆盖中部
    #   （如「1.肽聚糖」第 5 句的五肽交联桥），短 chunk 顺序补核心句。
    picked: dict = {}  # cid -> 已采句集合

    def key_of(r: dict):
        return r.get("id") or r.get("chunk_id")

    def take(r: dict, cands: list[str], sh: bool, idxs: list[int]):
        got = picked.setdefault(key_of(r), set())
        for idx in idxs:
            if len(evidence) >= max_sentences:
                break
            s = cands[idx]
            if s in got:
                continue
            if add_sentence(r, s, require_term=not sh):
                got.add(s)

    # 第一层：广度
    for r, cands, sh in chunks_cands:
        take(r, cands, sh, pick_indices(cands, 2))
    # 第二层：深度（长 chunk 优先，术语句优先采）
    for r, cands, sh in sorted(chunks_cands, key=lambda x: len(x[1]), reverse=True):
        take(r, cands, sh, pick_indices(cands, pick_count(len(cands)), term_first=True))
    # 兜底：预算未满时按顺序补满
    for r, cands, sh in chunks_cands:
        if len(evidence) >= max_sentences:
            break
        for sent in cands:
            if add_sentence(r, sent, require_term=not sh):
                if len(evidence) >= max_sentences:
                    break
    return evidence


# 英文停用词（语言基础设施级，非领域词表）：检索查询词过滤用。
# 只收「几乎没有检索价值」的纯功能词（疑问词/冠词/虚词）。
# 句式功能词（role/function/mechanism…）不进这组——它们在医学教材里
# 是高频检索术语（"mechanism of action"、"function" 小节标题），过滤会伤召回。
_EN_STOPWORDS = frozenset("""
what which who whom how why when where is are was were be been being am
do does did the a an of in on at to for with by from and or but not no
if as it its this that these those their there can could will would should
may might have has had about between please explain describe define tell me
give list explanation
""".split())

# 未覆盖报告的附加过滤：英文疑问句的句式功能词（"What is the role of X" 里
# X 才是术语，句式词报告「教材未覆盖」只会造成困惑）。只用于 _uncovered_terms，
# 不进检索查询（mechanism/function/effect 是医学教材高频检索词）。
_EN_UNCOVERED_FUNCTION_WORDS = frozenset("""
role function purpose meaning significance importance difference relationship
effect impact mechanism concept definition
""".split())


def _uncovered_terms(question: str, evidence: list[dict]) -> list[str]:
    """代码检测：问题术语中哪些没有出现在证据原句里（≥3 字才报告，避免 n-gram 噪音）。

    这是「教材未覆盖」声明的来源——完全由规则计算，不依赖 LLM 判断。
    英文适配（2026-08-21）：
    - 英文停用词/疑问词排除（"What" 不是术语）；
    - 大小写不敏感匹配（What ≠ what 不再误报）；
    - 连字符变体（backpropagation ↔ back-propagation 互认）。
    """
    if not evidence:
        return []
    terms = _fts_query_terms(question)  # jieba 词级，避免 n-gram 碎片误报「未覆盖」
    evidence_text = "".join(e["text"] for e in evidence).lower()
    # 连字符归一化：双向去连字符后再匹配（backpropagation ↔ back-propagation 互认）
    evidence_norm = evidence_text.replace("-", "")
    out: list[str] = []
    for t in terms:
        if len(t) < EVIDENCE_PARAMS["uncovered_min_len"]:
            continue
        tl = t.lower()
        # 纯 ASCII 词：停用词/句式功能词跳过 + 连字符变体匹配；中文词原样子串匹配
        if t.isascii():
            if tl in _EN_STOPWORDS or tl in _EN_UNCOVERED_FUNCTION_WORDS:
                continue
            variants = {tl, tl.replace("-", "")}
            if not any(v in evidence_norm for v in variants):
                out.append(t)
        else:
            if tl not in evidence_text:
                out.append(t)
    return out


# ── 1. 文本层检测 ──────────────────────────────────────────────

def detect_text_layer(pdf_path: str) -> dict:
    """返回该 PDF 的文本层情况。"""
    doc = PdfDocument(pdf_path)
    try:
        pages = doc.page_count
        text_pages = 0
        total_chars = 0
        sample_heads = []
        for i in range(pages):
            text = doc.page_text(i).strip()
            n = len(text)
            total_chars += n
            if n >= MIN_TEXT_CHARS:
                text_pages += 1
                if len(sample_heads) < 3:
                    sample_heads.append(text[:60].replace("\n", " "))
    finally:
        doc.close()
    ratio = text_pages / pages if pages else 0
    return {
        "pages": pages,
        "text_pages": text_pages,
        "text_page_ratio": round(ratio, 3),
        "total_chars": total_chars,
        "sample_heads": sample_heads,
        "ok": ratio >= TEXT_PAGE_RATIO and text_pages >= 3,
    }


# ── 2. 拆分 chunk ──────────────────────────────────────────────

_SUGGESTION_PREFIX_RE = re.compile(
    r"^第[一二三四五六七八九十百0-9]+[章篇节部分]\s*[\u2002\u2003|·:：—-]*\s*"
)
_SUGGESTION_NOISE_RE = re.compile(
    r"ISBN|主\s*编|副主编|编委|版权所有|服务热线|电话|邮编|定价|出版社|CIP|责任编辑|"
    r"扫码|二维码|序言|前言|目录|作者简介|主审简介",
    re.IGNORECASE,
)


def _clean_suggestion_title(value: str) -> str:
    value = re.sub(r"[\s\u2002\u2003\u2009]+", " ", str(value or "")).strip()
    value = _SUGGESTION_PREFIX_RE.sub("", value).strip(" |·:：—-　")
    return value


def _is_meaningful_suggestion(value: str) -> bool:
    if not (3 <= len(value) <= 32) or _SUGGESTION_NOISE_RE.search(value):
        return False
    if not re.search(r"[A-Za-z\u4e00-\u9fff]", value):
        return False
    digits = len(re.findall(r"\d", value))
    return digits / max(len(value), 1) < 0.35


def pick_search_suggestion(sections: list[dict], total_pages: int = 0) -> str:
    """从真实章节中挑一个适合放进搜索框的主题，不使用书名或硬编码示例。"""
    min_page = max(6, int((total_pages or 0) * 0.05))
    eligible = [s for s in sections if int(s.get("page_start") or 0) >= min_page]

    # 优先完整章标题；裸「第一章」清洗后为空，会自动跳过。
    chapters = [s for s in eligible if re.match(r"^第[一二三四五六七八九十百0-9]+章", str(s.get("section") or "").strip())]
    for item in chapters:
        title = _clean_suggestion_title(item.get("section", ""))
        if _is_meaningful_suggestion(title):
            return title

    # 没有章标题时退回有效小节或普通标题。
    for item in eligible:
        title = _clean_suggestion_title(item.get("section", ""))
        if _is_meaningful_suggestion(title):
            return title
    return ""


def _detect_page_number(lines: list[str]) -> int | None:
    """从每页文本的页眉区（前3行）或页脚（末行）识别教材印刷页码。"""
    if not lines:
        return None
    for c in lines[:3] + [lines[-1]]:
        s = c.strip()
        m = re.fullmatch(r"[\s·•\-–—]?(\d{1,4})[\s·•\-–—]?", s)
        if m:
            return int(m.group(1))
    return None


def _calc_book_page(pdf_page: int, page_calib: str | None) -> int | None:
    """按用户页码校准点换算教材印刷页（PDF 物理页 → 教材页码）。

    page_calib JSON = {"points": [[pdf_page, book_page], ...]}：
    - 1 个点：固定偏移（教材页 = PDF 页 - offset），绝大多数书适用
    - 2 个点：线性插值（两点偏移不一致，说明书中途有插图页/不编号页）
    无校准返回 None（显示层退回只显示 PDF 物理页）。
    """
    if not page_calib:
        return None
    try:
        calib = json.loads(page_calib)
        points = [tuple(p) for p in calib.get("points") or [] if len(p) == 2]
    except Exception:
        return None
    if not points:
        return None
    if len(points) == 1:
        p1, b1 = points[0]
        return int(pdf_page) - (int(p1) - int(b1))
    (p1, b1), (p2, b2) = points[0], points[1]
    p1, b1, p2, b2 = int(p1), int(b1), int(p2), int(b2)
    if p1 == p2:
        return int(pdf_page) - (p1 - b1)
    book = b1 + (int(pdf_page) - p1) * (b2 - b1) / (p2 - p1)
    return int(round(book))


def _calc_pdf_page(book_page: int, page_calib: str | None) -> int | None:
    """页码校准逆换算（教材印刷页 → PDF 物理页），供「按教材页取内容」查询。

    与 _calc_book_page 互为逆函数：
    - 1 个点（固定偏移）：pdf = book + offset
    - 2 个点（线性插值）：按两点直线反解；两点教材页相同（退化）时退回固定偏移
    无校准返回 None（调用方退回 display_page 匹配或 PDF 页兜底）。
    """
    if not page_calib:
        return None
    try:
        calib = json.loads(page_calib)
        points = [tuple(p) for p in calib.get("points") or [] if len(p) == 2]
    except Exception:
        return None
    if not points:
        return None
    if len(points) == 1:
        p1, b1 = points[0]
        return int(book_page) + (int(p1) - int(b1))
    (p1, b1), (p2, b2) = points[0], points[1]
    p1, b1, p2, b2 = int(p1), int(b1), int(p2), int(b2)
    if b1 == b2:
        return int(book_page) + (p1 - b1)
    pdf = p1 + (int(book_page) - b1) * (p2 - p1) / (b2 - b1)
    return int(round(pdf))


def extract_chunks(pdf_path: str, progress_cb=None) -> list[dict]:
    """逐页提取 → 识别章节/页码 → 按目标长度合并成 chunk。

    progress_cb(done, total) 可选，每页回调一次。
    """
    doc = PdfDocument(pdf_path)
    try:
        return _extract_chunks_document(doc, progress_cb)
    finally:
        doc.close()


# ── 标题识别（返回级别：1章 2节 3小节 4小标题 5无编号小标题） ──
_HEADING_STOPWORDS = re.compile(r"[是为有在则示称指如说其与和或但而从被对于及至出后等也中下以得]")
_HEADING_LEVEL_RE = [
    (1, re.compile(r"^第[一二三四五六七八九十百0-9]+[章篇]\s*")),
    (2, re.compile(r"^第[一二三四五六七八九十百0-9]+[节部分]\s*")),
    (3, re.compile(r"^[（(]\s*[一二三四五六七八九十]+[）)]")),
    (3, re.compile(r"^[一二三四五六七八九十]+[、.]")),
]

# 数字/括号编号子标题：`1. 标题`、`1、标题`、`（1）标题`。
# 教材 PDF 文本层常在编号后加全角空格 `\u2002`，且标题与正文同行（如
# 「1. 肽聚糖（peptidoglycan）是细菌细胞壁的…」），旧正则 `^\d{1,2}[、.]\S{1,20}$`
# 的 `\S` 不匹配空格、`len>40` 一刀切也挡掉同行正文，导致这些子标题全部漏识别、
# 靠 800 字长度硬切（「细胞壁」一节混成 7 个语义不清的 chunk）。
# 多段数字点标题：`1.1 标题`、`1.1.1 标题`（技术书/英文书的分级编号）。
# 段数映射层级：2段→level2(节)、3段→level3(小节)、4段→level4、5段→level5。
# 须在单数字 `_NUM_HEAD_RE` 之前匹配，避免「1.1」被吞成「1.」。
_DOTTED_NUM_HEAD_RE = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){1,4})[.、．]?\s+(.+)$")
_NUM_HEAD_RE = re.compile(r"^(\d{1,2})\s*[.、．]\s*(.+)$")
_PAREN_NUM_HEAD_RE = re.compile(r"^[（(]\s*(\d{1,2})\s*[）)]\s*(.+)$")
# 标题短语后的正文边界：术语注释括号 / 冒号 / 空白（含全角空格）
_TITLE_BOUNDARY_RE = re.compile(r"[（(]|[：:]|[\s\u2002\u2003\u3000\u00a0]")

# 学习目标/思考题等「编号列举」的引导动词：标题文字以这些词开头 → 非正文子标题。
# 教材每章开头常有「学习目标：1. 描述… 2. 列出…」，这些条目含关键词、分数高，
# 若被误判成正文标题（如「1. 描述细菌的大小与形态」）会挤掉真正的正文子标题（如「球菌」）。
# 引导动词是通用教材用语（任何科目通用），非某本书的领域硬编码。
_LEARNING_GOAL_VERBS = re.compile(
    r"^(描述|列出|说明|分析|掌握|了解|熟悉|简述|解释|比较|举例|阐述|概述|鉴别|叙述|区别|区分|"
    r"判断|理解|识记|记忆|归纳|总结|知道|认识|指出|说出|写出|概括|论述|评价|列举|辨明|分辨)"
)


def _short_title(body: str) -> tuple[str, str]:
    """从编号标题正文提取「短标题 + 剩余同行正文」。

    三重截断：英文术语注释括号（肽聚糖（peptidoglycan））、冒号（（1）…：正文）、
    空白（标题短语后空格再接正文）。标题过长（>20 字）取前 12 字兜底。
    """
    end = len(body)
    m = _TITLE_BOUNDARY_RE.search(body)
    if m:
        end = m.start()
    title = body[:end].strip(" \t\u2002\u2003\u3000：:。、，．")
    if len(title) > 20:
        title = title[:12].strip(" \t\u2002\u2003\u3000：:。、，．")
    rest = body[end:]
    # 剩余正文：剥掉紧跟标题的术语注释括号（中英文均可），保留真正正文
    rest = re.sub(r"^[（(][^）)]*[）)]", "", rest).strip(" \t\u2002\u2003\u3000：:。、，．")
    return title, rest


def _parse_numbered_heading(s: str):
    """识别数字/括号编号子标题（1. 2. （1）（2）…），返回 (level, title, remainder) 或 None。

    title 是干净标题（带编号前缀），remainder 是同行正文（标题后紧接的内容，可能为空）。
    标题必须含中文，防「1.5 倍」「2.0」这类数字开头正文行被误判。
    另支持多段数字点标题（1.1 / 1.1.1），映射 level 2~5，让技术书/英文书也能拆。
    """
    s = s.strip()
    dm = _DOTTED_NUM_HEAD_RE.match(s)
    if dm:
        segs = dm.group(1).count(".") + 1
        # 「X.0」形（如「2.0 版本」「3.0」）是版本号/小数，不是节号——节号从 1 起、无 .0。
        if dm.group(1).endswith(".0"):
            return None
        level = min(segs, 5)
        title, rest = _short_title(dm.group(2))
        if not title or len(title) < 2 or not re.search(r"[\u4e00-\u9fffA-Za-z]", title):
            return None
        if _LEARNING_GOAL_VERBS.match(title):
            return None
        return (level, dm.group(1) + " " + title, rest)
    m = _NUM_HEAD_RE.match(s)
    if m:
        level = 4
        prefix = m.group(1) + ". "
    else:
        m = _PAREN_NUM_HEAD_RE.match(s)
        if not m:
            return None
        # 括号数字是数字编号（N.）的子级，如「5.细胞壁的主要功能」下的「（1）（2）…」，
        # 判为 level 5 避免与数字编号同级、弹出父标题（否则 section 路径丢「细胞壁功能」一级）。
        level = 5
        prefix = "（" + m.group(1) + "）"
    title, rest = _short_title(m.group(2))
    if not title or not re.search(r"[\u4e00-\u9fff]", title):
        return None
    if _LEARNING_GOAL_VERBS.match(title):
        return None
    return (level, prefix + title, rest)


def _detect_heading(s: str) -> int | None:
    """标题级别识别；不是标题返回 None。"""
    s = s.strip()
    if not s:
        return None
    # 编号标题（章/节/小节/数字/括号）允许「标题+正文同行」的长行，不受 40 字限制
    for level, pat in _HEADING_LEVEL_RE:
        if pat.match(s):
            return level
    nh = _parse_numbered_heading(s)
    if nh is not None:
        return nh[0]
    if len(s) > 40:
        return None
    if re.search(r"[。！？!?；;]$", s):
        return None
    if re.fullmatch(r"[\d\s·•\-–—]+", s):
        return None
    # 无编号短行小标题：名词短语样式（无标点、无功能词、2-12 字、至少含 1 个中文）
    # 「至少含中文」排除「G+」「G-」这类 PDF 断行残留（（G+）菌 被断成 G+ 单独成行）。
    if (2 <= len(s) <= 12 and not re.search(r"[。；：，,.!?？()（）《》\"'“”｜|]", s)
            and not re.search(r"\s", s)
            and re.search(r"[\u4e00-\u9fff]", s)
            and not _HEADING_STOPWORDS.search(s) and not s.isdigit()):
        return 5
    return None


# ── Markdown 表格识别/转换（文本层 → | 单元格 | 格式） ──
def _is_table_line(s: str, loose: bool = False) -> bool:
    """表格行判断：空格/制表符分隔的短单元格 ≥4（loose 时 ≥2，用于单元格换行续行）。

    防误判：标题行、句末标点行、超长行（英文段落）不算。
    """
    if not s or len(s) > 90:
        return False
    lv = _detect_heading(s)
    if lv is not None and lv <= 4:
        return False  # 编号标题不算表格行；无编号短行（如表头）参与表格
    if re.search(r"[，。；：？！]", s):
        return False  # 含中文句逗标点 → 正文句，非表格
    toks = re.split(r"\s+", s.strip())
    n = len(toks)
    if n < 2:
        return False
    long_toks = [t for t in toks if len(t) > 8]
    if len(long_toks) > 1 or any(len(t) > 12 for t in toks):
        return False  # 表格单元格应短（允许 1 个 ≤12 字的长单元格，如「T1-T7、λ、N4」）
    if n >= 4:
        return True
    return loose and n >= 2


def _rows_to_markdown_table(rows: list[str]) -> str:
    """连续表格行 → Markdown 表格（首行为表头，单元格按空白分隔）。"""
    cell_rows: list[list[str]] = []
    for r in rows:
        if "|" in r:
            cells = [c.strip() for c in r.split("|")]
        elif "\t" in r:
            cells = [c.strip() for c in r.split("\t")]
        else:
            cells = [c.strip() for c in re.split(r"\s+", r.strip())]
        cell_rows.append([c for c in cells if c])
    if not cell_rows:
        return "\n".join(rows)
    ncols = max(len(c) for c in cell_rows)
    md = ["| " + " | ".join(c + [""] * (ncols - len(c))) + " |" for c in cell_rows]
    md.insert(1, "| " + " | ".join(["---"] * ncols) + " |")
    return "\n".join(md)


def _extract_chunks_document(doc: PdfDocument, progress_cb=None) -> list[dict]:
    """fast 引擎拆书：前置页清洗 + 标题识别 → 统一 # Markdown → 统一切块。

    chunk 结构：{section, title_path, page, page_end, book_page, text}
    - 标题识别（正则，fast 特有）产出「# 标题」行 + 正文行 → 喂 parse_markdown_text 统一切块
    - book_page（教材印刷页码）在切块后按 PDF 页码映射补充
    """
    import mineru_engine

    total_pages = doc.page_count

    # 预扫描：统计跨页重复的页眉/页脚装饰行。页眉（如「第一篇 细菌学」）位置不固定
    # （有时在页码前、有时在页码后），按位置比较会漏；跨页重复才是页眉的本质特征。
    # 拆书时跳过这些重复行，避免被误判为新标题、重置标题树（章→节层级断裂）。
    _repeat_counter: Counter = Counter()
    for _i in range(doc.page_count):
        _raw = doc.page_text(_i)
        _ls = [x.strip() for x in _raw.splitlines() if x.strip()]
        if not _ls:
            continue
        for _c in set(_ls[:3] + _ls[-1:]):  # 页眉区（前 3 行）+ 页脚（末行）
            _repeat_counter[_c] += 1
    repeat_lines = {_ln for _ln, _cnt in _repeat_counter.items() if _cnt >= 3}

    md_lines: list[str] = []              # 统一 Markdown：# 标题 + <!-- PAGE:N --> 页码标记
    page_books: dict[int, int] = {}       # PDF 页 -> 教材印刷页码
    body_started = False
    seen_headings: set[str] = set()

    last_bp: int | None = None
    last_pdf: int | None = None
    for i in range(doc.page_count):
        cur_page = i + 1
        if progress_cb:
            progress_cb(cur_page, total_pages)
        raw = doc.page_text(i)
        lines = [l.rstrip() for l in raw.splitlines() if l.strip()]
        if not lines:
            continue
        bp = _detect_page_number(lines)
        if bp is not None:
            page_books[cur_page] = bp
            last_bp, last_pdf = bp, cur_page
        elif last_bp is not None and cur_page - last_pdf <= 3:
            bp = last_bp + (cur_page - last_pdf)
            page_books[cur_page] = bp
        # 前置页清洗：正文开始前跳过封面/CIP/前言/目录/使用说明；
        # 正文起点 = 页首出现章/篇级标题（页眉「第一篇 细菌学」由页眉过滤排除）
        # 或数字点标题（1.1 节级，技术书/英文书无「第X章」格式时靠它判断正文开始）
        page_head_lvl = None
        for line in lines[:3]:
            lvl = _detect_heading(line)
            if lvl == 1:
                page_head_lvl = 1
                break
            if lvl == 2 and _DOTTED_NUM_HEAD_RE.match(line.strip()):
                page_head_lvl = 1
                break
        if not body_started:
            if page_head_lvl != 1:
                continue
            body_started = True
        # 页码标记：PDF 页码（教材页码存 page_books 供切块后补充）
        md_lines.append(f"<!-- PAGE:{cur_page} -->")
        # 预处理：连续表格行合并为 Markdown 表格块
        processed: list[str] = []
        j = 0
        while j < len(lines):
            if _is_table_line(lines[j]) and j + 1 < len(lines) and _is_table_line(lines[j + 1]):
                rows: list[str] = []
                while j < len(lines) and _is_table_line(lines[j], loose=True):
                    rows.append(lines[j])
                    j += 1
                processed.append(_rows_to_markdown_table(rows))
            else:
                processed.append(lines[j])
                j += 1
        # 标题识别 → # Markdown 行；正文 → 正文行
        for line in processed:
            s = line.strip()
            if s.isdigit() and len(s) <= 4:
                continue
            if re.fullmatch(r"[·•\s\d]+", s) and len(s) <= 8:
                continue
            numbered = _parse_numbered_heading(s)
            if numbered is not None:
                level, title_text, remainder = numbered
                # 跨页重复的标题行（页眉/页脚），第二次及以后出现 → 跳过
                if title_text in repeat_lines and title_text in seen_headings:
                    continue
                seen_headings.add(title_text)
                md_lines.append("#" * min(level, 5) + " " + title_text)
                if remainder:
                    md_lines.append(remainder)
                continue
            level = _detect_heading(s)
            if level is not None:
                # 跨页重复的标题行（页眉/页脚），第二次及以后出现 → 跳过
                if s in repeat_lines and s in seen_headings:
                    continue
                seen_headings.add(s)
                md_lines.append("#" * min(level, 5) + " " + s)
                continue
            # 正文行：转义 # 开头的行（技术书的代码注释/Markdown 语法），避免被统一切块器误判成标题
            md_lines.append("\\" + s if s.startswith("#") else s)

    # 统一切块：标题层级 + 切块交给 parse_markdown_text（与 MinerU/云端共用）
    md_text = "\n".join(md_lines)
    chunks = mineru_engine.parse_markdown_text(
        md_text, target_chars=CHUNK_TARGET_CHARS, max_chars=CHUNK_MAX_CHARS, sentence_flush=True,
    )
    # 后处理：教材页码 book_page + page_start（chunk 的 page 已是 PDF 起始页）
    for c in chunks:
        p = c.get("page", 0)
        c["book_page"] = page_books.get(p)
        c["page_start"] = p
    return chunks


# ── 3. 个人库（SQLite FTS5，按 user_id 隔离）───────────────────

SCHEMA = """
CREATE TABLE IF NOT EXISTS folders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    name TEXT NOT NULL,
    created_at TEXT DEFAULT (datetime('now','localtime'))
);
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    book_title TEXT NOT NULL,
    source_name TEXT NOT NULL,
    source_role TEXT DEFAULT 'primary',
    folder_id INTEGER,
    uploaded_at TEXT DEFAULT (datetime('now','localtime')),
    UNIQUE(user_id, source_name)
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    document_id INTEGER NOT NULL,
    book_title TEXT NOT NULL,
    source_name TEXT NOT NULL,
    source_role TEXT DEFAULT 'primary',
    page_start INTEGER,
    page_end INTEGER,
    section TEXT,
    text TEXT,
    text_seg TEXT,
    section_seg TEXT,
    metadata_json TEXT
);
CREATE TABLE IF NOT EXISTS learning_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    source_name TEXT NOT NULL,
    document_id INTEGER,
    concept_key TEXT NOT NULL,
    section TEXT NOT NULL,
    event_type TEXT NOT NULL,
    outcome TEXT,
    score REAL,
    max_score REAL,
    hint_count INTEGER DEFAULT 0,
    question_text TEXT,
    payload_json TEXT,
    created_at TEXT DEFAULT (datetime('now','localtime'))
);
CREATE INDEX IF NOT EXISTS learning_events_user_concept
ON learning_events(user_id, concept_key, created_at);
CREATE TABLE IF NOT EXISTS learning_quizzes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    source_name TEXT NOT NULL,
    document_id INTEGER,
    concept_key TEXT NOT NULL,
    section TEXT NOT NULL,
    question TEXT NOT NULL,
    options_json TEXT NOT NULL,
    answer TEXT NOT NULL,
    explanation TEXT NOT NULL,
    hint1 TEXT NOT NULL,
    hint2 TEXT NOT NULL,
    references_json TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'question',
    attempt_count INTEGER NOT NULL DEFAULT 0,
    hint_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT DEFAULT (datetime('now','localtime')),
    attempted_at TEXT,
    completed_at TEXT
);
CREATE TABLE IF NOT EXISTS study_plan_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    concept_key TEXT NOT NULL,
    source_name TEXT NOT NULL,
    section TEXT NOT NULL,
    position INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    reason TEXT NOT NULL,
    created_at TEXT DEFAULT (datetime('now','localtime')),
    completed_at TEXT
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text_seg, section_seg, content='chunks', content_rowid='id', tokenize='unicode61'
);
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, text_seg, section_seg) VALUES (new.id, new.text_seg, new.section_seg);
END;
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text_seg, section_seg) VALUES('delete', old.id, old.text_seg, old.section_seg);
END;
"""


class PrivateLibrary:
    def __init__(self, db_path: str):
        self.db_path = Path(db_path)
        if not self.db_path.parent.exists():
            self.db_path.parent.mkdir(parents=True)
        self._vec_lock = threading.Lock()
        self._init_schema()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        except Exception:
            conn.rollback()
            raise
        else:
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self):
        with self._connect() as conn:
            conn.executescript(SCHEMA)
            # 迁移：老库 documents 无 folder_id / pages 列则补上
            cols = [r["name"] for r in conn.execute("PRAGMA table_info(documents)").fetchall()]
            if "folder_id" not in cols:
                conn.execute("ALTER TABLE documents ADD COLUMN folder_id INTEGER")
            if "pages" not in cols:
                conn.execute("ALTER TABLE documents ADD COLUMN pages INTEGER")
            # 页码校准：用户手动标注「PDF 第 X 页 = 教材第 Y 页」的对应点
            # （扫描件 MinerU/云端 OCR 检测不到教材页码，靠用户校准换算）
            if "page_calib" not in cols:
                conn.execute("ALTER TABLE documents ADD COLUMN page_calib TEXT")
            # 伴学题目状态机迁移：Task 1 早期表没有以下字段；幂等补列，保留已生成题目。
            quiz_cols = {
                r["name"] for r in conn.execute(
                    "PRAGMA table_info(learning_quizzes)"
                ).fetchall()
            }
            if "state" not in quiz_cols:
                conn.execute(
                    "ALTER TABLE learning_quizzes "
                    "ADD COLUMN state TEXT NOT NULL DEFAULT 'question'"
                )
            if "attempt_count" not in quiz_cols:
                conn.execute(
                    "ALTER TABLE learning_quizzes "
                    "ADD COLUMN attempt_count INTEGER NOT NULL DEFAULT 0"
                )
            if "hint_count" not in quiz_cols:
                conn.execute(
                    "ALTER TABLE learning_quizzes "
                    "ADD COLUMN hint_count INTEGER NOT NULL DEFAULT 0"
                )
            if "completed_at" not in quiz_cols:
                conn.execute("ALTER TABLE learning_quizzes ADD COLUMN completed_at TEXT")
            # 迁移：老库 chunks 无 jieba 分词列（text_seg/section_seg）则补上 + 重建 FTS5
            chunk_cols = [r["name"] for r in conn.execute("PRAGMA table_info(chunks)").fetchall()]
            if "text_seg" not in chunk_cols or "section_seg" not in chunk_cols:
                self._migrate_fts5_jieba(conn)
            else:
                # 列已存在（迁移完成过）：每次启动按书注册术语，让查询侧 jieba 与
                # 索引侧（text_seg/section_seg 已持久化）分词一致。
                # 若发现新术语（jieba 词典变了），重分词让索引 token 同步，否则查询
                # 「单基因」被拆成「基因」，匹配不到索引里的「单基因」token。
                if _register_discovered_terms_by_book(conn) > 0:
                    self._reindex_seg(conn)
        # 启动自清理：删孤儿向量（chunk 已删但向量还在，参与 RRF 融合污染排序）。
        # 删书/重拆路径已同事务删除，不再产生新孤儿；这里兜底清理历史遗留，幂等。
        try:
            n = embed_engine.purge_orphan_vectors(self.db_path)
            if n:
                print(f"[shushou] 清理孤儿向量 {n} 条")
        except Exception:
            pass

    def _migrate_fts5_jieba(self, conn):
        """老库迁移：chunks 加 jieba 分词列 + chunks_fts 重建为索引分词列。

        触发条件：chunks 缺 text_seg/section_seg 列（老库为 unicode61 索引原文 text）。
        幂等：分词列生成后，后续启动检测到列存在即跳过。
        """
        # 1) 删旧触发器 + 旧 FTS5（unicode61 单列 text，与 SCHEMA 新结构不兼容）
        conn.execute("DROP TRIGGER IF EXISTS chunks_ai")
        conn.execute("DROP TRIGGER IF EXISTS chunks_ad")
        conn.execute("DROP TABLE IF EXISTS chunks_fts")
        # 2) chunks 加分词列
        conn.execute("ALTER TABLE chunks ADD COLUMN text_seg TEXT")
        conn.execute("ALTER TABLE chunks ADD COLUMN section_seg TEXT")
        # 2.5) 数据驱动术语发现：按书从现有 section 发现「单基因」等复合术语并注册进 jieba，
        # 让后续分词识别完整术语（否则「单基因」拆成「单/基因」，「单」被过滤无法区分）
        _register_discovered_terms_by_book(conn)
        # 3) 生成分词列（jieba 分词所有现有 chunk；新加列全 NULL）
        rows = conn.execute(
            "SELECT id, text, section FROM chunks WHERE text_seg IS NULL"
        ).fetchall()
        for r in rows:
            conn.execute(
                "UPDATE chunks SET text_seg=?, section_seg=? WHERE id=?",
                (_seg_text(r["text"] or ""), _seg_text(self._sub_section(r["section"] or "")), r["id"]),
            )
        # 4) 重建 FTS5（索引分词列）+ 触发器（同步分词列）
        conn.executescript(
            "CREATE VIRTUAL TABLE chunks_fts USING fts5("
            "text_seg, section_seg, content='chunks', content_rowid='id', tokenize='unicode61');"
            "CREATE TRIGGER chunks_ai AFTER INSERT ON chunks BEGIN "
            "INSERT INTO chunks_fts(rowid, text_seg, section_seg) "
            "VALUES (new.id, new.text_seg, new.section_seg); END;"
            "CREATE TRIGGER chunks_ad AFTER DELETE ON chunks BEGIN "
            "INSERT INTO chunks_fts(chunks_fts, rowid, text_seg, section_seg) "
            "VALUES('delete', old.id, old.text_seg, old.section_seg); END;"
        )
        # 5) rebuild：从 content 表（chunks）全量填充 FTS5
        conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild')")

    def _reindex_seg(self, conn):
        """全量重分词 text_seg/section_seg + rebuild FTS5。

        jieba 词典变化（新术语注册）后调用：已有分词列是旧词典生成的，
        需用新词典重分词，否则索引 token 与查询侧不一致（查「单基因」命中不了
        索引里的「单基因」token）。FTS5 是 external content 表，无 UPDATE 触发器，
        改 chunks 后必须手动 rebuild 才生效。
        """
        rows = conn.execute("SELECT id, text, section FROM chunks").fetchall()
        for r in rows:
            conn.execute(
                "UPDATE chunks SET text_seg=?, section_seg=? WHERE id=?",
                (_seg_text(r["text"] or ""), _seg_text(self._sub_section(r["section"] or "")), r["id"]),
            )
        conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild')")

    # ── 入库 ──
    def add_book(self, user_id: str, pdf_path: str, book_title: str = "",
                 folder_id: int | None = None, progress_cb=None,
                 engine: str = "fast", engine_key: str = "") -> dict:
        """检测 → 拆分 → 入库。progress_cb(done, total) 可选。

        engine: "fast"（本地快速，扫描件自动升级）/ "mineru"（本地高质量）/
                "glm"/"qwen"/"mistral"（云端 BYOK OCR）
        engine_key: 云端引擎的 API Key（本地引擎忽略）。
        """
        detect = detect_text_layer(pdf_path)
        chunks: list[dict] = []
        parse_mode = "pdfium"
        engine = (engine or "fast").strip()
        import parse_engine  # CLOUD_ENGINES（云端引擎名，数据驱动派生）
        # 快速模式但检测到扫描件 → 自动升级：装了 MinerU 用 MinerU，否则提示
        if engine == "fast" and not detect["ok"]:
            import mineru_engine
            engine = "mineru" if mineru_engine.engine_available() else "fast"
        if engine == "mineru":
            # 本地高质量解析：MinerU 引擎（支持扫描件/复杂版面）
            import mineru_engine
            if not mineru_engine.engine_available():
                return {
                    "ok": False,
                    "reason": "scan",
                    "message": "这是扫描件，需要「🧠 高质量引擎（MinerU）」解析。请先在设置中安装引擎（约 4GB 磁盘），或在「拆书引擎」中选择云端 OCR 引擎。",
                }
            with tempfile.TemporaryDirectory(prefix="shushou_mineru_") as tmp:
                res = mineru_engine.convert_pdf(pdf_path, tmp, progress_cb=progress_cb)
                if not res["ok"]:
                    return res
                # 优先用带页码的 markdown（middle.json 重建），保证引用可定位原书页码
                md_for_chunks = res.get("paged_md_path") or res["md_path"]
                chunks = mineru_engine.parse_markdown_chunks(md_for_chunks)
            parse_mode = "mineru"
        elif engine in parse_engine.CLOUD_ENGINES:
            # 云端 BYOK OCR：逐页视觉模型 → 带页码的 markdown
            if not engine_key:
                return {"ok": False, "reason": "no_key",
                        "message": "云端引擎需要 API Key，请在设置中填写（拆书引擎 → 云端 OCR）。"}
            res = parse_engine.parse_cloud_pdf(pdf_path, engine, engine_key, progress_cb=progress_cb)
            if not res["ok"]:
                return res
            # 拼成带页码标记的 markdown，走统一标题解析（与 MinerU 同款，提取 # 层级）
            md_parts = [f"<!-- PAGE:{p['page']} -->\n{p['text']}" for p in res["pages"]]
            import mineru_engine
            chunks = mineru_engine.parse_markdown_text("\n\n".join(md_parts))
            parse_mode = engine
        else:
            if not detect["ok"]:
                return {
                    "ok": False,
                    "reason": "scan",
                    "message": "这是扫描件，没有文本层。请选择「🧠 高质量引擎」或「云端 OCR 引擎」解析。",
                }
            chunks = extract_chunks(pdf_path, progress_cb=progress_cb)
        if not chunks:
            return {
                "ok": False,
                "reason": "empty",
                "message": "没有提取到有效文本内容。",
                "detect": detect,
            }
        source_name = Path(pdf_path).name
        title = book_title or Path(pdf_path).stem
        # 复制 PDF 存档（供查看器打开原始文件）
        try:
            PDFS_DIR.mkdir(parents=True, exist_ok=True)
            dest = PDFS_DIR / _sanitize_filename(source_name)
            import shutil
            shutil.copyfile(pdf_path, dest)
        except Exception as e:
            print(f"[shushou] PDF archive failed: {e}")
        with self._connect() as conn:
            # 覆盖式重拆：先删旧书（documents + chunks 一起删，避免 REPLACE 后 id 变化留下孤儿 chunks）
            old = conn.execute(
                "SELECT id FROM documents WHERE user_id=? AND source_name=?",
                (user_id, source_name),
            ).fetchone()
            old_chunk_ids: list[int] = []
            if old is not None:
                old_chunk_ids = [int(r[0]) for r in conn.execute(
                    "SELECT id FROM chunks WHERE document_id=? AND user_id=?",
                    (old["id"], user_id),
                ).fetchall()]
                conn.execute("DELETE FROM chunks WHERE document_id=? AND user_id=?", (old["id"], user_id))
                conn.execute("DELETE FROM documents WHERE id=?", (old["id"],))
            conn.execute(
                "INSERT INTO documents(user_id, book_title, source_name, folder_id, pages) VALUES (?,?,?,?,?)",
                (user_id, title, source_name, folder_id, detect.get("pages") or 0),
            )
            doc_id = conn.execute(
                "SELECT id FROM documents WHERE user_id=? AND source_name=?",
                (user_id, source_name),
            ).fetchone()["id"]
            for c in chunks:
                ps = c.get("page_start", c.get("page", 0))
                pe = c.get("page_end", c.get("page", 0))
                section = c.get("section", "全书")
                conn.execute(
                    "INSERT INTO chunks(user_id, document_id, book_title, source_name, "
                    "page_start, page_end, section, text, text_seg, section_seg, metadata_json) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        user_id, doc_id, title, source_name,
                        ps, pe, section, c["text"],
                        _seg_text(c["text"]), _seg_text(self._sub_section(section)),
                        json.dumps(
                            {"pdf_page": ps, "display_page": c.get("book_page"),
                             "title_path": c.get("title_path") or [],
                             "parse": parse_mode},
                            ensure_ascii=False,
                        ),
                    ),
                )
            # 取新 chunk id 必须在连接上下文内完成：此前在 with 块外继续用
            # 已关闭的 conn（异常被静默吞掉 → 后台建向量线程从不启动，
            # 第一次搜索被迫同步懒建卡顿）。
            new_ids = [int(r[0]) for r in conn.execute(
                "SELECT id FROM chunks WHERE document_id=?", (doc_id,)).fetchall()]
        # 旧书向量同步删除：重拆后旧 chunk id 的向量成孤儿，参与 RRF 融合会污染排序
        if old_chunk_ids:
            try:
                embed_engine.delete_vectors(self.db_path, old_chunk_ids)
            except Exception:
                pass
        # 后台建向量索引（不阻塞入库返回；search 懒建兜底）
        if new_ids:
            threading.Thread(target=self._ensure_vectors, args=(user_id, new_ids), daemon=True).start()
        return {
            "ok": True,
            "message": f"入库成功：{detect['pages']} 页 PDF，拆出 {len(chunks)} 个片段，仅供你本人检索。",
            "chunks": len(chunks),
            "detect": detect,
        }

    # ── 检索（只查该 user 的库）──
    def _filter_generic_terms(self, conn, terms, user_id, scope):
        """数据驱动剔除查询泛词（FTS5 + LIKE 共用，无领域词表，靠子串文档频率 DF）。

        泛词 = 子串 DF ≥ generic_term_df 的词（领域主题词：「遗传」30%「细菌」29%，
        几乎无处不有、无区分度）。但**只在查询里存在「强区分词」时剔除**——
        强区分词 = DF ≤ distinctive_term_df（已注册术语「单基因」2%「咨询」2%），
        能独立定位目标，此时泛词是冗余修饰（「单基因遗传」→「单基因」）。
        否则不剔除：如「细菌的形态」（「形态」5% 非强区分，不能独立定位），
        剔除「细菌」会召回「细胞形态」等噪声，误伤主体限定词。
        单查询词不剔除（用户就是要查它）。
        """
        if len(terms) <= 1:
            return terms
        doc_sql = ""
        doc_params: tuple = ()
        if scope:
            if scope.get("type") == "book":
                doc_sql = "AND document_id = ?"
                doc_params = (scope["id"],)
            elif scope.get("type") == "folder":
                doc_sql = "AND document_id IN (SELECT id FROM documents WHERE folder_id = ?)"
                doc_params = (scope["id"],)
        n = conn.execute(
            f"SELECT COUNT(DISTINCT section) FROM chunks "
            f"WHERE user_id=? {doc_sql} AND section IS NOT NULL",
            (user_id, *doc_params),
        ).fetchone()[0]
        if not n:
            return terms
        dfs = {}
        for t in terms:
            cnt = conn.execute(
                f"SELECT COUNT(DISTINCT section) FROM chunks "
                f"WHERE section LIKE ? AND user_id=? {doc_sql} AND section IS NOT NULL",
                (f"%{t}%", user_id, *doc_params),
            ).fetchone()[0]
            dfs[t] = cnt / n
        has_distinctive = any(df <= RETRIEVAL_PARAMS["distinctive_term_df"] for df in dfs.values())
        if not has_distinctive:
            return terms  # 无强区分词，不剔除（避免误伤「细菌的形态」）
        return [t for t in terms if dfs[t] < RETRIEVAL_PARAMS["generic_term_df"]]

    def search(self, user_id: str, query: str, limit: int = 8,
               scope: dict | None = None) -> list[dict]:
        query = query.strip()
        if not query:
            return []
        # None 是唯一的全局搜索表示；任何显式非法范围 fail-closed。
        try:
            scope = _normalize_scope(scope)
        except ValueError:
            return []
        # 范围过滤：{"type": "book", "id": doc_id} | {"type": "folder", "id": folder_id}
        scope_sql = ""
        scope_params: tuple = ()
        if scope:
            if scope.get("type") == "book":
                scope_sql = "AND c.document_id = ?"
                scope_params = (scope["id"],)
            elif scope.get("type") == "folder":
                scope_sql = "AND c.document_id IN (SELECT id FROM documents WHERE folder_id = ?)"
                scope_params = (scope["id"],)
        # 中文切词：jieba 词级（FTS5 索引侧已 jieba 分词，查询侧对称；
        # 无 jieba 时 _fts_query_terms 自动降级 n-gram，消除跨词边界碎片噪声）
        fts_terms = _fts_query_terms(query)[:RETRIEVAL_PARAMS["terms_limit"]]
        with self._connect() as conn:
            results: dict[int, dict] = {}
            # 数据驱动泛词剔除（FTS5 + LIKE 共用）：剔除「遗传」等领域主题词，
            # 否则 FTS5 的「遗传」token 命中「多基因遗传」等大量 chunk 混入候选池
            terms = self._filter_generic_terms(conn, fts_terms, user_id, scope)
            # FTS5
            try:
                fts_q = " OR ".join(f'"{t}"' for t in terms) if terms else query
                sw = RETRIEVAL_PARAMS["fts_section_weight"]
                rows = conn.execute(
                    f"""SELECT c.*, d.page_calib, bm25(chunks_fts, 1.0, {sw}) AS rank
                       FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid
                       JOIN documents d ON d.id = c.document_id
                       WHERE chunks_fts MATCH ? AND c.user_id = ? {scope_sql}
                       ORDER BY rank LIMIT ?""",
                    (fts_q, user_id, *scope_params, limit * RETRIEVAL_PARAMS["fts_factor"]),
                ).fetchall()
                for r in rows:
                    score = max(0.0, RETRIEVAL_PARAMS["fts_score_base"] - float(r["rank"]))
                    results[int(r["id"])] = self._row(r, score, "fts")
            except sqlite3.OperationalError:
                pass
            # LIKE fallback（子串匹配原文，兜底 FTS5 分词未覆盖的词；用同一套剔除泛词后的 terms）
            if terms:
                where = " OR ".join(["c.text LIKE ? OR c.section LIKE ? OR c.source_name LIKE ?" for _ in terms])
                params = []
                for t in terms:
                    params += [f"%{t}%"] * 3
                rows = conn.execute(
                    f"SELECT c.*, d.page_calib FROM chunks c "
                    f"JOIN documents d ON d.id = c.document_id "
                    f"WHERE ({where}) AND c.user_id=? {scope_sql} LIMIT ?",
                    (*params, user_id, *scope_params, limit * RETRIEVAL_PARAMS["like_factor"]),
                ).fetchall()
                for r in rows:
                    score = RETRIEVAL_PARAMS["like_score_base"] + sum(r["text"].count(t) for t in terms)
                    rid = int(r["id"])
                    if rid in results:
                        results[rid]["score"] += score
                        results[rid]["match_type"] = "fts+substring"
                    else:
                        results[rid] = self._row(r, score, "substring")
        # 向量增强（可用时）：FTS 结果 + 本地向量 top-k → RRF 融合
        pool = limit * RETRIEVAL_PARAMS["pool_factor"]  # 候选池放大，词法重排前保留足够候选（否则「球菌」等被截断）
        ranked = sorted(results.values(), key=lambda x: x["score"], reverse=True)[:pool]
        final = ranked
        try:
            if embed_engine.engine_available():
                all_ids = self._scope_chunk_ids(user_id, scope)
                # 空范围不是全局范围：选中的书/文件夹没有任何 chunk 时必须返回空。
                # 此前 `all_ids or None` 把 [] 变成 None，向量引擎将 None 解释为全库，
                # 导致空文件夹搜索泄漏全局结果。
                if scope and not all_ids:
                    return []
                if all_ids:
                    self._ensure_vectors(user_id, all_ids)
                if embed_engine.has_vectors(self.db_path, all_ids):
                    q_vec = embed_engine.embed_texts([query])[0]
                    fts_hits = [(r["id"], r.get("score", 0.0)) for r in ranked]
                    # scope 检索必须传 chunk_ids=all_ids：在 SQL 层先限定范围再算 top-k。
                    # 此前全库取 top-k 后才事后过滤 scope——单书检索被其他书的高相似
                    # 向量挤占（scope 内弱候选根本进不了 top-k，过滤后所剩无几）。
                    # 全局检索也传 all_ids：孤儿向量清理后（第三批）chunk_vectors 与
                    # chunks 完全对齐，SQL 层限定既干净又防止未来孤儿再次污染融合。
                    vec_scope_ids = all_ids or None
                    vec_hits = embed_engine.vector_search(
                        self.db_path, q_vec,
                        top_k=max(pool, RETRIEVAL_PARAMS["vec_top_k_min"]),
                        chunk_ids=vec_scope_ids,
                        title_weight=RETRIEVAL_PARAMS["title_weight"],
                        content_weight=RETRIEVAL_PARAMS["content_weight"],
                    )
                    fused = embed_engine.rrf_fuse(fts_hits, vec_hits, top_n=pool,
                                                  k=RETRIEVAL_PARAMS["rff_k"])
                    scope_set = set(all_ids) if all_ids else None
                    by_id = {r["id"]: r for r in ranked}
                    for cid in fused:
                        if cid not in by_id:
                            c = self.chunk_by_id(user_id, cid)
                            if c:
                                by_id[cid] = c
                    merged = [by_id[cid] for cid in fused if cid in by_id]
                    if scope_set:
                        merged = [r for r in merged if r["id"] in scope_set]
                    if merged:
                        for r in merged:
                            r["match_type"] = (r.get("match_type") or "fts") + "+vec"
                        final = merged[:pool]
        except Exception:
            pass
        # 词法重排：查询实义词精确出现在 section 标题的 chunk 加权
        # （bge 向量区分不了「形态」vs「结构」这类近义词，用字符串精确匹配做硬约束）
        return self._lexical_boost(query, final, limit)

    def _lexical_boost(self, query: str, results: list[dict], limit: int) -> list[dict]:
        """查询核心词精确出现在「节级以下标题」的 chunk 排前（近义词区分）。

        bge 向量区分不了「形态」vs「结构」（语义近），用字符串精确匹配做硬约束：
        - 核心词 = 「的」之后的部分（「细菌的形态」→「形态」）；无「的」的紧凑短语取
          最后一个实义词（「血吸虫生活史」→「生活史」），前面的词是范围限定词（已由
          FTS5/LIKE/向量召回），不重复 boost——否则「血吸虫」这类章/节标题词会让该章
          所有小节同加一分，淹没「生活史」这种小节词。
        - 按候选 section 出现广度自动剔除篇章主题泛词（≥50% 即无区分度，靠向量兜底）
        - 只看节级以下标题（去掉「第一章 形态与结构」章前缀，否则全章都含形态/结构）
        - **所有返回分支必须 [:limit]**（否则 limit 被突破：生产响应超量 +
          评测偷看 k 之后的命中造成虚高，2026-08-19 全项目审查实锤）
        """
        if "的" in query:
            core = query.split("的")[-1]
            norm = re.sub(r"[的了在是于与和或及为有]", "", core)
            terms = [t for t in _fts_query_terms(norm) if 2 <= len(t) <= 4]
        else:
            # 无「的」的紧凑短语：取最后一个实义词（重心词），排除范围词污染
            terms = [t for t in _fts_query_terms(query) if 2 <= len(t) <= 4][-1:]
        if not terms:
            return results[:limit]
        # 数据驱动判泛词（无领域词表）：某词出现在 ≥ 一半候选 chunk 的节级标题里，
        # 即「几乎无处不有、无区分度」（医学书里的「细菌」、药理书里的「药物」）。
        # 用它做 boost 会让所有 chunk 同加一分，等于没加。按出现广度自动剔除。
        sections = [self._sub_section(r.get("section") or "") for r in results]
        if sections:
            n = len(sections)
            terms = [t for t in terms
                     if sum(1 for s in sections if t in s) / n < _GENERIC_TERM_RATIO]
        if not terms:
            return results[:limit]

        def key(r):
            sec = self._sub_section(r.get("section") or "")
            bonus = sum(1 for t in terms if t in sec)
            return (bonus, r.get("score") or 0)

        return sorted(results, key=key, reverse=True)[:limit]

    @staticmethod
    def _sub_section(section: str) -> str:
        """去掉开头的章/篇标题（第X章/第X篇），返回节级及以下路径。"""
        parts = [p for p in (section or "").split(" > ") if p]
        if parts and re.match(r"^第[一二三四五六七八九十百0-9]+[章篇]", parts[0]):
            parts = parts[1:]
        return " > ".join(parts)

    # ── 向量增强（本地 embedding，FTS + 向量 RRF 融合） ──────────────
    def _scope_chunk_ids(self, user_id: str, scope: dict | None) -> list[int]:
        """scope 内的全部 chunk id（懒建向量索引用）。"""
        sql = "SELECT id FROM chunks WHERE user_id=?"
        params: list = [user_id]
        if scope:
            if scope.get("type") == "book":
                sql += " AND document_id=?"
                params.append(scope["id"])
            elif scope.get("type") == "folder":
                sql += " AND document_id IN (SELECT id FROM documents WHERE folder_id=?)"
                params.append(scope["id"])
        with self._connect() as conn:
            return [int(r[0]) for r in conn.execute(sql, params).fetchall()]

    def _ensure_vectors(self, user_id: str, chunk_ids: list[int]) -> bool:
        """懒建向量索引：这些 chunk 无向量时批量 embed 并写入（幂等）。

        双向量：title_vec（标题路径）+ content_vec（正文），检索时标题权重 > 内容权重。
        只补缺失 id（missing_vector_ids）：库中已有旧书向量时，旧版「存在任意一条
        即判全覆盖」会让新书永远不补建——以缺失列表为准。
        """
        if not embed_engine.engine_available() or not chunk_ids:
            return False
        with self._vec_lock:
            missing = embed_engine.missing_vector_ids(self.db_path, chunk_ids)
            if not missing:
                return True
            texts: list[str] = []
            titles: list[str] = []
            ids: list[int] = []
            for cid in missing:
                c = self.chunk_by_id(user_id, cid)
                if not c or not c.get("text"):
                    continue
                ids.append(cid)
                # 内容向量：去掉 Markdown 标记后的正文
                texts.append(re.sub(r"^#{1,6}\s*", "", c["text"])[:RETRIEVAL_PARAMS["embed_text_limit"]])
                # 标题向量：用「节级及以下」路径（去掉篇/章标题），让「形态」「结构」按小节粒度区分；
                # 章标题本身（无子级）回退到完整标题。避免「第一章 形态与结构」前缀让形态/结构无法区分。
                tp = (c.get("metadata") or {}).get("title_path") or []
                sub = [t["title"] for t in tp if t.get("level", 0) >= 2]
                if sub:
                    titles.append(" > ".join(sub)[:RETRIEVAL_PARAMS["embed_title_limit"]])
                elif tp:
                    titles.append(tp[-1]["title"][:RETRIEVAL_PARAMS["embed_title_limit"]])
                else:
                    titles.append((c.get("section") or "")[:RETRIEVAL_PARAMS["embed_title_limit"]])
            batch = RETRIEVAL_PARAMS["embed_batch"]
            for i in range(0, len(ids), batch):
                content_mat = embed_engine.embed_texts(texts[i:i + batch])
                title_mat = embed_engine.embed_texts(titles[i:i + batch])
                embed_engine.save_vectors(self.db_path, ids[i:i + batch], content_mat, title_mat)
            return True

    def books(self, user_id: str) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT book_title, source_name, COUNT(*) AS n FROM chunks "
                "WHERE user_id=? GROUP BY book_title, source_name",
                (user_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    # ── 文件夹 ────────────────────────────────────────────────

    def create_folder(self, user_id: str, name: str) -> dict:
        name = (name or "").strip()
        if not name:
            return {"ok": False, "message": "文件夹名不能为空"}
        if len(name) > 50:
            return {"ok": False, "message": "文件夹名过长"}
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO folders(user_id, name) VALUES (?,?)", (user_id, name)
            )
            return {"ok": True, "id": cur.lastrowid, "name": name}

    def rename_folder(self, user_id: str, folder_id: int, name: str) -> dict:
        name = (name or "").strip()
        if not name:
            return {"ok": False, "message": "文件夹名不能为空"}
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE folders SET name=? WHERE id=? AND user_id=?",
                (name, folder_id, user_id),
            )
            if cur.rowcount == 0:
                return {"ok": False, "message": "文件夹不存在"}
            return {"ok": True}

    def rename_book(self, user_id: str, document_id: int, name: str) -> dict:
        name = (name or "").strip()
        if not name:
            return {"ok": False, "message": "书名不能为空"}
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE documents SET book_title=? WHERE id=? AND user_id=?",
                (name, document_id, user_id),
            )
            if cur.rowcount == 0:
                return {"ok": False, "message": "书本不存在"}
            # chunks 里的 book_title 同步更新（显示与过滤一致）
            conn.execute(
                "UPDATE chunks SET book_title=? WHERE document_id=? AND user_id=?",
                (name, document_id, user_id),
            )
            return {"ok": True}

    def move_book(self, user_id: str, document_id: int, folder_id: int | None) -> dict:
        """把书本移动到文件夹（folder_id=None 移回根目录）。"""
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE documents SET folder_id=? WHERE id=? AND user_id=?",
                (folder_id, document_id, user_id),
            )
            if cur.rowcount == 0:
                return {"ok": False, "message": "书本不存在"}
            return {"ok": True}

    def delete_book(self, user_id: str, document_id: int) -> dict:
        """删除书本：chunks + documents + 向量 + PDF 存档。"""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT source_name FROM documents WHERE id=? AND user_id=?",
                (document_id, user_id),
            ).fetchone()
            if row is None:
                return {"ok": False, "message": "书本不存在"}
            chunk_ids = [int(r[0]) for r in conn.execute(
                "SELECT id FROM chunks WHERE document_id=? AND user_id=?",
                (document_id, user_id),
            ).fetchall()]
            conn.execute(
                "DELETE FROM chunks WHERE document_id=? AND user_id=?",
                (document_id, user_id),
            )
            conn.execute(
                "DELETE FROM documents WHERE id=? AND user_id=?",
                (document_id, user_id),
            )
        # 同步删向量（防孤儿；向量库与主库同目录不同文件，事务外删除）
        if chunk_ids:
            try:
                embed_engine.delete_vectors(self.db_path, chunk_ids)
            except Exception:
                pass
        pdf = PDFS_DIR / _sanitize_filename(row["source_name"])
        try:
            if pdf.exists():
                pdf.unlink()
        except Exception:
            pass
        return {"ok": True}

    def list_library(self, user_id: str) -> dict:
        """返回树状书库：文件夹（含书）+ 根目录书。"""
        with self._connect() as conn:
            folders = conn.execute(
                "SELECT f.id, f.name, COUNT(c.id) AS n FROM folders f "
                "LEFT JOIN documents d ON d.folder_id = f.id AND d.user_id = f.user_id "
                "LEFT JOIN chunks c ON c.document_id = d.id "
                "WHERE f.user_id=? GROUP BY f.id ORDER BY f.created_at, f.id",
                (user_id,),
            ).fetchall()
            docs = conn.execute(
                # 页数用 documents.pages（add_book 解析完成时写入的 PDF 真实页数），
                # 不用 MAX(c.page_end)——MinerU/云端 OCR 的 chunks 无页码（全 0）
                "SELECT d.id, d.book_title, d.folder_id, d.pages AS pages, COUNT(c.id) AS n "
                "FROM documents d LEFT JOIN chunks c ON c.document_id = d.id "
                "WHERE d.user_id=? GROUP BY d.id ORDER BY d.uploaded_at, d.id",
                (user_id,),
            ).fetchall()
        folder_list = []
        for f in folders:
            folder_list.append({
                "id": f["id"],
                "name": f["name"],
                "books": [
                    {"id": d["id"], "name": d["book_title"], "pages": d["pages"] or 0}
                    for d in docs if d["folder_id"] == f["id"]
                ],
            })
        root_books = [
            {"id": d["id"], "name": d["book_title"], "pages": d["pages"] or 0}
            for d in docs if d["folder_id"] is None
        ]
        return {"folders": folder_list, "root_books": root_books}

    # ── API 辅助查询 ─────────────────────────────────────────

    def book_detail(self, user_id: str, document_id: int) -> dict | None:
        """单本书元信息：标题、页数、片段数、章节数、文件夹归属、页码校准点。"""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT d.id, d.book_title, d.source_name, d.folder_id, d.pages, d.page_calib, "
                "COUNT(c.id) AS n "
                "FROM documents d LEFT JOIN chunks c ON c.document_id = d.id "
                "WHERE d.user_id=? AND d.id=? GROUP BY d.id",
                (user_id, document_id),
            ).fetchone()
            if row is None:
                return None
            folder_name = None
            if row["folder_id"]:
                f = conn.execute(
                    "SELECT name FROM folders WHERE id=? AND user_id=?",
                    (row["folder_id"], user_id),
                ).fetchone()
                folder_name = f["name"] if f else None
        try:
            calib = json.loads(row["page_calib"]) if row["page_calib"] else {}
            calib_points = [list(p) for p in calib.get("points") or [] if len(p) == 2]
        except Exception:
            calib_points = []
        return {
            "id": row["id"],
            "title": row["book_title"],
            "source_name": row["source_name"],
            "folder_id": row["folder_id"],
            "folder_name": folder_name,
            "pages": row["pages"] or 0,
            "chunks": row["n"] or 0,
            "calib_points": calib_points,
        }

    def calibrate_page(self, user_id: str, document_id: int, pdf_page: int, book_page: int) -> dict:
        """添加页码校准点（「PDF 第 X 页 = 教材第 Y 页」），最多保留 2 点。

        双点互验：两点偏移一致 = 全书固定偏移（可靠）；不一致 = 线性插值
        （书中有插图页/不编号页导致偏移中途变化）。同 PDF 页的旧点被覆盖。
        返回书内首/中/尾三页的换算预览，供前端对账确认。
        """
        try:
            pdf_page = int(pdf_page)
            book_page = int(book_page)
        except (TypeError, ValueError):
            return {"ok": False, "reason": "bad_input", "message": "页码必须是数字"}
        with self._connect() as conn:
            doc = conn.execute(
                "SELECT pages, page_calib FROM documents WHERE id=? AND user_id=?",
                (document_id, user_id),
            ).fetchone()
            if doc is None:
                return {"ok": False, "reason": "not_found", "message": "书本不存在"}
            total = int(doc["pages"] or 0)
            if not (1 <= pdf_page <= max(total, 1)):
                return {"ok": False, "reason": "bad_page",
                        "message": f"PDF 页码需在 1~{total} 之间"}
            if book_page < 1:
                return {"ok": False, "reason": "bad_page", "message": "教材页码需 ≥ 1"}
            try:
                calib = json.loads(doc["page_calib"]) if doc["page_calib"] else {}
                points = [tuple(p) for p in calib.get("points") or [] if len(p) == 2]
            except Exception:
                calib, points = {}, []
            # 同 PDF 页的旧点被覆盖；最多保留最近 2 个点
            points = [p for p in points if int(p[0]) != pdf_page]
            points.append((pdf_page, book_page))
            points = points[-2:]
            calib["points"] = [list(p) for p in points]
            calib_json = json.dumps(calib, ensure_ascii=False)
            conn.execute("UPDATE documents SET page_calib=? WHERE id=? AND user_id=?",
                         (calib_json, document_id, user_id))
            # 预览：书内首/中/尾三页的换算结果（供前端对账）
            pages = [int(r["page_start"]) for r in conn.execute(
                "SELECT DISTINCT page_start FROM chunks WHERE document_id=? "
                "AND page_start IS NOT NULL ORDER BY page_start",
                (document_id,),
            ).fetchall()]
            sample = []
            if pages:
                for idx in (0, len(pages) // 2, len(pages) - 1):
                    p = pages[idx]
                    b = _calc_book_page(p, calib_json)
                    # 负页保护：换算落在教材正文起始之前（<1）显示为 None
                    if b is not None and int(b) < 1:
                        b = None
                    sample.append({"pdf": p, "book": b})
            return {"ok": True, "points": [list(p) for p in points], "sample": sample}

    def clear_calibration(self, user_id: str, document_id: int) -> dict:
        """清除该书的页码校准点（恢复只显示 PDF 物理页）。"""
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE documents SET page_calib=NULL WHERE id=? AND user_id=?",
                (document_id, user_id),
            )
            if cur.rowcount == 0:
                return {"ok": False, "reason": "not_found", "message": "书本不存在"}
            return {"ok": True}

    def sections_by_book(self, user_id: str, document_id: int) -> list[dict]:
        """该书的章节结构：section 路径 + 起始页码。"""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT section, MIN(page_start) AS page_start "
                "FROM chunks WHERE user_id=? AND document_id=? AND section != '' "
                "GROUP BY section ORDER BY MIN(page_start)",
                (user_id, document_id),
            ).fetchall()
        return [{"section": r["section"], "page_start": r["page_start"]} for r in rows]

    def chunk_by_id(self, user_id: str, chunk_id: int) -> dict | None:
        """按 id 取完整片段。"""
        with self._connect() as conn:
            r = conn.execute(
                "SELECT * FROM chunks WHERE id=? AND user_id=?", (chunk_id, user_id)
            ).fetchone()
            calib_row = None
            if r is not None:
                calib_row = conn.execute(
                    "SELECT page_calib FROM documents WHERE id=?", (r["document_id"],)
                ).fetchone()
        if r is None:
            return None
        metadata = json.loads(str(r["metadata_json"] or "{}"))
        book_page = metadata.get("display_page")
        if book_page is None:
            book_page = _calc_book_page(int(r["page_start"]),
                                        calib_row["page_calib"] if calib_row else None)
        # 负页保护：校准换算可能落在教材正文起始之前（<1），不显示
        if book_page is not None and int(book_page) < 1:
            book_page = None
        return {
            "id": int(r["id"]),
            "book_title": r["book_title"],
            "section": r["section"] or "",
            "page": int(r["page_start"]),  # PDF 物理页（跳转用）
            "pdf_page": int(r["page_start"]),
            "book_page": int(book_page) if book_page is not None else None,
            "text": r["text"],
            "metadata": metadata,
        }

    def chunks_by_page(self, user_id: str, document_id: int, page: int,
                       pdf_mode: bool = False) -> list[dict]:
        """按页取片段：page=教材页码（默认）；pdf_mode=True 时按 PDF 页码。

        教材页模式的解析顺序：
        1) 有页码校准（page_calib）→ 逆换算成 PDF 物理页（扫描件也能按教材页查）；
        2) 无校准 → 退回 fast 引擎写入的 display_page 匹配（电子版）；
        3) 都没有 → 调用方（MCP get_page）再兜底按 PDF 页。
        """
        with self._connect() as conn:
            if pdf_mode:
                rows = conn.execute(
                    "SELECT * FROM chunks WHERE user_id=? AND document_id=? "
                    "AND page_start <= ? AND page_end >= ? ORDER BY page_start",
                    (user_id, document_id, page, page),
                ).fetchall()
            else:
                calib_row = conn.execute(
                    "SELECT page_calib FROM documents WHERE id=? AND user_id=?",
                    (document_id, user_id),
                ).fetchone()
                pdf_page = _calc_pdf_page(int(page),
                                          calib_row["page_calib"] if calib_row else None)
                if pdf_page is not None and pdf_page >= 1:
                    rows = conn.execute(
                        "SELECT * FROM chunks WHERE user_id=? AND document_id=? "
                        "AND page_start <= ? AND page_end >= ? ORDER BY page_start",
                        (user_id, document_id, pdf_page, pdf_page),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT * FROM chunks WHERE user_id=? AND document_id=? "
                        "AND json_extract(metadata_json, '$.display_page') = ? ORDER BY page_start",
                        (user_id, document_id, page),
                    ).fetchall()
        return [self.chunk_by_id(user_id, int(r["id"])) for r in rows]

    def expand_neighbors(self, user_id: str, hits: list[dict], top: int = 4,
                         before: int = 0, after: int = 1) -> list[dict]:
        """把 top 命中 chunk 的相邻 chunk（同书 id 连续）补入，让跨页连续内容（生活史类）完整。"""
        extra: list[dict] = []
        seen = {r.get("id") for r in hits if r.get("id") is not None}
        with self._connect() as conn:
            for r in hits[:top]:
                rid = r.get("id")
                doc = r.get("book_id")
                if rid is None or doc is None:
                    continue
                ids = [i for i in range(rid - before, rid + after + 1)
                       if i != rid and i not in seen]
                if not ids:
                    continue
                q = (f"SELECT * FROM chunks WHERE user_id=? AND document_id=? "
                     f"AND id IN ({','.join('?' * len(ids))})")
                for row in conn.execute(q, (user_id, doc, *ids)).fetchall():
                    if int(row["id"]) in seen:
                        continue
                    seen.add(int(row["id"]))
                    extra.append(self._row(row, 0.5, "neighbor"))
        return extra

    @staticmethod
    def _row(r: sqlite3.Row, score: float, match_type: str) -> dict:
        pdf_page = int(r["page_start"])
        metadata = json.loads(str(r["metadata_json"] or "{}"))
        # 教材印刷页：fast 引擎检测值（display_page）优先；无则用用户页码校准点换算。
        # page_calib 来自 search 的 SQL JOIN documents（无 JOIN 时 r 里没有该列，跳过）。
        book_page = metadata.get("display_page")
        if book_page is None:
            calib = r["page_calib"] if "page_calib" in r.keys() else None
            book_page = _calc_book_page(pdf_page, calib)
        # 负页保护：校准换算可能落在教材正文起始之前（<1），不显示
        if book_page is not None and int(book_page) < 1:
            book_page = None
        return {
            "id": int(r["id"]),
            "book_id": int(r["document_id"]),
            "book_title": r["book_title"],
            "page": pdf_page,  # PDF 物理页（跳转 PDF 查看器用）
            "pdf_page": pdf_page,
            "book_page": int(book_page) if book_page is not None else None,  # 教材印刷页（显示用）
            "section": r["section"] or "",
            "text": r["text"],
            "score": round(score, 2),
            "match_type": match_type,
        }
