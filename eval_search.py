"""棱镜书库 · 检索评测（L1 检索层）。

跑法：
    PYTHONPATH="" .webvenv/bin/python eval_search.py               # 纯检索（稳定，不调 LLM）
    PYTHONPATH="" .webvenv/bin/python eval_search.py --rerank      # 检索 + AI rerank（生产链路，调 LLM）
    PYTHONPATH="" .webvenv/bin/python eval_search.py --k 10        # 严格：只看前 10 名

当前基线（2026-08-20 孤儿向量清理后，勿误判为回归）：
    纯检索   7/10 —— 3 个「形态」case（form-morphology / section-morphology /
             combo-morph-struct）是词法层固有歧义：噪声节「检查法/细胞壁」的
             标题或正文真实含「形态」二字，FTS/向量都该召回，非检索 bug。
             孤儿清理前靠 13k 条重拆残留向量碰巧压住噪声才虚高 10/10。
    +rerank  9/10 —— 生产链路（build_answer 实际走这条），LLM 标题相关性
             重排滤掉「检查法/显微镜/染色法」，仅剩「维持菌体形态」这种
             标题字面就是形态主题的边界 chunk，属可接受残留。
    判定口径未放松（noise_rank=5 / threshold=30% 不变），7/10 是真实水平。
    调融合参数（rff_k/title_weight/pool_factor 等 12 组）救不回这 3 个，
    已验证为词法天花板，别在融合层反复试错。

判定规则（对每个 case 的 top-k 结果，按 section 字符串做小节级匹配）：
  - must_hit：核心词在 section 里至少命中 1 次（召回），并报告最早排名
  - must_not_hit：① 核心词出现在前 noise_rank 名（排序污染）或 ② 占比 >= noise_threshold（数量污染）
    任一触发即 FAIL。

section 格式例：第一章 … > 第一节 | 细菌的大小与形态 > 一、球菌
"""
import json
import os
import sys
import argparse
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from upload_processor import PrivateLibrary, RETRIEVAL_PARAMS
from ai_common import _search_merged, _ai_rerank, llm_config, DS_URL, DS_MODEL

USER_ID = "local"

# 评测口径默认值（eval_cases.json 可覆盖）
EVAL_PARAMS = {
    "k": 40,                 # top-k 召回窗口
    "noise_rank": 5,         # 噪声词出现在前 N 名即判 FAIL
    "noise_threshold": 0.30,  # 噪声词占比 ≥ 此值即判 FAIL
}


def evaluate_case(lib, case, k, noise_rank, noise_threshold, rerank_ctx=None):
    res = _search_merged(lib, USER_ID, case["query"], limit=k, scope=None)
    # 防御性强制截断：评测只看真正的 top-k。即使检索实现某分支漏切 limit，
    # 也不许靠 k 之后的命中蒙混过关（2026-08-19 全项目审查：曾出现 limit=40
    # 返回 117 条、评测报 @#73 仍算 top-40 的虚高）。
    assert len(res) <= k, f"检索返回 {len(res)} 条超过 limit={k}"
    res = res[:k]
    if rerank_ctx:
        res = _ai_rerank(case["query"], res, rerank_ctx["api_url"], rerank_ctx["model"],
                         rerank_ctx["key"], lambda m: None)
    secs = [PrivateLibrary._sub_section(r.get("section") or "") for r in res]
    n = len(secs)

    problems = []
    lines = []

    for w in case.get("must_hit", []):
        ranks = [i + 1 for i, s in enumerate(secs) if w in s]
        if ranks:
            lines.append(f"    ✓ 命中 {w} @#{ranks[0]}")
        else:
            lines.append(f"    ✗ 缺失 {w}")
            problems.append(f"缺失:{w}")

    for w in case.get("must_not_hit", []):
        ranks = [i + 1 for i, s in enumerate(secs) if w in s]
        cnt = len(ranks)
        ratio = cnt / n if n else 0.0
        hit_rank = ranks[0] if ranks else None
        bad_rank = hit_rank is not None and hit_rank <= noise_rank
        bad_ratio = ratio >= noise_threshold
        if bad_rank or bad_ratio:
            lines.append(f"    ✗ 噪声 {w} @#{hit_rank}（{cnt}/{n}={ratio:.0%}）")
            why = f"噪声:{w}@#{hit_rank}" if bad_rank else f"噪声:{w}={ratio:.0%}"
            problems.append(why)
        elif hit_rank is not None:
            lines.append(f"    ✓ 噪声 {w} 可容忍 @#{hit_rank}（{ratio:.0%}）")
        else:
            lines.append(f"    ✓ 无 {w}")

    return not problems, problems, lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=None, help="top-k（默认用 json 里的 k）")
    ap.add_argument("--rerank", action="store_true", help="检索后加 AI rerank（生产链路，调 LLM）")
    ap.add_argument("--set", action="append", default=[],
                    help="临时覆盖检索参数，如 --set pool_factor=5 --set rff_k=80")
    args = ap.parse_args()

    # 临时覆盖检索参数（改 RETRIEVAL_PARAMS dict，search 运行时读最新值）
    for kv in args.set:
        key, _, val = kv.partition("=")
        key = key.strip()
        if key not in RETRIEVAL_PARAMS:
            print(f"[警告] 未知检索参数：{key}（可用：{', '.join(sorted(RETRIEVAL_PARAMS))}）")
            continue
        orig = RETRIEVAL_PARAMS[key]
        val = val.strip()
        if isinstance(orig, bool):
            val = val.lower() in ("1", "true", "yes", "on")
        elif isinstance(orig, int):
            val = int(val)
        else:
            val = float(val)
        RETRIEVAL_PARAMS[key] = val
        print(f"[覆盖] {key} = {val}")

    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "eval_cases.json"), encoding="utf-8") as f:
        cfg = json.load(f)

    k = args.k or cfg.get("k", EVAL_PARAMS["k"])
    noise_rank = cfg.get("noise_rank", EVAL_PARAMS["noise_rank"])
    noise_threshold = cfg.get("noise_threshold", EVAL_PARAMS["noise_threshold"])
    db = str(Path(cfg.get("db", str(Path.home() / ".shusou" / "private_library.sqlite3"))).expanduser())

    rerank_ctx = None
    if args.rerank:
        llm = llm_config()
        api_url = (llm["base_url"] or DS_URL).rstrip("/") + "/chat/completions"
        model = llm["model"] or DS_MODEL
        if llm["key"]:
            rerank_ctx = {"api_url": api_url, "model": model, "key": llm["key"]}
            print(f"[rerank 模式] provider={llm['provider']} model={model}")
        else:
            print("[rerank 模式] 未配置 API Key，退化为纯检索")

    lib = PrivateLibrary(db)

    passed = 0
    total = 0
    for case in cfg["cases"]:
        ok, problems, lines = evaluate_case(lib, case, k, noise_rank, noise_threshold, rerank_ctx)
        total += 1
        passed += ok
        flag = "PASS" if ok else "FAIL"
        print(f"\n[{flag}] {case['id']}  ({case.get('group','')})  「{case['query']}」")
        print("\n".join(lines))
        if problems:
            print(f"    → 原因: {'; '.join(problems)}")

    mode = "+rerank" if rerank_ctx else "纯检索"
    print(f"\n{'=' * 56}")
    print(f"top-k={k}  {mode}  通过 {passed}/{total}")


if __name__ == "__main__":
    main()
