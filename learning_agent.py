"""棱镜书库自适应伴学业务层。

本模块承载稳定知识点标识、学习事件、画像、路径、练习与脚手架状态机。
Task 1 先落地稳定知识点主键；后续能力按计划逐步加入。
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from typing import Any


LEARNING_EVENT_QUESTIONED = "questioned"
LEARNING_EVENT_QUIZ_CORRECT = "quiz_correct"
LEARNING_EVENT_QUIZ_WRONG = "quiz_wrong"
LEARNING_STATUS_UNASSESSED = "unassessed"
LEARNING_STATUS_NEEDS_REVIEW = "needs_review"
LEARNING_STATUS_LEARNING = "learning"
LEARNING_STATUS_STRONG = "strong"
LEARNING_PARAMS = {
    "beta_prior_alpha": 1.0,
    "beta_prior_beta": 1.0,
    "hint_attempt_weight": 0.5,
    "strong_min_attempts": 3,
}


def _normalize_identity_text(value: object) -> str:
    text = unicodedata.normalize("NFKC", str(value or ""))
    return re.sub(r"\s+", " ", text).strip()


def _normalize_display_text(value: object) -> str:
    """只折叠空白，不改动中英文标点或用户可见字符。"""
    return re.sub(r"\s+", " ", str(value or "")).strip()


def normalize_title_path(title_path: list[dict[str, Any]]) -> list[str]:
    """将 chunk title_path 规范为稳定标题序列，忽略易变的附加 metadata。"""
    titles = [_normalize_identity_text(item.get("title")) for item in title_path]
    return [title for title in titles if title]


def concept_key(source_name: str, title_path: list[dict[str, Any]]) -> str:
    """返回稳定的 24 位知识点主键。

    主键只绑定规范化书源 ``source_name`` 和章节标题路径，不绑定易变化的
    document/chunk id，也不受空白、全角/半角或附加 metadata 差异影响。
    """
    payload = _normalize_identity_text(source_name) + "\n" + json.dumps(
        normalize_title_path(title_path), ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _title_path_from_row(section: str, metadata_json: str | None) -> list[dict[str, Any]]:
    try:
        metadata = json.loads(metadata_json or "{}")
    except (TypeError, json.JSONDecodeError):
        metadata = {}
    title_path = metadata.get("title_path")
    if isinstance(title_path, list) and title_path:
        return [item for item in title_path if isinstance(item, dict)]
    return [
        {"title": part.strip()}
        for part in str(section or "").split(">")
        if part.strip()
    ]


def record_answer_event(
    lib: Any,
    user_id: str,
    question: str,
    result: dict[str, Any],
    *,
    qtype: str = "knowledge",
    lang: str = "zh",
) -> int:
    """将一次有教材依据的成功问答记录为章节级 ``questioned`` 事件。

    同一答案可引用同一小节的多个 chunk；按稳定 concept_key 去重后，每个
    知识点只写一条事件。提问只表示关注/不确定，因此 outcome 与 score 均为空。
    """
    if not result.get("ok") or not result.get("strict"):
        return 0
    references = result.get("references") or []
    cited_text = str(result.get("conclusion") or result.get("answer") or "")
    cited_indexes = {
        int(value) for value in re.findall(r"\[(\d+)\]", cited_text)
        if 1 <= int(value) <= len(references)
    }
    if cited_indexes:
        references = [references[index - 1] for index in sorted(cited_indexes)]
    reference_rank_by_chunk = {
        int(ref["chunk_id"]): rank
        for rank, ref in enumerate(references, start=1)
        if isinstance(ref, dict) and ref.get("chunk_id") is not None
    }
    chunk_ids = sorted({
        int(ref["chunk_id"])
        for ref in references
        if isinstance(ref, dict) and ref.get("chunk_id") is not None
    })
    if not chunk_ids:
        return 0

    placeholders = ",".join("?" for _ in chunk_ids)
    with lib._connect() as conn:
        rows = conn.execute(
            f"""SELECT id, document_id, source_name, section, metadata_json
                FROM chunks
                WHERE user_id=? AND id IN ({placeholders})""",
            (user_id, *chunk_ids),
        ).fetchall()
        concepts: dict[str, dict[str, Any]] = {}
        for row in rows:
            path = _title_path_from_row(row["section"], row["metadata_json"])
            if not path:
                continue
            key = concept_key(row["source_name"], path)
            item = concepts.setdefault(key, {
                "source_name": row["source_name"],
                "document_id": int(row["document_id"]),
                "section": row["section"] or "",
                "reference_ids": [],
                "reference_rank": len(references) + 1,
            })
            chunk_id = int(row["id"])
            item["reference_ids"].append(chunk_id)
            item["reference_rank"] = min(
                item["reference_rank"], reference_rank_by_chunk.get(chunk_id, len(references) + 1)
            )

        for key, item in concepts.items():
            payload = json.dumps({
                "qtype": qtype,
                "lang": lang if lang in ("zh", "en") else "zh",
                "reference_ids": sorted(item["reference_ids"]),
                "reference_rank": item["reference_rank"],
            }, ensure_ascii=False, separators=(",", ":"))
            conn.execute(
                """INSERT INTO learning_events(
                       user_id, source_name, document_id, concept_key, section,
                       event_type, outcome, score, question_text, payload_json
                   ) VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (
                    user_id, item["source_name"], item["document_id"], key,
                    item["section"], LEARNING_EVENT_QUESTIONED,
                    None, None, question.strip(), payload,
                ),
            )
    return len(concepts)


def _empty_learning_profile() -> dict[str, Any]:
    return {
        "summary": {
            "concept_count": 0,
            "unassessed_count": 0,
            "needs_review_count": 0,
            "learning_count": 0,
            "strong_count": 0,
        },
        "concepts": [],
    }


def get_learning_profile(
    lib: Any,
    user_id: str,
    book_id: int | None = None,
) -> dict[str, Any]:
    """聚合章节级学情画像；只有提问、没有练习时保持“未测评”。"""
    with lib._connect() as conn:
        source_filter = None
        if book_id is not None:
            row = conn.execute(
                "SELECT source_name FROM documents WHERE id=? AND user_id=?",
                (int(book_id), user_id),
            ).fetchone()
            if row is None:
                return _empty_learning_profile()
            source_filter = row["source_name"]

        sql = "SELECT * FROM learning_events WHERE user_id=?"
        params: list[Any] = [user_id]
        if source_filter is not None:
            sql += " AND source_name=?"
            params.append(source_filter)
        sql += " ORDER BY id"
        events = conn.execute(sql, params).fetchall()
        documents = {
            row["source_name"]: {
                "book_id": int(row["id"]),
                "book": row["book_title"],
            }
            for row in conn.execute(
                "SELECT id, source_name, book_title FROM documents WHERE user_id=?",
                (user_id,),
            ).fetchall()
        }

    concepts: dict[str, dict[str, Any]] = {}
    for event in events:
        key = event["concept_key"]
        doc = documents.get(event["source_name"], {})
        item = concepts.setdefault(key, {
            "concept_key": key,
            "source_name": event["source_name"],
            "book_id": doc.get("book_id"),
            "book": doc.get("book") or event["source_name"],
            "section": event["section"],
            "attention_count": 0,
            "attempts": 0,
            "correct": 0,
            "wrong": 0,
            "hint_count": 0,
            "mastery": None,
            "confidence": 0.0,
            "status": LEARNING_STATUS_UNASSESSED,
            "_correct_weight": 0.0,
            "_wrong_weight": 0.0,
            "_quiz_hint_max": {},
            "_unscoped_hint_count": 0,
            "_reference_rank": 1_000_000,
        })
        item["section"] = event["section"] or item["section"]
        if event["event_type"] == LEARNING_EVENT_QUESTIONED:
            item["attention_count"] += 1
            try:
                question_payload = json.loads(event["payload_json"] or "{}")
            except json.JSONDecodeError:
                question_payload = {}
            try:
                item["_reference_rank"] = min(
                    item["_reference_rank"], int(question_payload.get("reference_rank", 1_000_000))
                )
            except (TypeError, ValueError):
                pass
        elif event["event_type"] in (LEARNING_EVENT_QUIZ_CORRECT, LEARNING_EVENT_QUIZ_WRONG):
            item["attempts"] += 1
            hints = max(0, int(event["hint_count"] or 0))
            try:
                event_payload = json.loads(event["payload_json"] or "{}")
            except json.JSONDecodeError:
                event_payload = {}
            quiz_id = event_payload.get("quiz_id")
            if quiz_id is None:
                item["_unscoped_hint_count"] += hints
            else:
                quiz_key = str(quiz_id)
                item["_quiz_hint_max"][quiz_key] = max(
                    hints, item["_quiz_hint_max"].get(quiz_key, 0)
                )
            if event["event_type"] == LEARNING_EVENT_QUIZ_CORRECT:
                item["correct"] += 1
                item["_correct_weight"] += (
                    LEARNING_PARAMS["hint_attempt_weight"] if hints else 1.0
                )
            else:
                item["wrong"] += 1
                item["_wrong_weight"] += 1.0

    for item in concepts.values():
        item["hint_count"] = (
            item["_unscoped_hint_count"] + sum(item["_quiz_hint_max"].values())
        )
        attempts = item["attempts"]
        if attempts:
            alpha = LEARNING_PARAMS["beta_prior_alpha"] + item["_correct_weight"]
            beta = LEARNING_PARAMS["beta_prior_beta"] + item["_wrong_weight"]
            item["mastery"] = round(alpha / (alpha + beta), 4)
            item["confidence"] = round(attempts / (attempts + 2), 4)
            if item["_wrong_weight"] > item["_correct_weight"]:
                item["status"] = LEARNING_STATUS_NEEDS_REVIEW
            elif (attempts >= LEARNING_PARAMS["strong_min_attempts"]
                  and item["wrong"] == 0 and item["hint_count"] == 0):
                item["status"] = LEARNING_STATUS_STRONG
            else:
                item["status"] = LEARNING_STATUS_LEARNING
        item.pop("_correct_weight", None)
        item.pop("_wrong_weight", None)
        item.pop("_quiz_hint_max", None)
        item.pop("_unscoped_hint_count", None)

    status_priority = {
        LEARNING_STATUS_NEEDS_REVIEW: 0,
        LEARNING_STATUS_LEARNING: 1,
        LEARNING_STATUS_UNASSESSED: 2,
        LEARNING_STATUS_STRONG: 3,
    }
    ordered = sorted(
        concepts.values(),
        key=lambda item: (
            status_priority[item["status"]],
            item["mastery"] if item["mastery"] is not None else 1.0,
            -item["attention_count"],
            item["_reference_rank"],
            item["section"],
            item["concept_key"],
        ),
    )
    status_counts = {
        status: sum(1 for item in ordered if item["status"] == status)
        for status in status_priority
    }
    for item in ordered:
        item.pop("_reference_rank", None)
    return {
        "summary": {
            "concept_count": len(ordered),
            "unassessed_count": status_counts[LEARNING_STATUS_UNASSESSED],
            "needs_review_count": status_counts[LEARNING_STATUS_NEEDS_REVIEW],
            "learning_count": status_counts[LEARNING_STATUS_LEARNING],
            "strong_count": status_counts[LEARNING_STATUS_STRONG],
        },
        "concepts": ordered,
    }


def validate_quiz_payload(
    payload: dict[str, Any],
    evidence_count: int,
) -> dict[str, Any]:
    """规范化并硬校验 AI 题目 JSON；不合格题目不得进入题库。"""
    if not isinstance(payload, dict):
        raise ValueError("quiz payload must be an object")
    question = _normalize_display_text(payload.get("question"))
    explanation = str(payload.get("explanation") or "").strip()
    hint1 = _normalize_display_text(payload.get("hint1"))
    hint2 = _normalize_display_text(payload.get("hint2"))
    options = payload.get("options")
    if not isinstance(options, dict):
        raise ValueError("options must be an object")
    normalized_options = {
        letter: _normalize_display_text(options.get(letter))
        for letter in ("A", "B", "C", "D")
    }
    if not question or not explanation or not hint1 or not hint2:
        raise ValueError("question, explanation and hints must be non-empty")
    if any(not value for value in normalized_options.values()):
        raise ValueError("all four options are required")
    if len({value.casefold() for value in normalized_options.values()}) != 4:
        raise ValueError("options must be unique")

    answer = _normalize_identity_text(payload.get("answer")).upper()
    if answer not in normalized_options:
        raise ValueError("answer must name an existing option")

    try:
        reference_ids = sorted({
            int(value) for value in (payload.get("reference_ids") or [])
        })
    except (TypeError, ValueError):
        raise ValueError("reference_ids must be integers") from None
    if (not reference_ids or evidence_count < 1
            or any(value < 1 or value > evidence_count for value in reference_ids)):
        raise ValueError("reference_ids must point to available evidence")
    cited_ids = {int(value) for value in re.findall(r"\[(\d+)\]", explanation)}
    if not cited_ids.intersection(reference_ids):
        raise ValueError("explanation must contain a valid citation")
    if any(value < 1 or value > evidence_count for value in cited_ids):
        raise ValueError("explanation contains an out-of-range citation")

    correct_option = normalized_options[answer]
    answer_letter_re = re.compile(
        rf"(?<![A-Za-z0-9]){re.escape(answer)}(?![A-Za-z0-9])",
        re.IGNORECASE,
    )
    for hint in (hint1, hint2):
        if answer_letter_re.search(hint) or correct_option.casefold() in hint.casefold():
            raise ValueError("hint leaks the answer")

    return {
        "question": question,
        "options": normalized_options,
        "answer": answer,
        "explanation": explanation,
        "hint1": hint1,
        "hint2": hint2,
        "reference_ids": reference_ids,
    }


def _quiz_evidence_for_concept(
    lib: Any,
    user_id: str,
    target_concept_key: str,
    limit: int = 6,
) -> list[dict[str, Any]]:
    with lib._connect() as conn:
        rows = conn.execute(
            """SELECT c.id, c.document_id, c.source_name, c.book_title,
                      c.section, c.page_start, c.text, c.metadata_json
               FROM chunks c
               WHERE c.user_id=?
               ORDER BY c.page_start, c.id""",
            (user_id,),
        ).fetchall()
    evidence = []
    for row in rows:
        path = _title_path_from_row(row["section"], row["metadata_json"])
        if not path or concept_key(row["source_name"], path) != target_concept_key:
            continue
        evidence.append({
            "chunk_id": int(row["id"]),
            "book_id": int(row["document_id"]),
            "source_name": row["source_name"],
            "book": row["book_title"],
            "section": row["section"] or "",
            "page": int(row["page_start"] or 0),
            "pdf_page": int(row["page_start"] or 0),
            "quote": str(row["text"] or "").strip(),
        })
        if len(evidence) >= limit:
            break
    return evidence


def _parse_quiz_json(raw: str) -> dict[str, Any]:
    text = str(raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("AI did not return a JSON object") from None
        try:
            data = json.loads(text[start:end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError("AI returned invalid quiz JSON") from exc
    if not isinstance(data, dict):
        raise ValueError("AI quiz JSON must be an object")
    return data


def generate_learning_quiz(
    lib: Any,
    user_id: str,
    target_concept_key: str,
    lang: str = "zh",
) -> dict[str, Any]:
    """根据单个知识点的教材原文生成、校验并保存一道选择题。"""
    from ai_common import chat_completion, llm_config

    lang = "en" if lang == "en" else "zh"
    evidence = _quiz_evidence_for_concept(lib, user_id, target_concept_key)
    if not evidence:
        return {
            "ok": False,
            "reason": "no_evidence",
            "message": "No textbook evidence found for this concept."
            if lang == "en" else "该知识点未找到可用教材证据。",
        }
    llm = llm_config()
    if not llm.get("key") and llm.get("provider") != "ollama":
        return {
            "ok": False,
            "reason": "no_key",
            "message": "Configure an AI key first."
            if lang == "en" else "请先配置 AI 密钥。",
        }
    base_url = str(llm.get("base_url") or "").rstrip("/")
    model = str(llm.get("model") or "").strip()
    if not base_url or not model:
        return {
            "ok": False,
            "reason": "invalid_llm_config",
            "message": "AI provider configuration is incomplete."
            if lang == "en" else "AI 供应商配置不完整。",
        }

    evidence_block = "\n\n".join(
        f"[{index}] {item['book']} p.{item['page']} ({item['section']})\n{item['quote']}"
        for index, item in enumerate(evidence, start=1)
    )
    if lang == "en":
        system_prompt = """You generate one textbook-grounded multiple-choice quiz.
Use only the supplied evidence. Return JSON only with fields: question, options
(an object with A/B/C/D), answer, explanation, hint1, hint2, reference_ids.
The explanation must cite evidence as [n]. Hints must guide reasoning without
revealing the answer letter or copying the complete correct option. Exactly one
option is correct."""
        user_msg = f"Concept: {evidence[0]['section']}\n\nEvidence:\n{evidence_block}"
    else:
        system_prompt = """你负责根据教材原文生成一道单选练习题。
只能使用给定证据。仅返回 JSON，字段必须为：question、options（A/B/C/D）、
answer、explanation、hint1、hint2、reference_ids。explanation 必须用 [n]
引用证据；两级提示只能引导思考，不能泄露答案字母，也不能照抄完整正确选项。
必须且只能有一个正确选项。"""
        user_msg = f"知识点：{evidence[0]['section']}\n\n教材证据：\n{evidence_block}"
    try:
        raw = chat_completion(
            f"{base_url}/chat/completions", model, str(llm.get("key") or ""),
            system_prompt, user_msg, json_mode=True,
        )
        quiz = validate_quiz_payload(
            _parse_quiz_json(raw), evidence_count=len(evidence)
        )
    except Exception as exc:
        return {
            "ok": False,
            "reason": "invalid_quiz",
            "message": f"Quiz generation failed: {exc}"
            if lang == "en" else f"练习题生成失败：{exc}",
        }

    with lib._connect() as conn:
        conn.execute(
            """INSERT INTO learning_quizzes(
                   user_id, source_name, document_id, concept_key, section,
                   question, options_json, answer, explanation, hint1, hint2,
                   references_json
               ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                user_id, evidence[0]["source_name"], evidence[0]["book_id"],
                target_concept_key, evidence[0]["section"], quiz["question"],
                json.dumps(quiz["options"], ensure_ascii=False, separators=(",", ":")),
                quiz["answer"], quiz["explanation"], quiz["hint1"], quiz["hint2"],
                json.dumps(evidence, ensure_ascii=False, separators=(",", ":")),
            ),
        )
        quiz_id = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
    return {
        "ok": True,
        "quiz_id": quiz_id,
        "concept_key": target_concept_key,
        "section": evidence[0]["section"],
        "question": quiz["question"],
        "options": quiz["options"],
        "reference_count": len(evidence),
    }


def get_active_learning_quiz(lib: Any, user_id: str) -> dict[str, Any]:
    """恢复最近一题未完成练习，只返回当前阶段允许展示的内容。"""
    with lib._connect() as conn:
        row = conn.execute(
            """SELECT * FROM learning_quizzes
               WHERE user_id=? AND state!='complete'
               ORDER BY id DESC LIMIT 1""",
            (user_id,),
        ).fetchone()
    if row is None:
        return {"ok": True, "quiz": None}
    try:
        options = json.loads(row["options_json"] or "{}")
    except json.JSONDecodeError:
        options = {}
    quiz = {
        "quiz_id": int(row["id"]),
        "concept_key": row["concept_key"],
        "section": row["section"],
        "question": row["question"],
        "options": options,
        "state": row["state"] or "question",
        "attempt_count": int(row["attempt_count"] or 0),
        "hint_count": int(row["hint_count"] or 0),
    }
    if quiz["state"] == "hint1":
        quiz["hint"] = row["hint1"]
    elif quiz["state"] == "hint2":
        quiz["hint"] = row["hint2"]
    return {"ok": True, "quiz": quiz}


def _completed_quiz_payload(row: Any, *, correct: bool, already_completed: bool = False) -> dict[str, Any]:
    try:
        references = json.loads(row["references_json"] or "[]")
    except json.JSONDecodeError:
        references = []
    return {
        "ok": True,
        "quiz_id": int(row["id"]),
        "state": "complete",
        "correct": bool(correct),
        "already_completed": already_completed,
        "answer": row["answer"],
        "explanation": row["explanation"],
        "references": references,
    }


def submit_learning_quiz(
    lib: Any,
    user_id: str,
    quiz_id: int,
    selected_answer: str,
) -> dict[str, Any]:
    """提交一次选择，按 question→hint1→hint2→complete 推进辅导状态。"""
    selected = _normalize_identity_text(selected_answer).upper()
    with lib._connect() as conn:
        row = conn.execute(
            "SELECT * FROM learning_quizzes WHERE id=? AND user_id=?",
            (int(quiz_id), user_id),
        ).fetchone()
        if row is None:
            return {"ok": False, "reason": "not_found", "message": "Quiz not found."}
        try:
            options = json.loads(row["options_json"] or "{}")
        except json.JSONDecodeError:
            options = {}
        if selected not in options:
            return {
                "ok": False,
                "reason": "invalid_answer",
                "message": "Answer must be one of A, B, C or D.",
            }
        state = row["state"] or "question"
        if state == "complete":
            return _completed_quiz_payload(
                row, correct=(selected == row["answer"]), already_completed=True,
            )

        correct = selected == row["answer"]
        attempts = int(row["attempt_count"] or 0) + 1
        hints_before = int(row["hint_count"] or 0)
        if correct:
            next_state = "complete"
            next_hint_count = hints_before
        elif state == "question":
            next_state = "hint1"
            next_hint_count = 1
        elif state == "hint1":
            next_state = "hint2"
            next_hint_count = 2
        else:
            next_state = "complete"
            next_hint_count = max(2, hints_before)

        conn.execute(
            """UPDATE learning_quizzes
               SET state=?, attempt_count=?, hint_count=?,
                   attempted_at=COALESCE(attempted_at, datetime('now','localtime')),
                   completed_at=CASE WHEN ?='complete'
                       THEN datetime('now','localtime') ELSE completed_at END
               WHERE id=? AND user_id=?""",
            (
                next_state, attempts, next_hint_count, next_state,
                int(quiz_id), user_id,
            ),
        )
        event_type = (
            LEARNING_EVENT_QUIZ_CORRECT if correct else LEARNING_EVENT_QUIZ_WRONG
        )
        conn.execute(
            """INSERT INTO learning_events(
                   user_id, source_name, document_id, concept_key, section,
                   event_type, outcome, score, max_score, hint_count,
                   question_text, payload_json
               ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                user_id, row["source_name"], row["document_id"],
                row["concept_key"], row["section"], event_type,
                "correct" if correct else "wrong", 1.0 if correct else 0.0,
                1.0, hints_before, row["question"],
                json.dumps({
                    "quiz_id": int(quiz_id),
                    "selected_answer": selected,
                    "state_before": state,
                    "state_after": next_state,
                }, ensure_ascii=False, separators=(",", ":")),
            ),
        )
        updated = conn.execute(
            "SELECT * FROM learning_quizzes WHERE id=? AND user_id=?",
            (int(quiz_id), user_id),
        ).fetchone()

    if next_state == "hint1":
        return {
            "ok": True, "quiz_id": int(quiz_id), "state": "hint1",
            "correct": False, "hint": row["hint1"],
        }
    if next_state == "hint2":
        return {
            "ok": True, "quiz_id": int(quiz_id), "state": "hint2",
            "correct": False, "hint": row["hint2"],
        }
    return _completed_quiz_payload(updated, correct=correct)


def _concept_nodes_for_source(
    lib: Any,
    user_id: str,
    source_name: str,
) -> dict[str, dict[str, Any]]:
    """从当前 chunks 的 title_path 派生教材结构节点与邻接关系。"""
    with lib._connect() as conn:
        rows = conn.execute(
            """SELECT c.document_id, c.source_name, c.section, c.page_start,
                      c.metadata_json, d.book_title
               FROM chunks c JOIN documents d ON d.id=c.document_id
               WHERE c.user_id=? AND c.source_name=?
               ORDER BY c.page_start, c.id""",
            (user_id, source_name),
        ).fetchall()

    nodes: dict[str, dict[str, Any]] = {}
    sequence = 0
    for row in rows:
        raw_path = _title_path_from_row(row["section"], row["metadata_json"])
        titles = normalize_title_path(raw_path)
        if not titles:
            continue
        canonical_path = [
            {
                "title": title,
                "level": int(raw_path[index].get("level") or index + 1),
            }
            for index, title in enumerate(titles)
        ]
        for end in range(1, len(canonical_path) + 1):
            prefix = canonical_path[:end]
            key = concept_key(row["source_name"], prefix)
            if key in nodes:
                continue
            sequence += 1
            parent_key = (
                concept_key(row["source_name"], prefix[:-1])
                if len(prefix) > 1 else None
            )
            nodes[key] = {
                "concept_key": key,
                "source_name": row["source_name"],
                "document_id": int(row["document_id"]),
                "book": row["book_title"],
                "title": prefix[-1]["title"],
                "section": " > ".join(item["title"] for item in prefix),
                "title_path": prefix,
                "level": prefix[-1]["level"],
                "page_start": int(row["page_start"] or 0),
                "parent_key": parent_key,
                "previous_sibling_key": None,
                "next_sibling_key": None,
                "_sequence": sequence,
            }

    sibling_groups: dict[str | None, list[dict[str, Any]]] = {}
    for node in nodes.values():
        sibling_groups.setdefault(node["parent_key"], []).append(node)
    for siblings in sibling_groups.values():
        siblings.sort(key=lambda node: (
            node["page_start"], node["_sequence"], node["title"]
        ))
        for index, node in enumerate(siblings):
            if index:
                node["previous_sibling_key"] = siblings[index - 1]["concept_key"]
            if index + 1 < len(siblings):
                node["next_sibling_key"] = siblings[index + 1]["concept_key"]
    for node in nodes.values():
        node.pop("_sequence", None)
    return nodes


def _select_path_target(profile: dict[str, Any]) -> dict[str, Any] | None:
    concepts = profile.get("concepts") or []
    for status in (
        LEARNING_STATUS_NEEDS_REVIEW,
        LEARNING_STATUS_UNASSESSED,
        LEARNING_STATUS_LEARNING,
        LEARNING_STATUS_STRONG,
    ):
        candidates = [item for item in concepts if item["status"] == status]
        if candidates:
            # get_learning_profile 已按状态、掌握度、关注度与首引优先级完成
            # 单一排序；路径层不得再用 concept_key 哈希打破平局。
            return candidates[0]
    return None


def _path_item(node: dict[str, Any], role: str, reason: str) -> dict[str, Any]:
    return {
        "role": role,
        "reason": reason,
        "concept_key": node["concept_key"],
        "source_name": node["source_name"],
        "book_id": node["document_id"],
        "book": node["book"],
        "title": node["title"],
        "section": node["section"],
        "page_start": node["page_start"],
        "status": "pending",
    }


def get_learning_path(
    lib: Any,
    user_id: str,
    book_id: int | None = None,
) -> dict[str, Any]:
    """依据画像与当前教材结构生成并持久化一条可解释学习路径。"""
    profile = get_learning_profile(lib, user_id, book_id=book_id)
    target_profile = _select_path_target(profile)
    if target_profile is None:
        return {"target_concept_key": None, "items": []}

    source_name = target_profile["source_name"]
    nodes = _concept_nodes_for_source(lib, user_id, source_name)
    target = nodes.get(target_profile["concept_key"])
    if target is None:
        return {"target_concept_key": target_profile["concept_key"], "items": []}

    items: list[dict[str, Any]] = []
    parent_key = target.get("parent_key")
    previous_key = target.get("previous_sibling_key")
    next_key = target.get("next_sibling_key")
    parent = nodes.get(parent_key) if parent_key else None
    previous = nodes.get(previous_key) if previous_key else None
    following = nodes.get(next_key) if next_key else None
    if parent:
        items.append(_path_item(parent, "overview", "parent_overview"))
    if previous:
        items.append(_path_item(previous, "review", "previous_sibling_review"))
    items.append(_path_item(target, "target", f"target_{target_profile['status']}"))
    items.append(_path_item(target, "quiz", "practice_target"))
    if following:
        items.append(_path_item(following, "next", "next_sibling_preview"))

    with lib._connect() as conn:
        completed = {
            (row["concept_key"], row["reason"]): int(row["id"])
            for row in conn.execute(
                """SELECT id,concept_key,reason FROM study_plan_items
                   WHERE user_id=? AND source_name=? AND status='completed'
                   ORDER BY id DESC""",
                (user_id, source_name),
            ).fetchall()
        }
        conn.execute(
            "DELETE FROM study_plan_items "
            "WHERE user_id=? AND source_name=? AND status='pending'",
            (user_id, source_name),
        )
        for position, item in enumerate(items, start=1):
            completed_id = completed.get((item["concept_key"], item["reason"]))
            if completed_id is not None:
                item["item_id"] = completed_id
                item["status"] = "completed"
                continue
            cursor = conn.execute(
                """INSERT INTO study_plan_items(
                       user_id, concept_key, source_name, section,
                       position, status, reason
                   ) VALUES (?,?,?,?,?,'pending',?)""",
                (
                    user_id, item["concept_key"], source_name, item["section"],
                    position, item["reason"],
                ),
            )
            item["item_id"] = int(cursor.lastrowid)
    return {
        "target_concept_key": target["concept_key"],
        "target_status": target_profile["status"],
        "items": items,
    }


def complete_plan_item(
    lib: Any,
    user_id: str,
    item_id: int,
) -> dict[str, Any]:
    """完成当前用户的一条路径项；其他用户的 ID 按不存在处理。"""
    with lib._connect() as conn:
        row = conn.execute(
            "SELECT status FROM study_plan_items WHERE id=? AND user_id=?",
            (int(item_id), user_id),
        ).fetchone()
        if row is None:
            return {"ok": False, "reason": "not_found", "message": "Plan item not found."}
        if row["status"] != "completed":
            conn.execute(
                """UPDATE study_plan_items
                   SET status='completed', completed_at=datetime('now','localtime')
                   WHERE id=? AND user_id=?""",
                (int(item_id), user_id),
            )
    return {"ok": True, "item_id": int(item_id), "status": "completed"}


def build_answer_and_record(
    lib: Any,
    q: str,
    limit: int = 6,
    scope: dict[str, Any] | None = None,
    *,
    user_id: str = "local",
    log_fn: Any = None,
    qtype: str = "knowledge",
    lang: str = "zh",
) -> dict[str, Any]:
    """复用现有作答管线，并在成功后尽力记录学习关注事件。

    学习日志属于附加能力：任何记录异常都不得让原本成功的 AI 问答失败。
    """
    from ai_common import build_answer

    result = build_answer(
        lib, q, limit, scope, user_id=user_id, log_fn=log_fn,
        qtype=qtype, lang=lang,
    )
    try:
        record_answer_event(
            lib, user_id, q, result, qtype=qtype, lang=lang,
        )
    except Exception as exc:  # 学习日志失败不能拖垮主问答
        if log_fn:
            log_fn(f"learning event record failed: {exc}")
    return result
