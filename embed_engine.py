"""本地向量检索引擎：BAAI/bge-small-zh-v1.5（ONNX，fastembed）。

- 模型打包在 models/embed（App 内用 sys._MEIPASS 定位），本地离线推理
- 索引存 SQLite chunk_vectors(chunk_id, embedding BLOB float32)
- 查询：余弦相似度 top-k；与 FTS5 混合时用 RRF 融合
"""
from __future__ import annotations

import os
import sqlite3
import sys
import threading
from pathlib import Path

import numpy as np

try:
    from fastembed import TextEmbedding
    _FASTEMBED_OK = True
except Exception:  # noqa: BLE001
    _FASTEMBED_OK = False


def _model_dir() -> Path:
    """模型目录：打包后 sys._MEIPASS/models/embed，开发时项目目录 models/embed。"""
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", ".")) / "models" / "embed"
    return Path(__file__).resolve().parent / "models" / "embed"


_lock = threading.Lock()
_model = None


def engine_available() -> bool:
    """向量引擎是否可用（fastembed + 模型文件存在）。"""
    if not _FASTEMBED_OK:
        return False
    return _model_dir().exists()


def _get_model():
    global _model
    if _model is None:
        with _lock:
            if _model is None:
                _model = TextEmbedding(
                    model_name="BAAI/bge-small-zh-v1.5",
                    cache_dir=str(_model_dir()),
                    local_files_only=True,
                )
    return _model


def embed_texts(texts: list[str]) -> np.ndarray:
    """文本 → 向量矩阵（n, 512）float32。"""
    if not texts:
        return np.zeros((0, 512), dtype=np.float32)
    model = _get_model()
    vecs = list(model.embed([t[:512] for t in texts]))
    return np.asarray(vecs, dtype=np.float32)


# ── SQLite 索引 ────────────────────────────────────────────────

def ensure_table(db_path: Path):
    with sqlite3.connect(db_path) as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS chunk_vectors ("
            "chunk_id INTEGER PRIMARY KEY, embedding BLOB NOT NULL)"
        )
        cols = [r[1] for r in db.execute("PRAGMA table_info(chunk_vectors)").fetchall()]
        if "title_embedding" not in cols:
            db.execute("ALTER TABLE chunk_vectors ADD COLUMN title_embedding BLOB")


def save_vectors(db_path: Path, chunk_ids: list[int], content_matrix: np.ndarray,
                 title_matrix: np.ndarray | None = None):
    """写入/覆盖指定 chunk 的向量（content + 可选 title 双向量）。"""
    if not chunk_ids:
        return
    ensure_table(db_path)
    if title_matrix is not None:
        rows = [(int(cid), content_matrix[i].tobytes(), title_matrix[i].tobytes())
                for i, cid in enumerate(chunk_ids)]
        with sqlite3.connect(db_path) as db:
            db.executemany(
                "INSERT OR REPLACE INTO chunk_vectors(chunk_id, embedding, title_embedding) "
                "VALUES (?,?,?)", rows
            )
    else:
        rows = [(int(cid), content_matrix[i].tobytes()) for i, cid in enumerate(chunk_ids)]
        with sqlite3.connect(db_path) as db:
            db.executemany(
                "INSERT OR REPLACE INTO chunk_vectors(chunk_id, embedding) VALUES (?,?)", rows
            )


def missing_vector_ids(db_path: Path, chunk_ids: list[int]) -> list[int]:
    """chunk_ids 中缺少向量的 id 列表（完整性检查的唯一事实来源）。

    旧版 has_vectors 只判「存在任意一条」，导致已有旧书向量的库里
    新书永远不补建（2026-08-19 全项目审查实锤）。一切完整性判定
    都应基于本函数的返回。
    """
    if not chunk_ids:
        return []
    ensure_table(db_path)
    uniq = list(set(int(c) for c in chunk_ids))
    with sqlite3.connect(db_path) as db:
        rows = db.execute(
            "SELECT chunk_id FROM chunk_vectors WHERE chunk_id IN ({})".format(
                ",".join("?" * len(uniq))), uniq
        ).fetchall()
    have = {int(r[0]) for r in rows}
    return [c for c in uniq if c not in have]


def delete_vectors(db_path: Path, chunk_ids: list[int]):
    """删除指定 chunks 的向量（删书/重拆时同步调用，防孤儿）。"""
    if not chunk_ids:
        return
    ensure_table(db_path)
    uniq = list(set(int(c) for c in chunk_ids))
    with sqlite3.connect(db_path) as db:
        db.execute(
            "DELETE FROM chunk_vectors WHERE chunk_id IN ({})".format(
                ",".join("?" * len(uniq))), uniq
        )


def purge_orphan_vectors(db_path: Path) -> int:
    """清理孤儿向量（chunk_id 在 chunks 表中已不存在）。返回删除条数。

    孤儿来源：删书/重拆只删 chunks 不删向量的历史遗留（2026-08-19 实测
    18k 向量里 13k 是孤儿，占 74%，还参与 RRF 融合污染排序）。
    启动时调用一次（幂等）；删书/重拆路径已同事务删除，不再产生新孤儿。
    """
    ensure_table(db_path)
    with sqlite3.connect(db_path) as db:
        has_chunks = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunks'"
        ).fetchone()
        if not has_chunks:
            return 0
        cur = db.execute(
            "DELETE FROM chunk_vectors WHERE NOT EXISTS "
            "(SELECT 1 FROM chunks c WHERE c.id = chunk_vectors.chunk_id)"
        )
        return cur.rowcount


def has_vectors(db_path: Path, chunk_ids: list[int] | None = None) -> bool:
    """向量是否存在。传 chunk_ids 时要求全部 id 都有向量（等量判定）。"""
    if chunk_ids is None:
        ensure_table(db_path)
        with sqlite3.connect(db_path) as db:
            n = db.execute("SELECT COUNT(*) FROM chunk_vectors").fetchone()[0]
        return n > 0
    return not missing_vector_ids(db_path, list(chunk_ids))


def vector_search(db_path: Path, query_vec: np.ndarray, top_k: int = 24,
                  chunk_ids: list[int] | None = None,
                  title_weight: float = 1.5, content_weight: float = 1.0) -> list[tuple[int, float]]:
    """双向量加权余弦检索：总分 = 标题相似度×title_weight + 内容相似度×content_weight。

    标题权重 > 内容权重（用户明确要求：标题权重大于内容权重）。
    chunk_ids 传入时在 SQL 层限定候选范围（scope 检索必须传，
    否则全库 top-k 被范围外的高相似向量挤占）。
    返回 [(chunk_id, score)]。
    """
    with sqlite3.connect(db_path) as db:
        sql = "SELECT chunk_id, embedding, title_embedding FROM chunk_vectors"
        params: list = []
        if chunk_ids:
            uniq = list(set(int(c) for c in chunk_ids))
            sql += " WHERE chunk_id IN ({})".format(",".join("?" * len(uniq)))
            params = uniq
        rows = db.execute(sql, params).fetchall()
    if not rows:
        return []
    ids = np.array([r[0] for r in rows], dtype=np.int64)
    q = query_vec.reshape(1, -1)
    qn = np.linalg.norm(q)
    if qn == 0:
        return []
    content_mat = np.vstack([np.frombuffer(r[1], dtype=np.float32) for r in rows])
    cn = np.linalg.norm(content_mat, axis=1) + 1e-9
    cs = (content_mat @ q.T).flatten() / cn
    scores = cs * content_weight
    has_title = [r[2] is not None for r in rows]
    if any(has_title):
        title_mat = np.vstack([
            np.frombuffer(r[2], dtype=np.float32) if r[2] is not None else np.zeros(q.shape[1], dtype=np.float32)
            for r in rows
        ])
        tn = np.linalg.norm(title_mat, axis=1) + 1e-9
        ts = (title_mat @ q.T).flatten() / tn
        scores += ts * title_weight
    order = np.argsort(-scores)[:top_k]
    return [(int(ids[i]), float(scores[i])) for i in order]


def rrf_fuse(fts: list[tuple[int, float]], vec: list[tuple[int, float]], k: int = 60,
             top_n: int = 24) -> list[int]:
    """Reciprocal Rank Fusion：融合 FTS 与向量检索结果，返回 chunk_id 列表。"""
    rank: dict[int, float] = {}
    for lst in (fts, vec):
        for i, (cid, _score) in enumerate(lst):
            rank[cid] = rank.get(cid, 0.0) + 1.0 / (k + i + 1)
    ordered = sorted(rank.items(), key=lambda x: -x[1])[:top_n]
    return [cid for cid, _ in ordered]
