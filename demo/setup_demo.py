from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / ".demo-data"
PDF = ROOT / "demo" / "Open_Epidemiology_Notes.pdf"

if not PDF.exists():
    raise SystemExit(f"Missing demo document: {PDF}")
if DATA.exists():
    shutil.rmtree(DATA)
DATA.mkdir(parents=True)
os.environ["SHUSOU_DATA"] = str(DATA)
sys.path.insert(0, str(ROOT))

from ai_common import (  # noqa: E402
    ANSWER_CACHE_VERSION,
    cache_set,
    library_revision,
    llm_config,
    load_config,
)
from learning_agent import concept_key, get_learning_path  # noqa: E402
from upload_processor import PrivateLibrary, RETRIEVAL_PARAMS, _seg_text  # noqa: E402

pages = [
    (1, "Chapter 1 · Measuring Disease Frequency", "Disease-frequency measures turn health events into comparable evidence.", [{"title": "Chapter 1 · Measuring Disease Frequency", "level": 1}]),
    (2, "Chapter 1 · Measuring Disease Frequency > 1.1 Prevalence", "Prevalence is the proportion of a population that has a condition at a specified time. It reflects current disease burden and helps plan services.", [{"title": "Chapter 1 · Measuring Disease Frequency", "level": 1}, {"title": "1.1 Prevalence", "level": 2}]),
    (3, "Chapter 1 · Measuring Disease Frequency > 1.2 Incidence", "Incidence measures new cases among people at risk during a defined period. It reflects the risk of developing disease and supports prevention research.", [{"title": "Chapter 1 · Measuring Disease Frequency", "level": 1}, {"title": "1.2 Incidence", "level": 2}]),
    (4, "Chapter 1 · Measuring Disease Frequency > 1.3 How Incidence and Prevalence Relate", "Prevalence depends on incidence and disease duration. For a rare disease in a stable population, prevalence is approximately incidence multiplied by average duration.", [{"title": "Chapter 1 · Measuring Disease Frequency", "level": 1}, {"title": "1.3 How Incidence and Prevalence Relate", "level": 2}]),
    (5, "Chapter 1 · Measuring Disease Frequency > 1.4 Choosing the Right Measure", "Use incidence to study new onset, risk factors, and prevention. Use prevalence to estimate current burden and plan healthcare capacity.", [{"title": "Chapter 1 · Measuring Disease Frequency", "level": 1}, {"title": "1.4 Choosing the Right Measure", "level": 2}]),
]

lib = PrivateLibrary(str(DATA / "private_library.sqlite3"))
with lib._connect() as conn:
    conn.execute(
        "INSERT INTO documents(user_id,book_title,source_name,pages) VALUES(?,?,?,?)",
        ("local", "Open Epidemiology Notes", PDF.name, len(pages)),
    )
    doc_id = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
    ids: list[int] = []
    for page, section, body, title_path in pages:
        conn.execute(
            """INSERT INTO chunks(
                user_id,document_id,book_title,source_name,page_start,page_end,
                section,text,text_seg,section_seg,metadata_json
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
            (
                "local", doc_id, "Open Epidemiology Notes", PDF.name,
                page, page, section, body, _seg_text(body),
                _seg_text(section.split(" > ")[-1]),
                json.dumps({"pdf_page": page, "title_path": title_path, "parse": "demo"}),
            ),
        )
        ids.append(int(conn.execute("SELECT last_insert_rowid()").fetchone()[0]))
    conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild')")

pdf_dir = DATA / "pdfs"
pdf_dir.mkdir(exist_ok=True)
shutil.copy2(PDF, pdf_dir / PDF.name)

relation_path = pages[3][3]
relation_section = pages[3][1]
ck = concept_key(PDF.name, relation_path)
with lib._connect() as conn:
    conn.execute(
        """INSERT INTO learning_events(
            user_id,source_name,document_id,concept_key,section,event_type,
            question_text,payload_json
        ) VALUES(?,?,?,?,?,'questioned',?,?)""",
        (
            "local", PDF.name, doc_id, ck, relation_section,
            "How do incidence and prevalence differ?",
            json.dumps({"lang": "en", "reference_ids": [ids[3]]}),
        ),
    )
    conn.execute(
        """INSERT INTO learning_events(
            user_id,source_name,document_id,concept_key,section,event_type,
            outcome,score,max_score,hint_count,question_text,payload_json
        ) VALUES(?,?,?,?,?,'quiz_wrong','wrong',0,1,0,?,?)""",
        (
            "local", PDF.name, doc_id, ck, relation_section,
            "Which factor can raise prevalence even if incidence is stable?",
            json.dumps({"selected_answer": "A"}),
        ),
    )
    refs = [{
        "chunk_id": ids[3], "book_id": doc_id, "source_name": PDF.name,
        "book": "Open Epidemiology Notes", "page": 4,
        "section": relation_section, "quote": pages[3][2],
    }]
    conn.execute(
        """INSERT INTO learning_quizzes(
            user_id,source_name,document_id,concept_key,section,question,
            options_json,answer,explanation,hint1,hint2,references_json,
            state,attempt_count,hint_count
        ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            "local", PDF.name, doc_id, ck, relation_section,
            "A chronic condition has stable incidence but patients live longer. What is most likely to happen to prevalence?",
            json.dumps({"A": "It decreases immediately", "B": "It increases", "C": "It always equals incidence", "D": "It becomes zero"}),
            "B", "Longer duration increases the number of existing cases, so prevalence rises [1].",
            "Think about how long each existing case remains in the population.",
            "Prevalence reflects both new cases and how long people remain cases.",
            json.dumps(refs), "question", 0, 0,
        ),
    )

path_result = get_learning_path(lib, "local", book_id=doc_id)

question = "How do incidence and prevalence differ?"
scope = {"type": "book", "id": doc_id, "name": "📖 Open Epidemiology Notes"}
limit = max(6, RETRIEVAL_PARAMS["answer_recall_min"])
llm = llm_config()
key_payload = {
    "v": ANSWER_CACHE_VERSION,
    "q": question,
    "scope": scope,
    "qtype": "knowledge",
    "prompt": load_config().get("system_prompt", ""),
    "provider": llm["provider"],
    "model": llm["model"],
    "base_url": llm["base_url"],
    "lib_rev": library_revision(lib.db_path),
    "lang": "en",
    "limit": limit,
}
answer_refs = [
    {"book": "Open Epidemiology Notes", "page": 2, "section": pages[1][1], "quote": pages[1][2], "book_id": doc_id, "chunk_id": ids[1], "pdf_page": 2},
    {"book": "Open Epidemiology Notes", "page": 3, "section": pages[2][1], "quote": pages[2][2], "book_id": doc_id, "chunk_id": ids[2], "pdf_page": 3},
]
cache_set(
    json.dumps(key_payload, ensure_ascii=False),
    {
        "ok": True,
        "conclusion": "In short, incidence counts **new cases** among people at risk during a defined period, so it measures the risk of developing disease [2]. Prevalence counts **all existing cases** at a specified time, so it measures current disease burden [1].",
        "uncovered": "",
        "supplement": None,
        "references": answer_refs,
        "raw_count": 4,
        "strict": True,
    },
)

print(json.dumps({
    "ok": True,
    "data_dir": str(DATA),
    "document_id": doc_id,
    "chunks": len(pages),
    "path_items": len(path_result.get("items") or []),
    "cache_seeded": True,
}))
