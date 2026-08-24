#!/usr/bin/env python3
"""拆书搜书 MCP 服务器（stdio）——让任何 AI agent 直接查询本地书籍库。

用法（Hermes ~/.hermes/config.yaml）：
  mcp_servers:
    shushou:
      command: "/Users/<你>/.shusou/mcp-venv/bin/python"
      args: ["<本文件绝对路径>/mcp_server.py"]

依赖：~/.shusou/mcp-venv（pip install "mcp>=1.0" pypdfium2）
      —— 新版 mcp SDK 使用 MCPServer API（2026+），旧版 Server.list_tools 已废弃。
数据：与拆书搜书 App 共用 ~/.shusou/private_library.sqlite3（只读）
"""
import json
import os
import sys
from pathlib import Path

# 保证能 import 项目内的 upload_processor
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mcp.server import MCPServer  # noqa: E402

from upload_processor import PrivateLibrary, _normalize_scope  # noqa: E402

DATA_DIR = Path(os.getenv("SHUSOU_DATA", str(Path.home() / ".shusou")))
USER = "local"

lib = PrivateLibrary(str(DATA_DIR / "private_library.sqlite3"))

server = MCPServer("shushou", description="棱镜书库：搜索教材、取页码、取片段")


def _js(obj) -> str:
    return json.dumps(obj, ensure_ascii=False)


@server.tool(description="书库树：文件夹、书本、每本页数")
async def list_books() -> str:
    return _js(lib.list_library(USER))


@server.tool(description="单本书信息：标题、页数、片段数、所属文件夹")
async def get_book(book_id: int) -> str:
    d = lib.book_detail(USER, int(book_id))
    return _js(d or {"error": "书本不存在"})


@server.tool(description="全文搜索教材，返回片段（带教材页码/章节/匹配分）。book_id 限定单本书，folder_id 限定文件夹，都不给则搜全部书库")
async def search(query: str, book_id: int | None = None,
                 folder_id: int | None = None, limit: int = 8) -> str:
    if book_id is not None and folder_id is not None:
        return _js({"error": "book_id 与 folder_id 只能提供一个"})
    try:
        if book_id is not None:
            scope = _normalize_scope({"type": "book", "id": book_id})
        elif folder_id is not None:
            scope = _normalize_scope({"type": "folder", "id": folder_id})
        else:
            scope = None
    except ValueError as e:
        return _js({"error": str(e)})
    limit = min(int(limit), 30)
    return _js(lib.search(USER, str(query), limit=limit, scope=scope))


@server.tool(description="某本书的章节结构：section 路径 + 起始 PDF 页")
async def get_sections(book_id: int) -> str:
    return _js(lib.sections_by_book(USER, int(book_id)))


@server.tool(description="某页的内容片段。page=教材印刷页码（推荐）；旧书没有书页号时自动按 PDF 页兜底；传 pdf_mode=true 强制按 PDF 页码")
async def get_page(book_id: int, page: int, pdf_mode: bool = False) -> str:
    chunks = lib.chunks_by_page(USER, int(book_id), int(page), pdf_mode=bool(pdf_mode))
    if not chunks and not pdf_mode:
        chunks = lib.chunks_by_page(USER, int(book_id), int(page), pdf_mode=True)
    return _js(chunks)


@server.tool(description="按 id 取完整片段（搜索结果的 text 是截断的，用这个拿全文）")
async def get_chunk(chunk_id: int) -> str:
    c = lib.chunk_by_id(USER, int(chunk_id))
    return _js(c or {"error": "片段不存在"})


if __name__ == "__main__":
    import anyio
    anyio.run(server.run_stdio_async)
