"""プレーンテキスト出力: 1列=1行、図は [図] プレースホルダ。"""

from __future__ import annotations

from ocr_tool.document import Document


def render_text(doc: Document) -> str:
    return doc.plain_text() + "\n"
