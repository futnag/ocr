"""JSON 出力（正本）: 全要素（座標・信頼度・画像パス）+ メタデータ。"""

from __future__ import annotations

import json

from ocr_tool.document import Document


def render_json(doc: Document) -> str:
    return json.dumps(doc.to_dict(), ensure_ascii=False, indent=2)
