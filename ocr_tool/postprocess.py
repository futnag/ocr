"""後処理: 読み順の復元とテキスト整形・結合。

読み順の規約:
  - 列は右→左（x中心の降順）
  - 列内は上→下（これはOCRエンジンが列画像単位で保証する）
  - ページ要素（本文列・図・キャプション）は「右端xの降順」。
    縦書きでは読者が右から左へ読み進むため、要素に「出会う」位置は
    その右端で決まる（ページ上部いっぱいの図は先頭に、左半分の図は
    その手前の列群の後に入る）。キャプションは対応する図の直後に置く。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ocr_tool.layout import ColumnBox

_ASCII_SPACES = re.compile(r"[ \t]+")


def sort_reading_order(boxes: list[ColumnBox]) -> list[ColumnBox]:
    """列boxを読み順（右→左）に整列する。"""
    return sorted(boxes, key=lambda b: b.cx, reverse=True)


@dataclass
class ElementSkeleton:
    """整列用の要素骨格。ref はキャプションが従う図のID（図は自身のID）。"""

    kind: str  # "text" | "figure" | "caption"
    box: ColumnBox
    ref: int | None = None


def _reading_order_cmp(a: ElementSkeleton, b: ElementSkeleton) -> int:
    """縦書きの読み順比較。

    基本は右端x降順（読者は右から左へ読み進むため、要素に「出会う」位置は
    その右端で決まる）。ただしx範囲が大きく重なる要素同士（列の上にある図、
    図の右肩に回り込んだ列など）は上→下とする。図のbboxは細い描線が
    横に伸びて本文列と僅かに重なることがあるため、この重なり判定が
    右端xの僅差より優先される。
    """
    x_overlap = min(a.box.x2, b.box.x2) - max(a.box.x, b.box.x)
    if x_overlap > 0.5 * min(a.box.w, b.box.w):
        if a.box.y != b.box.y:
            return a.box.y - b.box.y  # 上が先
    if a.box.x2 != b.box.x2:
        return b.box.x2 - a.box.x2  # 右端が右にある方が先
    return a.box.y - b.box.y


def order_elements(items: list[ElementSkeleton]) -> list[ElementSkeleton]:
    """ページ要素を縦書きの読み順に整列する。

    text/figure は _reading_order_cmp に従う。caption は対応する図の
    直後に挿入する。対応する図が見つからない caption は独立要素として並ぶ。
    """
    import functools

    fig_positions = {it.ref for it in items if it.kind == "figure"}
    mains = [
        it
        for it in items
        if it.kind != "caption" or it.ref not in fig_positions
    ]
    mains.sort(key=functools.cmp_to_key(_reading_order_cmp))

    ordered: list[ElementSkeleton] = []
    for it in mains:
        ordered.append(it)
        if it.kind == "figure":
            followers = [
                c
                for c in items
                if c.kind == "caption" and c.ref == it.ref
            ]
            followers.sort(key=lambda c: c.box.y)
            ordered.extend(followers)
    return ordered


def clean_column_text(text: str) -> str:
    """1列分の認識テキストを整形する。

    日本語本文に空白は不要なので ASCII 空白は除去する。
    句読点の重複などの軽微な揺れも正規化する。
    """
    text = _ASCII_SPACES.sub("", text)
    text = text.strip()
    text = re.sub(r"、{2,}", "、", text)
    text = re.sub(r"。{2,}", "。", text)
    return text


def assemble(column_texts: list[str], joiner: str = "\n") -> str:
    """読み順に並んだ列テキストを結合してページ全体のテキストにする。

    既定では1列=1行として改行で結合する（元レイアウトとの照合がしやすい）。
    joiner="" にすると段落として連結できる。
    """
    lines = [t for t in (clean_column_text(t) for t in column_texts) if t]
    return joiner.join(lines)
