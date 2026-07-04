"""Markdown 出力（主出力）: 本文 + 挿絵の埋め込み + キャプション。

要素を order 順に並べる。本文は1列=1行（元レイアウトとの照合を優先）。
挿絵は ![図NN](相対パス)、キャプションはその直後の行に置く。
"""

from __future__ import annotations

from ocr_tool.document import CAPTION, FIGURE, TEXT, Document


def render_markdown(doc: Document) -> str:
    blocks: list[str] = []
    text_lines: list[str] = []

    def flush_text() -> None:
        if text_lines:
            blocks.append("\n".join(text_lines))
            text_lines.clear()

    figure_no = 0
    for e in doc.elements:
        if e.type == TEXT:
            if e.text:
                text_lines.append(e.text)
        elif e.type == FIGURE:
            figure_no += 1
            flush_text()
            if e.image_path:
                blocks.append(f"![図{figure_no:02d}]({e.image_path})")
            else:
                blocks.append(f"[図{figure_no:02d}]")
        elif e.type == CAPTION:
            flush_text()
            if e.text:
                blocks.append(e.text)
    flush_text()

    return "\n\n".join(blocks) + "\n"
