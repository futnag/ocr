"""ページ要素モデル: ページ = 順序付き要素（text / figure / caption）の並び。

すべての出力（Markdown・プレーンテキスト・JSON）はこのモデルから派生する。
order は縦書きの読み進む順（列は右→左、要素はページ内の位置）で
postprocess.order_elements が決める。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ocr_tool import __version__

TEXT = "text"
FIGURE = "figure"
CAPTION = "caption"


@dataclass
class PageElement:
    type: str  # "text" | "figure" | "caption"
    box: tuple[int, int, int, int]  # 元画像座標の (x, y, w, h)
    order: int = -1  # 読み順（0始まり）
    text: str | None = None  # text / caption
    image_path: str | None = None  # figure: 切り出し画像への相対パス
    confidence: float | None = None
    attached_to: int | None = None  # caption: 対応する figure 要素の order

    def to_dict(self) -> dict:
        d: dict = {
            "order": self.order,
            "type": self.type,
            "box": list(self.box),
        }
        if self.type in (TEXT, CAPTION):
            d["text"] = self.text or ""
            d["confidence"] = (
                None if self.confidence is None else round(self.confidence, 4)
            )
        if self.type == FIGURE:
            d["image_path"] = self.image_path
        if self.type == CAPTION:
            d["attached_to"] = self.attached_to
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "PageElement":
        return cls(
            type=d["type"],
            box=tuple(d["box"]),
            order=d.get("order", -1),
            text=d.get("text"),
            image_path=d.get("image_path"),
            confidence=d.get("confidence"),
            attached_to=d.get("attached_to"),
        )


@dataclass
class Document:
    """1ページ分の解析結果。elements は読み順に整列済みであること。"""

    source: str
    engine: str
    elements: list[PageElement] = field(default_factory=list)
    started_at: str = ""
    elapsed_sec: float = 0.0
    deskew_angle: float = 0.0
    tool_version: str = __version__
    error: str | None = None

    def page_confidence(self) -> float | None:
        """文字数で重み付けした text/caption 要素 confidence の平均。"""
        pairs = [
            (len(e.text), e.confidence)
            for e in self.elements
            if e.confidence is not None and e.text
        ]
        if not pairs:
            return None
        total = sum(n for n, _ in pairs)
        return round(sum(n * c for n, c in pairs) / max(total, 1), 4)

    def plain_text(self) -> str:
        """プレーンテキスト派生。1列=1行、図は [図] プレースホルダ。"""
        lines: list[str] = []
        for e in self.elements:
            if e.type == TEXT and e.text:
                lines.append(e.text)
            elif e.type == FIGURE:
                lines.append("[図]")
            elif e.type == CAPTION and e.text:
                lines.append(e.text)
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "engine": self.engine,
            "tool_version": self.tool_version,
            "started_at": self.started_at,
            "elapsed_sec": round(self.elapsed_sec, 3),
            "deskew_angle": round(self.deskew_angle, 3),
            "confidence": self.page_confidence(),
            "text": self.plain_text(),
            "elements": [e.to_dict() for e in self.elements],
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Document":
        return cls(
            source=d.get("source", ""),
            engine=d.get("engine", ""),
            elements=[PageElement.from_dict(e) for e in d.get("elements", [])],
            started_at=d.get("started_at", ""),
            elapsed_sec=d.get("elapsed_sec", 0.0),
            deskew_angle=d.get("deskew_angle", 0.0),
            tool_version=d.get("tool_version", __version__),
            error=d.get("error"),
        )
