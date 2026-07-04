"""OCRエンジンの抽象インターフェース。

pipeline はこのインターフェースだけに依存し、個別エンジン実装
（manga-ocr 等）へのハードコード依存を持たない。
"""

from __future__ import annotations

import importlib
from abc import ABC, abstractmethod
from dataclasses import dataclass

from PIL import Image


@dataclass
class OCRResult:
    """1ブロック（1列）の認識結果。"""

    text: str
    confidence: float | None = None  # 0.0-1.0（エンジンが出せない場合は None）


class OCREngine(ABC):
    """OCRエンジンの抽象クラス。1ブロック画像 → OCRResult。"""

    name: str = "abstract"

    @abstractmethod
    def recognize(self, image: Image.Image) -> OCRResult:
        """1列（1ブロック）分の画像を認識する。"""


# エンジン名 → "モジュール:クラス"。遅延importで登録する
# （エンジンの依存ライブラリを使わない実行パスでは import しない）。
_ENGINE_REGISTRY: dict[str, str] = {
    "manga-ocr": "ocr_tool.engines.manga_ocr:MangaOcrEngine",
}


def available_engines() -> list[str]:
    return sorted(_ENGINE_REGISTRY)


def create_engine(name: str, **kwargs) -> OCREngine:
    """エンジン名からインスタンスを生成するファクトリ。"""
    try:
        spec = _ENGINE_REGISTRY[name]
    except KeyError:
        raise ValueError(
            f"unknown engine: {name!r} (available: {', '.join(available_engines())})"
        ) from None
    module_name, class_name = spec.split(":")
    module = importlib.import_module(module_name)
    cls = getattr(module, class_name)
    return cls(**kwargs)
