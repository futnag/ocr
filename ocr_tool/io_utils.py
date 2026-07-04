"""入出力: ファイル探索・出力書き出し・レジューム・マニフェスト。

数百枚のバッチを想定し、1枚処理するごとに逐次書き出す。
JSONを正本とし、.md（主出力）と .txt はそこから派生させる。
書き出しは一時ファイル→os.replace のアトミック置換で行い、
途中クラッシュで壊れた出力が残らないようにする
（レジューム判定を安全にするため）。
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from ocr_tool.document import Document
from ocr_tool.writers import render_json, render_markdown, render_text

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def find_images(directory: str | Path) -> list[Path]:
    directory = Path(directory)
    files = [
        p
        for p in sorted(directory.iterdir())
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return files


def output_paths(image_path: Path, out_dir: Path | None) -> tuple[Path, Path, Path]:
    """入力画像に対応する (json, md, txt) の出力パスを返す。"""
    base = out_dir if out_dir is not None else image_path.parent
    stem = image_path.stem
    return base / f"{stem}.json", base / f"{stem}.md", base / f"{stem}.txt"


def is_done(image_path: Path, out_dir: Path | None) -> bool:
    """レジューム判定: 主出力の .md が既に存在すれば処理済みとみなす。"""
    _, md_path, _ = output_paths(image_path, out_dir)
    return md_path.exists()


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


def write_document(
    doc: Document, image_path: Path, out_dir: Path | None
) -> tuple[Path, Path, Path]:
    """Document を JSON（正本）・Markdown（主出力）・テキストで書き出す。

    レジューム判定は .md 基準なので、.md を最後に書く。
    """
    json_path, md_path, txt_path = output_paths(image_path, out_dir)
    _atomic_write_text(json_path, render_json(doc))
    _atomic_write_text(txt_path, render_text(doc))
    _atomic_write_text(md_path, render_markdown(doc))
    return json_path, md_path, txt_path


class ManifestWriter:
    """処理マニフェスト。1枚ごとに manifest.jsonl へ追記し（クラッシュ耐性）、
    終了時に manifest.json へ集計を書く。"""

    def __init__(self, out_dir: Path):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.out_dir / "manifest.jsonl"
        self.entries: list[dict] = []

    def add(self, entry: dict) -> None:
        self.entries.append(entry)
        with open(self.jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def finalize(self, meta: dict) -> Path:
        summary = {
            **meta,
            "total": len(self.entries),
            "ok": sum(1 for e in self.entries if e.get("status") == "ok"),
            "error": sum(1 for e in self.entries if e.get("status") == "error"),
            "skipped": sum(1 for e in self.entries if e.get("status") == "skipped"),
            "entries": self.entries,
        }
        path = self.out_dir / "manifest.json"
        _atomic_write_text(path, json.dumps(summary, ensure_ascii=False, indent=2))
        return path
