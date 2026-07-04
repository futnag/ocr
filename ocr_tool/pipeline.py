"""統括パイプライン。

流れ: 読込 → 前処理 → 領域分類 → (text_block: 列分割→認識) /
(figure: 切り出し保存) / (caption: 認識) → 要素整列(order) → Document。

エンジンは OCREngine 抽象クラス経由でのみ扱う。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import cv2
from PIL import Image

from ocr_tool import layout, postprocess, preprocess
from ocr_tool.document import CAPTION, FIGURE, TEXT, Document, PageElement
from ocr_tool.engines.base import OCREngine
from ocr_tool.postprocess import ElementSkeleton


@dataclass
class PipelineOptions:
    deskew: bool = False
    # manga-ocr は縦長すぎる画像で精度が崩壊するため、列を空白ギャップで
    # 分割して認識する。実測では 8-10 文字が最も安定（stage1 検証）。
    max_chars_per_chunk: int = 10
    white_pad: int = 8  # チャンク切り出し後に付ける白余白(px)
    overlay_path: Path | None = None  # 指定時は領域分類オーバーレイを保存
    figure_dir: Path | None = None  # 図の切り出し画像の保存先
    figure_stem: str = "page"  # 図ファイル名の接頭辞（通常は入力画像のstem）


def analyze_page(
    page: preprocess.PreprocessedPage,
) -> tuple[int, layout.PageRegions, list[ElementSkeleton]]:
    """前処理済みページを領域分類し、読み順に整列した要素骨格を返す。

    認識は行わない（--layout-only とフル処理の共通部分）。
    """
    cleaned = layout.remove_border_components(page.binary)
    char_size = layout.estimate_char_size(cleaned)
    regions = layout.classify_regions(cleaned, char_size)
    col_boxes = layout.detect_columns(regions.text_binary, char_size=char_size)

    items = [ElementSkeleton(TEXT, b) for b in col_boxes]
    for fi, fb in enumerate(regions.figures):
        items.append(ElementSkeleton(FIGURE, fb, ref=fi))
    for cb, fi in regions.captions:
        items.append(ElementSkeleton(CAPTION, cb, ref=fi))

    return char_size, regions, postprocess.order_elements(items)


def _white_padded(crop, pad: int):
    return cv2.copyMakeBorder(
        crop, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255
    )


def _recognize_column(
    page: preprocess.PreprocessedPage,
    box: layout.ColumnBox,
    char_size: int,
    engine: OCREngine,
    options: PipelineOptions,
) -> tuple[str, float | None]:
    """1列をチャンクに分割して認識し、結合したテキストと信頼度を返す。"""
    chunks = layout.split_column(
        page.binary, box, char_size, max_chars=options.max_chars_per_chunk
    )
    texts: list[str] = []
    conf_pairs: list[tuple[int, float]] = []
    for chunk in chunks:
        crop = page.gray[chunk.y : chunk.y2, chunk.x : chunk.x2]
        # 隣接チャンクの文字断片を拾わないよう、はみ出しクロップではなく
        # 正確に切ってから白余白を付ける（境界の誤読・重複を防ぐ）
        result = engine.recognize(
            Image.fromarray(_white_padded(crop, options.white_pad))
        )
        chunk_text = postprocess.clean_column_text(result.text)
        texts.append(chunk_text)
        if result.confidence is not None and chunk_text:
            conf_pairs.append((len(chunk_text), result.confidence))
    text = "".join(texts)
    total = sum(n for n, _ in conf_pairs)
    conf = sum(n * c for n, c in conf_pairs) / total if total else None
    return text, conf


def _recognize_caption(
    page: preprocess.PreprocessedPage,
    box: layout.ColumnBox,
    char_size: int,
    engine: OCREngine,
    options: PipelineOptions,
) -> tuple[str, float | None]:
    """キャプション（横書き）を認識する。

    manga-ocr は複数行の横書きブロックをまとめて渡すと乱れるため、
    水平射影で行に分割して1行ずつ認識し、連結する。
    チェーン検出の取りこぼしで縁の文字が box から欠けることがあるため、
    実画像方向にも少し広げてから切り出す。
    """
    pad = int(layout.CAPTION_CROP_PAD * char_size)
    img_h, img_w = page.gray.shape
    x1, y1 = max(0, box.x - pad), max(0, box.y - pad)
    x2, y2 = min(img_w, box.x2 + pad), min(img_h, box.y2 + pad)

    strip = page.binary[y1:y2, x1:x2]
    proj = strip.sum(axis=1)
    runs = layout._ink_runs(proj > 0)
    # 行内の小さな切れ目（濁点など）を跨いで行にまとめる
    lines: list[tuple[int, int]] = []
    for r0, r1 in runs:
        if lines and r0 - lines[-1][1] <= 0.3 * char_size:
            lines[-1] = (lines[-1][0], r1)
        else:
            lines.append((r0, r1))
    if not lines:
        lines = [(0, y2 - y1)]

    texts: list[str] = []
    conf_pairs: list[tuple[int, float]] = []
    for r0, r1 in lines:
        crop = page.gray[y1 + r0 : y1 + r1, x1:x2]
        result = engine.recognize(
            Image.fromarray(_white_padded(crop, options.white_pad))
        )
        line_text = postprocess.clean_column_text(result.text)
        texts.append(line_text)
        if result.confidence is not None and line_text:
            conf_pairs.append((len(line_text), result.confidence))
    text = "".join(texts)
    total = sum(n for n, _ in conf_pairs)
    conf = sum(n * c for n, c in conf_pairs) / total if total else None
    return text, conf


def _save_figure(
    page: preprocess.PreprocessedPage,
    box: layout.ColumnBox,
    figure_mask,
    char_size: int,
    options: PipelineOptions,
    figure_no: int,
) -> str | None:
    """図を元画像（カラー）から切り出して保存し、相対パス（ファイル名）を返す。

    斜めに伸びた図の bbox には隣の本文列が入り込むことがあるため、
    bbox 全体をそのまま切り出さず、図の画素マスク（少し膨張させて
    アンチエイリアスの縁を含める）以外は白で塗って本文の写り込みを防ぐ。
    """
    if options.figure_dir is None:
        return None
    pad = int(layout.FIGURE_CROP_PAD * char_size)
    img_h, img_w = page.color.shape[:2]
    x1 = max(0, box.x - pad)
    y1 = max(0, box.y - pad)
    x2 = min(img_w, box.x2 + pad)
    y2 = min(img_h, box.y2 + pad)
    crop = page.color[y1:y2, x1:x2].copy()
    if figure_mask is not None:
        mask = figure_mask[y1:y2, x1:x2]
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.dilate(mask, kernel)
        crop[mask == 0] = (255, 255, 255)
    filename = f"{options.figure_stem}_figure{figure_no:02d}.png"
    options.figure_dir.mkdir(parents=True, exist_ok=True)
    preprocess.imwrite_unicode(options.figure_dir / filename, crop)
    return filename


def process_image(
    image_path: str | Path,
    engine: OCREngine,
    options: PipelineOptions | None = None,
) -> Document:
    """1枚の画像を処理して Document を返す。"""
    options = options or PipelineOptions()
    started_at = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    t0 = time.perf_counter()

    page = preprocess.prepare(image_path, deskew=options.deskew)
    char_size, regions, ordered = analyze_page(page)

    if options.overlay_path is not None:
        layout.save_classification_overlay(
            page.gray,
            [(s.kind, s.box) for s in ordered],
            options.overlay_path,
        )

    # figure の ref → 読み順(order) の対応（caption の attached_to 用）
    figure_orders = {
        s.ref: i for i, s in enumerate(ordered) if s.kind == FIGURE
    }

    elements: list[PageElement] = []
    figure_no = 0
    for i, skel in enumerate(ordered):
        if skel.kind == TEXT:
            text, conf = _recognize_column(page, skel.box, char_size, engine, options)
            elements.append(
                PageElement(
                    type=TEXT,
                    box=skel.box.as_tuple(),
                    order=i,
                    text=text,
                    confidence=conf,
                )
            )
        elif skel.kind == FIGURE:
            figure_no += 1
            image_rel = _save_figure(
                page, skel.box, regions.figure_mask, char_size, options, figure_no
            )
            elements.append(
                PageElement(
                    type=FIGURE,
                    box=skel.box.as_tuple(),
                    order=i,
                    image_path=image_rel,
                )
            )
        else:  # caption
            text, conf = _recognize_caption(page, skel.box, char_size, engine, options)
            elements.append(
                PageElement(
                    type=CAPTION,
                    box=skel.box.as_tuple(),
                    order=i,
                    text=text,
                    confidence=conf,
                    attached_to=figure_orders.get(skel.ref),
                )
            )

    return Document(
        source=str(image_path),
        engine=engine.name,
        elements=elements,
        started_at=started_at,
        elapsed_sec=time.perf_counter() - t0,
        deskew_angle=page.deskew_angle,
    )
