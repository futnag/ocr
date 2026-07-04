"""前処理: 読込・グレースケール化・二値化・（任意で）傾き補正。

レイアウト解析には二値画像（文字=255）を使い、認識にはグレースケール
画像から切り出した列画像をそのまま渡す（manga-ocr は生画像に近い方が
安定するため、認識用の crop には強い二値化をかけない）。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class PreprocessedPage:
    gray: np.ndarray  # 認識用グレースケール（傾き補正済み）
    binary: np.ndarray  # レイアウト解析用二値（文字=255, 背景=0）
    color: np.ndarray  # 元画像BGR（傾き補正済み）。挿絵の切り出しに使う
    deskew_angle: float  # 適用した回転角（度）。補正なしなら 0.0


def imread_unicode(path: str | Path) -> np.ndarray:
    """日本語などの非ASCIIパスでも読めるように np.fromfile 経由で読む。"""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"failed to decode image: {path}")
    return img


def imwrite_unicode(path: str | Path, img: np.ndarray) -> None:
    path = Path(path)
    ok, buf = cv2.imencode(path.suffix or ".png", img)
    if not ok:
        raise IOError(f"failed to encode image: {path}")
    buf.tofile(str(path))


def binarize(gray: np.ndarray) -> np.ndarray:
    """Otsu 二値化（文字=255）。背景白・文字黒の原稿を反転して返す。"""
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return binary


def estimate_skew_angle(binary: np.ndarray, max_angle: float = 5.0) -> float:
    """縦書きページの傾きを推定する（度）。

    確率的Hough変換で長い線分（列の並び・罫線・文字列の稜線）を拾い、
    垂直に近い線分の垂直からのずれの中央値を傾きとする。
    """
    h, w = binary.shape
    min_len = max(30, h // 8)
    lines = cv2.HoughLinesP(
        binary, 1, np.pi / 360, threshold=100, minLineLength=min_len, maxLineGap=5
    )
    if lines is None:
        return 0.0
    angles = []
    for x1, y1, x2, y2 in lines[:, 0]:
        dx, dy = x2 - x1, y2 - y1
        if abs(dy) < abs(dx):  # 水平寄りの線分は無視
            continue
        # 垂直からのずれ（反時計回りが正）
        angle = np.degrees(np.arctan2(dx, dy))
        if angle > 90:
            angle -= 180
        if abs(angle) <= max_angle:
            angles.append(angle)
    if not angles:
        return 0.0
    return float(np.median(angles))


def rotate(img: np.ndarray, angle: float, border_value: int = 255) -> np.ndarray:
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    # カラー画像でも余白が白になるようチャンネル数に合わせる
    fill = (border_value,) * (img.shape[2] if img.ndim == 3 else 1)
    return cv2.warpAffine(
        img, m, (w, h), flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT, borderValue=fill,
    )


def prepare(
    image_path: str | Path,
    deskew: bool = False,
    min_deskew_angle: float = 0.3,
) -> PreprocessedPage:
    """画像を読み込み、グレースケール・二値・（任意で）傾き補正を行う。"""
    bgr = imread_unicode(image_path)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    binary = binarize(gray)

    angle = 0.0
    if deskew:
        est = estimate_skew_angle(binary)
        if abs(est) >= min_deskew_angle:
            angle = est
            gray = rotate(gray, -angle, border_value=255)
            bgr = rotate(bgr, -angle, border_value=255)
            binary = binarize(gray)

    return PreprocessedPage(gray=gray, binary=binary, color=bgr, deskew_angle=angle)
