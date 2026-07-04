"""レイアウト解析: 領域分類（本文/挿絵/キャプション）と縦書き列の切り出し。

領域分類 (classify_regions):
  - 大きな連結成分（線画・図版）をシードに近接マージして figure 領域を作る
  - 横書きチェーン（後述）のうち図の近くにあるものを caption 領域とする
  - figure/caption の画素を除いた二値画像を本文列検出に渡す

列検出 (detect_columns):
  1. 画像縁に接する連結成分を除去（スキャン枠・ノイズ対策）
  2. 残った横書きチェーン（柱・奥付など）を画素マスク
  3. 縦方向モルフォロジー(close)で列内の文字を1つの塊に連結
  4. 連結成分のboxを取り、列らしい形状（縦長・幅≒1文字）だけ残す
  5. x範囲が重なるbox（段落字下げ等で分断された同一列）をマージ
  6. 幅広の塊（物理接触で融合した隣接列）をインク射影の谷で分割
  7. 幅の狭い塊（ルビ）を左隣の本文列にマージ
  8. 右→左の検出順は保証しない（読み順の確定は postprocess の責務）

返す box は元画像座標系の (x, y, w, h)。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ocr_tool.preprocess import imwrite_unicode

# --- 調整用しきい値 ---------------------------------------------------------
# 特記なき値は「文字サイズ（estimate_char_size の返す px）に対する倍率」。

# 列検出
NOISE_MAX_DIM = 0.25         # これ未満の成分はノイズとして無視
COLUMN_MAX_WIDTH = 3.0       # 列候補として許す最大幅
COLUMN_MIN_HEIGHT = 2.0      # 列の最小高さ
COLUMN_MIN_ASPECT = 1.8      # 列の最小縦横比 (h/w)
CLOSE_KERNEL_HEIGHT = 1.8    # 縦closeのカーネル高さ
MERGE_MAX_VGAP = 2.5         # 同一列とみなす縦方向ギャップの上限
MERGE_MAX_WIDTH = 1.8        # x重複マージに参加できる箱の最大幅
WIDE_SPLIT_RATIO = 1.6       # 中央値幅の何倍を超えたら融合列として分割を試みるか
WIDE_SPLIT_VALLEY_INK = 0.02 # 分割谷とみなすインク量（×箱の高さ）
RUBY_MAX_WIDTH = 0.6         # ルビとみなす幅（×本文列幅の中央値）
RUBY_MAX_GAP = 0.8           # ルビと本文列の最大水平ギャップ
TRIM_REF_PERCENTILE = 75     # 版面上端の参照パーセンタイル（融着は上方向なので高め）
TRIM_PROTRUSION = 1.5        # これ以上、参照上端より上に突き出た列頭は切り落とす

# 横書きテキスト（柱・キャプション・奥付）のチェーン検出
HORIZ_COMP_MAX_H = 2.5       # チェーン構成成分の最大高さ
HORIZ_COMP_MAX_W = 3.0       # チェーン構成成分の最大幅
HORIZ_CHAIN_GAP = 0.35       # 右隣とみなす最大水平ギャップ
HORIZ_CHAIN_MIN_LEN = 4      # 横書き行とみなす最小成分数
HORIZ_CHAIN_MIN_SPAN = 3.0   # 横書き行とみなす最小水平スパン

# 挿絵（図）の分類
FIGURE_SEED_MIN_DIM = 3.0    # 図のシードとみなす成分の最小「短辺」長。
                             # 短辺で判定するのは、本文中の絵文字が縦に連なった
                             # 細長い成分（列状）を図と誤認しないため
FIGURE_MERGE_GAP = 1.5       # シード同士をひとつの図に統合する最大距離
FIGURE_ABSORB_GAP = 0.6      # 図の周辺成分（図中ラベル等）を取り込む最大距離
FIGURE_ABSORB_ROUNDS = 3     # 取り込みの反復回数
FIGURE_CROP_PAD = 0.4        # 図の切り出し余白

# キャプションの分類
CAPTION_ATTACH_DIST = 4.0    # 図に付随するとみなす図との最大距離
CAPTION_LINE_GAP = 2.0       # 複数行・分断キャプションを1領域に束ねる距離の上限
CAPTION_CROP_PAD = 0.6       # キャプション認識時の切り出し余白


@dataclass
class ColumnBox:
    x: int
    y: int
    w: int
    h: int

    @property
    def x2(self) -> int:
        return self.x + self.w

    @property
    def y2(self) -> int:
        return self.y + self.h

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        return self.y + self.h / 2

    def union(self, other: "ColumnBox") -> "ColumnBox":
        x = min(self.x, other.x)
        y = min(self.y, other.y)
        return ColumnBox(x, y, max(self.x2, other.x2) - x, max(self.y2, other.y2) - y)

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.w, self.h)


def remove_border_components(binary: np.ndarray, margin: int = 3) -> np.ndarray:
    """画像縁に接する連結成分（スキャン枠・綴じ影など）を除去する。"""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    h, w = binary.shape
    border_ids = [
        i
        for i in range(1, n)
        if stats[i, cv2.CC_STAT_LEFT] <= margin
        or stats[i, cv2.CC_STAT_TOP] <= margin
        or stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] >= w - margin
        or stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] >= h - margin
    ]
    if not border_ids:
        return binary
    out = binary.copy()
    out[np.isin(labels, border_ids)] = 0
    return out


def _find_horizontal_chains(
    comps: list[tuple[int, ColumnBox]], char_size: int
) -> list[list[tuple[int, ColumnBox]]]:
    """横書きテキスト行を成す成分チェーンを検出する。

    「y位置を揃えて HORIZ_CHAIN_MIN_LEN 個以上、極小ギャップで横に連なり、
    HORIZ_CHAIN_MIN_SPAN 文字幅以上に伸びる」成分列だけを返す。
    漢字の偏旁や濁点の分裂は2〜3個・1文字幅強なので誤爆しない。
    縦書き本文の隣接列は列間ギャップ（通常0.4文字以上）で連ならない。
    """
    if len(comps) < HORIZ_CHAIN_MIN_LEN:
        return []
    max_gap = HORIZ_CHAIN_GAP * char_size
    order = sorted(range(len(comps)), key=lambda k: comps[k][1].x)

    # 各成分の「右隣」を探す: xがほぼ重ならず極小ギャップで続き、yが揃うもの。
    # 縦書き本文では同列の文字は x が重なり（リンクせず）、隣列とは列間
    # ギャップで離れる（リンクせず）ため、横書き行だけが数珠つなぎになる。
    next_link = [-1] * len(comps)
    has_incoming = [False] * len(comps)
    for pos, k in enumerate(order):
        b = comps[k][1]
        best = None
        for k2 in order[pos + 1 :]:
            c = comps[k2][1]
            if c.x - b.x2 > max_gap:
                break
            if c.x < b.x + 0.5 * b.w:
                continue  # xが大きく重なる = 同じ列の別の文字
            v_overlap = min(b.y2, c.y2) - max(b.y, c.y)
            if abs(b.cy - c.cy) <= 0.5 * char_size and v_overlap > 0:
                if best is None or comps[best][1].x > c.x:
                    best = k2
        if best is not None:
            next_link[k] = best
            has_incoming[best] = True

    chains: list[list[tuple[int, ColumnBox]]] = []
    for k in range(len(comps)):
        if has_incoming[k] or next_link[k] < 0:
            continue
        chain = [k]
        cur = k
        while next_link[cur] >= 0:
            cur = next_link[cur]
            chain.append(cur)
        span = max(comps[i][1].x2 for i in chain) - min(comps[i][1].x for i in chain)
        if len(chain) >= HORIZ_CHAIN_MIN_LEN and span >= HORIZ_CHAIN_MIN_SPAN * char_size:
            chains.append([comps[i] for i in chain])
    return chains


def _char_like_components(
    stats: np.ndarray, n: int, char_size: int
) -> list[tuple[int, ColumnBox]]:
    """横書きチェーンの構成要素になりうる文字サイズ程度の成分を集める。"""
    comps = []
    for i in range(1, n):
        x, y, w, h = (int(v) for v in stats[i, :4])
        if (
            h <= HORIZ_COMP_MAX_H * char_size
            and w <= HORIZ_COMP_MAX_W * char_size
            and max(w, h) >= 3
        ):
            comps.append((i, ColumnBox(x, y, w, h)))
    return comps


def _mask_horizontal_text(binary: np.ndarray, char_size: int) -> np.ndarray:
    """横書きテキスト（柱・奥付など）の画素を二値画像から除去する。

    縦closeの前に呼ぶこと。横書き行が本文列の直上にあると、close の段階で
    列の頭に融着したり、列とルビを水平に橋渡しして幅広の塊を作ったりして、
    box レベルでは修復できなくなる。
    （図に付随するキャプションは classify_regions が先に取り除いている。）
    """
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    comps = _char_like_components(stats, n, char_size)
    chains = _find_horizontal_chains(comps, char_size)
    drop_ids = [i for chain in chains for i, _ in chain]
    if not drop_ids:
        return binary
    out = binary.copy()
    out[np.isin(labels, drop_ids)] = 0
    return out


@dataclass
class PageRegions:
    """領域分類の結果。captions は (box, 対応するfigureのインデックス)。

    figure_mask は図に属する画素のマスク（文字=255）。挿絵は斜め・L字に
    伸びることがあり bbox の空白部分に本文が流れ込むため、切り出しは
    bbox ではなくこのマスクで行う。
    """

    figures: list[ColumnBox] = field(default_factory=list)
    captions: list[tuple[ColumnBox, int]] = field(default_factory=list)
    text_binary: np.ndarray | None = None  # figure/caption 画素を除去した二値
    figure_mask: np.ndarray | None = None  # 図に属する画素（255）


def _merge_intersecting_boxes(boxes: list[ColumnBox], gap: float) -> list[ColumnBox]:
    """互いの距離が gap 以下の box を union で統合する（不動点まで反復）。"""
    boxes = list(boxes)
    changed = True
    while changed:
        changed = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                if (
                    a.x - gap <= b.x2
                    and b.x - gap <= a.x2
                    and a.y - gap <= b.y2
                    and b.y - gap <= a.y2
                ):
                    boxes[i] = a.union(b)
                    del boxes[j]
                    changed = True
                    break
            if changed:
                break
    return boxes


def classify_regions(binary: np.ndarray, char_size: int) -> PageRegions:
    """ページを figure / caption / 本文（残り）に分類する。

    - figure: 文字よりはるかに大きい連結成分（線画・図版）をシードに、
      近接するシード同士を統合し、図中のラベル等の小成分を取り込む。
    - caption: 横書きチェーンのうち図の近くにあるもの。図のy範囲と
      重なるチェーン（図の右側の数値ラベル等）は図に取り込む。
    - text_binary: figure/caption に属する画素を除去した二値画像。
      本文の列検出はこれに対して行う。
    """
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    all_boxes = {
        i: ColumnBox(*(int(v) for v in stats[i, :4])) for i in range(1, n)
    }

    # 短辺で判定する: 本文中の絵文字が縦に連なった列状の成分を図と誤認しない
    seed_min = FIGURE_SEED_MIN_DIM * char_size
    seed_items = [(i, b) for i, b in all_boxes.items() if min(b.w, b.h) >= seed_min]
    if not seed_items:
        return PageRegions(text_binary=binary)

    figure_ids: set[int] = {i for i, _ in seed_items}
    figures = _merge_intersecting_boxes(
        [b for _, b in seed_items], FIGURE_MERGE_GAP * char_size
    )

    # 横書きチェーンを検出し、図のy範囲内のもの（図中の数値ラベル等）は
    # 図に取り込む。それ以外はキャプション候補行として残す。
    comps = _char_like_components(stats, n, char_size)
    chains = _find_horizontal_chains(comps, char_size)
    caption_lines: list[tuple[ColumnBox, list[int]]] = []
    for chain in chains:
        ids = [i for i, _ in chain]
        box = chain[0][1]
        for _, b in chain[1:]:
            box = box.union(b)
        near = _nearest_figure(box, figures, char_size)
        if near is not None:
            fig = figures[near]
            y_overlap = min(box.y2, fig.y2) - max(box.y, fig.y)
            if y_overlap >= 0.5 * box.h:
                figures[near] = fig.union(box)
                figure_ids.update(ids)
                continue
        caption_lines.append((box, ids))

    # キャプション候補行を先に近接グループ化する（複数行キャプションや、
    # チェーンの取りこぼしで分断された1行を束ねる）。
    groups = _group_boxes_with_ids(caption_lines, CAPTION_LINE_GAP * char_size)
    group_ids: set[int] = {i for _, ids in groups for i in ids}

    # 図中ラベル（A・B・Cなど）やサイコロの目のような内部成分を取り込む
    figure_ids = _absorb_into_figures(
        all_boxes, figures, figure_ids, group_ids, char_size
    )
    for i in figure_ids:
        near = _nearest_figure(all_boxes[i], figures, char_size)
        if near is not None:
            figures[near] = figures[near].union(all_boxes[i])
    figures = _merge_intersecting_boxes(figures, FIGURE_MERGE_GAP * char_size)

    # 図が確定してから、キャプショングループを最寄りの図に紐付ける。
    # グループ単位で判定するので、2行目が図から遠くても1行目と同じ
    # グループなら一緒にキャプションになる。どの図にも近くないグループは
    # 柱・奥付など → detect_columns 側のマスクに任せる。
    captions: list[tuple[ColumnBox, int]] = []
    caption_id_set: set[int] = set()
    for box, ids in groups:
        near = _nearest_figure(box, figures, char_size)
        if near is None:
            continue
        captions.append((box, near))
        caption_id_set.update(ids)
    caption_all_ids = list(caption_id_set)

    # figure/caption に属する画素を成分ID単位で除去した二値画像を作る。
    # bbox の矩形塗りにしないこと: 斜めに伸びた図の bbox には本文列が
    # 流れ込んでいることがあり、矩形で消すと本文が失われる。
    drop = list(figure_ids) + caption_all_ids
    text_binary = binary.copy()
    figure_mask = np.zeros_like(binary)
    if drop:
        text_binary[np.isin(labels, drop)] = 0
    if figure_ids:
        figure_mask[np.isin(labels, list(figure_ids))] = 255
        # 輪郭に囲まれた内部（サイコロの目・白地の領域）もマスクに含める。
        # 図の切り出しで内部の要素が白抜きで消えないようにするため。
        figure_mask = _fill_mask_holes(figure_mask)
        # 穴埋めで図の内側に入った本文画素があっても消してはいけないので、
        # text_binary への反映は成分ID単位のまま（上のdrop）とする。

    return PageRegions(
        figures=figures,
        captions=captions,
        text_binary=text_binary,
        figure_mask=figure_mask,
    )


def _fill_mask_holes(mask: np.ndarray) -> np.ndarray:
    """マスクの外側から flood fill し、届かなかった領域（穴）を塗りつぶす。"""
    h, w = mask.shape
    flood = mask.copy()
    ff_mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flood, ff_mask, (0, 0), 255)
    holes = cv2.bitwise_not(flood)  # 外側から届かない = 囲まれた穴
    return cv2.bitwise_or(mask, holes)


def _absorb_into_figures(
    all_boxes: dict[int, ColumnBox],
    figures: list[ColumnBox],
    figure_ids: set[int],
    protected_ids: set[int],
    char_size: int,
) -> set[int]:
    """図のbbox内側にある小成分（図中ラベル・サイコロの目など）を図に取り込む。

    縦に隣接する文字を持つ成分は本文列の一部とみなして取り込まない
    （斜めに伸びた図の bbox に本文列が流れ込むレイアウトでも本文を
    侵食しないための保険）。
    """
    figure_ids = set(figure_ids)
    gap = max(2, int(FIGURE_ABSORB_GAP * char_size))
    char_boxes = [
        (i, b)
        for i, b in all_boxes.items()
        if max(b.w, b.h) <= 2.5 * char_size
    ]

    def is_column_member(i: int, b: ColumnBox) -> bool:
        for j, c in char_boxes:
            if j == i:
                continue
            x_ov = min(b.x2, c.x2) - max(b.x, c.x)
            if x_ov < 0.5 * min(b.w, c.w):
                continue
            v_gap = max(b.y, c.y) - min(b.y2, c.y2)
            if v_gap <= 0.8 * char_size:
                return True
        return False

    for i, b in char_boxes:
        if i in figure_ids or i in protected_ids:
            continue
        inside = any(
            f.x - gap <= b.cx <= f.x2 + gap and f.y - gap <= b.cy <= f.y2 + gap
            for f in figures
        )
        if not inside:
            continue
        if is_column_member(i, b):
            continue  # 本文列の一部（図のbbox内に本文が流れ込むレイアウト対策）
        figure_ids.add(i)
    return figure_ids


def _group_boxes_with_ids(
    items: list[tuple[ColumnBox, list[int]]], gap: float
) -> list[tuple[ColumnBox, list[int]]]:
    """距離 gap 以下の (box, ids) 同士を union で束ねる（不動点まで反復）。"""
    items = [(b, list(ids)) for b, ids in items]
    changed = True
    while changed:
        changed = False
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                a, b = items[i][0], items[j][0]
                if (
                    a.x - gap <= b.x2
                    and b.x - gap <= a.x2
                    and a.y - gap <= b.y2
                    and b.y - gap <= a.y2
                ):
                    items[i] = (a.union(b), items[i][1] + items[j][1])
                    del items[j]
                    changed = True
                    break
            if changed:
                break
    return items


def _nearest_figure(
    box: ColumnBox, figures: list[ColumnBox], char_size: int
) -> int | None:
    """box から CAPTION_ATTACH_DIST 以内にある最も近い図のインデックス。"""
    best = None
    best_dist = CAPTION_ATTACH_DIST * char_size
    for i, fig in enumerate(figures):
        dx = max(fig.x - box.x2, box.x - fig.x2, 0)
        dy = max(fig.y - box.y2, box.y - fig.y2, 0)
        dist = max(dx, dy)
        if dist <= best_dist:
            best_dist = dist
            best = i
    return best


def estimate_char_size(binary: np.ndarray) -> int:
    """連結成分の寸法から文字サイズ（1文字の一辺, px）を推定する。"""
    n, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n <= 1:
        return 20
    dims = np.maximum(stats[1:, cv2.CC_STAT_WIDTH], stats[1:, cv2.CC_STAT_HEIGHT])
    dims = dims[dims >= 4]  # ごみを除外
    if len(dims) == 0:
        return 20
    # 漢字は部首単位に分かれることがあるため中央値より上寄りの分位点を使う
    size = int(np.percentile(dims, 80))
    return int(np.clip(size, 8, 120))


def _merge_overlapping_columns(
    boxes: list[ColumnBox],
    char_size: int,
    max_gap_ratio: float = MERGE_MAX_VGAP,
    max_width_ratio: float = MERGE_MAX_WIDTH,
) -> list[ColumnBox]:
    """x範囲の重なる列候補をマージする（段落字下げ・離れた見出し文字など）。

    縦方向の隙間が max_gap_ratio × 文字サイズ を超える場合はマージしない
    （欄外のノンブル等を本文列に取り込まないため）。
    幅が max_width_ratio × 文字サイズ を超える箱は「1列の断片」では
    ないため参加させない（本文中の挿絵・記号が複数列にx重複すると、
    それを橋渡しにして隣り合う列同士が連結されてしまう）。
    """
    boxes = list(boxes)
    max_gap = max_gap_ratio * char_size
    max_w = max_width_ratio * char_size
    changed = True
    while changed:
        changed = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                if a.w > max_w or b.w > max_w:
                    continue
                overlap = min(a.x2, b.x2) - max(a.x, b.x)
                if overlap < 0.5 * min(a.w, b.w):
                    continue
                v_gap = max(a.y, b.y) - min(a.y2, b.y2)  # 負なら縦にも重なる
                if v_gap > max_gap:
                    continue
                boxes[i] = a.union(b)
                del boxes[j]
                changed = True
                break
            if changed:
                break
    return boxes


def _merge_ruby_columns(
    boxes: list[ColumnBox], char_size: int
) -> list[ColumnBox]:
    """幅の狭い塊（ルビ）を、そのすぐ左にある本文列にマージする。

    縦書きのルビは親文字列の右脇に付くため、
    「狭い box の左隣・水平ギャップ小・縦に重なる」本文列を探して統合する。
    """
    if len(boxes) < 2:
        return boxes
    main_widths = [b.w for b in boxes if b.h >= 4 * char_size]
    if not main_widths:
        return boxes
    median_w = float(np.median(main_widths))

    main = [b for b in boxes if b.w >= RUBY_MAX_WIDTH * median_w]
    narrow = [b for b in boxes if b.w < RUBY_MAX_WIDTH * median_w]
    if not narrow or not main:
        return boxes

    result = list(main)
    for r in narrow:
        host_idx = None
        best_gap = RUBY_MAX_GAP * char_size  # これより離れていたらルビとみなさない
        for i, m in enumerate(result):
            gap = r.x - m.x2  # ルビは本文列の右側
            v_overlap = min(r.y2, m.y2) - max(r.y, m.y)
            if -0.3 * char_size <= gap <= best_gap and v_overlap > 0.5 * r.h:
                best_gap = gap
                host_idx = i
        if host_idx is not None:
            result[host_idx] = result[host_idx].union(r)
        else:
            result.append(r)  # ルビと確信できないものは独立列として残す
    return result


def _drop_caption_debris(
    boxes: list[ColumnBox],
    char_size: int,
    max_height_ratio: float = 5.0,
    max_gap_ratio: float = 0.35,
) -> list[ColumnBox]:
    """横書きテキスト（キャプション・奥付など）の断片を除去する。

    横書きの行は縦モルフォロジーで文字ごとの細い偽列に分断される。
    その特徴は「背が低い箱が極小の水平ギャップでy位置を揃えて密着して
    並ぶ」こと。本文の縦列はギャップが文字幅の4割以上空くため誤爆しない。
    密着ペアとして連結した短い箱をまとめて落とす。
    """
    short_idx = [i for i, b in enumerate(boxes) if b.h <= max_height_ratio * char_size]
    if len(short_idx) < 3:
        return boxes
    max_gap = max_gap_ratio * char_size

    # 背の低い箱を y中心の近さ（1文字以内）で帯（バンド）にクラスタする
    bands: list[list[int]] = []
    for i in sorted(short_idx, key=lambda i: boxes[i].cy):
        if bands and boxes[i].cy - boxes[bands[-1][-1]].cy <= 1.0 * char_size:
            bands[-1].append(i)
        else:
            bands.append([i])

    drop: set[int] = set()
    for band in bands:
        if len(band) < 3:
            continue
        # 帯内を「密着チェーン」（水平ギャップ≤文字幅の1/3で連結）に分ける
        members = sorted(band, key=lambda i: boxes[i].x)
        chains: list[list[int]] = [[members[0]]]
        tight_pairs = 0
        for a, b in zip(members, members[1:]):
            if boxes[b].x - boxes[a].x2 <= max_gap:
                chains[-1].append(b)
                tight_pairs += 1
            else:
                chains.append([b])
        # ルールA: 3箱以上が横に2.5文字幅以上密着して並ぶ → 横書き行の断片。
        # 濁点や偏旁の分裂は2箱・スパン1文字強なので誤爆しない。
        for chain in chains:
            span = max(boxes[i].x2 for i in chain) - min(boxes[i].x for i in chain)
            if len(chain) >= 3 and span >= 2.5 * char_size:
                drop.update(chain)
        # ルールB: 帯そのものが大所帯かつ密着ペアが複数 → 奥付などの
        # 横書きブロック。帯ごと落とす。
        if len(band) >= 6 and tight_pairs >= 2:
            drop.update(band)
    return [b for i, b in enumerate(boxes) if i not in drop]


def _split_wide_columns(
    boxes: list[ColumnBox],
    binary: np.ndarray,
    char_size: int,
    width_ratio: float = WIDE_SPLIT_RATIO,
) -> list[ColumnBox]:
    """隣接列が物理的に接触して1つの塊になったものを、インク射影の谷で割る。

    文字のはみ出しや飾り（例: 本文中のサイコロ絵文字）が隣の列に触れると、
    連結成分の段階で2列が1箱になる。中央値幅より明らかに広い箱について、
    内部の縦射影（x方向のインク量）がほぼゼロになる谷を探して分割する。
    """
    ref = [b.w for b in boxes if b.h >= 4 * char_size]
    if not ref:
        return boxes
    med_w = float(np.median(ref))

    result: list[ColumnBox] = []
    queue = list(boxes)
    while queue:
        box = queue.pop()
        if box.w <= width_ratio * med_w:
            result.append(box)
            continue
        strip = binary[box.y : box.y2, box.x : box.x2]
        col_ink = (strip > 0).sum(axis=0)
        lo, hi = int(0.25 * box.w), int(0.75 * box.w) + 1
        window = col_ink[lo:hi]
        valley = int(window.min())
        if valley > WIDE_SPLIT_VALLEY_INK * box.h:
            result.append(box)  # 明確な谷がない → 本当に幅広の1列とみなす
            continue
        split = lo + int(window.argmin())
        for piece in (
            ColumnBox(box.x, box.y, split, box.h),
            ColumnBox(box.x + split, box.y, box.w - split, box.h),
        ):
            tightened = _tighten_to_ink(piece, binary)
            if tightened is not None:
                queue.append(tightened)
    return result


def _tighten_to_ink(box: ColumnBox, binary: np.ndarray) -> ColumnBox | None:
    """box をその中のインクのバウンディングボックスへ縮める。インクが無ければ None。"""
    strip = binary[box.y : box.y2, box.x : box.x2]
    ys, xs = np.nonzero(strip)
    if len(xs) == 0:
        return None
    return ColumnBox(
        box.x + int(xs.min()),
        box.y + int(ys.min()),
        int(xs.max() - xs.min() + 1),
        int(ys.max() - ys.min() + 1),
    )


def _trim_tops_to_block(
    boxes: list[ColumnBox],
    binary: np.ndarray,
    char_size: int,
    k_neighbors: int = 10,
) -> list[ColumnBox]:
    """近傍列の上端より不自然に上へ突き出た列頭を切り落とす。

    日本語書籍の版面では本文列の上端は揃う。上端より上にあるインクは
    キャプション・表などが縦closeで本文列に融着したものなので、
    参照上端付近の空白ギャップで切り離す。参照上端は近傍列の中央値
    （見開きでページごとに版面が違っても局所参照なら破綻しない）。
    """
    tall = [b for b in boxes if b.h >= 8 * char_size]
    if len(tall) < 3:
        return boxes

    result = []
    for box in boxes:
        others = sorted(
            (t for t in tall if t is not box), key=lambda t: abs(t.cx - box.cx)
        )[:k_neighbors]
        if not others:
            result.append(box)
            continue
        # 融着した列頭は常に上（yが小さい）方向へ突き出るため、
        # 汚染に対して下側に頑健な上位パーセンタイルを参照上端とする
        ref_top = float(np.percentile([t.y for t in others], TRIM_REF_PERCENTILE))

        if box.y2 <= ref_top:
            continue  # 全体が版面上端より上 → キャプション残骸として除去
        if box.y >= ref_top - TRIM_PROTRUSION * char_size:
            result.append(box)
            continue

        # 列頭から参照上端+1文字の範囲で、参照上端に最も近い空白ギャップを探す
        search_end = min(int(ref_top + char_size), box.y2)
        strip = binary[box.y : search_end, box.x : box.x2]
        proj = strip.sum(axis=1)
        gaps = _ink_runs(proj == 0)
        gaps = [(g0, g1) for g0, g1 in gaps if g1 - g0 >= 0.3 * char_size]
        if not gaps:
            result.append(box)  # 切れる空白がない場合は手を付けない
            continue
        g0, g1 = min(gaps, key=lambda g: abs((box.y + (g[0] + g[1]) / 2) - ref_top))
        new_top = box.y + (g0 + g1) // 2
        result.append(ColumnBox(box.x, int(new_top), box.w, box.y2 - int(new_top)))
    return result


def detect_columns(
    binary: np.ndarray,
    char_size: int | None = None,
    min_height_ratio: float = COLUMN_MIN_HEIGHT,
    min_aspect: float = COLUMN_MIN_ASPECT,
    max_width_ratio: float = COLUMN_MAX_WIDTH,
) -> list[ColumnBox]:
    """二値画像（文字=255）から縦書きの列boxを検出する。

    挿絵を含むページでは classify_regions の text_binary を渡すこと。
    返り値の順序は不定。読み順への整列は postprocess.sort_reading_order で行う。
    """
    cleaned = remove_border_components(binary)
    if char_size is None:
        char_size = estimate_char_size(cleaned)

    # 横書き行（柱・奥付など）は close の前に画素ごと除去する
    cleaned = _mask_horizontal_text(cleaned, char_size)

    # 列内の文字を縦方向に連結（幅1のカーネルなので隣の列とは繋がらない）
    kh = max(3, int(char_size * CLOSE_KERNEL_HEIGHT)) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, kh))
    closed = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

    n, _, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    candidates: list[ColumnBox] = []
    for i in range(1, n):
        x, y, w, h = (
            stats[i, cv2.CC_STAT_LEFT],
            stats[i, cv2.CC_STAT_TOP],
            stats[i, cv2.CC_STAT_WIDTH],
            stats[i, cv2.CC_STAT_HEIGHT],
        )
        if w < NOISE_MAX_DIM * char_size and h < NOISE_MAX_DIM * char_size:
            continue  # 微小ノイズ
        if w > max_width_ratio * char_size:
            continue  # 横書きの柱・キャプション・挿絵などの幅広成分
        candidates.append(ColumnBox(int(x), int(y), int(w), int(h)))

    # 横書き行の断片はここで先に落とす。x重なりマージの後では
    # 直下の本文列に吸収されてしまい、除去できなくなる。
    candidates = _drop_caption_debris(candidates, char_size)

    merged = _merge_overlapping_columns(candidates, char_size)

    columns = [
        b
        for b in merged
        if b.h >= min_height_ratio * char_size and b.h / max(b.w, 1) >= min_aspect
    ]

    columns = _split_wide_columns(columns, cleaned, char_size)
    columns = _merge_ruby_columns(columns, char_size)
    columns = _drop_caption_debris(columns, char_size)
    columns = _trim_tops_to_block(columns, cleaned, char_size)
    return columns


def _ink_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """1次元bool配列から True の連続区間 [(start, end), ...] を返す（end は排他）。"""
    idx = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(np.int8), [0]))))
    return list(zip(idx[::2], idx[1::2]))


def split_column(
    binary: np.ndarray,
    box: ColumnBox,
    char_size: int,
    max_chars: int = 12,
) -> list[ColumnBox]:
    """長い列を、文字と文字の間の空白ギャップでのみ分割してチャンクにする。

    manga-ocr は極端に縦長の画像（およそ十数文字を超える列）で精度が
    崩壊するため、max_chars 文字程度ごとに分割する。文字の途中で
    切らないよう、インクの連続区間を「文字セル」にまとめ
    （「こ」「三」のような文字内空白を跨いで統合）、セルの境界だけを
    分割点に使う。
    """
    col = binary[box.y : box.y2, box.x : box.x2]
    proj = col.sum(axis=1)
    runs = _ink_runs(proj > 0)
    if not runs:
        return [box]

    # インク区間を文字セルへ統合（セル先頭から 1.2文字分までは同一文字とみなす）
    cells: list[tuple[int, int]] = []
    cur_s, cur_e = runs[0]
    for s0, e0 in runs[1:]:
        if e0 - cur_s <= 1.2 * char_size:
            cur_e = e0
        else:
            cells.append((cur_s, cur_e))
            cur_s, cur_e = s0, e0
    cells.append((cur_s, cur_e))

    max_h = max_chars * char_size
    if cells[-1][1] - cells[0][0] <= max_h:
        return [box]

    chunks: list[ColumnBox] = []
    chunk_start = cells[0][0]
    prev_end = cells[0][1]
    for cell_s, cell_e in cells[1:]:
        if cell_e - chunk_start > max_h and prev_end > chunk_start:
            boundary = (prev_end + cell_s) // 2  # 直前セルとの空白の中央で切る
            chunks.append(
                ColumnBox(box.x, box.y + int(chunk_start), box.w, int(boundary - chunk_start))
            )
            chunk_start = boundary
        prev_end = cell_e
    chunks.append(
        ColumnBox(box.x, box.y + int(chunk_start), box.w, int(prev_end - chunk_start))
    )
    return chunks


def save_overlay(
    gray: np.ndarray, boxes: list[ColumnBox], path, numbered: bool = True
) -> None:
    """検出列を元画像に重ねたオーバーレイ画像を保存する（目視確認用）。

    box の並び順をそのまま読み順として番号を振るので、
    渡す前に postprocess.sort_reading_order で整列しておくこと。
    """
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for idx, b in enumerate(boxes):
        color = (0, 180, 0) if idx % 2 == 0 else (200, 0, 200)
        cv2.rectangle(vis, (b.x, b.y), (b.x2, b.y2), color, 2)
        if numbered:
            cv2.putText(
                vis,
                str(idx + 1),
                (b.x, max(18, b.y - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
    imwrite_unicode(path, vis)


# 分類オーバーレイの色 (BGR): text=緑 / figure=青 / caption=橙
CLASSIFICATION_COLORS = {
    "text": (0, 180, 0),
    "figure": (220, 80, 0),
    "caption": (0, 140, 255),
}


def save_classification_overlay(
    gray: np.ndarray,
    typed_boxes: list[tuple[str, ColumnBox]],
    path,
) -> None:
    """領域分類の結果を色分けして重ねたオーバーレイ画像を保存する。

    typed_boxes は (type, box) の読み順リスト。並び順で番号を振る。
    """
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for idx, (kind, b) in enumerate(typed_boxes):
        color = CLASSIFICATION_COLORS.get(kind, (128, 128, 128))
        thickness = 3 if kind == "figure" else 2
        cv2.rectangle(vis, (b.x, b.y), (b.x2, b.y2), color, thickness)
        cv2.putText(
            vis,
            f"{idx + 1}",
            (b.x, max(18, b.y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
    imwrite_unicode(path, vis)
