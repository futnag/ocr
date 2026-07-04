# ocr_tool — 縦書き日本語OCR CLI（挿絵・Markdown対応）

縦書き日本語（右→左に列が進む本文）のページ画像を、領域分類（本文/挿絵/キャプション）
した上で列単位に切り出して manga-ocr で認識し、読み順どおりの Markdown を復元する
ローカルCLIツール。オフラインで完結し、数百枚のバッチ処理を想定。

## セットアップ（uv）

```powershell
uv sync
```

これだけで `.venv` の作成と全依存のインストールが行われる。
torch / torchvision は `pyproject.toml` の `[tool.uv.sources]` 設定により
CUDA 12.6 ビルドが PyTorch 専用インデックスから入る
（CPUのみの環境では pyproject.toml 内の index url を `/whl/cpu` に変更）。
依存は `uv.lock` で固定されており、`uv sync` で完全再現できる。

初回実行時に manga-ocr のモデル（約400MB）が Hugging Face からダウンロードされ、
以降はローカルキャッシュで動く（完全オフラインで使う場合は初回のみオンライン必須）。

## 使い方

```powershell
uv run ocr-tool image.png                          # 単一 → image.md / .json / .txt
uv run ocr-tool --dir ./scans --out ./text         # 一括
uv run ocr-tool --dir ./input --out ./output         # 一括
uv run ocr-tool --dir ./scans --workers 4 --resume # 並列・レジューム付き
uv run ocr-tool image.png --layout-only            # 領域分類の目視確認のみ（認識なし）
```

`uv run python -m ocr_tool ...` でも同じ。

主なオプション:

| オプション | 説明 |
| --- | --- |
| `--out DIR` | 出力先（省略時は入力と同じ場所） |
| `--engine manga-ocr` | エンジン選択（抽象クラス経由で差し替え可能） |
| `--workers N` | 並列数（上限8。各ワーカーがモデルを個別ロードするのでメモリ注意） |
| `--resume` | 主出力の .md が既にある入力をスキップ |
| `--overlay` | 領域分類オーバーレイを `overlay/` に保存（text=緑/figure=青/caption=橙、番号=読み順） |
| `--layout-only` | 認識せず領域分類＋オーバーレイのみ |
| `--deskew` | 傾き補正を有効化 |
| `--force-cpu` | GPUを使わない |

## 出力

- `<stem>.md` — **主出力**。本文＋挿絵埋め込み `![図NN](相対パス)` ＋キャプションを読み順に並べた Markdown
- `<stem>.json` — 正本。順序付き要素列（type/box/text/image_path/confidence/attached_to）＋エンジン名・時刻
- `<stem>.txt` — プレーンテキスト派生（1列=1行、図は `[図]` プレースホルダ）
- `<stem>_figureNN.png` — 挿絵の切り出し画像（図の画素マスクで白抜き。本文の写り込みなし）
- `manifest.jsonl` / `manifest.json` — バッチ処理のマニフェスト（1枚ごとに追記）
- `overlay/<stem>_overlay.png` — 領域分類の目視確認用（`--overlay` 時）

1枚処理するごとに逐次書き出すため、途中でクラッシュしても `--resume` で再開できる。

## 構成

```
ocr_tool/
├── cli.py            # 引数解析・バッチ・並列・レジューム
├── pipeline.py       # 読込→前処理→領域分類→(本文:列分割→認識)/(図:切出保存)/(キャプション:行単位認識)→整列→Document
├── document.py       # ページ要素モデル（ページ=順序付き要素の並び）。全出力の源
├── engines/
│   ├── base.py       # OCREngine 抽象クラス + ファクトリ
│   └── manga_ocr.py  # manga-ocr 実装（confidence はトークン確率の幾何平均）
├── preprocess.py     # グレースケール化・Otsu二値化・傾き補正（任意）
├── layout.py         # 領域分類（figure/caption）＋縦列検出。調整用しきい値は冒頭に集約
├── postprocess.py    # 読み順復元（列は右→左、x重複要素は上→下）・整形
├── writers/          # markdown（主出力）/ text / json レンダラ
└── io_utils.py       # 探索・アトミック書き出し・レジューム判定・マニフェスト
```

## レイアウト解析の仕組み

1. **領域分類** (`classify_regions`): 文字よりはるかに大きい連結成分（短辺≥3文字）を
   シードに図領域を構成。横書きチェーン（密着して横に連なる成分列）のうち図の近くの
   ものをキャプションに、図のy範囲内のもの（542回等の図中ラベル）は図に統合。
   図中のA/B/C・サイコロの目のような内部成分も取り込み、マスクの穴埋めで完全にする
2. **本文列検出**: figure/caption の画素を除いた二値画像に対して、縦close→形状フィルタ→
   字下げマージ→融合列分割→ルビ統合→列頭トリム
3. **読み順**: 列・図とも右端x降順。ただしx範囲が大きく重なる要素同士（列の上の図など）は
   上→下。キャプションは対応する図の直後

## 制約・方針

- manga-ocr は1ブロック単位の認識前提のため、必ず列単位に切り出して渡す
- manga-ocr は縦長すぎる画像（十数文字を超える列）で精度が崩壊するため、
  列を**文字間の空白ギャップでのみ**約10文字ごとのチャンクに分割して認識する
  （サンプル実測: 機械的な等分割は文字を切断して誤読を生む。8〜10文字で完全一致）
- チャンクは正確に切り出してから白余白を付ける（隣接文字の断片を拾うと
  境界で誤読・重複が発生する）
- 横書きの柱・奥付は、縦closeで本文列と融着する前に連結成分レベルで検出して除去する
- **キャプション（横書き小活字）の認識精度は本文より低い**（manga-ocr は縦書き中心の
  学習のため）。行単位に分割して認識するが誤読が残る。confidence で判別可能
- 太字などの文字装飾は対象外。ルビは本文列に統合して認識（括弧付き出力は未対応）
