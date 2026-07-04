"""CLI: 単一ファイル / --dir バッチ、--workers 並列、--resume レジューム。

使い方:
  python -m ocr_tool image.png                          # 単一 → image.txt / image.json
  python -m ocr_tool --dir ./scans --out ./text         # 一括
  python -m ocr_tool --dir ./scans --workers 4 --resume # 並列・レジューム付き
  python -m ocr_tool image.png --layout-only            # 列検出の目視確認のみ
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from ocr_tool import io_utils
from ocr_tool.engines.base import available_engines, create_engine

MAX_WORKERS = 8

# --- ワーカープロセス側 ---------------------------------------------------
# 各ワーカーはエンジンを1回だけロードして使い回す。
_WORKER_ENGINE = None


def _init_worker(engine_name: str, engine_kwargs: dict) -> None:
    global _WORKER_ENGINE
    _WORKER_ENGINE = create_engine(engine_name, **engine_kwargs)


def _run_one(image_path_str: str, options_kwargs: dict) -> dict:
    """ワーカー内で1枚処理し、Document dict（またはエラーdict）を返す。"""
    from ocr_tool.pipeline import PipelineOptions, process_image

    try:
        options = PipelineOptions(**options_kwargs)
        result = process_image(image_path_str, _WORKER_ENGINE, options)
        return result.to_dict()
    except Exception:
        return {"source": image_path_str, "error": traceback.format_exc(), "elements": []}


# --- メインプロセス側 -----------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ocr_tool", description="縦書き日本語OCR（列単位認識・右→左読み順復元）"
    )
    p.add_argument("input", nargs="?", help="入力画像（--dir と排他）")
    p.add_argument("--dir", dest="directory", help="入力ディレクトリ（一括処理）")
    p.add_argument("--out", help="出力ディレクトリ（省略時は入力と同じ場所）")
    p.add_argument(
        "--engine",
        default="manga-ocr",
        choices=available_engines(),
        help="OCRエンジン（既定: manga-ocr）",
    )
    p.add_argument("--workers", type=int, default=1, help=f"並列数（上限 {MAX_WORKERS}）")
    p.add_argument("--resume", action="store_true", help="JSON出力が既にある入力をスキップ")
    p.add_argument("--overlay", action="store_true", help="列検出オーバーレイ画像も保存")
    p.add_argument("--layout-only", action="store_true", help="認識せず列検出+オーバーレイのみ")
    p.add_argument("--deskew", action="store_true", help="傾き補正を有効化")
    p.add_argument("--force-cpu", action="store_true", help="GPUがあってもCPUで認識")
    return p


def _overlay_path(image_path: Path, out_dir: Path | None) -> Path:
    base = out_dir if out_dir is not None else image_path.parent
    return base / "overlay" / f"{image_path.stem}_overlay.png"


def _options_kwargs(args, image_path: Path, out_dir: Path | None) -> dict:
    overlay = None
    if args.overlay or args.layout_only:
        overlay = _overlay_path(image_path, out_dir)
        overlay.parent.mkdir(parents=True, exist_ok=True)
    figure_dir = out_dir if out_dir is not None else image_path.parent
    return {
        "deskew": args.deskew,
        "overlay_path": overlay,
        "figure_dir": figure_dir,
        "figure_stem": image_path.stem,
    }


def _run_layout_only(image_paths: list[Path], args, out_dir: Path | None) -> int:
    """認識せず領域分類＋列検出だけ行い、分類オーバーレイを保存する。"""
    from ocr_tool import preprocess
    from ocr_tool.layout import save_classification_overlay
    from ocr_tool.pipeline import analyze_page

    for image_path in image_paths:
        page = preprocess.prepare(image_path, deskew=args.deskew)
        char_size, _regions, ordered = analyze_page(page)
        overlay = _overlay_path(image_path, out_dir)
        overlay.parent.mkdir(parents=True, exist_ok=True)
        save_classification_overlay(
            page.gray, [(s.kind, s.box) for s in ordered], overlay
        )
        counts = {"text": 0, "figure": 0, "caption": 0}
        for s in ordered:
            counts[s.kind] = counts.get(s.kind, 0) + 1
        print(
            f"{image_path.name}: text={counts['text']} figure={counts['figure']} "
            f"caption={counts['caption']} (char_size={char_size}px) -> {overlay}"
        )
    return 0


def _process_sequential(image_paths, args, out_dir, manifest) -> None:
    from ocr_tool.pipeline import PipelineOptions, process_image

    engine = create_engine(args.engine, force_cpu=args.force_cpu)
    total = len(image_paths)
    for i, image_path in enumerate(image_paths, 1):
        try:
            options = PipelineOptions(**_options_kwargs(args, image_path, out_dir))
            page_dict = process_image(image_path, engine, options).to_dict()
        except Exception:
            page_dict = {"source": str(image_path), "error": traceback.format_exc(), "elements": []}
        _finish_page(page_dict, image_path, out_dir, manifest, i, total)


def _process_parallel(image_paths, args, out_dir, manifest, workers: int) -> None:
    ctx_kwargs = {}
    executor = ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(args.engine, {"force_cpu": args.force_cpu}),
        **ctx_kwargs,
    )
    total = len(image_paths)
    done = 0
    with executor:
        futures = {
            executor.submit(
                _run_one, str(p), _options_kwargs(args, p, out_dir)
            ): p
            for p in image_paths
        }
        for future in as_completed(futures):
            image_path = futures[future]
            done += 1
            page_dict = future.result()
            _finish_page(page_dict, image_path, out_dir, manifest, done, total)


def _finish_page(page_dict, image_path: Path, out_dir, manifest, i: int, total: int) -> None:
    """1枚分の結果を逐次書き出し、マニフェストへ追記する。"""
    if page_dict.get("error"):
        status = "error"
        print(f"[{i}/{total}] {image_path.name}: ERROR", file=sys.stderr)
        print(page_dict["error"], file=sys.stderr)
        entry = {"input": str(image_path), "status": status, "error": page_dict["error"]}
    else:
        from ocr_tool.document import Document

        doc = Document.from_dict(page_dict)
        json_path, md_path, txt_path = io_utils.write_document(doc, image_path, out_dir)
        counts: dict[str, int] = {}
        for e in doc.elements:
            counts[e.type] = counts.get(e.type, 0) + 1
        conf = page_dict.get("confidence")
        conf_str = f", conf={conf:.3f}" if conf is not None else ""
        parts = [f"{counts.get('text', 0)} cols"]
        if counts.get("figure"):
            parts.append(f"{counts['figure']} figs")
        if counts.get("caption"):
            parts.append(f"{counts['caption']} caps")
        print(
            f"[{i}/{total}] {image_path.name}: ok "
            f"({', '.join(parts)}, {page_dict.get('elapsed_sec', 0):.1f}s{conf_str}) -> {md_path.name}"
        )
        entry = {
            "input": str(image_path),
            "status": "ok",
            "output_json": str(json_path),
            "output_md": str(md_path),
            "output_txt": str(txt_path),
            "text_columns": counts.get("text", 0),
            "figures": counts.get("figure", 0),
            "captions": counts.get("caption", 0),
            "confidence": conf,
            "elapsed_sec": page_dict.get("elapsed_sec"),
        }
    if manifest is not None:
        manifest.add(entry)


def main(argv: list[str] | None = None) -> int:
    # Windowsコンソール(cp932)での日本語出力の文字化けを防ぐ
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    args = _build_parser().parse_args(argv)

    if bool(args.input) == bool(args.directory):
        print("error: 入力ファイルか --dir のどちらか一方を指定してください", file=sys.stderr)
        return 2

    out_dir = Path(args.out) if args.out else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    if args.input:
        image_paths = [Path(args.input)]
        if not image_paths[0].is_file():
            print(f"error: file not found: {args.input}", file=sys.stderr)
            return 2
    else:
        if not Path(args.directory).is_dir():
            print(f"error: directory not found: {args.directory}", file=sys.stderr)
            return 2
        image_paths = io_utils.find_images(args.directory)
        if not image_paths:
            print(f"error: no images found in {args.directory}", file=sys.stderr)
            return 2

    if args.layout_only:
        return _run_layout_only(image_paths, args, out_dir)

    if args.resume:
        remaining = [p for p in image_paths if not io_utils.is_done(p, out_dir)]
        skipped = len(image_paths) - len(remaining)
        if skipped:
            print(f"resume: {skipped} 枚をスキップ（出力済み）")
        image_paths = remaining
        if not image_paths:
            print("resume: すべて処理済みです")
            return 0

    manifest = None
    if args.directory:
        manifest_dir = out_dir if out_dir is not None else Path(args.directory)
        manifest = io_utils.ManifestWriter(manifest_dir)

    started = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    workers = max(1, min(args.workers, os.cpu_count() or 1, MAX_WORKERS))
    if workers > 1 and len(image_paths) > 1:
        print(f"workers={workers} で並列処理します（各ワーカーがモデルを個別ロード）")
        _process_parallel(image_paths, args, out_dir, manifest, workers)
    else:
        _process_sequential(image_paths, args, out_dir, manifest)

    if manifest is not None:
        path = manifest.finalize(
            {
                "engine": args.engine,
                "started_at": started,
                "finished_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
                "argv": sys.argv[1:],
            }
        )
        print(f"manifest -> {path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
