"""manga-ocr エンジン実装。

manga-ocr は1ブロック単位の認識を前提とするため、呼び出し側で
列単位に切り出した画像を渡すこと。

confidence は生成トークンの確率の幾何平均。manga-ocr 本体は
確信度を公開していないため、内部の model/tokenizer を直接使って
スコア付き生成を行う。内部構造が変わった場合は通常呼び出しに
フォールバックし confidence=None を返す。
"""

from __future__ import annotations

import logging

import numpy as np
from PIL import Image

from ocr_tool.engines.base import OCREngine, OCRResult

logger = logging.getLogger(__name__)


class MangaOcrEngine(OCREngine):
    name = "manga-ocr"

    def __init__(self, force_cpu: bool = False):
        from manga_ocr import MangaOcr  # 遅延import（モデルロードが重い）

        self._mocr = MangaOcr(force_cpu=force_cpu)
        self._scored_generation_ok = True
        try:
            from manga_ocr.ocr import post_process

            self._post_process = post_process
        except ImportError:
            self._post_process = lambda t: "".join(t.split())

    def recognize(self, image: Image.Image) -> OCRResult:
        img = image.convert("L").convert("RGB")
        if self._scored_generation_ok:
            try:
                return self._recognize_with_confidence(img)
            except Exception:
                logger.warning(
                    "scored generation failed; falling back to plain manga-ocr call",
                    exc_info=True,
                )
                self._scored_generation_ok = False
        return OCRResult(text=self._mocr(img), confidence=None)

    def _recognize_with_confidence(self, img: Image.Image) -> OCRResult:
        import torch

        mocr = self._mocr
        pixel_values = mocr.processor(img, return_tensors="pt").pixel_values
        with torch.inference_mode():
            out = mocr.model.generate(
                pixel_values.to(mocr.model.device),
                max_length=300,
                output_scores=True,
                return_dict_in_generate=True,
            )
        seq = out.sequences[0].cpu()
        text = mocr.tokenizer.decode(seq, skip_special_tokens=True)
        text = self._post_process(text)

        # ビームサーチでも正しくトークンごとの遷移log確率を得られる正規APIを使う
        transition = mocr.model.compute_transition_scores(
            out.sequences,
            out.scores,
            beam_indices=getattr(out, "beam_indices", None),
            normalize_logits=True,
        )[0]
        special_ids = set(mocr.tokenizer.all_special_ids)
        generated = seq[len(seq) - len(transition) :]
        log_probs = [
            float(lp)
            for tok, lp in zip(generated, transition.cpu())
            if int(tok) not in special_ids and np.isfinite(float(lp))
        ]
        confidence = float(np.exp(np.mean(log_probs))) if log_probs else None
        return OCRResult(text=text, confidence=confidence)
