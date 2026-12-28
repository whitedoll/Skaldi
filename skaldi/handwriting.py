"""원문 글자가 손으로 쓴 글씨인지, 조판한 글꼴인지 가린다.

글자를 흔한 일본어 인쇄 글꼴(명조·고딕)로 그려 원문에 맞춰 보고, 어느 글꼴과도 잘 안 맞으면 손글씨로 본다.
획 굵기만 재는 방법(order.pixel_styles)은 명조를 손글씨로 보는 일이 많고, 비전 모델도 인쇄체 48곳 중 22곳을 손글씨라 했다.
이 방법은 69개 작품 98곳에서 인쇄체 0.85~0.98, 손글씨 0.61~0.80 으로 갈렸다(어긋난 곳 셋)."""
from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .page import Region
from .textfit import source_font_size

PRINTED = 0.82          # 인쇄 글꼴과의 일치도가 이보다 낮으면 손글씨
DARK = 70               # 상자 밝기 중앙값이 이보다 낮으면 검은 말풍선
_FONTS = ("yumindb.ttf", "msgothic.ttc", "YuGothB.ttc", "msmincho.ttc", "BIZ-UDMinchoM.ttc", "BIZ-UDGothicB.ttc", "meiryob.ttc")
_SIZE = 36              # 원문 글자를 이 크기로 맞춰 놓고 견준다(px)
_ENOUGH = 0.92          # 이만큼 맞는 글꼴이 나오면 그 글자는 더 찾지 않는다
# 모양이 단순해 손글씨도 인쇄 글꼴과 잘 맞는 글자, 작은 글자는 뺀다
_SKIP = set("ぁぃぅぇぉっゃゅょァィゥェォッャュョーへヘノくしつ")


@lru_cache(1)
def _fonts() -> tuple[str, ...]:
    root = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    return tuple(str(root / n) for n in _FONTS if (root / n).exists())


@lru_cache(8000)
def _template(font: str, ch: str, size: int, slant: float) -> np.ndarray | None:
    f = ImageFont.truetype(font, size)
    x1, y1, x2, y2 = f.getbbox(ch)
    if x2 - x1 < 6 or y2 - y1 < 6:
        return None
    m = Image.new("L", (int(x2 - x1) + 6, int(y2 - y1) + 6))
    ImageDraw.Draw(m).text((3 - x1, 3 - y1), ch, 255, font=f)
    a = np.asarray(m)
    if slant:
        h = a.shape[0]
        a = cv2.warpAffine(a, np.float32([[1, -slant, slant * h], [0, 1, 0]]), (a.shape[1] + int(slant * h), h))
    return cv2.GaussianBlur(a, (0, 0), 1.2)


def print_score(gray: np.ndarray, r: Region) -> float | None:
    """원문 글자가 인쇄 글꼴과 맞는 정도(0~1). 견줄 글자나 글꼴이 없으면 None."""
    chars = [c for c in dict.fromkeys(r.text_ja) if re.match("[ぁ-んァ-ヶ一-龥]", c) and c not in _SKIP][:5]
    x1, y1, x2, y2 = max(0, r.box[0]), max(0, r.box[1]), r.box[2], r.box[3]
    g = gray[y1:y2, x1:x2]
    if not chars or not _fonts() or min(g.shape) < 8:
        return None
    a = np.abs(g.astype(np.float32) - float(np.median(g)))
    a = np.clip(a / max(60.0, float(np.percentile(a, 98))) * 255, 0, 255).astype(np.uint8)
    k = _SIZE * 0.79 / (source_font_size(r.text_ja, g.shape[1], g.shape[0]) or 0.79 * min(g.shape))
    a = cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    a = cv2.GaussianBlur(cv2.copyMakeBorder(a, 8, 8, 8, 8, cv2.BORDER_CONSTANT), (0, 0), 1.2)
    scores = []
    for ch in chars:
        best = 0.0
        for font in _fonts():
            for size in range(22, 60, 3):
                for slant in (0.0, 0.2):
                    t = _template(font, ch, size, slant)
                    if t is not None and t.shape[0] <= a.shape[0] and t.shape[1] <= a.shape[1]:
                        best = max(best, float(cv2.matchTemplate(a, t, cv2.TM_CCOEFF_NORMED).max()))
            if best >= _ENOUGH:
                break
        scores.append(best)
    return float(np.median(scores))


def unlike_print(gray: np.ndarray, r: Region) -> bool:
    """흔한 인쇄 글꼴과 닮지 않은 글인가. 손글씨이거나, 검은 말풍선에 쓰는 장식 글꼴이다."""
    # 따옴표·괄호로 여는 글은 조판한 설명글이다. 작게 조판한 글은 뭉개져 일치도가 낮게 나온다
    if r.text_ja.lstrip()[:1] in tuple("「『(（【"):
        return False
    s = print_score(gray, r)
    return s is not None and s < PRINTED


def is_handwritten(gray: np.ndarray, r: Region) -> bool:
    """손으로 쓴 글씨인가. 한 번 잰 결과는 r.handwritten 에 남긴다."""
    if r.handwritten is None:
        g = gray[max(0, r.box[1]):r.box[3], max(0, r.box[0]):r.box[2]]
        # 검은 바탕의 글은 기울인 장식 글꼴이 많아 일치도로 손글씨와 갈리지 않는다(9곳이 0.61~0.71)
        r.handwritten = bool(g.size) and float(np.median(g)) >= DARK and unlike_print(gray, r)
    return r.handwritten
