"""표지 제목 로고를 Claude 가 SVG 로 다시 그린다(--cover).

표지 제목은 손으로 디자인한 큰 로고라(그라데이션·두꺼운 흰 테두리·계단식 배치) 보통 대사처럼 지우고 고딕으로
쓰면 어색하다. 그래서 그림은 Claude 에게 맡긴다. Claude 는 이미지를 만들지는 못하지만 SVG 는 잘 짠다.

1. 지울 자리를 찾는다. 기본(cover.locate=vlm)은 로컬 비전 모델이 제목·부제·문구 상자를 찾고 그 안의 획만 잡는다
   (cover_locate.py — 분할 모델은 장식 로고 제목을 3분의 1쯤 통째로 놓쳤다). 실패하면 아래 분할 모델 방식으로 물러난다.
   분할 모델의 글자 마스크 중 큰 것(제목)을 테두리까지 넓혀 LaMa 로 지운다. 넓힐 때는 아주 밝은 픽셀(흰 테두리)과
   아주 어두운 픽셀(테두리 바깥의 가는 선)로만 넓힌다. 밝은 쪽만 넓히면 어두운 선이 남아 얼룩으로 번졌고, 고르게
   넓히면 맞닿은 권수 배지 「3」 오른쪽 가장자리를 통째로 갉아 그 자리를 덮느라 로고가 배지를 가렸다(nashio 3권).
2. 원본에서 지울 글자 자리만 남기고 나머지는 회색으로 덮은 그림을 보여 주고 한국어 제목과 SVG 로고를 받는다(글꼴은 fonts/ 의 것만).
   표지 그림은 밖으로 보내지 않는다(lettering_only).
3. resvg 로 그려 지운 표지에 얹는다. 고치게 할 때도 회색 바탕에 로고만 얹은 것을 보여 준다(cover.rounds 번).

nashio 3권 표지 시험: sonnet 이 opus 보다 나았다(opus 는 「性활」로 배지를 통째로 덮었고 비용은 2.5배).
지운 자리 중 원래 글자 밑이던 곳은 메워도 얼룩이 남으므로, 그 자리를 글자로 덮으라고 좌표를 알려 줘야 했다."""
from __future__ import annotations

import io
import json
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .config import Config
from .glossary import glossary_prompt
from .review import _image_block, call_model, usage_line

STAGE = "Claude 표지"

_SCHEMA = {"type": "object", "properties": {
    "title_ko": {"type": "string"}, "svg": {"type": "string"}, "notes": {"type": "string"}},
    "required": ["title_ko", "svg"]}

_FONT_NOTES = {
    "NanumSquareRound": "둥근 고딕(400/700/800, 800 이 가장 굵다)",
    "NanumGothic": "각진 고딕",
    "Noto Sans KR": "고딕 가변 굵기 100~900(900 이 매우 굵다)",
    "NanumMyeongjo": "명조(400/700)",
    "Nanum Brush Script": "붓글씨",
    "Nanum Pen": "펜글씨",
    "Black Han Sans": "아주 굵은 제목용 고딕",
    "Jua": "둥글고 통통한 손글씨풍",
    "Do Hyeon": "굵은 손글씨풍 고딕",
    "Dokdo": "거친 마커 손글씨",
    "Gaegu": "동글동글한 손글씨",
    # fonts/display — 표지 로고용으로 받은 OFL 글꼴(상업 이용 가능)
    "Gasoek One": "가장 굵은 블랙 제목체, 획이 꽉 찬 사각 덩어리. 글자 속 틈이 아주 좁아 작은 글에는 쓰지 않는다",
    "Bagel Fat One": "아주 굵고 통통한 둥근 제목체(귀엽고 말랑함)",
    "Gugi": "굵고 각진 레트로 제목체(흔치 않은 글자 일부 빠짐)",
    "Black And White Picture": "거친 붓 질감 손글씨, 획 가장자리가 갈라지고 번짐",
    "East Sea Dokdo": "거칠게 휘갈긴 붓펜 손글씨",
    "Yeon Sung": "굵고 둥글게 휘는 붓펜 손글씨(흔치 않은 글자 일부 빠짐)",
    "Kirang Haerang": "굵고 삐뚤빼뚤한 개성 손글씨",
    "Single Day": "굵은 손글씨, ㅅ·ㅈ 등에 하트 장식(달달·연애물)",
    "Song Myung": "붓맛 나는 굵은 명조(흔치 않은 글자 일부 빠짐)",
    "Diphylleia": "가늘고 우아한 명조",
    "Grandiflora One": "아주 가는 장식 명조",
    "Moirai One": "속이 빈 둥근 외곽선(풍선) 글씨",
    "Stylish": "깔끔한 중간 굵기 손글씨풍",
    "Dongle": "작고 둥근 굵은 손글씨(같은 font-size 에서 글자가 작게 나온다 — 1.5배 크게)",
    "Hi Melody": "가는 볼펜 손글씨",
    "Poor Story": "가는 연필 손글씨",
    "Cute Font": "가늘고 귀여운 손글씨(흔치 않은 글자 일부 빠짐)",
}
_SPECIMEN_TEXT = "제목 로고 사랑해 2"

_FIRST = """일본 만화 표지의 제목 로고를 {target}로 바꿔 그린다. 너는 로고 디자이너다.
첫 이미지는 원본 표지에서 글자 자리만 남기고 나머지 그림은 회색으로 덮은 것이다({scale:.2f} 배로 줄여 보냈다. SVG 는 원래 크기 좌표로
그린다). 표지 그림은 보여 주지 않는다 — 네 SVG 는 내 쪽에서 제목을 지운 표지에 얹는다.
판독기가 읽은 제목(틀리거나 빠졌을 수 있으니 원본 이미지에서 직접 읽어라): {title_ja}
{hint}
할 일:
1) 표지에 어울리게 {target} 제목을 정한다. 뜻은 살리고, 말장난이 있으면 살린다. 너무 길면 표지 제목답게 다듬는다.
2) 지운 표지 위에 얹을 제목 로고를 SVG 하나로 '그린다'. 글자를 한 줄로 타이핑한 것처럼 보이면 실패다 — 표지 디자이너가
   손으로 다듬은 로고처럼 보여야 한다. 둘째 이미지는 원본 제목 글자를 크게 잘라 낸 것이다. 먼저 이것을 뜯어보고(notes 에
   한두 줄로 적는다) 같은 기법을 {target} 글자에 옮긴다:
   - 겹: 원본 글자가 바깥에서 안으로 몇 겹인지 센다(예: 진한 바깥 테두리 → 굵은 흰 테두리 → 색 테두리 → 그라데이션 채움 →
     하이라이트 줄). 같은 순서·두께 비율로 겹친다 — 같은 글자를 stroke-width 를 줄여 가며 여러 번 겹쳐 그린다. 그림자나
     입체(같은 글자를 어두운 색으로 몇 px씩 비껴 여러 번 겹친 두께)·번짐이 있으면 따라 한다.
   - 글자마다 따로: 글자 하나하나를 따로 <text> 로 두고 크기·기울기(rotate -25~25°)·위아래 위치·간격을 글자마다 다르게
     한다. 원본에서 크게 쓴 낱말에 해당하는 말은 1.5~2배로 키우고 조사·어미·작은 말은 작게 한다. 글자끼리 살짝 겹치거나
     맞물려(앞 글자 테두리 위로 뒤 글자가 올라타게) 한 덩어리 로고가 되게 한다. 원본이 계단식·비스듬·물결 배치면 따른다.
   - 손맛: 원본이 손글씨·붓·말랑한 글씨면 feTurbulence(baseFrequency 0.02~0.04) + feDisplacementMap(scale 1.5~3)으로 획
     가장자리를 살짝 흔들어 손으로 그린 느낌을 낸다(scale 5 면 110px 글자도 뭉개져 못 읽는다). 채움 글자에만 걸고 테두리는
     덜 흔든다. 반듯한 디자인 글씨면 흔들지 않는다. 기울임은 skewX 로, 획 끝 모양은 글꼴과 stroke-linejoin 으로 맞춘다.
   - 장식: 원본 로고에 붙은 하트·별·반짝이·밑줄·속도선·작은 루비 글자·글자 뒤 색 도형 같은 장식을 <path> 로 비슷하게 그린다.
   - 글꼴: 셋째 이미지는 쓸 수 있는 글꼴의 견본이다(글꼴 이름 옆에 그 글꼴로 쓴 글). 둘째 이미지의 원본 획(굵기, 모서리가
     둥근지 각진지, 획 끝이 뭉툭·뾰족·붓끝인지, 말랑한지 딱딱한지)과 견본을 한 줄씩 견주어 가장 닮은 두세 개를 notes 에
     이유와 함께 적고 그중 하나를 쓴다. 'Black Han Sans' 는 각지고 딱딱한 굵은 고딕이라 둥글거나 귀엽거나 손맛 있는 원본에
     쓰면 실패다 — 습관처럼 고르지 않는다. 굵고 각진 제목은 'Gasoek One'·'Black Han Sans'·'Gugi', 통통·귀여우면 'Bagel Fat One'·'Jua',
     붓·마커로 휘갈겼으면 'Black And White Picture'·'East Sea Dokdo'·'Yeon Sung'·'Dokdo', 연애·달달하면 'Single Day',
     붓맛 명조면 'Song Myung', 가는 손글씨면 'Nanum Pen'·'Hi Melody'. 고딕·명조 기본체는 원본이 반듯한 활자일 때만 쓴다.
     한 로고 안에서 강조 낱말만 다른 글꼴을 써도 된다. '흔치 않은 글자 일부 빠짐' 글꼴은 뷁·똠 같은 드문 글자가 네모로 나온다.
   배치는 가로쓰기가 기본이다 — 원본이 세로쓰기여도 제목은 원본 제목 자리를 가로줄 여러 개로 크게 채운다. 글자를 세로로
   쌓는 것은 폭이 글자 하나뿐인 좁은 띠 안에 써야 할 때만 한다. 원본 제목이 있던 영역(대략 {area})을 원본처럼 크게
   채운다 — 원본 글자 크기는 약 {glyph}px 이니 글자 크기(font-size)를 {min_size}px 이상으로 하고, 강조할 말은 더 크게 한다.
   멋을 내도 읽을 수는 있어야 한다.
3) 지운 자리는 메웠지만 얼룩이 남을 수 있으니 원래 글자가 있던 자리를 글자나 테두리로 덮는다.{cover_spots} 회색으로 덮인 곳은
   네가 못 보는 그림이므로, 원본 글자가 차지하던 범위를 크게 벗어나 그리지 않는다.
4) 지운 글 덩어리는 아래 목록과 같다. 제목뿐 아니라 부제·띠 문구·말풍선 문구까지 덩어리마다 그 자리에 번역을 그린다
   (지운 자리를 비워 두면 안 된다). 원본에서 글이 놓였던 띠·말칸 같은 바탕은 지우지 않았으니 그 위에 쓴다.
   지운 덩어리(원래 크기 좌표, ja 는 판독기가 읽은 원문 — 틀릴 수 있다): {blocks}

SVG 규칙:
- <svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">. 배경은 투명(배경 사각형 금지).
- 글자는 <text> 로 쓰고 font-family 는 아래 글꼴만 쓴다:
{fonts}
- 흰 테두리는 같은 글자를 stroke 로 크게(stroke-linejoin="round") 먼저 그리고 그 위에 채움 글자를 겹치거나 paint-order 를 쓴다.
  맨 위 채움 글자에는 채움과 같은 색 stroke 를 덧대지 않는다 — 굵은 글꼴은 ㅎ·ㅁ·ㄹ 속 틈이 메워져 까만 덩어리가 된다.
  linearGradient·filter(feDropShadow/feGaussianBlur)·transform(rotate/skewX) 를 써도 된다.
- 세로로 쓸 수밖에 없는 자리(좁고 긴 띠 등)는 글자를 하나씩 위에서 아래로 쌓아 쓴다 — 글자마다 따로 <text> 를 두고 글자는 모두 똑바로 세운다. 가로줄을 rotate(90)·rotate(-90) 로 눕혀 옆으로 읽게 만들면 안 된다.
- <image>, 외부 파일·URL, <script>, <foreignObject> 금지.
JSON 으로만 답한다: title_ko(정한 제목), svg(SVG 전체), notes(디자인 의도 한두 문장)."""

_AGAIN = """둘째 이미지는 방금 네 SVG 를 회색 바탕에 얹은 것이다(첫 이미지는 원본 글자만 남긴 것). 셋째·넷째 이미지는 같은 자리를
확대한 것이다(셋째 원본 제목, 넷째 네 로고). 둘을 나란히 놓고 냉정하게 본다 — 가장 흔한 실패는 '글꼴로 타이핑한 글'처럼
보이는 것이다. 점검: 겹(테두리·입체·그림자) 수와 두께 비율이 원본과 같은가, 글자마다 크기·기울기·위치 변화가 있어 한 덩어리
로고로 보이는가, 원본의 손맛(흔들림·획 끝)과 장식을 옮겼는가, 색·그라데이션·번짐이 맞는가, 제목은 가로줄로 크게(세로로
쌓기는 좁은 띠 안에서만) 원본 자리를 채우는가, 읽을 수 있는가(ㅎ·ㅁ·ㄹ 속과 획 사이 틈이 메워지지 않고 보이는가), 원본 글자 자리를 벗어나지 않는가, 원본 글자 자리를 덮는가.
가장 원본과 다른 점 두세 가지를 notes 에 적고 그것을 고친 SVG 전체를 다시 낸다(같은 규칙). 이미 충분히 좋으면 거의 그대로 내도 된다.
title_ko 에는 표지 제목 그대로를 넣는다(수정 내용은 notes 에).
지난 SVG:
"""


def title_mask(items: list[dict] | None, image: np.ndarray, min_area: float) -> np.ndarray | None:
    """지울 제목 마스크(0/255). 분할 모델 글자 중 상자가 페이지의 min_area 이상인 것(작은 작가명 등은 둔다).
    다각형은 테두리를 다 덮지 못해 페이지 폭의 0.8% 만큼, 흰 테두리·검은 선 같은 픽셀로만 넓힌다."""
    from . import layout as L

    if not items:
        return None
    h, w = image.shape[:2]
    m = np.zeros((h, w), np.uint8)
    for it in items:
        if it.get("cls") != "text":
            continue
        x1, y1, x2, y2 = it["box"]
        if (x2 - x1) * (y2 - y1) < min_area * w * h:
            continue
        m |= L.rasterize(it, (h, w))
    if not m.any():
        return None
    lum = image.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    k = max(3, int(0.008 * w) | 1)
    grown = cv2.dilate(m, np.ones((k, k), np.uint8))
    m = m | (grown & (((lum > 190) | (lum < 90)).astype(np.uint8) * 255))
    return m | (cv2.dilate(m, np.ones((5, 5), np.uint8)) & grown)     # 안티에일리어싱 가장자리까지 조금 더


def damaged_spots(orig: np.ndarray, clean: np.ndarray, mask: np.ndarray, core: np.ndarray,
                  min_px: int) -> list[list[int]]:
    """지운 자리 중 그림을 갉아 먹은 곳의 상자 목록. 제목 다각형(core) 바깥으로 넓힌 띠에서 원본과 메운 결과가
    크게 다른 덩어리다 — 거기엔 원래 다른 그림(배지 「3」 가장자리 등)이 있었고 LaMa 가 그것을 지워 얼룩이 됐다.
    로고로 덮으라고 좌표를 알려 준다(말로만 '얼룩을 덮어라' 하면 놓치곤 했다)."""
    ring = (mask > 0) & (core == 0)
    diff = np.abs(orig.astype(np.int16) - clean.astype(np.int16)).sum(2) > 120
    m = (ring & diff).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    # 제목 둘레를 따라 길게 이어진 띠(흰 테두리를 지운 자리, 늘 원본과 다르다)는 상자가 제목 전체만큼 크다.
    # 그런 것은 빼고 제목 상자의 5% 안쪽인 덩어리만 본다(nashio 3권: 배지 「3」 가장자리 78x304)
    ys, xs = np.where(mask > 0)
    limit = 0.05 * (xs.max() - xs.min()) * (ys.max() - ys.min())
    spots = [[int(st[i][0]), int(st[i][1]), int(st[i][0] + st[i][2]), int(st[i][1] + st[i][3])]
             for i in range(1, n) if st[i][4] >= min_px and st[i][2] * st[i][3] <= limit]
    return sorted(spots, key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))[:4]


def _glyph(image: np.ndarray, items: list[dict] | None, min_area: float) -> int:
    """원본 제목 글자 크기(px) 어림. 제목 상자의 세로 열 폭으로 잰다. 못 재면 페이지 폭의 8%."""
    from .columns import find_columns

    h, w = image.shape[:2]
    best = 0.0
    for it in items or []:
        x1, y1, x2, y2 = it["box"]
        if it.get("cls") != "text" or (x2 - x1) * (y2 - y1) < min_area * w * h:
            continue
        _, g = find_columns(image[y1:y2, x1:x2])
        best = max(best, g)
    return int(best) if best else int(0.08 * w)


def _glyph_from_blocks(blocks: list[dict]) -> int:
    """비전 모델 제목 상자로 잰 원본 제목 글자 크기(px). 한 줄·한 열짜리 상자(길쭉한 것)의 짧은 변 중 가장 큰 것."""
    sizes = [min(b["box"][2] - b["box"][0], b["box"][3] - b["box"][1]) for b in blocks if b["label"] == "title"
             and max(b["box"][2] - b["box"][0], b["box"][3] - b["box"][1])
             >= 1.8 * min(b["box"][2] - b["box"][0], b["box"][3] - b["box"][1])]
    return max(sizes) if sizes else 0


def _font_list(font_files: list[str]) -> str:
    from PIL import ImageFont

    names = []
    for f in font_files:
        try:
            fam = ImageFont.truetype(f, 20).getname()[0]
        except Exception:  # noqa: BLE001
            continue
        if fam not in names:
            names.append(fam)
    return "\n".join(f'- "{n}"' + (f" ({_FONT_NOTES[n]})" if n in _FONT_NOTES else "") for n in names)


def _specimen(font_files: list[str], sample: str) -> Image.Image:
    """글꼴 견본(이름 + 그 글꼴로 쓴 sample). 이름과 설명만으로는 Claude 가 원본 획에 맞는 글꼴을 못 골라
    늘 고딕·붓글씨 두어 개만 썼다. 가족마다 한 줄, 두 단으로 놓는다."""
    from PIL import ImageDraw, ImageFont

    fams: dict[str, str] = {}
    for f in font_files:
        try:
            fam = ImageFont.truetype(f, 20).getname()[0]
        except Exception:  # noqa: BLE001
            continue
        fams.setdefault(fam, f)
    label_file = next((f for n, f in fams.items() if n == "NanumGothic"), None)
    label = ImageFont.truetype(label_file, 17) if label_file else ImageFont.load_default()
    names = list(fams)
    rows = (len(names) + 1) // 2
    rh, cw = 56, 760
    img = Image.new("RGB", (cw * 2, rows * rh + 8), "white")
    d = ImageDraw.Draw(img)
    for i, n in enumerate(names):
        x, y = (i // rows) * cw + 8, (i % rows) * rh + 8
        d.text((x, y + 16), n, fill=(90, 90, 90), font=label)
        d.text((x + 230, y + 4), sample, fill="black", font=ImageFont.truetype(fams[n], 40))
    return img


def _area(mask: np.ndarray) -> str:
    ys, xs = np.where(mask > 0)
    return f"x {xs.min()}~{xs.max()}, y {ys.min()}~{ys.max()}"


def _blank(svg: str) -> bool:
    """그릴 것이 하나도 없는 SVG 인가(빈 <svg></svg>)."""
    return not re.search(r"<(text|path|g|use|image|rect|circle|ellipse|polygon|polyline|line|tspan)\b", svg or "")


_INHERIT = ("font-family", "font-size", "font-weight", "font-style", "text-anchor", "letter-spacing")


def _fix_defs_text(svg: str) -> str:
    """<defs> 안 <g font-family=...> 에 넣은 <text> 를 <use> 로 불러오면, 복제본은 <use> 쪽에서 상속받아 글꼴을 잃는다.
    시스템 글꼴을 끄고 그리니 그런 글자는 통째로 안 나왔다(ドスケベ 1회차: 하트·별만 남음). 조상의 글꼴 속성을 <text> 에 직접 옮긴다."""
    if "<use" not in svg or "<defs" not in svg:
        return svg
    import xml.etree.ElementTree as ET

    ns = "http://www.w3.org/2000/svg"
    ET.register_namespace("", ns)
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    try:
        root = ET.fromstring(svg)
    except ET.ParseError:
        return svg

    def walk(el, inh: dict):
        own = {k: el.get(k) for k in _INHERIT if el.get(k) is not None}
        cur = {**inh, **own}
        if el.tag in (f"{{{ns}}}text", "text"):
            for k, v in cur.items():
                el.set(k, el.get(k) or v)
        for ch in el:
            walk(ch, cur)

    for defs in root.iter(f"{{{ns}}}defs"):
        walk(defs, {})
    return ET.tostring(root, encoding="unicode")


# 글자 속 틈이 좁아 같은 색 덧선을 대면 뭉치는 글꼴. 가는 붓글씨는 덧선으로 굵게 하는 것이 맞으므로 넣지 않는다
_FAT_FONTS = {"Gasoek One", "Black Han Sans", "Bagel Fat One"}
_THICKEN_MAX = 0.08         # 글자 크기의 이 비율보다 굵은 stroke 는 덧선이 아니라 테두리로 본다


def _num(v: str | None, default: float) -> float:
    m = re.match(r"\s*(-?[\d.]+)\s*(?:px)?\s*$", v or "")
    return float(m[1]) if m else default


def _drop_thicken(svg: str) -> str:
    """굵은 글꼴의 맨 위 채움 글자에 채움과 같은 색으로 덧댄 얇은 stroke 를 없앤다. 획이 사방으로 두꺼워져 글자 속 틈이
    메워지면 까만 덩어리만 남는다(Hanamaru 표지: Gasoek One 62px 에 검은 stroke 3px). 바깥 테두리도 fill 과 stroke 를
    같은 색으로 쓰는 일이 많아, 같은 글자를 마지막으로 그리는 층만 본다."""
    import xml.etree.ElementTree as ET

    ns = "{http://www.w3.org/2000/svg}"
    ET.register_namespace("", ns[1:-1])
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    try:
        root = ET.fromstring(svg)
    except ET.ParseError:
        return svg
    ids = {el.get("id"): el for el in root.iter() if el.get("id")}
    keys = ("fill", "stroke", "stroke-width", "font-size", "font-family")
    drawn: list[tuple[tuple, Any, bool, float]] = []    # (글자, stroke 를 정한 요소, 덧선 꼴인가, 굵기) 를 그리는 순서대로

    def walk(el, inh: dict, src, soft: bool, depth: int) -> None:
        tag = el.tag.replace(ns, "") if isinstance(el.tag, str) else ""
        if depth > 20 or tag in ("defs", "clipPath", "mask", "pattern", "symbol"):
            return
        cur = {**inh, **{k: el.get(k) for k in keys if el.get(k) is not None}}
        if el.get("stroke") is not None:
            src = el
        soft = soft or el.get("filter") is not None     # 번짐·그림자 층
        if tag == "text":
            size = _num(cur.get("font-size"), 16)
            fill = cur.get("fill", "#000").strip().lower()
            family = cur.get("font-family", "").split(",")[0].strip(" '\"")
            thick = (src is not None and not soft and family in _FAT_FONTS and fill != "none"
                     and fill == cur.get("stroke", "none").strip().lower())
            drawn.append((("".join(el.itertext()), el.get("x"), el.get("y"), size), src, thick,
                          _num(cur.get("stroke-width"), 1)))
        elif tag == "use":
            href = el.get("href") or el.get("{http://www.w3.org/1999/xlink}href") or ""
            ref = ids.get(href.lstrip("#"))
            if ref is not None:
                walk(ref, cur, src, soft, depth + 1)
        else:
            for ch in el:
                walk(ch, cur, src, soft, depth + 1)

    walk(root, {}, None, False, 0)
    last = {k: i for i, (k, *_) in enumerate(drawn)}
    # 굵기는 stroke 를 함께 쓰는 글자 중 가장 큰 것에 견준다(작은 조사에 맞추면 제목 전체가 테두리로 보인다)
    big: dict[int, float] = {}
    for k, src, _, _ in drawn:
        big[id(src)] = max(big.get(id(src), 0.0), k[3])
    # 한 요소의 stroke 를 여러 글자가 물려받으므로 모두 덧선일 때만 없앤다
    keep = {id(src) for i, (k, src, thick, sw) in enumerate(drawn)
            if not (thick and last[k] == i and sw <= _THICKEN_MAX * big[id(src)])}
    hit = {id(src): src for _, src, thick, _ in drawn if thick and id(src) not in keep}
    if not hit:
        return svg
    for el in hit.values():
        el.set("stroke", "none")
    return ET.tostring(root, encoding="unicode")


def _compose(clean: Image.Image, svg: str, font_files: list[str]) -> Image.Image:
    import resvg_py

    # 글꼴을 못 찾은 글자도 비지 않게 기본 글꼴을 둔다
    png = resvg_py.svg_to_bytes(svg_string=_fix_defs_text(_drop_thicken(svg)), font_files=font_files, skip_system_fonts=True,
                                font_family="Noto Sans KR")
    logo = Image.open(io.BytesIO(bytes(png))).convert("RGBA")
    if logo.size != clean.size:
        logo = logo.resize(clean.size)
    return Image.alpha_composite(clean.convert("RGBA"), logo).convert("RGB")


def lettering_only(image: Image.Image, mask: np.ndarray) -> Image.Image:
    """글자 자리(mask)의 원본 픽셀만 남기고 나머지는 회색으로 덮는다. 표지 AI 에게는 이 그림만 보낸다."""
    a = np.asarray(image.convert("RGB"))
    out = np.full_like(a, 128)
    out[mask > 0] = a[mask > 0]
    return Image.fromarray(out)


def wrong_words(terms: list, title_ko: str, svg: str) -> list[tuple[str, str]]:
    """표지에 쓴 '고칠 표기'들 (표기, 정한 번역). 표지 원문은 자주 틀리게 읽혀(弱男 → ザ男) 원문에 낱말이 있는지는 보지 않는다.
    SVG 는 글자마다 <text> 를 따로 두고 같은 글자를 여러 번 겹치므로, 이어 붙인 뒤 겹친 글자를 하나로 줄여 찾는다."""
    drawn = "".join(re.findall(r">([^<>]+)<", svg or ""))
    def squeeze(s: str) -> str:
        return re.sub(r"(.)\1+", r"\1", re.sub(r"\s", "", s))
    title = re.sub(r"\s", "", title_ko or "")
    drawn = squeeze(drawn)
    # 금지 표기에도 같은 글자가 이어질 수 있어(하하) 그림 쪽은 같은 식으로 줄여서 비교한다
    return [(w, t.ko) for t in terms for w in t.wrong
            if (k := re.sub(r"\s", "", w)) and (k in title or squeeze(k) in drawn)]


def redraw_cover(cfg: Config, eraser, src: Path, image: Image.Image, items: list[dict] | None,
                 title_ja: str = "", title_ko: str = "", work: Path | None = None,
                 log=print, regions: list | None = None, glossary: dict | None = None) -> tuple[Image.Image | None, dict[str, Any]]:
    """표지 한 장을 다시 그린다. (결과 그림 또는 None, 기록). 실패하면 None 과 이유를 돌려준다(원본을 둔다)."""
    cc = cfg.cover
    try:
        import resvg_py  # noqa: F401
    except ImportError:
        return None, {"error": "resvg-py 가 없다 (uv sync 로 설치)"}
    a = np.asarray(image.convert("RGB"))
    h, w = a.shape[:2]
    located: list[dict] = []
    loc_rec: dict[str, Any] = {}
    if cc.locate == "vlm":
        # 로컬 비전 모델이 글자 자리를 찾고, 그 상자 안의 획만 지운다. 분할 모델은 장식 로고를 3분의 1쯤 놓쳤다
        from .cover_locate import block_mask, locate

        located, loc_rec = locate(cfg, image, log=log)
        if loc_rec.get("error"):
            log(f"  비전 모델로 글자 자리를 못 찾아 분할 모델로 찾습니다: {loc_rec['error']}")
    if located:
        mask, core = block_mask(a, located, items)
        if not mask.any():
            located = []
    if not located:
        mask = title_mask(items, a, cc.min_area)
        if mask is None:
            return None, {"error": "분할 모델이 제목 글자를 찾지 못함", "locate": loc_rec}
        core = np.zeros_like(mask)
        from . import layout as L
        for it in items or []:
            bx = it["box"]
            if it.get("cls") == "text" and (bx[2] - bx[0]) * (bx[3] - bx[1]) >= cc.min_area * w * h:
                core |= L.rasterize(it, (h, w))
    e = cfg.erase
    old = (e.lama_size, e.lama_feather)
    e.lama_size, e.lama_feather = cc.lama_size, cc.lama_feather
    try:
        clean = Image.fromarray(eraser._inpaint(a.copy(), mask))
    finally:
        e.lama_size, e.lama_feather = old

    # fonts/ 아래 하위 폴더(sfx 의 손글씨·제목용 글꼴)까지 쓴다 — 예전에는 맨 위 폴더만 봐서 고를 글꼴이 고딕뿐이었다
    font_files = [str(p.resolve()) for p in sorted(cfg.abs(Path(cc.fonts_dir)).rglob("*.tt[fc]"))]
    long_side = cc.image_long_side
    scale = min(1.0, long_side / max(w, h))
    hint = f"참고용 기계 번역: {title_ko}\n" if title_ko else ""
    terms = (glossary or {}).get("terms") or []
    if rules := glossary_prompt(glossary or {}):
        hint += f"작품 용어집(제목·부제·띠 문구에 모두 반드시 따른다):\n{rules}\n"
    if ask := (glossary or {}).get("cover"):
        hint += f"이 표지에 대해 사용자가 정한 것(아래 다른 지시보다 우선한다):\n{ask}\n"
    spots = damaged_spots(a, np.asarray(clean), mask, core, min_px=int(0.0004 * w * h))
    # '반드시 덮어라' 로 쓰면 그 옆 배지까지 통째로 덮었다. 원본 제목이 걸쳤던 만큼만 걸치라고 한다
    spot_txt = (" 다음 자리(원래 크기 좌표 x1,y1,x2,y2)는 다른 그림의 가장자리가 제목 밑에 깔려 있던 곳이라 지운 뒤 얼룩이"
                " 남았을 수 있다: " + ", ".join(str(b) for b in spots) + ". 원본에서 제목이 걸쳐 있던 만큼만 글자나"
                " 흰 테두리를 걸쳐 얼룩을 가린다.") if spots else ""
    if located:
        # 비전 모델이 읽은 원문을 그대로 쓴다(분할 모델이 놓친 로고는 OCR 결과도 없다)
        blocks = [{"box": b["box"], "ja": b["text"]} for b in located]
        if not title_ja:
            title_ja = " ".join(b["text"] for b in located if b["label"] == "title")
        glyph = _glyph_from_blocks(located) or _glyph(a, items, cc.min_area)
    else:
        glyph = _glyph(a, items, cc.min_area)
        blocks = []
    for it in ([] if located else items or []):
        bx = [int(v) for v in it["box"]]
        if it.get("cls") == "text" and (bx[2] - bx[0]) * (bx[3] - bx[1]) >= cc.min_area * w * h:
            ja = ""
            for r in regions or []:
                rb = r.box
                inter = max(0, min(bx[2], rb[2]) - max(bx[0], rb[0])) * max(0, min(bx[3], rb[3]) - max(bx[1], rb[1]))
                if inter >= 0.5 * max(1, (rb[2] - rb[0]) * (rb[3] - rb[1])) and r.text_ja.strip():
                    ja += r.text_ja + " "
            blocks.append({"box": bx, "ja": ja.strip()})
    text = _FIRST.format(target=cfg.translate.target_lang, scale=scale, title_ja=title_ja or "(없음)", hint=hint,
                         area=_area(mask), w=w, h=h, fonts=_font_list(font_files), glyph=glyph,
                         min_size=int(glyph * 0.7), cover_spots=spot_txt,
                         blocks=json.dumps(blocks, ensure_ascii=False))
    rec: dict[str, Any] = {"rounds": [], "spots": spots, "glyph": glyph, "locate": loc_rec}
    ys, xs = np.where(mask > 0)
    pad = int(0.03 * max(w, h))
    crop_box = (max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad),
                min(w, int(xs.max()) + pad), min(h, int(ys.max()) + pad))
    letters = lettering_only(image, mask)
    blank = Image.new("RGB", image.size, (128, 128, 128))
    title_crop = letters.crop(crop_box)
    # 견본 글은 기계 번역 제목 앞부분(빠진 글자가 네모로 보이게), 없으면 고정 문구
    sample = re.sub(r"\s+", " ", title_ko).strip()[:10] or _SPECIMEN_TEXT
    data, usage, err = call_model(cfg, [_image_block(letters, long_side), _image_block(title_crop, 1280), _image_block(_specimen(font_files, sample), 1568),
                                         {"type": "text", "text": text}], _SCHEMA,
                                   model=cc.model, effort=cc.effort, timeout=cc.timeout, page=src.name, stage=STAGE, crops=True)
    log(usage_line(usage, "Claude 표지 1회차") if usage else "Claude 표지 1회차")
    if err or not data:
        return None, {"error": err or "답 없음", **rec}
    if _blank(data.get("svg", "")):
        # 그리기를 거절하면 빈 SVG 를 돌려준다. 그걸 얹으면 제목·배지를 지운 바탕만 표지로 남았다
        # (Sei Shoujo Gakuen 2: 'R18' 배지가 검은 팔각형만 남음). 그리지 않았으면 실패로 보고 원본을 둔다
        return None, {"error": f"AI가 제목을 그리지 않음: {data.get('notes', '')}".strip(), **rec}
    out = None
    from .lettering import FIX_SIDEWAYS, sideways

    rounds = max(1, cc.rounds)
    n, bad = 0, []
    while n < rounds:
        n += 1
        if n > 1:
            fix = FIX_SIDEWAYS if sideways(data["svg"]) else _AGAIN
            if bad:
                fix = ("반드시 고칠 것: 용어집이 금지한 낱말을 썼다 — " + ", ".join(f"'{x}' → '{y}'" for x, y in bad)
                       + ". 제목·부제·띠 문구에서 모두 바꾼다.\n" + fix)
            logo = _compose(blank, data["svg"], font_files)
            # 전체 표지만 보여 주면 글자 질감 차이가 안 보여 '거의 그대로' 내곤 했다. 제목 자리를 확대해 나란히 보여 준다
            new, usage, err = call_model(cfg, [_image_block(letters, long_side), _image_block(logo, long_side),
                                                _image_block(title_crop, 1024), _image_block(logo.crop(crop_box), 1024),
                                                {"type": "text", "text": fix + data["svg"]}], _SCHEMA,
                                          model=cc.model, effort=cc.effort, timeout=cc.timeout,
                                          page=src.name, stage=STAGE, crops=True)
            log(usage_line(usage, f"Claude 표지 {n}회차") if usage else f"Claude 표지 {n}회차")
            if err or not new or _blank(new.get("svg", "")):
                log(f"  고치기 실패, 앞 회차 것을 쓴다: {err or (new or {}).get('notes', '빈 SVG')}")
                break
            data = new
        bad = wrong_words(terms, data.get("title_ko", ""), data["svg"])
        if n == rounds and (bad or sideways(data["svg"])) and rounds < cc.rounds + 1:
            rounds += 1                               # 마지막 회차에도 글줄을 눕혔으면 한 번 더(규칙을 가끔 어긴다)
        try:
            cur = _compose(clean, data["svg"], font_files)
        except Exception as ex:  # noqa: BLE001  SVG 가 깨졌으면 앞 회차 것을 쓴다
            log(f"  SVG 를 그리지 못함({ex}), 앞 회차 것을 쓴다")
            if out is None:
                return None, {"error": f"SVG 를 그리지 못함: {ex}", **rec}
            break
        out = cur
        rec["rounds"].append({"title_ko": data.get("title_ko", ""), "notes": data.get("notes", ""), "usage": usage})
        if work is not None:
            d = work / "cover"
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{src.stem}_round{n}.svg").write_text(data["svg"], encoding="utf-8")
    # 제목은 첫 회차 것을 믿는다(고치는 회차에서 '2차 수정' 같은 말을 넣기도 했다)
    titles = [r["title_ko"] for r in rec["rounds"]] or [data.get("title_ko", "")]
    rec["title_ko"] = next((t for t in titles if not wrong_words(terms, t, "")), titles[0])
    if bad:
        log("  용어집이 금지한 낱말이 표지에 남았습니다: " + ", ".join(x for x, _ in bad))
    if work is not None and out is not None:
        clean.save(work / "cover" / f"{src.stem}_clean.png")
        (work / "cover" / f"{src.stem}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    return out, rec
