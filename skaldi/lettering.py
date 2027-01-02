"""손글씨 느낌의 외침·신음·효과음을 Claude 가 SVG 로 그린다(review.extras 로 번역하기로 한 영역).

글꼴은 나눔손글씨 붓(OFL)으로 통일했다. 둥근 Jua 와 견줘 원문 붓글씨·마커 글씨에 가까웠다(nashio 27쪽 きたッ·くるッ).

Pillow 고딕으로 쓰면 원문의 붓글씨·말랑한 효과음 글씨 느낌이 사라진다. 사람이 하는 식자처럼 손글씨 계열 글꼴에
회전·글자마다 다른 크기·두꺼운 테두리를 입히면 되는데, 그 디자인을 표지(cover.py)처럼 Claude 에게 맡긴다.

1. 대상 영역 자리의 원문을 지운다. 분할 모델의 글자·효과음 다각형 중 영역과 겹치는 것, 없으면 잉크 조각으로 마스크를
   잡고, 테두리까지 아주 밝은·어두운 픽셀로만 넓혀(cover.title_mask 와 같은 이유) LaMa 로 메운다.
2. 원본과 지운 그림, 영역 목록(번호·자리·번역·글자 모양·색)을 주고 그 자리들만 그린 SVG 를 받는다.
3. resvg 로 얹는다. SVG 는 page.lettering 에 서명과 함께 남겨, 같은 글을 다시 그릴 때(--rerender)는 Claude 를 안 부른다."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .config import Config
from .page import Page, Region

STAGE = "Claude 식자"

_SCHEMA = {"type": "object", "properties": {"svg": {"type": "string"}, "notes": {"type": "string"}},
           "required": ["svg"]}

_FONT_NOTES = {
    "Black Han Sans": "아주 굵고 각진 제목·외침용, ♡ 없음",
    "Jua": "둥글고 통통한 손글씨풍, 귀여운 외침·신음에 좋다, ♡ 있음",
    "Do Hyeon": "굵은 손글씨풍 고딕, ♡ 있음",
    "Dokdo": "거친 붓·마커 손글씨, 기합·효과음에 좋다, ♡ 없음",
    "Gaegu": "동글동글한 손글씨(굵게), ♡ 없음",
    "Nanum Brush Script": "붓글씨",
    "Nanum Pen": "펜글씨",
    "Hakgyoansim Mindeulleholssi R": "높이·기울기가 들쭉날쭉한 손글씨",
    "NanumSquareRound": "둥근 고딕(400/700/800)",
    "NanumGothic": "각진 고딕",
    "Noto Sans KR": "고딕 가변 100~900",
}

_PROMPT = """일본 만화 한 페이지의 외침·신음·효과음 글자를 {target}로 바꿔 그린다. 너는 만화 효과음 식자 전문가다.
첫 이미지는 원본, 둘째는 아래 영역들의 원문을 지운 페이지다(둘 다 {scale:.2f} 배). 그 뒤는 영역마다 원본 글자를 크게 잘라 낸
조각(앞에 영역 번호를 적었다){ref_note}. SVG 는 원래 크기 좌표로 그린다.

목표: 반듯한 글꼴로 '쓴' 느낌이 아니라 붓펜으로 빠르게 '그린' 손글씨 느낌. 원본 조각의 흐름·크기·기울기를 따른다.
- style 이 plain 인 영역(원문이 인쇄체 — 후기·설명문 같은 긴 글)은 손글씨로 쓰지 않는다: 'NanumSquareRound'(400)로 원문처럼
  반듯하게 여러 줄로, 원문 글자 크기로 쓴다(기울기·크기 변화 없이). 아래 붓·크기 변화 규칙은 그 밖의 영역에만 쓴다.
- 글꼴은 모두 '{hand}'(손글씨)로 통일한다. 이 글꼴은 획이 가늘다 — 굵은 원문이면 같은 색 stroke(글자
  크기의 4~8%, stroke-linejoin round)를 채움 아래에 깔아 획을 두껍게 한다. ♡·♥ 는 이 글꼴 것을 쓰지 않는다 — 하트를 쓰는 <text> 에는
  반드시 font-family="Jua" 를 붙인다.
  거칠기 필터(feTurbulence·feDisplacementMap)는 쓰지 않는다 — 획이 부서져 읽기 어려웠다.
- 글자 크기를 과감하게 바꿔 자리를 채운다(글자를 하나씩 <text> 로). 글자마다 크기를 원문 글자 크기의 0.6~1.8 배 사이에서
  크게 달리하고, 기울기(-25~25°)·높낮이도 달리한다. 힘준 첫 글자나 끝 글자는 가장 크게(원문 글자의 1.5 배 이상), 늘어지는
  소리(엇·읏·~·♡)는 점점 작아지며 흐르게. 글자 수가 적어 자리가 남으면 글자를 키워 원문이 차지하던 높이·폭을 거의 다 채운다
  (원문 글자들의 바깥 상자와 번역 글자들의 바깥 상자가 비슷해야 한다). 글자끼리 살짝 맞닿을 만큼 붙이되 크게 겹치지 않게.
  단 하트(♡·♥)는 이웃 글자에 닿지 않게 하트 크기의 10% 이상 띄운다. y 는 기준선이다: 붓글씨 받침(ㅇ·ㄹ·ㅅ 등)은 기준선 아래로
  글자 크기의 15~35% 내려오고, Jua 하트는 기준선 위로 하트 크기의 75% 솟는다. 받침 있는 글자 아래에 하트를 쌓을 때는
  하트의 y 를 (앞 글자 y + 앞 글자 크기×0.35 + 하트 크기×0.85) 이상으로 둔다.
- 테두리는 원본을 따른다. 영역 목록의 outline 이 null 이고 조각에서도 원본 글자에 테두리가 없으면 테두리를 넣지 않는다
  (글자 채움만). 원본에 흰 테두리가 있으면 둥근 흰 stroke(글자 크기의 15~22%, stroke-linejoin round)를, 흰 테두리 바깥에
  검은 선이 한 겹 더 있으면 그것까지 그린다. 글자 색(fill)도 원본을 따른다(회색 채움+검은 선 같은 것도 그대로).
- 원문 자리(box)를 원문만큼 크게 채운다. 읽을 수 있어야 한다 — 글자가 뒤집히거나 크게 겹치면 안 된다.
- 지운 자리에 남은 얼룩은 글자로 덮는다(테두리가 없는 원본이면 글자 크기·위치로 덮는다). 영역 밖의 그림·다른 글은 가리지 않는다.

영역(box 는 원래 크기 좌표 [x1,y1,x2,y2], fill·outline 은 검수가 본 원문 색, outline 이 null 이면 원문에 테두리 없음):
{items}

SVG 규칙:
- <svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">. 배경은 투명(배경 사각형 금지).
- font-family 는 아래 글꼴만 쓴다:
{fonts}
- transform(rotate/skewX/scale), <textPath>, 그림자 filter 는 써도 된다(기울기는 -25~25° 안에서만).
- 세로로 쓸 수밖에 없는 자리(좁고 긴 띠 등)는 글자를 하나씩 위에서 아래로 쌓아 쓴다 — 글자마다 따로 <text> 를 두고 글자는 모두 똑바로 세운다. 가로줄을 rotate(90)·rotate(-90) 로 눕혀 옆으로 읽게 만들면 안 된다.
- <image>, 외부 파일·URL, <script>, <foreignObject> 금지.
JSON 으로만 답한다: svg(SVG 전체), notes(한두 문장)."""

_AGAIN = """방금 SVG 를 얹은 결과가 둘째 이미지, 그 뒤는 영역마다 원본 조각과 지금 결과 조각을 나란히 붙인 것(왼쪽 원본 | 오른쪽 지금)이다.
원본의 흐름과 붓펜 손글씨 느낌에 더 가깝게 고치고, 글자가 원문 자리보다 작게 비어 보이면 크기 변화를 더 키워 채우고, 테두리·색은 원본과 같게(원본에 테두리가 없으면 없게) 맞춘다.
지운 얼룩이 드러나거나 다른 그림·글을 가리면 고친다. 읽기 쉬움은 지킨다. 고친 SVG 전체를 다시 낸다(같은 규칙).
지난 SVG:
"""


def items(page: Page) -> list[Region]:
    return [r for r in page.regions if r.render and r.lettering == "svg" and r.text_ko.strip()]


def signature(rs: list[Region]) -> str:
    """그릴 대상이 같은지 가리는 서명. 번호·번역·자리만 본다(굵기 등은 지우기 단계가 다시 재면서 바뀐다)."""
    raw = json.dumps([[r.id, r.text_ko, r.box] for r in rs], ensure_ascii=False)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def bubble_inside(lum: np.ndarray, r: Region, bubble: np.ndarray | None) -> np.ndarray | None:
    """말풍선 테두리 안쪽(페이지 크기 bool, 글자 자리 포함). 밝은 바탕이 어두운 테두리로 닫혀 있지 않으면 None.
    bubble 은 분할 모델의 말풍선 마스크. 테두리에 붙은 글자는 안쪽에서 빠지므로 이 마스크로 채운다."""
    x1, y1, x2, y2 = r.box
    h, w = lum.shape
    pad = max(x2 - x1, y2 - y1) + 8             # 붙은 말풍선 둘이 이어져 있어도 함께 들어오는 폭
    ox, oy = max(0, x1 - pad), max(0, y1 - pad)
    light = (lum[oy:min(h, y2 + pad), ox:min(w, x2 + pad)] >= 140).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(light, connectivity=4)
    if n < 2:
        return None
    i = 1 + int(np.argmax(np.bincount(lab[y1 - oy:y2 - oy, x1 - ox:x2 - ox].ravel(), minlength=n)[1:]))
    x, y, bw, bh = (int(v) for v in st[i, :4])
    if x == 0 or y == 0 or x + bw == light.shape[1] or y + bh == light.shape[0]:
        return None
    cnts, _ = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    body = cv2.drawContours(np.zeros_like(light), cnts, -1, 1, -1)
    if body.sum() < 0.6 * (x2 - x1) * (y2 - y1):
        return None                             # 글자 획 사이나 그림 조각이다
    if bubble is not None:
        edge = 2 * max(3, int(0.004 * w)) + 1
        body |= cv2.erode((bubble > 0).astype(np.uint8), np.ones((edge, edge), np.uint8))[
            oy:oy + light.shape[0], ox:ox + light.shape[1]]
    out = np.zeros((h, w), bool)
    out[oy:oy + light.shape[0], ox:ox + light.shape[1]] = body > 0
    return out


def _inside(lum: np.ndarray, r: Region, bubble: np.ndarray | None) -> tuple[np.ndarray | None, bool]:
    """(bubble_inside, 틈을 메워 찾았나). 분할 모델이 말풍선을 못 본 보탠 말풍선이면 틈을 메워 한 번 더 본다."""
    from . import layout as L

    inside = bubble_inside(lum, r, bubble)
    if inside is None and bubble is None and L.BUBBLE_NOTE in r.notes:
        inside = L.sealed_bubble(lum, r.box)
        return inside, inside is not None
    return inside, False


def erase_mask(image: np.ndarray, rs: list[Region], layout: list[dict] | None) -> np.ndarray:
    """지울 자리(0/255). 영역과 겹치는 분할 모델 글자·효과음 다각형, 없으면 영역 안의 잉크 조각.
    테두리가 닫힌 말풍선에서는 그 안쪽만 지워 말풍선을 남긴다."""
    from . import layout as L
    from .columns import ink_glyph_mask

    h, w = image.shape[:2]
    lum = image.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    k = max(3, int(0.008 * w) | 1)
    bubbles = L.bubble_masks(layout, (h, w)) if any(r.kind == "bubble_text" for r in rs) else []

    def grow(m: np.ndarray) -> np.ndarray:
        grown = cv2.dilate(m, np.ones((k, k), np.uint8))
        m = m | (grown & (((lum > 190) | (lum < 90)).astype(np.uint8) * 255))
        return m | (cv2.dilate(m, np.ones((5, 5), np.uint8)) & grown)

    total = np.zeros((h, w), np.uint8)
    for r in rs:
        if r.notes == L.WHITE_NOTE:             # 분할 모델이 못 본 글씨라 픽셀로 잡는다
            from .inkplate import white_mask
            total |= white_mask(lum, r.box)
            continue
        if closed := closed_strokes(image, r, layout):
            total |= closed[0].astype(np.uint8) * 255
            continue
        m = np.zeros((h, w), np.uint8)
        x1, y1, x2, y2 = r.box
        got = whole = False
        bubble = L.bubble_for(r.box, bubbles) if r.kind == "bubble_text" else None
        for it in layout or []:
            if it.get("cls") not in ("text", "onomatopoeia", "sfx") or float(it.get("conf", 0)) < 0.2:
                continue
            bx = it["box"]
            if (bx[2] - bx[0]) * (bx[3] - bx[1]) > 4 * max(1, (x2 - x1) * (y2 - y1)):
                continue                        # 여러 효과음을 묶은 큰 덩어리는 빼고 그 영역 것만
            inter = max(0, min(x2, bx[2]) - max(x1, bx[0])) * max(0, min(y2, bx[3]) - max(y1, bx[1]))
            if inter >= 0.3 * max(1, (bx[2] - bx[0]) * (bx[3] - bx[1])) or inter >= 0.5 * max(1, (x2 - x1) * (y2 - y1)):
                pm = L.rasterize(it, (h, w))
                if bubble is not None and ((pm > 0) & (bubble > 0)).sum() >= 0.8 * (bubble > 0).sum():
                    whole = True                # 말풍선 모양을 통째로 글자로 잡은 것이다(Hanamaru 25쪽 おッ♥)
                    continue
                pad = int(0.15 * max(x2 - x1, y2 - y1))
                clip = np.zeros_like(pm)
                clip[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad] = 255
                m |= pm & clip
                got = True
        if not got:
            pad = 8
            cx1, cy1, cx2, cy2 = max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad)
            ink = ink_glyph_mask(image[cy1:cy2, cx1:cx2], inner=(x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1))
            m[cy1:cy2, cx1:cx2] |= ink.astype(np.uint8) * 255
        if not m.any():
            continue
        m = grow(m)
        inside, leaky = _inside(lum, r, bubble) if r.kind == "bubble_text" else (None, False)
        seen = m if leaky and got else np.zeros_like(m)     # 틈으로 새는 말풍선은 획이 테두리를 넘는다. 모델이 본 획은 다 지운다
        if inside is not None:
            m = np.where(inside, m, 0).astype(np.uint8)
            # 글자 마스크가 놓친 획을 채운다(ほ 의 굵은 왼쪽 획이 남았다). 가는 것은 말풍선 바탕의 빗금일 수 있어 두고 간다
            near = np.zeros_like(inside)
            near[max(0, y1 - 4):y2 + 4, max(0, x1 - 4):x2 + 4] = True
            ink = (lum < 140) & inside & near
            if L.BUBBLE_NOTE in r.notes and L.even_ground(lum, inside, m):
                # 보탠 말풍선은 모델이 획을 못 본 곳이 많다. 바탕이 고르면 붉은 글씨 같은 옅은 획까지 지운다. 모든 말풍선에
                # 쓰면 성긴 빗금 무늬가 지워졌다
                whole = True
                core = cv2.erode(inside.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                ink |= (np.abs(lum - np.median(lum[core & (m == 0)])) > L.ENCLOSED_TOL) & core & near
            ink = ink.astype(np.uint8)
            thick = cv2.distanceTransform(cv2.copyMakeBorder(ink, 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.DIST_L2, 3)[1:-1, 1:-1]
            least = 0.5 * float(thick[m > 0].max(initial=0))
            n, lab, _, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
            for c in range(1, n):
                part = lab == c
                if (m[part] > 0).mean() < 0.9 and (whole or thick[part].max() >= least):
                    m |= cv2.dilate(part.astype(np.uint8), np.ones((5, 5), np.uint8)) * 255
            m = np.where(inside, m, 0).astype(np.uint8) | seen
        total |= m
    return total


def closed_strokes(image: np.ndarray, r: Region, layout: list[dict] | None) -> tuple[np.ndarray, np.ndarray] | None:
    """말풍선 밖 글로 분류됐지만 닫힌 테두리 안에 든 글의 (획, 테두리 안쪽)."""
    from . import layout as L

    if r.kind == "bubble_text" or (ink := L.text_mask(layout, image.shape[:2])) is None:
        return None
    lum = image.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    return L.closed_strokes(lum, r.box, ink, L.stroke_grow(lum))


def closed_inside(image: np.ndarray, r: Region, layout: list[dict] | None) -> np.ndarray | None:
    """영역이 테두리가 닫힌 밝은 말풍선 안이면 그 안쪽(bubble_inside)."""
    from . import layout as L

    if r.kind != "bubble_text":
        return None
    lum = image.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    return _inside(lum, r, L.bubble_for(r.box, L.bubble_masks(layout, lum.shape)))[0]


def erase(cfg: Config, eraser, original: Image.Image, rendered: Image.Image, page: Page,
          rs: list[Region]) -> Image.Image:
    """rendered(다른 원문을 지운 그림)에서 rs 자리의 원문을 지운다. 마스크는 원본에서 잡는다. 번역문은 이 뒤에 쓴다."""
    from . import layout as L

    a = np.asarray(original.convert("RGB"))
    mask = erase_mask(a, rs, page.layout)
    if not mask.any():
        return rendered
    out = np.asarray(rendered.convert("RGB")).copy()
    for r in rs:
        inside = closed_inside(a, r, page.layout)
        if inside is None and (closed := closed_strokes(a, r, page.layout)):
            inside = closed[1]
        if inside is not None:
            L.paint_flat(a, out, mask, inside)
    if not mask.any():
        return Image.fromarray(out)
    e = cfg.erase
    old = (e.lama_size, e.lama_feather)
    e.lama_size, e.lama_feather = cfg.review.letter_lama_size, max(2, e.lama_feather)
    try:
        return Image.fromarray(eraser._inpaint(out, mask))
    finally:
        e.lama_size, e.lama_feather = old


def _font_files(cfg: Config) -> list[str]:
    root = cfg.abs(Path("fonts"))
    return [str(p.resolve()) for p in sorted(root.rglob("*.tt[fc]"))]


def hand_font(cfg: Config) -> tuple[str, str]:
    """외침·소리를 그리는 손글씨 글꼴의 (파일, 이름). 손글씨 대사와 같은 글꼴(render.fonts.hand)이라 한 책의 손글씨가 섞이지 않는다."""
    from PIL import ImageFont

    path = cfg.abs(Path(cfg.render.fonts.get("hand") or "fonts/NanumBrushScript-Regular.ttf"))
    if not path.exists():
        path = cfg.abs(Path("fonts/NanumBrushScript-Regular.ttf"))
    return str(path), ImageFont.truetype(str(path), 20).getname()[0]


def _font_list(files: list[str]) -> str:
    from PIL import ImageFont

    names = []
    for f in files:
        try:
            fam = ImageFont.truetype(f, 20).getname()[0]
        except Exception:  # noqa: BLE001
            continue
        if fam not in names:
            names.append(fam)
    return "\n".join(f'- "{n}"' + (f" ({_FONT_NOTES[n]})" if n in _FONT_NOTES else "") for n in names)


def compose(base: Image.Image, svg: str, font_files: list[str]) -> Image.Image:
    import io

    import resvg_py

    png = resvg_py.svg_to_bytes(svg_string=svg, font_files=font_files, skip_system_fonts=True)
    logo = Image.open(io.BytesIO(bytes(png))).convert("RGBA")
    if logo.size != base.size:
        logo = logo.resize(base.size)
    return Image.alpha_composite(base.convert("RGBA"), logo).convert("RGB")


# ---------------------------------------------------------------- 하트 띄우기
# Claude 는 글자마다 기준선(y)만 정하고 잉크가 어디까지 차는지는 모른다. 붓글씨(Nanum Brush Script)는 받침이 기준선 아래로
# 글자 크기의 15~35% 내려오고, 하트(Jua)는 기준선 위로 73% 솟아서, 세로로 쌓으면 하트가 위 글자 받침을 덮는다
# (실제 작업 손글씨 하트 290개 중 29% 가 이웃 글자와 겹쳤다: 흥♡ 앙♡ 응♡ 헐♥). 그린 뒤 코드로 하트를 옮겨 틈을 둔다.
HEARTS = "♡♥❤"
HEART_FONT = "Jua"                  # 붓글씨에는 ♡·♥ 자형이 없다. 빠지면 resvg 가 아무 글꼴이나 골라 대신 그린다
HEART_GAP = 0.10                    # 하트와 이웃 글자 잉크 사이에 둘 틈(하트 크기 대비)
HEART_MAX_SHIFT = 0.8               # 하트를 옮길 수 있는 거리 상한(하트 크기 대비). 더 멀면 줄여 본다
_TEXT_RE = re.compile(r"<text\b([^>]*)>([^<]*)</text>")


def _is_heart(t: str) -> bool:
    t = t.strip()
    return bool(t) and all(c in HEARTS for c in t)


def _heart_font(attrs: str) -> str:
    if "font-family" in attrs:
        return attrs
    return f' font-family="{HEART_FONT}"' + attrs


def _render_alpha(svg: str, font_files: list[str]) -> np.ndarray:
    """글자 채움만 그린 알파(테두리 stroke 는 빼고 잰다: 흰 테두리끼리 맞닿는 것은 괜찮다)."""
    import io

    import resvg_py

    flat = re.sub(r'stroke-width\s*=\s*"[^"]*"', 'stroke-width="0"', svg)
    flat = re.sub(r"stroke-width\s*:\s*[^;\"']+", "stroke-width:0", flat)
    png = resvg_py.svg_to_bytes(svg_string=flat, font_files=font_files, skip_system_fonts=True)
    return np.asarray(Image.open(io.BytesIO(bytes(png))).convert("RGBA"))[:, :, 3] > 40


def _keep_texts(svg: str, keep) -> str:
    """keep(번호, 속성, 글자) 가 False 인 <text> 는 글자를 비운다(자리·순서는 그대로)."""
    i = -1

    def sub(m: re.Match) -> str:
        nonlocal i
        i += 1
        return m.group(0) if keep(i, m.group(1), m.group(2)) else f"<text{m.group(1)}></text>"

    return _TEXT_RE.sub(sub, svg)


def _place(heart: np.ndarray, dt: np.ndarray, gap: float, size: float, away: tuple[float, float],
           allowed: np.ndarray | None = None) -> tuple[float, float, float] | None:
    """하트 마스크를 (dx, dy) 옮기고 s 배 줄였을 때 다른 잉크와 gap 이상 떨어지는 가장 가까운 자리. (dx, dy, s) 또는 None.
    allowed 가 있으면 하트가 그 안(원문 영역 상자 둘레)에만 놓인다 — 말풍선 밖 그림 위로 밀려나지 않게.

    away 쪽(이웃 잉크 반대편)을 먼저, 그다음 그 둘레 방향을 본다. 같은 거리면 away 에 가까운 방향을 고른다."""
    h, w = dt.shape
    ys, xs = np.nonzero(heart)
    cx, cy = xs.mean(), ys.mean()
    base = np.arctan2(away[1], away[0])
    best = None
    for s in (1.0, 0.85, 0.7):
        px, py = cx + (xs - cx) * s, cy + (ys - cy) * s
        step = max(1.0, size * 0.03)
        for k in range(0, int(HEART_MAX_SHIFT * size / step) + 1):
            r = k * step
            for da in ((0.0,) if r == 0 else (0, 0.4, -0.4, 0.8, -0.8, 1.3, -1.3)):
                a = base + da
                dx, dy = r * np.cos(a), r * np.sin(a)
                qx, qy = np.round(px + dx).astype(int), np.round(py + dy).astype(int)
                if qx.min() < 0 or qy.min() < 0 or qx.max() >= w or qy.max() >= h:
                    continue
                if allowed is not None and not allowed[qy, qx].all():
                    continue
                if dt[qy, qx].min() >= gap:
                    cost = r * (1 + 0.3 * abs(da))
                    if best is None or cost < best[0]:
                        best = (cost, dx, dy, s)
            if best is not None:
                return best[1], best[2], best[3]
    return None


def fix_hearts(svg: str, font_files: list[str], boxes: list[list[int]] | None = None) -> tuple[str, int]:
    """하트에 글꼴(Jua)을 채우고, 이웃 글자 잉크와 겹치거나 너무 붙은 하트를 옮겨(모자라면 조금 줄여) 틈을 둔다.
    (고친 SVG, 옮긴 하트 수). 같은 하트가 테두리 무리·채움 무리에 두 번 들어 있으면 함께 옮긴다.
    boxes(손글씨 영역 상자들)를 주면 하트는 원래 놓인 상자(둘레 15% 여유) 밖으로 옮기지 않는다."""
    if not svg or not any(c in svg for c in HEARTS):
        return svg, 0
    svg = _TEXT_RE.sub(lambda m: f"<text{_heart_font(m.group(1))}>{m.group(2)}</text>" if _is_heart(m.group(2))
                       else m.group(0), svg)
    texts = [(m.group(1), m.group(2)) for m in _TEXT_RE.finditer(svg)]
    num = lambda a, k: (re.search(rf'\b{k}="([-\d.]+)"', a) or [None, None])[1]   # noqa: E731
    groups: dict[tuple, list[int]] = {}         # 같은 자리·같은 글자의 하트 → <text> 번호들
    for i, (a, t) in enumerate(texts):
        if _is_heart(t):
            groups.setdefault((num(a, "x"), num(a, "y"), t.strip(), num(a, "font-size")), []).append(i)
    moves: dict[int, str] = {}
    try:
        for idx in groups.values():
            mine = set(idx)
            heart = _render_alpha(_keep_texts(svg, lambda i, a, t: i in mine), font_files)
            if not heart.any():
                continue
            others = _render_alpha(_keep_texts(svg, lambda i, a, t: i not in mine), font_files)
            if not others.any():
                continue
            ys, xs = np.nonzero(heart)
            size = float(max(xs.max() - xs.min(), ys.max() - ys.min()) + 1)
            gap = max(2.0, HEART_GAP * size)
            dt = cv2.distanceTransform((~others).astype(np.uint8), cv2.DIST_L2, 3)
            if dt[heart].min() >= gap:
                continue
            # 이웃 잉크(하트 둘레 1.5배 안)의 무게중심 반대쪽으로 민다
            cx, cy = xs.mean(), ys.mean()
            r = int(size * 1.5)
            y1, y2, x1, x2 = max(0, int(cy) - r), int(cy) + r, max(0, int(cx) - r), int(cx) + r
            ny, nx = np.nonzero(others[y1:y2, x1:x2])
            away = (cx - (nx.mean() + x1), cy - (ny.mean() + y1)) if len(nx) else (0.0, 1.0)
            if abs(away[0]) + abs(away[1]) < 1e-6:
                away = (0.0, 1.0)
            allowed = None
            if boxes:
                H, W = heart.shape
                allowed = np.zeros((H, W), bool)
                for b in boxes:
                    bx1, by1, bx2, by2 = b
                    if not (bx1 - size <= cx <= bx2 + size and by1 - size <= cy <= by2 + size):
                        continue                        # 이 하트와 상관없는 영역
                    p = int(0.15 * max(bx2 - bx1, by2 - by1)) + 2
                    allowed[max(0, by1 - p):by2 + p, max(0, bx1 - p):bx2 + p] = True
                allowed |= heart                        # 지금 자리는 늘 허용(원래 상자를 조금 벗어나 그렸어도)
            got = _place(heart, dt, gap, size, away, allowed)
            if got is None:
                continue
            dx, dy, s = got
            # SVG transform 목록은 왼쪽이 바깥쪽이다: 기존 변환(회전 등)을 다 한 뒤 하트 중심 기준으로 줄이고 옮긴다
            t = f"translate({dx:.1f} {dy:.1f})"
            if s < 1.0:
                t += f" translate({cx:.1f} {cy:.1f}) scale({s:.2f}) translate({-cx:.1f} {-cy:.1f})"
            for i in idx:
                moves[i] = t
    except Exception:  # noqa: BLE001  재기에 실패하면 글꼴만 채운 SVG 를 그대로 쓴다
        return svg, 0
    if not moves:
        return svg, 0

    def add_transform(i: int, a: str, t: str) -> str:
        if i not in moves:
            return f"<text{a}>{t}</text>"
        m = re.search(r'\btransform="([^"]*)"', a)
        if m:
            a = a[:m.start()] + f'transform="{moves[i]} {m.group(1)}"' + a[m.end():]
        else:
            a += f' transform="{moves[i]}"'
        return f"<text{a}>{t}</text>"

    k = -1

    def sub(m: re.Match) -> str:
        nonlocal k
        k += 1
        return add_transform(k, m.group(1), m.group(2))

    return _TEXT_RE.sub(sub, svg), len({tuple(v) for v in groups.values() if v[0] in moves})


def _crop(img: Image.Image, b: list[int], pad: float = 0.15) -> Image.Image:
    x1, y1, x2, y2 = b
    px, py = int((x2 - x1) * pad), int((y2 - y1) * pad)
    return img.crop((max(0, x1 - px), max(0, y1 - py), min(img.width, x2 + px), min(img.height, y2 + py)))


def _pair(a: Image.Image, b: Image.Image) -> Image.Image:
    out = Image.new("RGB", (a.width + b.width + 10, max(a.height, b.height)), "white")
    out.paste(a, (0, 0))
    out.paste(b, (a.width + 10, 0))
    return out


_SIDEWAYS = __import__("re").compile(r"rotate\(\s*[-+]?(?:9\d|8[5-9]|2[67]\d)(?:\.\d+)?(?![\d.])")


def sideways(svg: str) -> bool:
    """글줄을 90° 가까이 눕혀 옆으로 읽게 만든 곳이 있는가(세로쓰기는 글자를 세워 쌓아야 한다)."""
    return bool(_SIDEWAYS.search(svg or ""))


FIX_SIDEWAYS = ("고칠 것: 글줄을 rotate 로 90° 가까이 눕혀 옆으로 읽게 쓴 곳이 있다. 세로로 써야 하는 자리는 글자를 하나씩 "
                "위에서 아래로 쌓고 글자는 모두 똑바로 세운다(글자마다 따로 <text>). rotate 는 -25~25° 안에서만 쓴다. "
                "고친 SVG 전체를 다시 낸다(같은 규칙). 지난 SVG:\n")


def is_plain(r: Region) -> bool:
    """원문이 인쇄체 긴 글(후기·설명문)인가. 이런 것은 손글씨로 그리면 읽기 어렵다(shuumatsu 41쪽 후기를 붓으로 그렸다).
    Claude 에게 '반듯하게 쓰라'고만 하면 무시하고 붓으로 그려서, 여기서 직접 그린다."""
    return r.style != "hand" and r.weight != "bold" and len(r.text_ko) >= 12


def _xml(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def plain_svg(cfg: Config, rs: list[Region], w: int, h: int) -> str:
    """인쇄체 긴 글을 둥근 고딕으로 원문 자리에 반듯하게 줄바꿈해 쓴 SVG 조각(<g>). 원문이 왼쪽 맞춤이라 왼쪽에 붙인다."""
    from .textfit import fit_text

    font_path = str(cfg.abs(Path("fonts/NanumSquareRoundR.ttf")))
    out = []
    for r in rs:
        x1, y1, x2, y2 = r.box
        bw, bh = max(10, x2 - x1), max(10, y2 - y1)
        base = int(r.glyph_px or r.src_font_size or 40)
        size, lines, _ = fit_text(r.text_ko, font_path, bw, bh, base, max(10, base // 2), 1.4)
        fill = "#%02x%02x%02x" % tuple(r.color_fix) if r.color_fix else "#000000"
        rows = "".join(f'<text x="{x1}" y="{y1 + int(size * (1.1 + 1.4 * i))}">{_xml(ln)}</text>'
                       for i, ln in enumerate(lines))
        out.append(f'<g font-family="NanumSquareRound" font-weight="400" font-size="{size}" fill="{fill}">{rows}</g>')
    return "".join(out)


def _merge(svg: str | None, extra: str, w: int, h: int) -> str:
    if not svg:
        return f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">{extra}</svg>'
    i = svg.rfind("</svg>")
    return svg[:i] + extra + svg[i:] if i >= 0 else svg


_TWO_IMAGES = "첫 이미지는 원본, 둘째는 아래 영역들의 원문을 지운 페이지다(둘 다 {scale:.2f} 배)"


def listing(rs: list[Region]) -> list[dict[str, Any]]:
    """모델에 보낼 영역 목록(번호·자리·원문·번역·글자 모양·색)."""
    hx = lambda v: "#%02x%02x%02x" % tuple(v) if v else None   # noqa: E731
    return [{"id": r.id, "box": r.box, "ja": r.text_ja, "ko": r.text_ko,
             "style": "hand" if r.style == "hand" else ("bold" if r.weight == "bold" else "plain"),
             "fill": hx(r.color_fix), "outline": hx(r.outline_fix)} for r in rs]


def request(cfg: Config, original: Image.Image, erased: Image.Image | None, rs: list[Region], files: list[str],
            rules: str = "") -> list[dict[str, Any]]:
    """식자 요청 내용(그림·글 블록). rules 를 주면 SVG 규칙 대신 그 답 형식을 쓰고, 지운 페이지와 참고 예시는 뺀다
    (letter_local.py: 자리만 정하는 데는 필요 없고, 로컬에서는 그림 읽는 시간이 절반을 넘는다)."""
    from .review import _image_block

    rc = cfg.review
    w, h = original.size
    ref = cfg.abs(Path(rc.letter_reference)) if rc.letter_reference else None
    ref = ref if ref is not None and ref.exists() and not rules else None
    template = _PROMPT
    if rules:
        template = _PROMPT.split("SVG 규칙:")[0].replace(_TWO_IMAGES, "첫 이미지는 원본이다({scale:.2f} 배)")
    text = template.format(hand=hand_font(cfg)[1], target=cfg.translate.target_lang, scale=min(1.0, rc.image_long_side / max(w, h)),
                           items=json.dumps(listing(rs), ensure_ascii=False), w=w, h=h, fonts=_font_list(files),
                           ref_note=", 마지막은 참고 식자 예시(다른 작품의 한국어판 — 이런 생동감 있는 손글씨 식자 느낌을 낸다)" if ref else "")
    content = [_image_block(im, rc.image_long_side) for im in ((original,) if rules else (original, erased))]
    for r in rs:
        content += [{"type": "text", "text": f"영역 #{r.id} 원본 조각"}, _image_block(_crop(original, r.box), 768)]
    if ref:
        content += [{"type": "text", "text": "참고 식자 예시"}, _image_block(ref, 1280)]
    content.append({"type": "text", "text": text + rules})
    return content


def design(cfg: Config, src: Path, original: Image.Image, erased: Image.Image, rs: list[Region],
           log=print) -> tuple[str | None, list[dict[str, Any]], str]:
    """SVG 를 만든다. 인쇄체 긴 글은 직접, 나머지는 Claude 에게. (SVG 또는 None, 회차별 토큰, 오류).

    페이지 전체는 줄여 보내므로 효과음 획의 모양이 뭉개진다. 영역마다 원본 조각을 크게 따로 붙이고, 사람이 고른 참고 식자
    예시(review.letter_reference)가 있으면 그것도 붙인다 — 예시가 있으니 말랑한 손글씨 느낌이 바로 나왔다(nashio 20쪽)."""
    from .review import _image_block, call_model, usage_line

    rc = cfg.review
    w, h = original.size
    plain = [r for r in rs if is_plain(r)]
    rs = [r for r in rs if not is_plain(r)]
    extra = plain_svg(cfg, plain, w, h) if plain else ""
    if not rs:
        return _merge(None, extra, w, h), [], ""
    files = _font_files(cfg)
    content = request(cfg, original, erased, rs, files)
    data, usage, err = call_model(cfg, content, _SCHEMA, model=rc.model, effort=rc.effort,
                                   timeout=rc.timeout, page=src.name, stage=STAGE)
    usages = [usage] if usage else []
    log(usage_line(usage, "Claude 식자 1회차") if usage else "Claude 식자 1회차")
    if err or not data or not data.get("svg"):
        return None, usages, err or "SVG 없음"
    svg = data["svg"]
    for n in range(2, max(1, rc.letter_rounds) + 1):
        try:
            cur = compose(erased, svg, files)
        except Exception as ex:  # noqa: BLE001
            return None, usages, f"SVG 를 그리지 못함: {ex}"
        cont = [_image_block(original, rc.image_long_side), _image_block(cur, rc.image_long_side)]
        for r in rs:
            cont += [{"type": "text", "text": f"영역 #{r.id} 원본 | 지금"},
                     _image_block(_pair(_crop(original, r.box), _crop(cur, r.box)), 1024)]
        cont.append({"type": "text", "text": _AGAIN + svg})
        new, usage, err = call_model(cfg, cont, _SCHEMA, model=rc.model,
                                      effort=rc.effort, timeout=rc.timeout, page=src.name, stage=STAGE)
        if usage:
            usages.append(usage)
            log(usage_line(usage, f"Claude 식자 {n}회차"))
        if err or not new or not new.get("svg"):
            break
        svg = new["svg"]
    if sideways(svg):                              # 눕힌 글줄은 한 번 더 고치게 한다(규칙을 줘도 가끔 어긴다)
        log("  눕혀 쓴 글줄이 있어 한 번 더 고칩니다")
        new, usage, err = call_model(cfg, [_image_block(original, rc.image_long_side),
                                            {"type": "text", "text": FIX_SIDEWAYS + svg}], _SCHEMA, model=rc.model,
                                      effort=rc.effort, timeout=rc.timeout, page=src.name, stage=STAGE)
        if usage:
            usages.append(usage)
        if not err and new and new.get("svg"):
            svg = new["svg"]
    svg, moved = fix_hearts(svg, files, [r.box for r in rs])   # 위 글자 받침을 덮은 하트를 옮겨 틈을 둔다
    if moved:
        log(f"  붙거나 겹친 하트 {moved}개를 띄웠습니다")
    return _merge(svg, extra, w, h) if extra else svg, usages, ""


def erase_cached(cfg: Config, eraser, original: Image.Image, clean: Image.Image, page: Page) -> Image.Image | None:
    """page.lettering 에 지금 대상과 같은 서명의 SVG 가 있으면 clean 에서 그 자리의 원문까지 지운 그림을, 없으면 None.

    다른 글을 쓰기 전에 지워야 한다. 다 쓴 그림에서 지우면 바로 옆에 새로 쓴 번역문까지 지워졌다(Takeda SS 084쪽: 분할
    모델이 손글씨와 옆 대사를 한 덩어리로 잡아 'OK☆ 소리…' 의 왼쪽이 뭉개졌다)."""
    rs = items(page)
    lt = page.lettering or {}
    if not rs or lt.get("sig") != signature(rs) or not lt.get("svg"):
        return None
    try:
        return erase(cfg, eraser, original, clean, page, rs)
    except Exception:  # noqa: BLE001  못 지우면 손글씨 없이 둔다
        return None


def apply_cached(cfg: Config, rendered: Image.Image, page: Page) -> Image.Image | None:
    """erase_cached 로 지운 그림에 다른 글을 다 쓴 rendered 위에 손글씨 SVG 를 얹은 결과. 못 얹으면 None."""
    rs = items(page)
    lt = page.lettering or {}
    if not rs or lt.get("sig") != signature(rs) or not lt.get("svg"):
        return None
    files = _font_files(cfg)
    if not lt.get("hearts_fixed"):                 # 예전에 그려 둔 SVG 도 다시 그릴 때 하트를 띄운다(Claude 는 안 부른다)
        try:
            lt["svg"], _ = fix_hearts(lt["svg"], files, [r.box for r in rs])
        except Exception:  # noqa: BLE001
            pass
        lt["hearts_fixed"] = True
    try:
        return compose(rendered, lt["svg"], files)
    except Exception:  # noqa: BLE001  깨진 SVG 면 손글씨 없이 둔다
        return None
