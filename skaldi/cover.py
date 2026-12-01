"""표지 제목 로고를 Claude 가 SVG 로 다시 그린다(--cover).

표지 제목은 손으로 디자인한 큰 로고라(그라데이션·두꺼운 흰 테두리·계단식 배치) 보통 대사처럼 지우고 고딕으로
쓰면 어색하다. 그래서 그림은 Claude 에게 맡긴다. Claude 는 이미지를 만들지는 못하지만 SVG 는 잘 짠다.

1. 분할 모델의 글자 마스크 중 큰 것(제목)을 테두리까지 넓혀 LaMa 로 지운다. 넓힐 때는 아주 밝은 픽셀(흰 테두리)과
   아주 어두운 픽셀(테두리 바깥의 가는 선)로만 넓힌다. 밝은 쪽만 넓히면 어두운 선이 남아 얼룩으로 번졌고, 고르게
   넓히면 맞닿은 권수 배지 「3」 오른쪽 가장자리를 통째로 갉아 그 자리를 덮느라 로고가 배지를 가렸다(nashio 3권).
2. 원본·지운 표지를 보여 주고 한국어 제목과 SVG 로고를 받는다(글꼴은 fonts/ 의 것만).
3. resvg 로 그려 지운 표지에 얹고, 그 결과를 다시 보여 주며 고치게 한다(cover.rounds 번).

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
from .review import _image_block, call_claude, usage_line

STAGE = "Claude 표지"

_SCHEMA = {"type": "object", "properties": {
    "title_ko": {"type": "string"}, "svg": {"type": "string"}, "notes": {"type": "string"},
    "unerased": {"type": "array", "items": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4}}},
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
}

_FIRST = """일본 만화 표지의 제목 로고를 {target}로 바꿔 그린다. 너는 로고 디자이너다.
첫 이미지는 원본 표지, 둘째는 제목을 지운 표지다(둘 다 {scale:.2f} 배로 줄여 보냈다. SVG 는 원래 크기 좌표로 그린다).
판독기가 읽은 제목(틀리거나 빠졌을 수 있으니 원본 이미지에서 직접 읽어라): {title_ja}
{hint}
할 일:
1) 표지에 어울리게 {target} 제목을 정한다. 뜻은 살리고, 말장난이 있으면 살린다. 너무 길면 표지 제목답게 다듬는다.
2) 지운 표지 위에 얹을 제목 로고를 SVG 하나로 그린다. 셋째 이미지는 원본 제목 글자를 크게 잘라 낸 것이다 — 이 글자의
   모양을 최대한 닮게 그린다: 손글씨인지 인쇄체인지, 획 굵기와 굵기 변화, 획 끝 모양, 글자 폭·자간, 색·그라데이션·
   번짐(glow)·테두리. 아래 글꼴 중 가장 닮은 것을 고르고(붓펜·펜 손글씨면 'Nanum Brush Script'·'Nanum Pen'), 굵기는 같은
   색 stroke 로, 번짐은 feGaussianBlur 로 맞춘다. 배치는 가로쓰기가 기본이다 — 원본이 세로쓰기여도 제목은 원본 제목 자리를
   가로줄 여러 개로 크게 채운다. 글자를 세로로 쌓는 것은 폭이 글자 하나뿐인 좁은 띠 안에 써야 할 때만 한다.
   원본 제목이 있던 영역(대략 {area})을 원본처럼 크게 채운다 — 원본 글자 크기는 약 {glyph}px 이니 줄마다 글자 크기
   (font-size)를 {min_size}px 이상으로 하고, 가장 강조할 말은 더 크게 한다.
3) 지운 자리는 메웠지만 원래 글자 밑이던 곳, 특히 다른 그림(배지·로고·인물)과 맞닿은 가장자리는 얼룩이 남을 수 있다
   (둘째 이미지에서 보인다). 그런 얼룩은 글자나 테두리로 덮는다.{cover_spots} 인물 얼굴처럼 중요한 그림과 남아 있는
   다른 표지 요소(권수 배지·작가명 등)는 대부분 보이게 두되, 원본에서 제목이 걸쳐 있던 만큼은 걸쳐도 된다.
4) 지운 글 덩어리는 아래 목록과 같다. 제목뿐 아니라 부제·띠 문구·말풍선 문구까지 덩어리마다 그 자리에 번역을 그린다
   (지운 자리를 비워 두면 안 된다). 원본에서 글이 놓였던 띠·말칸 같은 바탕은 지우지 않았으니 그 위에 쓴다.
   지운 덩어리(원래 크기 좌표, ja 는 판독기가 읽은 원문 — 틀릴 수 있다): {blocks}
5) 일본어 제목·부제 글자 중 지워지지 않고 둘째 이미지에 그대로 남은 것이 있으면 그 상자(원래 크기 좌표 [x1,y1,x2,y2])를
   unerased 에 적는다 — 다음 회차 전에 그 자리를 지워 준다. 그 자리에도 번역이 들어가게 디자인한다(색 띠 위의 흰 글자처럼 띠는
   두고 글자만 지워지니 띠 위에 쓴다). 제목·부제·띠 문구가 아닌 그림 속 글자(배경 만화 칸의 대사·효과음 등)는 지우지도
   번역하지도 않는다.

SVG 규칙:
- <svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">. 배경은 투명(배경 사각형 금지).
- 글자는 <text> 로 쓰고 font-family 는 아래 글꼴만 쓴다:
{fonts}
- 흰 테두리는 같은 글자를 stroke 로 크게(stroke-linejoin="round") 먼저 그리고 그 위에 채움 글자를 겹치거나 paint-order 를 쓴다.
  linearGradient·filter(feDropShadow/feGaussianBlur)·transform(rotate/skewX) 를 써도 된다.
- 세로로 쓸 수밖에 없는 자리(좁고 긴 띠 등)는 글자를 하나씩 위에서 아래로 쌓아 쓴다 — 글자마다 따로 <text> 를 두고 글자는 모두 똑바로 세운다. 가로줄을 rotate(90)·rotate(-90) 로 눕혀 옆으로 읽게 만들면 안 된다.
- <image>, 외부 파일·URL, <script>, <foreignObject> 금지.
JSON 으로만 답한다: title_ko(정한 제목), svg(SVG 전체), notes(디자인 의도 한두 문장)."""

_AGAIN = """방금 네 SVG 를 지운 표지에 얹은 결과가 둘째 이미지다(첫 이미지는 원본 표지). 원본 제목 글자의 모양(손글씨·획 굵기·
번짐)을 더 닮게, 제목은 가로줄로 크게(세로로 쌓기는 좁은 띠 안에서만) 고친다. 원본 로고와 비교해
크기·배치·굵기·색·테두리·글자 간격·읽기 쉬움을 점검하고, 중요한 그림을 가리지 않는지, 지운 흔적(얼룩)이 로고에
덮였는지 본다. 고칠 점을 반영한 SVG 전체를 다시 낸다(같은 규칙). 이미 충분히 좋으면 거의 그대로 내도 된다.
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


def _area(mask: np.ndarray) -> str:
    ys, xs = np.where(mask > 0)
    return f"x {xs.min()}~{xs.max()}, y {ys.min()}~{ys.max()}"


def _blank(svg: str) -> bool:
    """그릴 것이 하나도 없는 SVG 인가(빈 <svg></svg>)."""
    return not re.search(r"<(text|path|g|use|image|rect|circle|ellipse|polygon|polyline|line|tspan)\b", svg or "")


def _compose(clean: Image.Image, svg: str, font_files: list[str]) -> Image.Image:
    import resvg_py

    png = resvg_py.svg_to_bytes(svg_string=svg, font_files=font_files, skip_system_fonts=True)
    logo = Image.open(io.BytesIO(bytes(png))).convert("RGBA")
    if logo.size != clean.size:
        logo = logo.resize(clean.size)
    return Image.alpha_composite(clean.convert("RGBA"), logo).convert("RGB")


def redraw_cover(cfg: Config, eraser, src: Path, image: Image.Image, items: list[dict] | None,
                 title_ja: str = "", title_ko: str = "", work: Path | None = None,
                 log=print, regions: list | None = None) -> tuple[Image.Image | None, dict[str, Any]]:
    """표지 한 장을 다시 그린다. (결과 그림 또는 None, 기록). 실패하면 None 과 이유를 돌려준다(원본을 둔다)."""
    cc = cfg.cover
    try:
        import resvg_py  # noqa: F401
    except ImportError:
        return None, {"error": "resvg-py 가 없다 (uv sync 로 설치)"}
    a = np.asarray(image.convert("RGB"))
    h, w = a.shape[:2]
    mask = title_mask(items, a, cc.min_area)
    if mask is None:
        return None, {"error": "분할 모델이 제목 글자를 찾지 못함"}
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
    spots = damaged_spots(a, np.asarray(clean), mask, core, min_px=int(0.0004 * w * h))
    # '반드시 덮어라' 로 쓰면 그 옆 배지까지 통째로 덮었다. 원본 제목이 걸쳤던 만큼만 걸치라고 한다
    spot_txt = (" 다음 자리(원래 크기 좌표 x1,y1,x2,y2)는 다른 그림의 가장자리가 제목 밑에 깔려 있던 곳이라 지운 뒤 얼룩이"
                " 남았을 수 있다: " + ", ".join(str(b) for b in spots) + ". 원본에서 제목이 그 그림에 걸쳐 있던 만큼만 글자나"
                " 흰 테두리를 걸쳐 얼룩을 가리고, 그 그림 자체는 대부분 보이게 둔다.") if spots else ""
    glyph = _glyph(a, items, cc.min_area)
    blocks = []
    for it in items or []:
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
    again = _AGAIN.replace("덮였는지 본다.", "덮였는지 본다." + (
        " 얼룩이 남았을 수 있는 자리: " + ", ".join(str(b) for b in spots) + " — 원본처럼 살짝만 걸쳐 가리고, 그 옆 그림"
        "(배지 등)을 원본보다 더 가리지 않는다." if spots else ""))
    rec: dict[str, Any] = {"rounds": [], "spots": spots, "glyph": glyph}
    ys, xs = np.where(mask > 0)
    pad = int(0.03 * max(w, h))
    title_crop = image.crop((max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad),
                             min(w, int(xs.max()) + pad), min(h, int(ys.max()) + pad)))
    data, usage, err = call_claude(cfg, [_image_block(image, long_side), _image_block(clean, long_side),
                                         _image_block(title_crop, 1280), {"type": "text", "text": text}], _SCHEMA,
                                   model=cc.model, effort=cc.effort, timeout=cc.timeout, page=src.name, stage=STAGE)
    log(usage_line(usage, "Claude 표지 1회차") if usage else "Claude 표지 1회차")
    if err or not data:
        return None, {"error": err or "답 없음", **rec}
    if _blank(data.get("svg", "")):
        # 그리기를 거절하면 빈 SVG 를 돌려준다. 그걸 얹으면 제목·배지를 지운 바탕만 표지로 남았다
        # (Sei Shoujo Gakuen 2: 'R18' 배지가 검은 팔각형만 남음). 그리지 않았으면 실패로 보고 원본을 둔다
        return None, {"error": f"Claude 가 제목을 그리지 않음: {data.get('notes', '')}".strip(), **rec}
    out = None
    from .lettering import FIX_SIDEWAYS, sideways

    rounds = max(1, cc.rounds)
    n = 0
    while n < rounds:
        n += 1
        if n > 1:
            fix = FIX_SIDEWAYS if sideways(data["svg"]) else again
            new, usage, err = call_claude(cfg, [_image_block(image, long_side), _image_block(out, long_side),
                                                {"type": "text", "text": fix + data["svg"]}], _SCHEMA,
                                          model=cc.model, effort=cc.effort, timeout=cc.timeout,
                                          page=src.name, stage=STAGE)
            log(usage_line(usage, f"Claude 표지 {n}회차") if usage else f"Claude 표지 {n}회차")
            if err or not new or _blank(new.get("svg", "")):
                log(f"  고치기 실패, 앞 회차 것을 쓴다: {err or (new or {}).get('notes', '빈 SVG')}")
                break
            data = new
        if n == rounds and sideways(data["svg"]) and rounds < cc.rounds + 1:
            rounds += 1                               # 마지막 회차에도 글줄을 눕혔으면 한 번 더(규칙을 가끔 어긴다)
        try:
            cur = _compose(clean, data["svg"], font_files)
        except Exception as ex:  # noqa: BLE001  SVG 가 깨졌으면 앞 회차 것을 쓴다
            log(f"  SVG 를 그리지 못함({ex}), 앞 회차 것을 쓴다")
            if out is None:
                return None, {"error": f"SVG 를 그리지 못함: {ex}", **rec}
            break
        out = cur
        boxes = [b for b in (data.get("unerased") or []) if isinstance(b, list) and len(b) == 4][:6]
        if boxes and not rec.get("reerased"):
            # Claude 가 짚은 남은 일본어 제목을 지우고 다음 회차에 그 지운 바탕 위에 다시 그리게 한다
            from .lettering import erase_mask
            from .page import Region

            rs_ = [Region(id=-1, kind="free_text", box=[max(0, b[0]), max(0, b[1]), min(w, b[2]), min(h, b[3])])
                   for b in boxes if b[2] > b[0] and b[3] > b[1]]
            m2 = erase_mask(a, rs_, items)
            for r_ in rs_:
                x1, y1, x2, y2 = r_.box
                area_ = max(1, (x2 - x1) * (y2 - y1))
                if (m2[y1:y2, x1:x2] > 0).sum() < 0.08 * area_:
                    m2[y1:y2, x1:x2] = 255          # 옅은 글자라 획이 거의 안 잡혔다(shuumatsu 'クール系')
            if m2.any():
                e = cfg.erase
                old = (e.lama_size, e.lama_feather)
                e.lama_size, e.lama_feather = cc.lama_size, cc.lama_feather
                try:
                    clean = Image.fromarray(eraser._inpaint(np.asarray(clean).copy(), m2))
                finally:
                    e.lama_size, e.lama_feather = old
                out = _compose(clean, data["svg"], font_files)
                rec["reerased"] = boxes
                log(f"  남은 일본어 제목 {len(boxes)}곳을 더 지웠습니다")
                if n == rounds:
                    rounds += 1                    # 더 지운 바탕에서 한 번 더 그리게 한다
        rec["rounds"].append({"title_ko": data.get("title_ko", ""), "notes": data.get("notes", ""), "usage": usage})
        if work is not None:
            d = work / "cover"
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{src.stem}_round{n}.svg").write_text(data["svg"], encoding="utf-8")
    # 제목은 첫 회차 것을 믿는다(고치는 회차에서 '2차 수정' 같은 말을 넣기도 했다)
    rec["title_ko"] = rec["rounds"][0]["title_ko"] if rec["rounds"] else data.get("title_ko", "")
    if work is not None and out is not None:
        clean.save(work / "cover" / f"{src.stem}_clean.png")
        (work / "cover" / f"{src.stem}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    return out, rec
