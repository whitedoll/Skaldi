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
- 글꼴은 모두 'Nanum Brush Script'(붓펜 손글씨)로 통일한다. 이 글꼴은 획이 가늘다 — 굵은 원문이면 같은 색 stroke(글자
  크기의 4~8%, stroke-linejoin round)를 채움 아래에 깔아 획을 두껍게 한다. ♡ 는 이 글꼴에 없으니 ♡ 만 'Jua' 로 쓴다.
  거칠기 필터(feTurbulence·feDisplacementMap)는 쓰지 않는다 — 획이 부서져 읽기 어려웠다.
- 글자 크기를 과감하게 바꿔 자리를 채운다(글자를 하나씩 <text> 로). 글자마다 크기를 원문 글자 크기의 0.6~1.8 배 사이에서
  크게 달리하고, 기울기(-25~25°)·높낮이도 달리한다. 힘준 첫 글자나 끝 글자는 가장 크게(원문 글자의 1.5 배 이상), 늘어지는
  소리(엇·읏·~·♡)는 점점 작아지며 흐르게. 글자 수가 적어 자리가 남으면 글자를 키워 원문이 차지하던 높이·폭을 거의 다 채운다
  (원문 글자들의 바깥 상자와 번역 글자들의 바깥 상자가 비슷해야 한다). 글자끼리 살짝 맞닿을 만큼 붙이되 크게 겹치지 않게.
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


def erase_mask(image: np.ndarray, rs: list[Region], layout: list[dict] | None) -> np.ndarray:
    """지울 자리(0/255). 영역과 겹치는 분할 모델 글자·효과음 다각형, 없으면 영역 안의 잉크 조각."""
    from . import layout as L
    from .columns import ink_glyph_mask

    h, w = image.shape[:2]
    m = np.zeros((h, w), np.uint8)
    for r in rs:
        x1, y1, x2, y2 = r.box
        got = False
        for it in layout or []:
            if it.get("cls") not in ("text", "onomatopoeia", "sfx") or float(it.get("conf", 0)) < 0.2:
                continue
            bx = it["box"]
            if (bx[2] - bx[0]) * (bx[3] - bx[1]) > 4 * max(1, (x2 - x1) * (y2 - y1)):
                continue                        # 여러 효과음을 묶은 큰 덩어리는 빼고 그 영역 것만
            inter = max(0, min(x2, bx[2]) - max(x1, bx[0])) * max(0, min(y2, bx[3]) - max(y1, bx[1]))
            if inter >= 0.3 * max(1, (bx[2] - bx[0]) * (bx[3] - bx[1])) or inter >= 0.5 * max(1, (x2 - x1) * (y2 - y1)):
                pm = L.rasterize(it, (h, w))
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
        return m
    lum = image.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    k = max(3, int(0.008 * w) | 1)
    grown = cv2.dilate(m, np.ones((k, k), np.uint8))
    m = m | (grown & (((lum > 190) | (lum < 90)).astype(np.uint8) * 255))
    return m | (cv2.dilate(m, np.ones((5, 5), np.uint8)) & grown)


def erase(cfg: Config, eraser, original: Image.Image, rendered: Image.Image, page: Page,
          rs: list[Region]) -> Image.Image:
    """rendered(Pillow 로 다른 글을 그린 결과)에서 rs 자리의 원문을 지운다. 마스크는 원본에서 잡는다."""
    a = np.asarray(original.convert("RGB"))
    mask = erase_mask(a, rs, page.layout)
    if not mask.any():
        return rendered
    e = cfg.erase
    old = (e.lama_size, e.lama_feather)
    e.lama_size, e.lama_feather = cfg.review.letter_lama_size, max(2, e.lama_feather)
    try:
        return Image.fromarray(eraser._inpaint(np.asarray(rendered.convert("RGB")).copy(), mask))
    finally:
        e.lama_size, e.lama_feather = old


def _font_files(cfg: Config) -> list[str]:
    root = cfg.abs(Path("fonts"))
    return [str(p.resolve()) for p in sorted(root.rglob("*.tt[fc]"))]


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


def design(cfg: Config, src: Path, original: Image.Image, erased: Image.Image, rs: list[Region],
           log=print) -> tuple[str | None, list[dict[str, Any]], str]:
    """SVG 를 만든다. 인쇄체 긴 글은 직접, 나머지는 Claude 에게. (SVG 또는 None, 회차별 토큰, 오류).

    페이지 전체는 줄여 보내므로 효과음 획의 모양이 뭉개진다. 영역마다 원본 조각을 크게 따로 붙이고, 사람이 고른 참고 식자
    예시(review.letter_reference)가 있으면 그것도 붙인다 — 예시가 있으니 말랑한 손글씨 느낌이 바로 나왔다(nashio 20쪽)."""
    from .review import _image_block, call_claude, usage_line

    rc = cfg.review
    w, h = original.size
    plain = [r for r in rs if is_plain(r)]
    rs = [r for r in rs if not is_plain(r)]
    extra = plain_svg(cfg, plain, w, h) if plain else ""
    if not rs:
        return _merge(None, extra, w, h), [], ""
    scale = min(1.0, rc.image_long_side / max(w, h))
    hx = lambda v: "#%02x%02x%02x" % tuple(v) if v else None   # noqa: E731
    listing = [{"id": r.id, "box": r.box, "ja": r.text_ja, "ko": r.text_ko,
                "style": "hand" if r.style == "hand" else ("bold" if r.weight == "bold" else "plain"),
                "fill": hx(r.color_fix), "outline": hx(r.outline_fix)} for r in rs]
    files = _font_files(cfg)
    ref = cfg.abs(Path(rc.letter_reference)) if rc.letter_reference else None
    ref = ref if ref is not None and ref.exists() else None
    text = _PROMPT.format(target=cfg.translate.target_lang, scale=scale, items=json.dumps(listing, ensure_ascii=False),
                          w=w, h=h, fonts=_font_list(files),
                          ref_note=", 마지막은 참고 식자 예시(다른 작품의 한국어판 — 이런 생동감 있는 손글씨 식자 느낌을 낸다)" if ref else "")
    content = [_image_block(original, rc.image_long_side), _image_block(erased, rc.image_long_side)]
    for r in rs:
        content += [{"type": "text", "text": f"영역 #{r.id} 원본 조각"}, _image_block(_crop(original, r.box), 768)]
    if ref:
        content += [{"type": "text", "text": "참고 식자 예시"}, _image_block(ref, 1280)]
    content.append({"type": "text", "text": text})
    data, usage, err = call_claude(cfg, content, _SCHEMA, model=rc.model, effort=rc.effort,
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
        new, usage, err = call_claude(cfg, cont, _SCHEMA, model=rc.model,
                                      effort=rc.effort, timeout=rc.timeout, page=src.name, stage=STAGE)
        if usage:
            usages.append(usage)
            log(usage_line(usage, f"Claude 식자 {n}회차"))
        if err or not new or not new.get("svg"):
            break
        svg = new["svg"]
    if sideways(svg):                              # 눕힌 글줄은 한 번 더 고치게 한다(규칙을 줘도 가끔 어긴다)
        log("  눕혀 쓴 글줄이 있어 한 번 더 고칩니다")
        new, usage, err = call_claude(cfg, [_image_block(original, rc.image_long_side),
                                            {"type": "text", "text": FIX_SIDEWAYS + svg}], _SCHEMA, model=rc.model,
                                      effort=rc.effort, timeout=rc.timeout, page=src.name, stage=STAGE)
        if usage:
            usages.append(usage)
        if not err and new and new.get("svg"):
            svg = new["svg"]
    return _merge(svg, extra, w, h) if extra else svg, usages, ""


def apply_cached(cfg: Config, eraser, original: Image.Image, rendered: Image.Image, page: Page) -> Image.Image | None:
    """page.lettering 에 지금 대상과 같은 서명의 SVG 가 있으면 지우고 얹은 결과를, 없으면 None."""
    rs = items(page)
    lt = page.lettering or {}
    if not rs or lt.get("sig") != signature(rs) or not lt.get("svg"):
        return None
    try:
        return compose(erase(cfg, eraser, original, rendered, page, rs), lt["svg"], _font_files(cfg))
    except Exception:  # noqa: BLE001  깨진 SVG 면 손글씨 없이 둔다
        return None
