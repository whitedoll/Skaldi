"""표지 글자 자리를 로컬 비전 모델(Ollama)로 찾는다 — 표지 다시 그리기(cover.py)의 지울 자리.

분할 모델(koharu)은 Manga109 본문으로 배워서 표지의 장식 로고를 3분의 1쯤 통째로 놓쳤다(35장 중 10장, 확신도도
0.25~0.37 로 겨우 걸침). 상자를 낼 줄 아는 비전 모델에게 '제목·부제·문구가 어디냐'만 묻고, 실제로 지울 획은
그 상자 안에서 분할 모델 다각형과 픽셀(국소 대비 획)로 잡는다. 비전 모델 상자는 지우기 마스크로 쓰기엔 거칠다.

17장 비교(bench_cover_locate.py): qwen3-vl:30b-a3b-instruct 가 17/17 에 상자도 가장 꼭 맞았다.
gemma4 26B 2비트는 다 찾지만 4장에서 상자가 한 줄쯤 밀렸고, qwen3-vl:8b 는 반복 폭주로 2장을 놓쳤다.
번역과 같은 gemma4 26B 4비트로 바꾸면 모델 교체(권당 약 23초)가 없지만, qwen3-vl:30b 가 지우던 획의 77% 만 덮고(가장 나쁜
표지 44%) 제목 글자도 86% 만 맞게 읽었다(qwen 96%, 15장). gemma4 자리에서는 Hayai(67%)나 sonnet(77%)이 읽어도 나아지지 않았다.
좌표는 모델이 배운 형식으로 묻는다 — 둘 다 0~1000 정규화. 원래 픽셀로 물으면 엉뚱한 좌표가 나온다.
  Qwen3-VL  bbox_2d [x1, y1, x2, y2]      Gemma 4  box_2d [ymin, xmin, ymax, xmax]
Ollama 의 qwen3-vl:8b / :30b 기본 태그는 생각 전용판이라 think=False 를 무시하고 토큰을 생각에 다 써 답이 빈다
(-instruct 태그를 쓴다)."""
from __future__ import annotations

import base64
import io
import json
import re
import time

import cv2
import numpy as np
from PIL import Image

from .config import Config

_TASK = """This is the front cover of a Japanese comic book.
Find every block of Japanese lettering printed on the cover as cover design: the title logo (even when it is
heavily stylized, outlined, gradient or hand-drawn), subtitle, volume/episode number text, catch copy and banner text,
and the author name. Do NOT include small rating badges (R18, ADULT ONLY), publisher logos, or text that is part of
the artwork itself (speech in comic panels, writing on bodies or objects).
One block = one visually connected group of lettering (one line or one column of a logo). Give a tight box around
each block, including its outline/glow.
"""
_QWEN = """Output a JSON array only. Each item: {"bbox_2d": [x1, y1, x2, y2], "label": "title|subtitle|copy|author", "text": "<the Japanese text>"}.
Coordinates are relative, 0-1000 on both axes."""
_GEMMA = """Output a JSON array only. Each item: {"box_2d": [ymin, xmin, ymax, xmax], "label": "title|subtitle|copy|author", "text": "<the Japanese text>"}.
Coordinates are normalized to a 1000x1000 grid."""

# 지우지 않을 것: 등급 배지·출판사 표시. 모델이 하지 말라 해도 가끔 넣는다
_BADGE = re.compile(r"R-?18|ADULT|成年|成人|18禁|COMICS?|コミック|MEGASTORE|SHINGEKI", re.I)
_ITEM = re.compile(r'\{[^{}]*?"(?:bbox_2d|box_2d)"\s*:\s*\[[^\]]*\][^{}]*?\}')


def _schema(kind: str) -> dict:
    """답 형식. 개수를 묶어 같은 상자를 끝없이 되풀이하는 폭주를 끊는다(gemma4 가 17장 중 1장에서 20초를 썼다)."""
    key = "bbox_2d" if kind == "qwen" else "box_2d"
    item = {"type": "object", "required": [key, "label", "text"], "properties": {
        key: {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4},
        "label": {"type": "string", "enum": ["title", "subtitle", "copy", "author"]}, "text": {"type": "string"}}}
    return {"type": "array", "items": item, "maxItems": 16}


def _kind(model: str) -> str:
    return "gemma" if "gemma" in model.lower() else "qwen"


def _parse(text: str) -> list[dict]:
    """JSON 배열을 읽는다. 같은 줄을 반복하다 잘린 답(qwen3-vl:8b 에서 봤다)도 온전한 항목까지는 살린다."""
    s = text.strip()
    i, j = s.find("["), s.rfind("]")
    if 0 <= i < j:
        try:
            data = json.loads(s[i:j + 1])
            if isinstance(data, list):
                return [d for d in data if isinstance(d, dict)]
        except json.JSONDecodeError:
            pass
    out = []
    for m in _ITEM.finditer(s):
        try:
            out.append(json.loads(m.group(0)))
        except json.JSONDecodeError:
            continue
    return out


def _to_pixels(items: list[dict], kind: str, w: int, h: int) -> list[dict]:
    out, seen = [], set()
    for d in items:
        b = d.get("bbox_2d") if kind == "qwen" else d.get("box_2d")
        if not (isinstance(b, list) and len(b) == 4 and all(isinstance(v, (int, float)) for v in b)):
            continue
        x1, y1, x2, y2 = b if kind == "qwen" else (b[1], b[0], b[3], b[2])
        box = [int(x1 / 1000 * w), int(y1 / 1000 * h), int(x2 / 1000 * w), int(y2 / 1000 * h)]
        box = [max(0, min(w, box[0])), max(0, min(h, box[1])), max(0, min(w, box[2])), max(0, min(h, box[3]))]
        if box[2] - box[0] < 4 or box[3] - box[1] < 4 or tuple(box) in seen:
            continue                                    # 반복 폭주는 같은 상자를 되풀이한다
        seen.add(tuple(box))
        out.append({"box": box, "label": str(d.get("label") or "").lower(), "text": str(d.get("text") or "")})
    return out


def locate(cfg: Config, image: Image.Image, log=print) -> tuple[list[dict], dict]:
    """표지 글자 덩어리 [{box(원래 픽셀), label, text}] 와 기록. 실패하면 빈 목록(부르는 쪽이 분할 모델로 물러난다)."""
    import ollama

    cc = cfg.cover
    model = cc.locate_model
    kind = _kind(model)
    w, h = image.size
    im = image.convert("RGB")
    im.thumbnail((cc.locate_long_side, cc.locate_long_side))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    t = time.time()
    try:
        client = ollama.Client(host=cfg.llm.ollama_host, timeout=cc.timeout)
        # 번역에 쓰는 모델이면 그대로 올려 둔다(내리면 번역 때 다시 올리느라 약 11초). 다른 모델이면 바로 내려
        # 뒤이은 LaMa·번역 모델과 VRAM 을 다투지 않게 한다
        keep = None if model in (cfg.llm.vision_model, cfg.llm.translate_model) else 0
        r = client.chat(model=model, think=False, keep_alive=keep, format=_schema(kind),
                        messages=[{"role": "user", "content": _TASK + (_QWEN if kind == "qwen" else _GEMMA),
                                   "images": [base64.b64encode(buf.getvalue()).decode()]}],
                        options={"temperature": 0, "num_ctx": 8192, "num_predict": 1500})
        text = r["message"]["content"] or ""
    except Exception as e:  # noqa: BLE001  모델이 없거나 Ollama 가 꺼져 있다
        return [], {"model": model, "error": str(e)}
    blocks = _to_pixels(_parse(text), kind, w, h)
    rec = {"model": model, "seconds": round(time.time() - t, 1), "found": blocks}
    keep = [b for b in blocks if b["label"] != "author" and not _BADGE.search(b["text"])
            and (b["box"][2] - b["box"][0]) * (b["box"][3] - b["box"][1]) < 0.6 * w * h]
    rec["blocks"] = keep
    log(f"표지 글자 자리 {len(keep)}곳({model}, {rec['seconds']}초"
        + (f", 작가명·배지 {len(blocks) - len(keep)}곳 제외" if len(blocks) > len(keep) else "") + ")")
    return keep, rec


def _logo_mask(crop: np.ndarray, glyph: int) -> np.ndarray:
    """로고 글자 획 마스크(크롭 크기, 0/255). 상자째 지우면 제목 뒤의 인물까지 네모로 뭉개지므로 획만 잡는다.

    1) 색 대비: 채널마다 국소 중앙값과 40 넘게 다른 픽셀. 회색으로 재면 파랑 바탕 분홍 글자처럼 밝기가 비슷한 로고를 놓친다.
    2) 굵은 글자는 속이 국소 중앙값과 같아 테두리만 잡히므로, 테두리에 갇힌 구멍(글자 크기 정도까지)을 채운다.
    erase._art_text_mask 는 닫기 크기를 상자 짧은 변의 1/4 로 잡아, 여러 열을 묶은 상자에서 통째로 메워지거나
    (덮는 비율 85% 초과) 못 찾으면 상자 전체로 물러나 인물 얼굴까지 지웠다."""
    h, w = crop.shape[:2]
    if min(h, w) < 8:
        return np.zeros((h, w), np.uint8)
    # 국소 바탕 창은 글자보다 넓어야 굵은 획(性少女学園의 「2」, 획 폭 100px 넘음)의 속이 바탕과 다르게 잡힌다.
    # 81px 상한에서는 속이 중앙값이 돼 테두리만 지워지고 유령 글자가 남았다. 큰 창은 줄인 그림에서 잰다
    k = int(max(15, glyph * 1.2))
    s = min(1.0, 81 / k)
    small = cv2.resize(crop, (max(8, int(w * s)), max(8, int(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else crop
    ks = max(3, int(k * s)) | 1
    diff = np.zeros((h, w), np.int16)
    for c in range(3):
        ch = np.ascontiguousarray(small[..., c])
        bg = cv2.medianBlur(ch, ks)
        if s < 1:
            bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)
        diff = np.maximum(diff, np.abs(crop[..., c].astype(np.int16) - bg.astype(np.int16)))
    m = (diff > 40).astype(np.uint8) * 255
    k2 = max(3, int(glyph * 0.06)) | 1
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k2, k2)))
    # 테두리에 갇힌 구멍 = 굵은 글자의 속(또는 口 같은 글자 안 틈). 크롭 가장자리에 닿거나 글자보다 큰 구멍은 바탕이다
    n, lab, st, _ = cv2.connectedComponentsWithStats((m == 0).astype(np.uint8), connectivity=4)
    for i in range(1, n):
        x, y, bw, bh, area = st[i]
        if x > 0 and y > 0 and x + bw < w and y + bh < h and area <= 1.2 * glyph * glyph:
            m[lab == i] = 255
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    small = [i for i in range(1, n) if st[i][4] < (0.08 * glyph) ** 2]
    if small:
        m[np.isin(lab, small)] = 0
    return cv2.dilate(m, np.ones((3, 3), np.uint8))


def block_mask(image: np.ndarray, blocks: list[dict], items: list[dict] | None) -> tuple[np.ndarray, np.ndarray]:
    """(지울 마스크, 원래 글자 자리) 둘 다 0/255. 덩어리마다 그 상자에 걸친 분할 모델 글자·효과음 다각형과,
    상자 안의 로고 획(_logo_mask)을 합친다. 분할 모델이 일부만 잡은 로고(「任」 한 글자만)도 획 마스크가 나머지를
    채운다. 그다음 흰 테두리·검은 선 같은 픽셀로만 넓힌다(cover.title_mask 와 같은 규칙)."""
    from . import layout as L

    h, w = image.shape[:2]
    core = np.zeros((h, w), np.uint8)
    for b in blocks:
        x1, y1, x2, y2 = b["box"]
        pad = max(6, int(0.06 * min(x2 - x1, y2 - y1)))      # 비전 모델 상자는 외곽선 끝을 조금씩 자른다
        cx1, cy1, cx2, cy2 = max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad)
        for it in items or []:
            if it.get("cls") not in ("text", "onomatopoeia"):
                continue
            bx = it["box"]
            inter = max(0, min(x2, bx[2]) - max(x1, bx[0])) * max(0, min(y2, bx[3]) - max(y1, bx[1]))
            if inter >= 0.3 * max(1, (bx[2] - bx[0]) * (bx[3] - bx[1])):
                pm = L.rasterize(it, (h, w))
                core[cy1:cy2, cx1:cx2] |= pm[cy1:cy2, cx1:cx2]
        bw, bh = x2 - x1, y2 - y1
        # 글자 크기 어림: 한 줄·한 열이면 짧은 변, 네모난 상자는 여러 줄을 묶었을 수 있어 절반
        glyph = max(16, min(bw, bh) if max(bw, bh) >= 1.8 * min(bw, bh) else min(bw, bh) // 2)
        core[cy1:cy2, cx1:cx2] |= _logo_mask(image[cy1:cy2, cx1:cx2], glyph)
    if not core.any():
        return core, core
    lum = image.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    k = max(3, int(0.008 * w) | 1)
    grown = cv2.dilate(core, np.ones((k, k), np.uint8))
    m = core | (grown & (((lum > 190) | (lum < 90)).astype(np.uint8) * 255))
    return m | (cv2.dilate(m, np.ones((5, 5), np.uint8)) & grown), core
