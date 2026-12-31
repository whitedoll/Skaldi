"""페이지 배치 분할: 말풍선·글자·효과음을 모양(마스크)으로 찾는다 (koharu-layout-rfdetr-seg).

지금까지는 말풍선 안쪽을 색으로 채워 나가며(flood fill) 추정했다. 빗금·가시 테두리·옅어지는 바탕·반투명·
망점에서 채우기가 막히거나 새어, 글자가 작아지거나(Kamaboko 異世界 03·05쪽) 한쪽으로 밀렸다(test05).
분할 모델은 모양을 학습해 이런 말풍선에서도 윤곽을 잡는다. 네 모델을 견줘 이 모델을 골랐다:
kitsumed yolov8m-seg 는 반투명 말풍선 절반을 놓쳤고, ShadowB YOLO26s-seg 는 손글씨 효과음 말풍선을
못 잡고 효과음 구분이 없다.

모델은 Manga109(학술·비상업 조건)로 학습돼 저장소에 넣지 않고 처음 쓸 때 Hugging Face 에서 받는다.
결과는 페이지마다 <작업폴더>/layout/<이름>.json 에 다각형으로 남겨, 다시 그릴 때 모델을 돌리지 않는다.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .config import Config

CLASSES = ["text", "onomatopoeia", "bubble", "panel"]


class KoharuLayout:
    def __init__(self, cfg: Config):
        from huggingface_hub import hf_hub_download
        from rfdetr import RFDETRSeg2XLarge
        from rfdetr.config import PretrainWeightsCompatibilityWarning
        from safetensors.torch import load_file

        lc = cfg.layout
        self.cfg = lc
        path = hf_hub_download(lc.repo, "model.safetensors",
                               local_dir=str(cfg.abs(cfg.paths.models_dir) / "koharu-layout"))
        # 모델 저장소의 load_model.py 와 같은 방식으로 만든다
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PretrainWeightsCompatibilityWarning)
            model = RFDETRSeg2XLarge(pretrain_weights=None, resolution=1152, num_select=160,
                                     num_classes=len(CLASSES))
        bad = model.model.model.load_state_dict(load_file(path, device="cpu"), strict=True)
        if bad.missing_keys or bad.unexpected_keys:
            raise RuntimeError(f"koharu 레이아웃 가중치가 맞지 않습니다: {bad}")
        model.model.class_names = CLASSES.copy()
        self.model = model

    def predict(self, image: Image.Image) -> list[dict]:
        """[{cls, conf, box, polys}] — polys 는 마스크 바깥 윤곽 다각형들(글자 마스크는 글자마다 조각이 여럿이다)."""
        import torch

        th = {"text": self.cfg.text_threshold, "onomatopoeia": self.cfg.sfx_threshold,
              "bubble": self.cfg.bubble_threshold, "panel": self.cfg.panel_threshold}
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                det = self.model.predict(image.convert("RGB"), threshold=min(th.values()))
        finally:
            # 계산 중 임시 메모리가 2.7GB 라, 번역 모델(11GB)과 같은 카드에서 쓰려면 바로 비운다
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        out = []
        for i in range(len(det)):
            cls = CLASSES[int(det.class_id[i])]
            conf = float(det.confidence[i])
            if conf < th[cls]:
                continue
            m = det.mask[i].astype(np.uint8)
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            polys = [cv2.approxPolyDP(c, 1.0, True).reshape(-1, 2).tolist() for c in cnts if cv2.contourArea(c) >= 4]
            if polys:
                out.append({"cls": cls, "conf": round(conf, 3),
                            "box": [int(v) for v in det.xyxy[i]], "polys": polys})
        return out


def save(path: Path, items: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"version": 1, "items": items}, ensure_ascii=False), encoding="utf-8")


def load(path: Path) -> list[dict] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("items")
    except Exception:  # noqa: BLE001
        return None


def rasterize(item: dict, shape: tuple[int, int]) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.array(p, np.int32) for p in item["polys"]], 255)
    return m


def bubble_masks(items: list[dict] | None, shape: tuple[int, int]) -> list[tuple[list[int], np.ndarray]]:
    """말풍선 마스크 목록 [(상자, 페이지 크기 마스크 0/255)]."""
    if not items:
        return []
    return [(it["box"], rasterize(it, shape)) for it in items if it["cls"] == "bubble"]


def bubble_for(box: list[int], bubbles: list[tuple[list[int], np.ndarray]], min_cover: float = 0.5
               ) -> np.ndarray | None:
    """글자 상자를 가장 많이 덮는 말풍선 마스크. 글자 상자의 min_cover 이상을 덮어야 그 말풍선의 글로 본다."""
    x1, y1, x2, y2 = box
    area = max(1, (x2 - x1) * (y2 - y1))
    best, best_cov = None, min_cover
    for bb, m in bubbles:
        if bb[2] <= x1 or bb[0] >= x2 or bb[3] <= y1 or bb[1] >= y2:
            continue
        cov = float((m[y1:y2, x1:x2] > 0).sum()) / area
        if cov >= best_cov:
            best, best_cov = m, cov
    return best


SFX_NOTE = "분할:효과음"


def mark_sfx(page, items: list[dict] | None, shape: tuple[int, int], min_cover: float = 0.15) -> int:
    """분할 모델이 효과음으로 본 글자는 번역해 그리지 않고 원본을 둔다. 바꾼 영역 수를 돌려준다.

    손글씨 효과음은 번역하지 않기로 했다. 그동안은 비전·번역 모델의 판단과 글꼴 판정(손글씨인가)을
    엮어 가렸는데, 손글씨 효과음을 OCR 이 헛읽으면('射的精米' 'おはようございます' '．．．') 대사로
    번역돼 그려졌다. 분할 모델은 모양으로 효과음을 따로 구분한다.

    영역 상자 안에서 효과음 마스크가 min_cover 이상이고 글자 마스크보다 넓을 때만 효과음으로 본다.
    실측(작품 6종·테스트 페이지 721 영역): 지금 번역해 그리는데 이 기준에 걸린 것 55개 중 52개가
    손글씨 효과음·신음이었다. 예외는 원 안의 로고 글자('催眠'), 손글씨 단어('また'), 손글씨 나레이션
    ('朝の空', 0.14 라 기준에 안 걸린다). test02·04·05 의 인쇄체 나레이션·대사는 하나도 걸리지 않았다."""
    if not items:
        return 0
    # 같은 글자를 효과음과 글자로 겹쳐 잡는 경우가 흔하다(Kamaboko 08쪽 'オオォォォ': 효과음 0.50, 글자
    # 0.44 로 같은 픽셀). 마스크를 그냥 합치면 두 비율이 같아져 가를 수 없으므로, 픽셀마다 확신도가 더
    # 높은 쪽 분류로 칠한다
    sfx_conf = np.zeros(shape, np.float32)
    txt_conf = np.zeros(shape, np.float32)
    for it in items:
        if it["cls"] in ("onomatopoeia", "text"):
            m = rasterize(it, shape) > 0
            tgt = sfx_conf if it["cls"] == "onomatopoeia" else txt_conf
            np.maximum(tgt, np.where(m, it["conf"], 0).astype(np.float32), out=tgt)
    sfx = sfx_conf > txt_conf
    txt = txt_conf > sfx_conf
    if not sfx.any():
        return 0
    n = 0
    for r in page.regions:
        if r.category == "sfx" or not r.text_ja.strip():
            continue
        x1, y1, x2, y2 = r.box
        area = max(1, (x2 - x1) * (y2 - y1))
        sc = float(sfx[y1:y2, x1:x2].sum()) / area
        tc = float(txt[y1:y2, x1:x2].sum()) / area
        if sc >= min_cover and sc > tc:
            r.category, r.render, r.erase = "sfx", False, "none"
            r.notes = (r.notes + f" {SFX_NOTE}({sc:.2f}/{tc:.2f})").strip()
            n += 1
    return n



MISSED_NOTE = "분할 모델 보충"


def glyph_px(items: list[dict] | None) -> float | None:
    """글자 마스크 조각의 짧은 변을 면적 가중으로 모은 중앙값 = 글자 크기 어림(px). 조각은 대개 세로 열 한 토막이라
    짧은 변이 열 폭이다. 그냥 중앙값은 점·문장부호 같은 작은 조각에 끌려 절반쯤으로 나왔다(test 011쪽 28px, 실제 55px)."""
    sizes = []
    for it in items or []:
        if it["cls"] != "text":
            continue
        for p in it["polys"]:
            a = np.asarray(p)
            sw, sh = int(np.ptp(a[:, 0])), int(np.ptp(a[:, 1]))
            if min(sw, sh) >= 4:
                sizes.append((min(sw, sh), sw * sh))
    if not sizes:
        return None
    sizes.sort()
    acc = np.cumsum([a for _, a in sizes])
    return float(sizes[int(np.searchsorted(acc, acc[-1] / 2))][0])


def _weighted_short_side(mask: np.ndarray) -> float | None:
    """마스크 조각들의 짧은 변을 면적 가중으로 모은 중앙값."""
    n, _, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    sizes = sorted((min(int(st[i, 2]), int(st[i, 3])), int(st[i, 4])) for i in range(1, n)
                   if min(st[i, 2], st[i, 3]) >= 4)
    if not sizes:
        return None
    acc = np.cumsum([a for _, a in sizes])
    return float(sizes[int(np.searchsorted(acc, acc[-1] / 2))][0])


def missed_text(items: list[dict] | None, boxes: list[list[int]], shape: tuple[int, int]) -> list[list[int]]:
    """탐지기가 놓친 글 덩어리의 상자들. 분할 모델이 글자로 본 픽셀 중 탐지 상자에 안 덮인 곳을 덩어리로 묶는다.

    탐지기(ogkalu)는 말풍선 없는 세로 대사 덩어리를 통째로 놓치기도 하고(test 009쪽 「ええ。ちゃんと…」,
    012쪽 「ひゃうぅっ♪…」), 상자가 옆 열 하나를 덜 덮기도 한다(011쪽 「はいっ……」). 분할 모델은 두 경우 모두
    그 자리를 글자로 잡았다. 덩어리 단위로 보므로 둘 다 걸린다.

    거르는 기준(g = 글자 크기 어림): 탐지 상자를 0.3g 넓혀 덮인 것으로 치고(상자 가장자리에 걸친 획 조각은 버림),
    남은 글자 픽셀을 0.8g 로 닫아 덩어리로 이은 뒤, 글자 픽셀이 g² 이상(글자 두세 개)이고 긴 변 2g·짧은 변 0.5g
    이상인 것만.

    한계: 분할 모델이 손글씨 효과음을 onomatopoeia 가 아닌 text 로 내놓는 일이 잦아 그것도 걸린다(다른 작품
    표본 1835장에서 1042곳, 대부분 효과음). 탐지기를 낮은 기준(0.02)으로 돌린 점수로도 진짜 대사(0~0.25)와
    효과음(0.02~0.3)이 갈리지 않았다. 그래서 layout.fill_missed 는 기본으로 끈다."""
    if not items:
        return []
    texts = [it for it in items if it["cls"] == "text"]
    g = glyph_px(texts)
    if not texts or not g:
        return []
    H, W = shape
    pad = max(2, int(0.3 * g))
    covered = np.zeros(shape, bool)
    for b in boxes:
        covered[max(0, b[1] - pad):min(H, b[3] + pad), max(0, b[0] - pad):min(W, b[2] + pad)] = True
    k = max(3, int(0.8 * g)) | 1
    out: list[list[int]] = []
    # 큰 것부터: 분할 모델은 같은 글을 열 하나·여러 열 묶음으로 겹쳐 내놓는다. 큰 묶음을 먼저 받으면 나머지는 덮인다
    for it in sorted(texts, key=lambda it: -(it["box"][2] - it["box"][0]) * (it["box"][3] - it["box"][1])):
        left = (rasterize(it, shape) > 0) & ~covered
        if left.sum() < g * g:
            continue
        closed = cv2.morphologyEx(left.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
        for i in range(1, n):
            x, y, bw, bh = (int(v) for v in st[i, :4])
            part = left & (lab == i)
            ink = int(part.sum())
            if ink < g * g or max(bw, bh) < 2 * g or min(bw, bh) < 0.5 * g:
                continue
            box = [max(0, x - pad), max(0, y - pad), min(W, x + bw + pad), min(H, y + bh + pad)]
            out.append(box)
            covered[box[1]:box[3], box[0]:box[2]] = True
    # 한 덩어리가 분할 항목 경계에서 위아래로 갈려 겹친 상자 둘이 되기도 한다(012쪽). 겹치면 하나로 합친다
    merged = True
    while merged:
        merged = False
        for i, a in enumerate(out):
            for b in out[i + 1:]:
                if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                    a[:] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    out.remove(b)
                    merged = True
                    break
            if merged:
                break
    return out


BUBBLE_NOTE = "말풍선 글 보충"
# 탐지기의 약한 말풍선 후보를 근거로 받는 기준(missed_bubbles): 글자 점수, 말풍선 점수, 말풍선/글자 상자 넓이 비율의 상한
WEAK_TEXT, WEAK_BUBBLE, WEAK_SPREAD = 0.08, 0.1, 2.6
# 탐지기가 놓친 글(missed_bubbles)은 글자 근거도 함께 보므로 말풍선 점수를 더 낮게 받는다. C100 Blue 11쪽의 말풍선이 0.07
# 이었고, 165쪽 표본에서 0.1 보다 늘어난 다섯 곳이 모두 손글씨 말풍선이었다
WEAK_BODY = 0.06
ENCLOSED_TOL = 40           # 바탕과 이만큼까지 밝기가 다른 픽셀을 말풍선 안쪽으로 본다


def _enclosed(lum: np.ndarray, box: list[int], ink: np.ndarray) -> tuple[int, int, np.ndarray, float, list[int]] | None:
    """글자 상자를 닫힌 테두리가 둘러싸면 (창의 왼쪽, 위, 창 크기 안쪽 마스크, 바탕 밝기, 안쪽 상자), 아니면 None.
    ink 는 페이지 크기 글자 마스크.

    글자 둘레의 바탕색에서 번져 나가, 상자를 절반쯤 넓힌 창의 가장자리에 닿으면 열린 그림 위로 본다. 분할 모델이 말풍선을
    못 본 약한 후보 75곳: 받은 것은 모두 말풍선이었고, 그림 위 효과음 45곳은 하나도 받지 않았다. 대신 말풍선의
    절반 남짓(칸 밖으로 잘린 것, 이웃 흰 바탕과 이어진 것)은 놓친다."""
    x1, y1, x2, y2 = box
    H, W = lum.shape
    m = max(x2 - x1, y2 - y1) // 2 + 4
    ox, oy = max(0, x1 - m), max(0, y1 - m)
    g = lum[oy:min(H, y2 + m), ox:min(W, x2 + m)].astype(np.int16)
    k = ink[oy:min(H, y2 + m), ox:min(W, x2 + m)] > 0
    inside = np.zeros(g.shape, bool)
    inside[y1 - oy:y2 - oy, x1 - ox:x2 - ox] = True
    near = cv2.dilate(k.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    ring = (cv2.dilate(near.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & ~near & inside
    if ring.sum() < 20 or not k.any():
        return None
    bg = float(np.median(g[ring]))
    same = np.abs(g - bg) <= ENCLOSED_TOL
    if same[ring].mean() < 0.65:                            # 바탕이 고르지 않으면 그림 위다
        return None
    n, lab, st, _ = cv2.connectedComponentsWithStats(
        cv2.erode((same | near).astype(np.uint8), np.ones((3, 3), np.uint8)), connectivity=4)
    if n < 2:
        return None
    i = 1 + int(np.argmax(np.bincount(lab[inside], minlength=n)[1:]))
    x, y, w, h, area = (int(v) for v in st[i])
    if x == 0 or y == 0 or x + w == g.shape[1] or y + h == g.shape[0] or area < 0.5 * inside.sum():
        return None
    body = cv2.dilate((lab == i).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if (k & body).sum() < 0.95 * k.sum():                   # 이웃 글자까지 걸친 창이면 가를 수 없다
        return None
    return ox, oy, body, bg, [ox + x, oy + y, ox + x + w, oy + y + h]


def enclosing_bubble(lum: np.ndarray, box: list[int], ink: np.ndarray) -> list[int] | None:
    """글자 상자를 둘러싼 닫힌 테두리의 안쪽 상자. 열려 있으면 None."""
    got = _enclosed(lum, box, ink)
    return got[4] if got else None


def sealed_bubble(lum: np.ndarray, box: list[int], gaps: tuple[int, ...] = (1, 3, 5, 7)) -> np.ndarray | None:
    """보탠 말풍선 상자(글자가 아니라 말풍선에 맞는 상자) 안의 흰 바탕을 페이지 크기 bool 로. 말풍선답지 않으면 None.

    테두리를 넘는 획 둘레의 흰 외곽선 때문에 바탕이 밖으로 새므로 틈을 7px 까지 메워 본다. moji 가 찾은 말풍선 16곳 중
    12곳이 닫혔다."""
    x1, y1, x2, y2 = box
    h, w = lum.shape
    pad = max(x2 - x1, y2 - y1) + 8
    ox, oy = max(0, x1 - pad), max(0, y1 - pad)
    page = lum[oy:min(h, y2 + pad), ox:min(w, x2 + pad)]
    area = (x2 - x1) * (y2 - y1)
    for k in gaps:
        ker = np.ones((k, k), np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.erode((page >= 140).astype(np.uint8), ker), connectivity=4)
        if n < 2:
            return None
        i = 1 + int(np.argmax(np.bincount(lab[y1 - oy:y2 - oy, x1 - ox:x2 - ox].ravel(), minlength=n)[1:]))
        x, y, bw, bh = (int(v) for v in st[i, :4])
        if x == 0 or y == 0 or x + bw == page.shape[1] or y + bh == page.shape[0]:
            continue
        cnts, _ = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        body = cv2.dilate(cv2.drawContours(np.zeros(page.shape, np.uint8), cnts, -1, 1, -1), ker)
        hull = cv2.contourArea(cv2.convexHull(np.vstack(cnts)))
        if (0.45 * area <= body.sum() <= ROOMY * area and body.sum() >= SOLID * hull
                and even_ground(page, body > 0, (page < 110) & (body > 0))):
            out = np.zeros(lum.shape, bool)
            out[oy:oy + page.shape[0], ox:ox + page.shape[1]] = body > 0
            return out
    return None


def stroke_grow(page: np.ndarray) -> int:
    """획을 넓혀 지우는 폭(px). 획 가장자리의 흐린 픽셀까지 덮는다."""
    return max(2, round(0.0015 * max(page.shape[:2])))


# 닫힌 자리를 말풍선으로 볼 기준: 볼록한 윤곽 대비 넓이, 바탕색이 고른 비율, 글 상자 대비 넓이 상한(이보다 크면 흰 칸이다)
SOLID, EVEN, ROOMY = 0.84, 0.85, 2.4


def even_ground(lum: np.ndarray, inside: np.ndarray, text: np.ndarray) -> bool:
    """말풍선 안쪽(bool)에서 테두리와 글자 둘레를 뺀 바탕의 밝기가 고른가. 빗금·음영이 있으면 아니다."""
    clear = (cv2.erode(inside.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & (
        cv2.dilate((text > 0).astype(np.uint8), np.ones((9, 9), np.uint8)) == 0)
    px = lum[clear]
    return len(px) >= 50 and float((np.abs(px - np.median(px)) <= 12).mean()) >= EVEN


def _merged_halo(lum: np.ndarray, full: np.ndarray, text: np.ndarray, bg: float) -> bool:
    """닫힌 흰 자리(bool)가 말풍선이 아니라 이웃 글자끼리 붙은 흰 외곽선 덩어리인가.

    열 사이가 좁으면 두꺼운 외곽선이 한 덩어리로 붙어 볼록하고 속도 고르다. 말풍선으로 보면 글자만 칠해 흰 덩어리가 남았다
    (Takeda SS 093·095·107쪽). 외곽선은 가장자리에서 글자까지가 어디나 글자 크기의 0.2~0.45 배로 고르고, 바깥에 테두리 선이
    없다. 닫힌 자리 47곳을 재니 테두리 선이 있는 비율이 외곽선은 0.31 이하, 글자에 바짝 붙은 말풍선은 거의 0.5 이상이었다."""
    k = np.ones((3, 3), np.uint8)
    ink = (text & full).astype(np.uint8)
    char = _weighted_short_side(ink * 255)
    if bg < 246 or not char:                       # 외곽선은 순백이다. 반투명 말풍선은 239 였다
        return False
    # 모델이 놓친 획도 글자다. 가장자리의 흐린 픽셀은 뺀다
    ink |= ((np.abs(lum - bg) > ENCLOSED_TOL) & (cv2.erode(full.astype(np.uint8), k, iterations=4) > 0)).astype(np.uint8)
    edge = full & (cv2.erode(full.astype(np.uint8), k) == 0)
    q1, mid, q3 = np.percentile(cv2.distanceTransform(1 - ink, cv2.DIST_L2, 5)[edge], [25, 50, 75])
    if not 0.1 * char <= mid <= 0.55 * char or q1 < 0.4 * mid or q3 > 1.6 * mid:
        return False
    # 테두리 선: 가장자리 바로 바깥(8px)이 그 너머(10~18px)와 안쪽보다 모두 어둡다
    out = cv2.distanceTransform((~full).astype(np.uint8), cv2.DIST_L2, 5)
    dark = cv2.erode(np.where((out > 0) & (out <= 8), lum, 255).astype(np.float32), np.ones((13, 13), np.uint8))
    far = ((out > 10) & (out <= 18)).astype(np.float32)
    beyond = cv2.blur(lum * far, (37, 37)) / np.maximum(cv2.blur(far, (37, 37)), 1e-4)
    return float((dark[edge] < np.minimum(beyond, bg)[edge] - 40).mean()) < 0.4


def closed_strokes(lum: np.ndarray, box: list[int], ink: np.ndarray, grow: int) -> tuple[np.ndarray, np.ndarray] | None:
    """말풍선 밖 글로 분류됐지만 바탕이 고른 말풍선 안에 든 글자의 (지울 획, 말풍선 안쪽). 둘 다 페이지 크기 bool, 아니면 None.

    손글씨 말풍선(あッ, はぁ♡)이 말풍선 밖 글로 분류되면 글자 둘레를 넓게 지워 테두리까지 뭉개졌다. 안쪽에서는 바탕과 밝기가
    다른 것이 모두 획이므로 그것만 지우고, 테두리 밖으로 튀어나온 획은 모델이 본 글자와 그 흰 외곽선만 지운다.
    그림 위 글의 두꺼운 흰 외곽선도 닫힌 테두리로 보이지만 글자를 따라 울퉁불퉁하다. 549쪽의 닫힌 자리 90곳에서 볼록한
    윤곽 대비 넓이가 말풍선은 0.85 이상, 외곽선은 셋만 빼고 0.82 이하였고, 그 셋은 바탕이 고르지 않았다. 빗금·음영이 있는
    말풍선도 바탕이 고르지 않아 여기서 빠진다(무늬까지 획으로 보고 지운다)."""
    got = _enclosed(lum, box, ink)
    if got is None:
        return None
    ox, oy, body, bg, _ = got
    win = np.s_[oy:oy + body.shape[0], ox:ox + body.shape[1]]
    square = lambda k: np.ones((k, k), np.uint8)   # noqa: E731
    x1, y1, x2, y2 = box
    cnts, _ = cv2.findContours(body.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    full = cv2.drawContours(np.zeros(body.shape, np.uint8), cnts, -1, 1, -1)
    if full.sum() < SOLID * cv2.contourArea(cv2.convexHull(np.vstack(cnts))):
        return None
    text, page = ink[win] > 0, lum[win].astype(np.float32)
    if full.sum() > ROOMY * (x2 - x1) * (y2 - y1) or not even_ground(page, full > 0, text):
        return None
    if _merged_halo(page, full > 0, text, bg):
        return None
    # body 는 글자를 이으려고 2px 넓힌 것이라 테두리 선에 걸친다. 도로 깎고, 테두리를 넘어 튀어나온 획도 떼어 낸다
    # (획보다 조금 굵은 붓으로 훑어 못 들어가는 자리). 그대로 두면 획 모양 흰 혹이 남는다
    full = cv2.erode(full, square(5))
    thick = 2 * int(cv2.distanceTransform((text & (full > 0)).astype(np.uint8), cv2.DIST_L2, 5).max()) + 5
    brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (min(thick, 1 + min(x2 - x1, y2 - y1) // 2),) * 2)
    core = cv2.morphologyEx(full, cv2.MORPH_OPEN, brush) > 0
    reached = cv2.dilate((text & ~core).astype(np.uint8), square(2 * grow + 1)) > 0
    full = core | ((full > 0) & ~reached)
    reach = grow + (y2 - y1 + x2 - x1) // 12
    near = np.zeros(body.shape, bool)
    near[max(0, y1 - oy - reach):y2 - oy + reach, max(0, x1 - ox - reach):x2 - ox + reach] = True
    wide = lambda m, k: cv2.dilate(m.astype(np.uint8), square(2 * k + 1)) > 0   # noqa: E731
    # 모델이 놓친 획도 지우되, 글 상자 밖으로 뻗은 것은 그림 선이다(흰 칸 전체가 닫힌 자리로 잡히기도 한다)
    mark = full & (np.abs(page - bg) > ENCLOSED_TOL)
    n, lab, st, _ = cv2.connectedComponentsWithStats(mark.astype(np.uint8), connectivity=8)
    own = np.bincount(lab[near], minlength=n) >= 0.9 * st[:, cv2.CC_STAT_AREA]
    own[0] = False
    stroke = wide((text & full & near) | own[lab], grow) & full
    over = text & near & ~full
    if over.any():
        stroke |= (wide(over, grow) | (wide(over, 3 * grow) & ((page > 190) | (page < 90)))) & ~full
    out = np.zeros((2, *lum.shape), bool)
    out[0][win], out[1][win] = stroke, full
    return out[0], out[1]


def paint_flat(a: np.ndarray, out: np.ndarray, mask: np.ndarray, inside: np.ndarray) -> None:
    """바탕이 고른 말풍선은 지울 자리를 그 색으로 칠하고 mask 에서 뺀다. 인페인팅은 테두리 색이 번져 회색 얼룩을 남긴다."""
    # 테두리 곁의 흐린 픽셀과 다른 글자는 바탕을 재는 데서 뺀다
    clear = (cv2.erode(inside.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & (cv2.dilate(mask, np.ones((5, 5), np.uint8)) == 0)
    px = a[clear].astype(np.int16)
    if len(px) < 50:
        return
    bg = np.median(px, axis=0)
    if (np.abs(px - bg).max(axis=1) <= 12).mean() < 0.9:
        return
    spot = inside & (mask > 0)
    out[spot] = bg.astype(np.uint8)
    mask[spot] = 0


def missed_bubbles(items: list[dict] | None, weak: list, boxes: list[list[int]], lum: np.ndarray,
                   moji: list[list[int]] = ()) -> list[tuple[list[int], list[int] | None]]:
    """탐지기가 놓친 말풍선 글의 (글자 상자, 말풍선 상자)들. weak 는 탐지기의 약한 후보(Detector.detect_weak).

    굵은 손글씨가 한두 자 든 작은 말풍선(フッ♡, イクッ♡, セックス)은 탐지 점수가 0.05~0.29 로 낮다. 기준만 내리면 얼굴·귀·
    배경이 들어온다(약한 후보 중 분할 모델이 글자로 안 본 39곳은 대부분 그림이었다). 그래서 분할 모델이 글자나 효과음으로
    본 곳만, 말풍선 안이라는 근거가 있을 때 받는다: 분할 모델의 말풍선 안이거나(49곳 중 46곳이 말풍선 글),
    닫힌 테두리가 둘러쌌거나(enclosing_bubble). 분할 모델이 말풍선과 글자를 모두 봤으면 탐지 후보가 없어도 받는다.

    바탕이 비치는 손글씨 말풍선은 분할 모델이 말풍선으로 못 보고 테두리도 그림과 이어진다(C100 Blue 8쪽: 네 곳을 모두 놓침).
    이런 곳은 탐지기가 약하게나마 글자와 말풍선을 함께 봤고, 분할 모델이 효과음만이 아니라 글자로도 봤을 때 받는다.
    88개 작품 901쪽에서 60여 곳이 늘었고 열에 여덟은 말풍선이었다. 효과음으로만 본 곳까지 받으면 그림 위 효과음과
    수정 막대가 섞인다.

    moji 는 다른 글자 탐지 모델이 말풍선 글로 본 상자들(moji.py). 분할 모델도 탐지기도 못 본 손글씨 말풍선을 찾으므로
    지울 수 있는 곳이면 받고, 그림을 잘못 본 것은 판독에서 거른다(pipeline). 말풍선을 모르면 상자는 None 이다."""
    from .detect import contain_ratio, iou

    glyphs = [it for it in items or [] if it["cls"] in ("text", "onomatopoeia")]
    if not glyphs and not moji:
        return []
    bubbles = [it["box"] for it in items or [] if it["cls"] == "bubble"]
    ink = text_mask(items, lum.shape)
    taken = [list(b) for b in boxes]
    out: list[tuple[list[int], list[int] | None]] = []

    def free(b: list[int]) -> bool:
        return not any(contain_ratio(b, t) > 0.5 or contain_ratio(t, b) > 0.5 for t in taken)

    def around(b: list[int], outer: list[list[int]]) -> list[int] | None:
        return max((o for o in outer if contain_ratio(b, o) > 0.6), key=lambda o: iou(b, o), default=None)

    def take(b: list[int], bubble: list[int] | None) -> None:
        out.append((b, bubble))
        taken.append(b)

    weak_bubbles = [d.box for d in weak if d.label == "bubble"]
    likely = [d.box for d in weak if d.label == "bubble" and d.score >= WEAK_BODY]
    texts = [g["box"] for g in glyphs if g["cls"] == "text"]

    def weak_body(d) -> list[int] | None:
        """탐지기가 이 글자를 감싼다고 약하게 본 말풍선. 글자라는 근거가 모자라면 None."""
        if d.score < WEAK_TEXT or not any(contain_ratio(t, d.box) > 0.6 or contain_ratio(d.box, t) > 0.6 for t in texts):
            return None
        size = lambda b: (b[2] - b[0]) * (b[3] - b[1])   # noqa: E731
        return around(d.box, [b for b in likely if contain_ratio(d.box, b) > 0.8 and size(b) <= WEAK_SPREAD * size(d.box)])

    for d in sorted((d for d in weak if d.label == "text_bubble"), key=lambda d: -d.score):
        if not free(d.box) or not any(contain_ratio(g["box"], d.box) > 0.6 or contain_ratio(d.box, g["box"]) > 0.6
                                      for g in glyphs):
            continue
        seg = around(d.box, bubbles)
        if seg:
            # 붙은 말풍선 둘을 분할 모델이 하나로 보기도 한다. 탐지기의 말풍선이 있으면 그쪽이 하나하나에 맞는다
            take(d.box, around(d.box, weak_bubbles) or seg)
        elif body := enclosing_bubble(lum, d.box, ink):
            take(d.box, body)
        elif body := weak_body(d):
            take(d.box, body)
    for b in bubbles:
        if any(contain_ratio(t, b) > 0.5 for t in taken):   # 이미 글이 있는 말풍선의 곁다리 글자는 두고 간다
            continue
        inner = [g["box"] for g in glyphs if contain_ratio(g["box"], b) > 0.8 and free(g["box"])]
        if inner:
            a = np.array(inner)
            take([int(v) for v in (*a[:, :2].min(0), *a[:, 2:].max(0))], b)
    for b in moji:
        # 분할 모델이 글자를 못 봤고 획이 테두리를 넘으면 깨끗이 지울 수 없다. 원문을 그대로 두는 편이 낫다
        if free(b) and (any(contain_ratio(g["box"], b) > 0.6 for g in glyphs) or sealed_bubble(lum, b, (1,)) is not None):
            take(b, around(b, bubbles) or around(b, weak_bubbles))
    return out


OUTSIDE_NOTE = "말풍선 밖 글 보충"
WHITE_NOTE = "큰 흰 글씨 보충"      # 두 모델이 다 놓친, 검은 테두리를 두른 큰 흰 글씨(inkplate.white_groups)
# 쪼개진 열 사이 틈의 상한(열 폭 대비). 한 글의 열은 0.1 이하였고, 0.41 떨어진 다른 외침 둘(ビクンッ / ミルクでちゃうッ)이
# 묶이면 한쪽만 읽혀 나머지가 사라졌다
OUTSIDE_GAP = 0.25


def missed_outside(items: list[dict] | None, boxes: list[list[int]]) -> list[list[int]]:
    """탐지기가 놓친 말풍선 밖 손글씨의 상자들. 분할 모델이 글자(text)로 본 곳만 돌려준다.

    번진 테두리나 흰 외곽선만 두른 손글씨 외침·대사는 탐지 점수가 0.02~0.2 이고 말풍선이라는 근거도 없어
    missed_bubbles 가 버린다(Kuramari 네 쪽에서 17곳). 여기서는 근거를 묻지 않으므로, 부른 쪽이 두 판독의 일치로
    그림을 거르고 효과음은 뒤의 분류(mark_sfx, 번역 모델)가 가린다.

    열마다 쪼개진 글(チャラ男 / ダーリンの / ザーメン / ミルクッ)은 나란한 열을 한 상자로 묶는다. 한 글의 열 일부를 효과음으로
    보는 일이 잦아 묶을 때는 효과음 조각도 쓰되, 글자로 본 조각이 하나도 없는 묶음은 버린다."""
    from .columns import side_by_side, tall_column
    from .detect import contain_ratio

    parts: list[tuple[list[int], bool]] = []
    for cls in ("text", "onomatopoeia"):
        for it in sorted((it for it in items or [] if it["cls"] == cls), key=lambda it: -it["conf"]):
            b = [max(0, int(v)) for v in it["box"]]
            if not any(contain_ratio(b, t) > 0.5 or contain_ratio(t, b) > 0.5 for t in [*boxes, *(p for p, _ in parts)]):
                parts.append((b, cls == "text"))
    out: list[list[int]] = []
    left = list(range(len(parts)))
    while left:
        group, todo = [], [left.pop(0)]
        while todo:
            i = todo.pop()
            group.append(i)
            near = [j for j in left if tall_column(parts[i][0]) and tall_column(parts[j][0])
                    and side_by_side(parts[i][0], parts[j][0], OUTSIDE_GAP)]
            left = [j for j in left if j not in near]
            todo += near
        if any(parts[i][1] for i in group):
            a = np.array([parts[i][0] for i in group])
            out.append([int(v) for v in (*a[:, :2].min(0), *a[:, 2:].max(0))])
    return out


FAINT_NOTE = "흐린 말풍선"
PALE = 0.25                 # 외곽선 너머의 이만큼이 밝으면 반투명 말풍선으로 본다


def _pale_beyond_halo(rgb: np.ndarray, box: list[int], ink: np.ndarray) -> bool:
    """글자의 흰 외곽선을 지나서도 바탕이 밝은가. 반투명 말풍선은 외곽선 너머까지 밝고, 그림 위 글은 외곽선만 희다."""
    x1, y1, x2, y2 = box
    sub = (ink[y1:y2, x1:x2] > 0).astype(np.uint8)
    if not sub.any():
        return False
    far = cv2.distanceTransform(1 - sub, cv2.DIST_L2, 5) > 0.12 * min(x2 - x1, y2 - y1)
    px = rgb[y1:y2, x1:x2][far]
    return len(px) > 50 and float((px.min(1) > 185).mean()) >= PALE


def faint_bubbles(regions: list, items: list[dict] | None, weak: list, rgb: np.ndarray) -> int:
    """바탕이 비쳐 말풍선 점수가 기준에 못 미친 글에 탐지기의 약한 말풍선을 붙인다. 붙인 수를 돌려준다.

    C100 Blue 13쪽: 말풍선 점수가 0.23·0.14 라 하나는 말풍선 없는 글이 되어 밖으로 나갔고, 하나는 옆의 속마음과 합쳐졌다.
    말풍선 글인데 말풍선이 없으면 감싸는 약한 말풍선을, 말풍선 밖 글이면 탐지기가 같은 상자를 말풍선 글로도 말풍선으로도
    봤고 분할 모델이 효과음만이 아니라 글자로도 봤으며 바탕이 밝을 때만 붙인다(조건 없이는 여섯 곳 중 다섯이 그림 위 글·
    효과음이었다. 1190쪽 표본에서 이 조건에 든 손글씨는 13쪽의 그 말풍선뿐이다). 조판한 글일 수 있으므로 판독 뒤에 손글씨인지 확인한다(pipeline). 글 상자가 말풍선 중간에서
    끝났으면 분할 모델이 본 글자까지 넓힌다."""
    from .detect import contain_ratio, iou

    size = lambda b: (b[2] - b[0]) * (b[3] - b[1])   # noqa: E731
    bubbles = sorted((d for d in weak if d.label == "bubble" and d.score >= WEAK_BUBBLE), key=lambda d: -d.score)
    inner = [d for d in weak if d.label == "text_bubble" and d.score >= WEAK_BUBBLE]
    glyphs = [it["box"] for it in items or [] if it["cls"] in ("text", "onomatopoeia")]
    texts = [it["box"] for it in items or [] if it["cls"] == "text"]
    ink = text_mask(items, rgb.shape[:2])
    n = 0
    for r in sorted(regions, key=lambda r: r.kind == "bubble_text"):       # 상자가 딱 맞는 말풍선 밖 글부터 짝짓는다
        if r.bubble_box or not any(contain_ratio(g, r.box) > 0.6 or contain_ratio(r.box, g) > 0.6 for g in glyphs):
            continue
        if r.kind == "bubble_text":
            fit = [d for d in bubbles if contain_ratio(r.box, d.box) > 0.8 and size(d.box) <= WEAK_SPREAD * size(r.box)]
        else:
            fit = [d for d in bubbles if iou(r.box, d.box) > 0.8 and any(iou(r.box, t.box) > 0.8 for t in inner)]
            if fit and not (any(contain_ratio(t, r.box) > 0.6 for t in texts) and _pale_beyond_halo(rgb, r.box, ink)):
                continue
        # 다른 글까지 품은 후보는 이 글의 말풍선이 아니다. 제 말풍선이 따로 있는 글은 상자가 겹쳐도 상관없다
        fit = [d for d in fit if not any(o is not r and not (o.bubble_box and iou(o.bubble_box, d.box) < 0.5)
                                         and contain_ratio(o.box, d.box) > 0.5 for o in regions)]
        if not fit:
            continue
        body = fit[0].box
        near = [g for g in glyphs if contain_ratio(r.box, g) > 0.6 and contain_ratio(g, body) > 0.8]
        a = np.array([r.box, *near])
        grown = [int(v) for v in (*a[:, :2].min(0), *a[:, 2:].max(0))]
        r.notes = (r.notes + f" {FAINT_NOTE}({r.kind})").strip()
        # 끝의 하트는 말풍선 아래로 조금 삐져나온다. 거기까지 지운다
        tail = int(0.08 * (body[3] - body[1]))
        r.box = [max(grown[0], min(r.box[0], body[0])), max(grown[1], min(r.box[1], body[1])),
                 min(grown[2], max(r.box[2], body[2])), min(grown[3], max(r.box[3], body[3] + tail))]
        r.kind, r.bubble_box, r.bubble_score = "bubble_text", list(body), round(fit[0].score, 3)
        n += 1
    return n


def text_mask(items: list[dict] | None, shape: tuple[int, int]) -> np.ndarray | None:
    """글자·효과음 마스크를 합친 페이지 크기 마스크(0/255). 없으면 None."""
    if not items:
        return None
    m = np.zeros(shape, np.uint8)
    for it in items:
        if it["cls"] in ("text", "onomatopoeia"):
            m |= rasterize(it, shape)
    return m if m.any() else None


def limit_to_text(mask: np.ndarray, tmask: np.ndarray, tbox: tuple[int, int, int, int], halo: int,
                  lum: np.ndarray | None = None, bg_lum: float | None = None, restrict: bool = True,
                  region: np.ndarray | None = None) -> np.ndarray | None:
    """지우기 마스크를 분할 모델 글자 근처로 줄이고, 모델 글자 자체는 꼭 넣는다. 모델이 이 글을 못 잡았으면 None.

    색으로 만든 지우기 마스크는 흰 외곽선까지 잡으려고 바탕과 조금만 달라도 넣어, 말풍선 안에 비치는 그림 선·
    집중선까지 지웠다(test04 23쪽·Kamaboko 03쪽 반투명 말풍선의 흰 조각). 모델 글자 마스크는 글자 채움에
    딱 맞고 외곽선은 빠지므로 셋을 남긴다.
    - 모델 글자에서 halo 안: 마스크 그대로
    - 3×halo 안: 바탕보다 밝은 것(흰 외곽선)만. 거리로만 자르면 두꺼운 흰 외곽선이 글자 모양 흰 윤곽으로
      남고, LaMa 는 그 흰 테두리를 보고 글자 자리를 흰색으로 메웠다(test04 '舌が勝手に')
    - 모델 글자 halo 안의 짙은 픽셀(색 마스크가 놓친 획)
    - 모델이 못 잡은 작은 글자·기호(후리가나 'わらわ', ♥): 글자 상자 안의 짙은 조각 중 글자 한 칸 남짓 이하
    restrict=False 면 줄이지 않고 보충만 한다(마스크 ∪ 위의 둘째·셋째 것). region 을 주면 보충은 그 안에서만
    한다(말풍선 안쪽 — 테두리 가까운 글자의 halo 가 말풍선 밖 그림까지 넘지 않게).
    mask·tmask·lum 은 같은 크롭 크기, tbox 는 크롭 좌표의 글자 상자."""
    x1, y1, x2, y2 = (max(0, v) for v in tbox)
    got = int((tmask[y1:y2, x1:x2] > 0).sum())
    had = int((mask[y1:y2, x1:x2] > 0).sum())
    if got < 30 or got < 0.1 * had:
        return None
    el = lambda k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))  # noqa: E731
    near = cv2.dilate(tmask, el(halo))
    keep = cv2.bitwise_and(mask, near)
    extra = np.zeros_like(mask)
    if lum is not None and bg_lum is not None:
        if bg_lum >= 128:
            # 흰 외곽선은 밝은 바탕에서만 따진다. 검은 말풍선에서는 모든 픽셀이 '바탕보다 밝아' 말풍선 밖
            # 머리카락까지 지워 검게 칠했다(Tsusauto 106쪽)
            far = cv2.dilate(tmask, el(3 * halo))
            light = ((lum >= bg_lum + 8) | (lum >= 250)).astype(np.uint8) * 255
            keep = cv2.bitwise_or(keep, cv2.bitwise_and(cv2.bitwise_and(mask, far), light))
        dark = (np.abs(lum - bg_lum) > 40).astype(np.uint8)
        # 모델 글자 근처의 짙은 픽셀은 색 마스크에 없어도 지운다. 색 마스크가 글자를 통째로 놓친 곳이 있고
        # (Tsusauto 106쪽 'あっ'), 모델 마스크는 획 끝을 조금 놓친다
        extra = cv2.bitwise_and(dark * 255, near)
        char = halo / 0.2
        n, lab, st, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
        small = np.zeros_like(mask)
        for i in range(1, n):
            bx, by, bw, bh, area = (int(v) for v in st[i])
            # 후리가나·하트처럼 모델이 글자로 안 본 기호: 글자 상자 안, 글자 한 칸 남짓 이하
            if (area >= 6 and bx >= x1 and by >= y1 and bx + bw <= x2 and by + bh <= y2
                    and max(bw, bh) <= 1.2 * char and area >= 0.1 * bw * bh
                    and not (tmask[lab == i] > 0).any()):
                small[lab == i] = 255
        if small.any():
            keep = cv2.bitwise_or(keep, cv2.bitwise_and(mask, cv2.dilate(small, el(max(2, halo // 2)))))
    core = cv2.dilate(tmask, el(2))
    lim = np.zeros_like(mask)
    lim[max(0, y1 - halo):y2 + halo, max(0, x1 - halo):x2 + halo] = 255
    extra = cv2.bitwise_and(cv2.bitwise_or(extra, core), lim)
    if region is not None:
        extra = cv2.bitwise_and(extra, region)
    return cv2.bitwise_or(keep if restrict else mask, extra)
