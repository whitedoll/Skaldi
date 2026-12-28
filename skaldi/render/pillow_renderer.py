"""Pillow 렌더러: 가로쓰기, 자동 줄바꿈, 크기 이진탐색, 그림 위 글자는 흰 외곽선.
기운 원문은 같은 각도로 돌려 그리고, 작은 글자는 크게 그려 줄인다."""
from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ..columns import glyph_size, is_vertical_block, measure
from ..config import Config
from ..erase import poly_mask, region_target_box
from ..faces import FaceFinder, face_model_path
from ..normalize import normalize_ko
from ..page import Page, Region
from ..placement import LINE, _bare, _spoken, place
from ..rows import lay_out, widest
from ..textfit import (FONT_SCALE, HALF_CELL_PUNCT, column_steps, fit_polygon, fit_text, fit_vertical, font, has_glyph,
                       run_size, source_font_size, split_runs, split_variation, text_width, unsupported)

# 세로쓰기에서 가로 모양 그대로 쓰면 어색한 문장부호: 세로 전용 자형(CJK 호환 형태)으로 바꾼다
VERTICAL_FORMS = {
    "…": "︙", "‥": "︰", "、": "︑", "。": "︒", "，": "︐", "：": "︓", "；": "︔",
    "「": "﹁", "」": "﹂", "『": "﹃", "』": "﹄", "（": "︵", "）": "︶", "(": "︵", ")": "︶",
    "【": "︻", "】": "︼", "〔": "︹", "〕": "︺", "〈": "︿", "〉": "﹀", "《": "︽", "》": "︾",
    "｛": "︷", "｝": "︸", "—": "︱", "–": "︲",
}
# 세로 자형이 따로 없는 길게 늘이는 기호: 글자를 90° 돌려 세운다
VERTICAL_ROTATE = set("ー〜～~-－―")


def _fit_one_line(text: str, font_path: str, box_w: int, box_h: int, base: int, minimum: int,
                  fallback: str | None) -> tuple[int, list[str], bool]:
    """한 줄로 넣을 수 있는 가장 큰 크기 (옆으로 돌려 세우는 라벨용). 돌려주는 값: (크기, [줄], overflow)"""
    size = max(minimum, base)
    while size > minimum and (text_width(text, font_path, size, fallback) > box_w or size > box_h):
        size -= max(1, size // 24)
    ok = text_width(text, font_path, size, fallback) <= box_w and size <= box_h
    return size, [text], not ok


class PillowRenderer:
    name = "pillow"

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.face_finder: FaceFinder | bool | None = None      # 처음 쓸 때 연다. 못 열면 False
        self.font_path = str(cfg.abs(cfg.paths.font))
        # 손글씨 폰트에 없는 기호(♥ 〜 …)를 대신 그릴 폰트
        fb = cfg.render.fonts.get("fallback") or str(cfg.paths.font)
        fb_base, fb_var = split_variation(str(fb))
        self.fallback_path = str(cfg.abs(Path(fb_base))) + (f"#{fb_var}" if fb_var else "")

    def pick_font(self, r: Region) -> tuple[str, float]:
        """영역의 글꼴 계열·굵기에 맞는 폰트 경로와 크기 보정 배율."""
        rc = self.cfg.render
        # 계열 판정(match_style)은 꺼도 굵기는 픽셀에서 잰 값이라 믿을 만하므로 항상 반영한다.
        follow = rc.match_font and rc.match_style
        key = r.style if (follow and r.style in ("gothic", "mincho", "hand")) else "gothic"
        if rc.hand_dialogue and r.handwritten and r.kind == "bubble_text":
            key = "hand"
        if r.weight == "bold" and rc.match_font and rc.match_weight:
            key_b = key + "_bold"
            path = rc.fonts.get(key_b) or rc.fonts.get(key)
            scale = rc.font_scale.get(key_b, rc.font_scale.get(key, 1.0))
        else:
            path = rc.fonts.get(key)
            scale = rc.font_scale.get(key, 1.0)
        if not path:
            return self.font_path, 1.0
        base, var = split_variation(path)
        ap = self.cfg.abs(Path(base))
        full = str(ap) + (f"#{var}" if var else "")
        if not ap.exists():
            return self.font_path, float(scale)
        FONT_SCALE[full] = float(scale)
        return full, float(scale)

    def colors(self, r: Region) -> tuple[tuple, tuple]:
        """(글자색, 외곽선색). 외곽선을 실제로 그릴지·얼마나 두껍게 그릴지는 호출부가 정한다.

        측정한 획 색은 '유채색일 때만' 쓴다. 흑백 페이지에서는 안티앨리어싱과 흰 외곽선 때문에
        획 색 측정이 회색으로 흔들려서, 배경 밝기로 정하는 기존 규칙(검정/흰색/검정+흰 외곽선)이
        더 안정적이다."""
        rc = self.cfg.render
        if r.color_fix:                             # Claude 검수가 원본을 보고 정한 색(측정이 틀린 자리)
            fill = tuple(r.color_fix)
            if r.outline_fix:
                return fill, tuple(r.outline_fix)
            lum = 0.299 * fill[0] + 0.587 * fill[1] + 0.114 * fill[2]
            return fill, ((0, 0, 0) if lum > 128 else (255, 255, 255))
        base_fill = (255, 255, 255) if r.text_color == "white" else (0, 0, 0)
        base_stroke = (0, 0, 0) if r.text_color == "white" else (255, 255, 255)
        if rc.match_color and r.text_rgb and max(r.text_rgb) - min(r.text_rgb) > 40:
            fill = tuple(r.text_rgb)
            if r.outline_rgb and max(r.outline_rgb) - min(r.outline_rgb) > 40:
                return fill, tuple(r.outline_rgb)
            lum = 0.299 * fill[0] + 0.587 * fill[1] + 0.114 * fill[2]
            return fill, ((0, 0, 0) if lum > 128 else (255, 255, 255))
        return base_fill, base_stroke

    def render(self, clean: Image.Image, original: Image.Image, page: Page) -> Image.Image:
        img = clean.convert("RGB").copy()
        rc = self.cfg.render
        base = max(8, int(page.height * rc.font_ratio))
        minimum = max(6, int(page.height * rc.min_font_ratio))
        # 손글씨 식자(lettering.py)로 그릴 영역은 여기서 그리지 않는다
        todo = [r for r in page.regions if r.render and r.text_ko.strip() and not r.lettering]
        for r in todo:
            # 정규화 이전에 만든 JSON 으로 다시 그릴 때도 표기를 정리한다 (여러 번 해도 결과가 같다).
            # 폰트가 '…'를 가운데 점(⋯)으로 그려 좁은 말풍선에서 콜론처럼 보이므로 '...'로 통일
            r.text_ko = normalize_ko(r.text_ko).replace("…", "...").replace("‥", "..")
            # 어느 글꼴에도 없는 글자(주로 한자)는 빼고 그린다. 그대로 두면 빈 네모가 찍힌다
            # (20쪽 '무모(無毛)구나'). 번역 단계에서 이미 경고가 남지만 옛 JSON 으로 다시 그릴 때도 막는다
            bad = unsupported(r.text_ko, *self.pick_font(r)[:1], self.fallback_path)
            if bad:
                cleaned = "".join(ch for ch in r.text_ko if ch not in bad)
                page.warnings.append(f"글꼴에 없는 글자를 빼고 그림 (id={r.id}): {bad}")
                r.text_ko = re.sub(r"\s{2,}", " ", cleaned).strip() or r.text_ko
        for r in todo:
            r.placed = None
        todo = [r for r in todo if not self._draw_rows(img, page, r)]
        if rc.free_place:
            todo = self._draw_free(img, clean, original, page, todo)
        self._measure_source(todo, base, original)
        caps = self._group_caps(page, base, minimum)
        free = self._free_caps(page, todo, base, minimum)
        bubble = self._bubble_caps(page, todo, original, base, minimum, caps)
        for r in todo:
            cap = caps.get(r.group) if r.group is not None else free.get(id(r))
            if id(r) in bubble:
                cap = bubble[id(r)] if cap is None else min(cap, bubble[id(r)])
            self._draw_region(img, r, page, base, minimum, cap=cap)
        return img

    def _faces(self, original: Image.Image, page: Page) -> list[list[int]]:
        """피해 놓을 얼굴 상자. 모델을 못 받거나 못 열면 경고만 남기고 얼굴을 모르는 채로 놓는다."""
        if not self.cfg.render.avoid_faces or self.face_finder is False:
            return []
        try:
            if self.face_finder is None:
                self.face_finder = FaceFinder(face_model_path(self.cfg))
            return self.face_finder.find(original)
        except Exception as e:
            self.face_finder = False
            page.warnings.append(f"얼굴 찾기를 건너뜀: {e}")
            return []

    def _draw_rows(self, img: Image.Image, page: Page, r: Region) -> bool:
        """여백에 가로로 쓴 글(r.says)을 원문 자리에 말마다 원문 색으로 쓴다(rows.py). 그렸으면 True."""
        if not r.says or r.kind != "free_text":
            return False
        plain = self.pick_font(Region(id=-1, kind="free_text", box=[0, 0, 1, 1]))[0]
        said = [t for _, t in _spoken(r)] if r.said else [r.text_ko]
        if len(said) == len(r.says):
            parts = [(_bare(t), s) for t, s in zip(said, r.says) if _bare(t)]
        else:                                       # 번역문이 많이 바뀌어 말마다 나눌 수 없다
            whole = r.says[0].model_copy(update={"box": [min(s.box[0] for s in r.says), r.says[0].box[1],
                                                         max(s.box[2] for s in r.says), r.says[-1].box[3]]})
            parts = [(_bare(r.text_ko), whole)]
        placed = lay_out(np.asarray(img), page, r, parts, plain, self.fallback_path, LINE)
        if not placed:
            return False
        rc = self.cfg.render
        med = float(np.median([p.size for p in placed]))
        ow = r.halo_px or max(1, round(med * rc.stroke_ratio))
        x0, y0 = placed[0].x - ow - 4, min(p.y for p in placed) - ow - 4
        W = widest(placed, plain, self.fallback_path) + ow + 4 - x0
        H = max(p.y + int(1.3 * p.size) for p in placed) + ow + 4 - y0
        # 외곽선을 모두 그린 뒤 글자를 그린다. 줄마다 그리면 아랫줄의 두꺼운 외곽선이 윗줄 글자를 덮는다
        blank = Image.new("L", (W, H), 0)
        fills = []
        for p in placed:
            m = blank.copy()
            self._glyph_masks(None, m, p.x - x0, p.y - y0, p.text, plain, p.size, 0, 0)
            fills.append((m, p.rgb))
        # 글꼴의 외곽선 기능은 이렇게 두꺼우면 'ㅇ' 속에 구멍을 남긴다. 글자에서 잰 거리로 띠를 만든다
        ink = np.max([np.asarray(m) for m, _ in fills], axis=0)
        dist = cv2.distanceTransform((ink < 128).astype(np.uint8), cv2.DIST_L2, 5)
        band = (np.clip(ow + 0.5 - dist, 0, 1) * 255).astype(np.uint8)
        # 줄과 줄 사이에 갇힌 작은 틈은 바탕이 점처럼 비쳐 지저분하다
        n, lab, st, _ = cv2.connectedComponentsWithStats((band < 255).astype(np.uint8), connectivity=8)
        band[np.isin(lab, [i for i in range(1, n) if st[i][4] < 0.5 * med * med])] = 255
        img.paste((255, 255, 255), (x0, y0), Image.fromarray(band))
        for m, rgb in fills:
            fill = tuple(r.color_fix or (rgb if rc.match_color else (0, 0, 0)))
            img.paste(fill, (x0, y0), m)
        r.placed = [[x0, y0, x0 + W, y0 + H]]
        r.font_size, r.src_font_size, r.overflow, r.vertical = int(med), int(r.says[0].glyph), False, False
        return True

    def _draw_free(self, img: Image.Image, clean: Image.Image, original: Image.Image, page: Page,
                   todo: list[Region]) -> list[Region]:
        """말풍선 밖 대사·나레이션을 근처 빈자리에 가로 덩어리로 그린다(placement.py). 예전 방식으로 그릴 나머지를 돌려준다."""
        # 여러 열에 걸친 긴 글은 라벨로 분류됐어도 대사다(014쪽: 대사 가운데 세 열만 라벨로 남아 따로 놀았다)
        free = [r for r in todo if r.kind == "free_text"
                and (r.category in ("dialogue", "narration") or r.dashed or r.category == "label" and is_vertical_block(r.box)
                     and r.w() > 0.035 * page.width and len(r.text_ja) >= 16)
                and r.writing in ("auto", "hcols") and not (r.angle and r.rot_box)]
        rc = self.cfg.render
        # 글꼴이 다르면 폭도 다르므로 글꼴마다 재야 하지만, 자리는 한 번에 정해야 서로 비킨다. 폭은 기본 글꼴로 재고
        # match_font 로 글꼴이 달라진 글은 예전 방식으로 둔다
        plain = self.pick_font(Region(id=-1, kind="free_text", box=[0, 0, 1, 1]))[0]
        free = [r for r in free if self.pick_font(r)[0] == plain]
        if not free:
            return todo
        try:
            pieces = place(clean, original, page, free, plain, self.fallback_path, rc.free_grow,
                           self._faces(original, page))
        except Exception as e:  # noqa: BLE001 - 자리를 못 정해도 예전 방식으로 그릴 수 있다
            page.warnings.append(f"말풍선 밖 글 자리 찾기 실패, 원문 자리에 그림: {e}")
            return todo
        for p in pieces:
            r, (x1, y1, x2, y2) = p.region, p.at
            look = r
            if p.rgb and not r.color_fix:           # 말마다 잰 원문 색. 무채색이면 검정 글자에 흰 외곽선
                look = r.model_copy(update={"text_rgb": p.rgb, "outline_rgb": None, "text_color": "outline"})
            fill, stroke = self.colors(look)
            ow = max(1, round(p.size * rc.stroke_ratio)) if rc.stroke_ratio > 0 else 0
            pad = ow + 2
            ss = 3 if p.size < rc.supersample_below else 1      # 작은 글자는 크게 그려 줄인다(계단 현상)
            S, W, H = p.size * ss, x2 - x1 + 2 * pad, y2 - y1 + 2 * pad
            stroke_m = Image.new("L", (W * ss, H * ss), 0) if ow else None
            fill_m = Image.new("L", (W * ss, H * ss), 0)
            for i, line in enumerate(p.lines):
                lw = text_width(line, plain, S, self.fallback_path)
                self._glyph_masks(stroke_m, fill_m, (W * ss - lw) / 2, (pad + i * int(p.size * LINE)) * ss, line,
                                  plain, S, ow * ss, 0)
            if ss > 1:
                stroke_m = stroke_m.resize((W, H), Image.LANCZOS) if stroke_m is not None else None
                fill_m = fill_m.resize((W, H), Image.LANCZOS)
            if stroke_m is not None:
                img.paste(stroke, (x1 - pad, y1 - pad), stroke_m)
            img.paste(fill, (x1 - pad, y1 - pad), fill_m)
            r.placed = (r.placed or []) + [[x1, y1, x2, y2]]
            r.font_size, r.src_font_size, r.overflow, r.vertical = p.size, int(p.glyph), False, False
        done = {id(p.region) for p in pieces}
        return [r for r in todo if id(r) not in done]

    def _free_caps(self, page: Page, todo: list[Region], base: int, minimum: int) -> dict[int, int]:
        """원문 글자 크기가 비슷한 말풍선 밖 세로 글은 번역문도 같은 크기로 맞춘다. {id(r): 상한}

        '비슷하다'는 크기순으로 늘어놓아 이웃끼리 20% 안이고 묶음 전체가 35% 안인 것. 열 폭으로 잰 글자 크기는
        ±10% 쯤 흔들린다(319쪽: 같은 크기의 두 글이 42·36 으로 측정됐다).

        원문은 같은 크기인데 번역문은 글 양에 따라 제각각이 된다(test02 319쪽: 긴 나레이션은 작게, 짧은
        대사는 크게). 묶음 안에서 가장 작게 들어가는 크기를 모두의 상한으로 한다. 다만 원문 크기의
        free_group_floor 배 밑으로는 끌어내리지 않는다 — 한 곳이 유난히 좁다고 전부 작아지면 안 된다."""
        items = sorted((r for r in todo if r.writing in ("vcols", "hcols") and r.glyph_px and r.group is None),
                       key=lambda r: r.glyph_px)
        clusters: list[list[Region]] = []
        for r in items:
            if (clusters and r.glyph_px <= clusters[-1][-1].glyph_px * 1.2
                    and r.glyph_px <= clusters[-1][0].glyph_px * 1.35):
                clusters[-1].append(r)
            else:
                clusters.append([r])
        caps: dict[int, int] = {}
        scratch = Image.new("RGB", (page.width, page.height))
        for cl in clusters:
            if len(cl) < 2:
                continue
            # 크기는 글꼴 보정(font_scale) 전 값으로 견준다. 손글씨체는 같은 크기에서 작아 보여 1.42 배로
            # 키우는데, 보정 뒤 크기로 상한을 걸면 그 보정이 지워진다
            nominal = []
            for r in cl:
                self._draw_region(scratch, r, page, base, minimum)
                if r.font_size:
                    nominal.append(r.font_size / self.pick_font(r)[1])
            if not nominal:
                continue
            cap = max(min(nominal), max(r.glyph_px for r in cl) * self.cfg.render.free_group_floor)
            for r in cl:
                caps[id(r)] = int(cap * self.pick_font(r)[1])
        return caps

    def _bubble_caps(self, page: Page, todo: list[Region], original: Image.Image, base: int, minimum: int,
                     group_caps: dict[int, int]) -> dict[int, int]:
        """원문 글자 크기가 비슷한 말풍선 대사끼리 번역문 크기를 맞춘다. {id(r): 상한}

        원문은 한 페이지 대사가 거의 같은 크기인데, 번역문은 글 양과 말풍선 모양에 따라 21~34px 로
        제각각이 됐다(Kamaboko 異世界 46쪽). 원문 크기는 세로 열 폭(픽셀)으로 재서 _free_caps 와 같은 기준으로
        묶고(이웃 20%·묶음 35% 안), 세 곳 이상인 묶음에서 가장 작게 들어간 크기를 상한으로 한다. 다만 기준
        크기 중앙값의 bubble_group_floor 배 밑으로는 끌어내리지 않는다 — 한 곳이 유난히 좁다고 전부 작아지면
        안 된다. 크게 쓴 외침은 원문 크기가 달라 다른 묶음이 되므로 그대로 크게 남는다."""
        floor = self.cfg.render.bubble_group_floor
        if floor <= 0:
            return {}
        sized = []
        for r in todo:
            if r.kind != "bubble_text" or r.category != "dialogue":
                continue
            cols, g = measure(original, r.box)
            if cols:
                sized.append((glyph_size(cols, g), r))
        sized.sort(key=lambda t: t[0])
        clusters: list[list[tuple[int, Region]]] = []
        for gs, r in sized:
            if clusters and gs <= clusters[-1][-1][0] * 1.2 and gs <= clusters[-1][0][0] * 1.35:
                clusters[-1].append((gs, r))
            else:
                clusters.append([(gs, r)])
        caps: dict[int, int] = {}
        scratch = Image.new("RGB", (page.width, page.height))
        for cl in clusters:
            if len(cl) < 3:
                continue
            nominal, bases = [], []
            for _, r in cl:
                self._draw_region(scratch, r, page, base, minimum,
                                  cap=group_caps.get(r.group) if r.group is not None else None)
                if r.font_size:
                    nominal.append(r.font_size / self.pick_font(r)[1])
                bases.append(self._base_for(r, base))
            if not nominal:
                continue
            bases.sort()
            cap = max(min(nominal), bases[len(bases) // 2] * floor)
            for _, r in cl:
                caps[id(r)] = int(cap * self.pick_font(r)[1])
        return caps

    def _measure_source(self, todo: list[Region], page_base: int, original: Image.Image | None = None) -> None:
        """영역마다 원문 글자 크기를 되짚어 r.src_font_size 에 넣는다.

        세로로 긴 원문은 원본 이미지에서 글자 조각 크기로 다시 잰다. 글자 수와 상자 넓이로 어림한 값은
        같은 크기 글자를 59~87px 로 들쭉날쭉하게 잡았고(test 011쪽: 같은 60px 대사가 87 로 잡혀 번역문이
        80px 로 커졌다), 열 폭은 괄호(「)·후리가나가 옆으로 삐져나와 넓게 잡힌다. 그래서 열 폭으로 잰 값도
        조각 크기(g)의 1.1 배를 넘지 않게 묶는다.

        글자가 너무 짧아 못 재는 영역('응!')은 같은 페이지의 중앙값을 쓴다. 혼자 페이지 기준값을
        쓰면 옆 말풍선과 크기가 따로 논다."""
        if not self.cfg.render.match_size:
            for r in todo:
                r.src_font_size = None
            return
        for r in todo:
            size = None
            if original is not None and is_vertical_block(r.box):
                cols, g = measure(original, r.box)
                # 글자 서너 개짜리 열('はいっ……')은 작은 っ·점이 조각 크기를 끌어내려 작게 잡힌다(36px).
                # 글자 셋 이상인 열이 있을 때만 믿는다
                if g > 0 and any(c.n >= 3 for c in cols):
                    size = min(glyph_size(cols, g), int(1.1 * g))
            # 세로 열 폭으로 잰 값이 있으면 글자 수 어림보다 믿을 만하다(글자 수에 기대지 않는다)
            r.src_font_size = size or r.glyph_px or source_font_size(r.text_ja, r.w(), r.h(),
                                                                       self.cfg.render.src_font_scale)
        measured = sorted(r.src_font_size for r in todo if r.src_font_size)
        if not measured:
            return
        fallback = measured[len(measured) // 2]
        for r in todo:
            if not r.src_font_size:
                r.src_font_size = min(fallback, min(max(10, r.w()), max(10, r.h())))

    def _base_for(self, r: Region, page_base: int) -> int:
        """이 영역의 기준 글자 크기. 원문을 잰 값이 있으면 그것을 쓴다(판형에 휘둘리지 않는다).

        말풍선 대사는 원문 크기의 bubble_grow 배까지 키워 본다(자리에 안 들어가면 맞춤 단계가 줄인다).
        한글은 같은 글자 크기에서 한자·가나보다 작아 보이고, 세로 몇 열로 말풍선 높이를 채우던 원문과 달리
        가운데 작은 덩어리로 모여 말풍선이 비어 보였다(nashio 3권 4쪽: 원문 32px 를 그대로 31px 로)."""
        rc = self.cfg.render
        if not (rc.match_size and r.src_font_size):
            return page_base
        if r.kind == "bubble_text" and rc.bubble_grow > 1:
            return int(r.src_font_size * rc.bubble_grow)
        return r.src_font_size

    def _group_caps(self, page: Page, base: int, minimum: int) -> dict[int, int]:
        """겹친 말풍선 묶음(r.group)마다 글자 크기 상한 = 묶음에서 가장 작게 들어가는 크기.
        빈 캔버스에 한 번 그려 보고 실제 크기를 잰다(그리기는 영역당 수 ms 라 두 번 해도 싸다).
        단 기준 크기의 group_floor 배 밑으로는 끌어내리지 않는다. 한 글이 좁은 자리에서 작아졌다고 넉넉한
        이웃까지 따라 줄면 구름 전체가 작아진다(07_05_1: 39px 이던 글이 31px 로). 그보다 작은 글은
        자기 자리에 맞는 크기로 그대로 그려진다."""
        caps: dict[int, int] = {}
        floors: dict[int, int] = {}
        scratch = Image.new("RGB", (page.width, page.height))
        for r in page.regions:
            if r.group is None or not r.render or not r.text_ko.strip():
                continue
            self._draw_region(scratch, r, page, base, minimum)
            if r.font_size:
                caps[r.group] = min(caps.get(r.group, r.font_size), r.font_size)
            floors[r.group] = max(floors.get(r.group, 0), self._base_for(r, base))
        gf = self.cfg.render.group_floor
        return {g: max(c, int(floors.get(g, base) * gf)) for g, c in caps.items()}

    def _glyph_masks(self, stroke_m: Image.Image | None, fill_m: Image.Image, x: float, y: float,
                     text: str, font_path: str, size: int, outline_w: int, bold_w: int) -> float:
        """한 줄(또는 한 글자)을 외곽선 마스크와 글자 마스크에 그리고 다음 x 를 돌려준다.

        색을 바로 칠하지 않고 모양만 그려 두면 통째로 돌리거나(기운 글자) 크게 그려 줄일 수(작은 글자)
        있다. 합성은 외곽선 색 → 글자 색 순서라 예전의 draw.text(stroke_width=…) 와 결과가 같다.
        폰트에 없는 글자(♥ 등)는 대체 폰트로 이어 그리고, 진짜 굵은 자형이 없는 폰트는 같은 색 테두리로
        두껍게 만든다."""
        ds = ImageDraw.Draw(stroke_m) if stroke_m is not None else None
        df = ImageDraw.Draw(fill_m)
        for chunk, path in split_runs(text, font_path, self.fallback_path):
            rs = run_size(path, font_path, size)
            f, cy = font(path, rs), y + (size - rs) / 2         # 작게 그리는 대체 글자는 줄 가운데에
            if ds is not None and outline_w:
                ds.text((x, cy), chunk, font=f, fill=255, stroke_width=outline_w + bold_w, stroke_fill=255)
            if bold_w:
                df.text((x, cy), chunk, font=f, fill=255, stroke_width=bold_w, stroke_fill=255)
            else:
                df.text((x, cy), chunk, font=f, fill=255)
            x += df.textlength(chunk, font=f)
        return x

    def _draw_region(self, img: Image.Image, r: Region, page: Page, base: int, minimum: int,
                     cap: int | None = None) -> None:
        rc = self.cfg.render
        angle = r.angle if (r.angle and r.rot_box) else 0.0
        if angle:                                   # 기운 글자: 세운 좌표의 상자에 맞추고 나중에 돌린다
            cx, cy, bw, bh = r.rot_box              # type: ignore[misc]
            box_w, box_h = max(10, int(bw)), max(10, int(bh))
        else:
            x1, y1, x2, y2 = region_target_box(r, self.cfg, page.width, page.height)
            box_w, box_h = max(10, x2 - x1), max(10, y2 - y1)
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        fill, stroke_fill = self.colors(r)
        # 그림 위 글자는 두껍게, 말풍선 안 글자는 얇게 (원문도 대개 얇은 흰 테두리를 두른다)
        on_art = r.kind == "free_text" or r.text_color == "outline"
        ratio = rc.stroke_ratio if on_art else rc.bubble_stroke_ratio
        font_path, fscale = self.pick_font(r)
        fake_bold = (rc.match_font and rc.match_weight and rc.match_style and r.weight == "bold"
                     and r.style in set(rc.fake_bold_styles))
        base = self._base_for(r, base)
        base, minimum = max(6, int(base * fscale)), max(6, int(minimum * fscale))
        # 원문 글자 크기에서 너무 작아지지 않게 한다. 자리가 좁아 안 들어가면 더 줄이기 전에 단어 중간에서도
        # 줄을 바꾼다(fit_text). 한 페이지에서 번역문이 44~80px 로 제각각이던 것(test 011쪽)을 막는다
        word_min = None
        if rc.min_src_ratio > 0 and rc.match_size and r.src_font_size:
            page_min = minimum
            minimum = max(minimum, min(base, int(r.src_font_size * rc.min_src_ratio * fscale)))
            # 단어 중간을 끊기 전에는 이 크기까지 단어 단위로 더 줄여 본다
            if 0 < rc.word_src_ratio < rc.min_src_ratio:
                word_min = max(page_min, int(r.src_font_size * rc.word_src_ratio * fscale))
        if cap:                                     # 같은 묶음(겹친 말풍선)의 글자 크기를 맞춘다
            base = max(minimum, min(base, cap))
        if r.poly and r.writing == "auto" and self._draw_poly(img, r, font_path, base, minimum, ratio,
                                                              fake_bold, fill, stroke_fill):
            return

        writing = r.writing
        if not rc.vertical_text and writing in ("vertical", "sideways") or (
                not rc.vertical_text and writing == "vcols" and r.kind == "bubble_text"):
            writing = "auto"                        # 세로쓰기를 막았으면 예전 JSON 의 세로 표시도 가로로 그린다
        # 원문이 세로 한 열인 라벨(writing): 세로 제목은 원래 크게 쓰므로 기준 크기 대신 자리 폭을 상한으로
        label_col = writing in ("vertical", "sideways")
        if label_col:
            base = max(base, int(min(box_w, box_h) * 0.8))
        if writing == "sideways":                   # 가로 한 줄을 시계 방향으로 90° 돌린다: 세운 상자에서 맞춘다
            box_w, box_h = box_h, box_w
            angle -= 90.0
        vertical = writing in ("vertical", "vcols") or (
            writing == "auto" and rc.vertical_for_narrow and box_h / box_w >= rc.narrow_ratio)
        if vertical:                                # 한 글자씩 세로로 (라벨은 원문처럼 한 열)
            text = r.text_ko.replace("...", "…").replace("..", "‥")
            size, cols, overflow = fit_vertical(text, box_w, box_h, base, minimum, rc.line_spacing,
                                                max_cols=1 if label_col else None)
        elif writing == "sideways":                 # 원문처럼 한 줄로
            size, lines, overflow = _fit_one_line(r.text_ko, font_path, box_w, box_h, base, minimum,
                                                  self.fallback_path)
        else:
            size, lines, overflow = fit_text(r.text_ko, font_path, box_w, box_h, base, minimum,
                                             rc.line_spacing, fallback=self.fallback_path,
                                             word_minimum=word_min)
        r.font_size, r.overflow, r.vertical = size, overflow, vertical
        outline_w = max(1, round(size * ratio)) if ratio > 0 else 0
        bold_w = max(1, round(size * rc.fake_bold_ratio)) if fake_bold else 0

        # 작은 글자는 크게 그려 줄이고(계단 현상), 돌릴 글자도 크게 그려 돌린 뒤 줄인다(회전 보간 번짐)
        ss = 3 if size < rc.supersample_below else (2 if angle else 1)
        S = size * ss
        ow, bw_ = outline_w * ss, bold_w * ss
        edge = (outline_w + bold_w + 2) * ss        # 외곽선이 상자 밖으로 번지는 여유
        if vertical:
            step = int(size * rc.line_spacing) * ss
            col_w = size * 1.08 * ss
            text_w = col_w * len(cols)
            text_h = step * max(column_steps(c) for c in cols)
        else:
            line_h = int(size * rc.line_spacing) * ss
            widths = [text_width(l, font_path, S, self.fallback_path) for l in lines]
            text_w = max(widths)
            text_h = line_h * len(lines) + S         # 마지막 줄의 아래 획 여유
        W = int(max(box_w * ss, text_w) + 2 * edge)
        H = int(max(box_h * ss, text_h) + 2 * edge)
        stroke_m = Image.new("L", (W, H), 0) if outline_w else None
        fill_m = Image.new("L", (W, H), 0)
        mx, my = W / 2, H / 2                       # 마스크 중심 = 페이지의 (cx, cy)
        if vertical:
            right = mx + text_w / 2
            for ci, col in enumerate(cols):
                ccx = right - col_w * (ci + 0.5)
                y = my - step * column_steps(col) / 2
                for ch in col:
                    if ch == " ":                   # 띄어쓰기는 반 칸 틈
                        y += step * 0.5
                        continue
                    if ch in HALF_CELL_PUNCT:       # 마침표·쉼표: 반 칸, 앞 글자의 오른쪽 아래에 붙인다
                        self._vertical_glyph(stroke_m, fill_m, ccx + S * 0.3, y - step * 0.45, ch,
                                             font_path, S, ow, bw_)
                        y += step * 0.5
                        continue
                    self._vertical_glyph(stroke_m, fill_m, ccx, y, ch, font_path, S, ow, bw_)
                    y += step
        else:
            top = my - line_h * len(lines) / 2
            for i, (line, lw) in enumerate(zip(lines, widths)):
                self._glyph_masks(stroke_m, fill_m, mx - lw / 2, top + i * line_h, line, font_path, S, ow, bw_)

        masks = [m for m in (stroke_m, fill_m) if m is not None]
        if angle:
            masks = [m.rotate(angle, resample=Image.BICUBIC, expand=True) for m in masks]
        if ss > 1:
            w2, h2 = max(1, round(masks[0].width / ss)), max(1, round(masks[0].height / ss))
            masks = [m.resize((w2, h2), Image.LANCZOS) for m in masks]
        px, py = round(cx - masks[0].width / 2), round(cy - masks[0].height / 2)
        if stroke_m is not None:
            img.paste(stroke_fill, (px, py), masks[0])
        img.paste(fill, (px, py), masks[-1])

    def _draw_poly(self, img: Image.Image, r: Region, font_path: str, base: int, minimum: int, ratio: float,
                   fake_bold: bool, fill: tuple, stroke_fill: tuple) -> bool:
        """겹친 말풍선에서 폴리곤 배치를 고른 영역: 줄마다 그 높이의 실제 폭을 써서 그린다. 못 맞추면 False
        (호출부가 네모 배치로 그린다)."""
        rc = self.cfg.render
        m, x0, y0 = poly_mask(r.poly)               # type: ignore[arg-type]
        f = fit_polygon(r.text_ko, font_path, m, base, minimum, rc.line_spacing, self.fallback_path)
        if f is None:
            return False
        size, lines = f
        r.font_size, r.overflow, r.vertical = size, False, False
        outline_w = max(1, round(size * ratio)) if ratio > 0 else 0
        bold_w = max(1, round(size * rc.fake_bold_ratio)) if fake_bold else 0
        ss = 3 if size < rc.supersample_below else 1
        S, ow, bw_ = size * ss, outline_w * ss, bold_w * ss
        edge = (outline_w + bold_w + 2) * ss
        H, W = m.shape
        stroke_m = Image.new("L", (W * ss + 2 * edge, H * ss + 2 * edge + S), 0) if outline_w else None
        fill_m = Image.new("L", (W * ss + 2 * edge, H * ss + 2 * edge + S), 0)
        for text, cx, y in lines:
            w = text_width(text, font_path, S, self.fallback_path)
            self._glyph_masks(stroke_m, fill_m, cx * ss + edge - w / 2, y * ss + edge, text, font_path, S, ow, bw_)
        masks = [mk for mk in (stroke_m, fill_m) if mk is not None]
        if ss > 1:
            masks = [mk.resize((max(1, round(mk.width / ss)), max(1, round(mk.height / ss))), Image.LANCZOS)
                     for mk in masks]
        px, py = x0 - edge // ss, y0 - edge // ss
        if stroke_m is not None:
            img.paste(stroke_fill, (px, py), masks[0])
        img.paste(fill, (px, py), masks[-1])
        return True

    def _vertical_glyph(self, stroke_m: Image.Image | None, fill_m: Image.Image, ccx: float, y: float,
                        ch: str, font_path: str, size: int, ow: int, bw_: int) -> None:
        """세로쓰기 한 글자. 문장부호는 세로 자형으로 바꾸고, 자형이 없으면 가로 글자를 90° 돌린다."""
        form = VERTICAL_FORMS.get(ch)
        if form and (has_glyph(font_path, form) or has_glyph(self.fallback_path, form)):
            ch, turn = form, False
        else:
            turn = ch in VERTICAL_ROTATE or form is not None
        if not turn:
            tw = text_width(ch, font_path, size, self.fallback_path)
            self._glyph_masks(stroke_m, fill_m, ccx - tw / 2, y, ch, font_path, size, ow, bw_)
            return
        # 한 글자짜리 작은 마스크에 그려 시계 방향으로 90° 돌린 뒤 제자리에 붙인다
        pad = ow + bw_ + 2
        side = int(size * 1.4) + 2 * pad
        gs = Image.new("L", (side, side), 0) if stroke_m is not None else None
        gf = Image.new("L", (side, side), 0)
        tw = text_width(ch, font_path, size, self.fallback_path)
        self._glyph_masks(gs, gf, side / 2 - tw / 2, pad, ch, font_path, size, ow, bw_)
        ox, oy = round(ccx - side / 2), round(y - pad)
        for src, dst in ((gs, stroke_m), (gf, fill_m)):
            if src is not None and dst is not None:
                dst.paste(255, (ox, oy), src.transpose(Image.ROTATE_270))
