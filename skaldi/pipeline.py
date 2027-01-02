"""페이지 처리 파이프라인: 탐지 → OCR → 순서·분류 → 번역 → JSON → 지우기 → 렌더링."""
from __future__ import annotations

import shutil
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from rich.console import Console
from rich.markup import escape

from .config import Config
from .columns import clip_to_panel, column_boxes, dash_ends, dedupe_overlap, drop_ghosts, short_edges, is_vertical_block, stands_in_columns, merge_free_columns, merge_unquoted, split_by_color
from .columns import measure as measure_columns
from .debug import debug_image
from .detect import Detector, attach_bubbles
from .erase import Eraser
from .export import export_result
from .frontmatter import find as find_frontmatter
from .glossary import glossary_paths, glossary_prompt, load_glossary
from .handwriting import is_handwritten
from .llm import TOKENS, make_client
from .rows import find_rows, group_says, keep_printed
from .ocr import COLUMNS_RECHECK, columns_better, columns_fit, columns_rescue, cross_check, crop_region, dots_over_strokes, drop_added_close, make_ocr, ocr_agreement, only_dots_added, reads_as_speech, reads_as_text, reread_tight, upright_better
from .memory import StoryMemory
from .order import classify_styles, order_and_classify, order_by_panels, pixel_style_check, pixel_styles
from .page import Page, Region
from .skew import page_tilts, upright
from .progress import emit
from .render import make_renderer
from .render.compare import compare_sheet
from .translate import translate_page

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


MANUAL_NOTE = "수동 지정"           # 검수 탭에서 사람이 그리기 여부를 바꾼 영역


def apply_label_policy(page: Page, cfg: Config, is_cover: bool) -> None:
    """라벨(제목·이름표·간판·화면 글자)을 그릴지 정한다. 번역문은 분석 단계에서 이미 JSON 에 있다.

    분석 때가 아니라 그리기 직전에 정하므로, 예전 JSON 을 --rerender 해도 이 규칙이 적용된다.
    zip 의 첫 이미지(표지)는 제목 로고가 그림의 일부라 원본을 둔다(cover_labels 로 바꿀 수 있다).
    검수 탭에서 사람이 직접 정한 라벨(notes == MANUAL_NOTE)은 건드리지 않는다."""
    draw = cfg.render.draw_labels and (cfg.render.cover_labels or not is_cover)
    for r in page.regions:
        if r.category != "label" or r.notes == MANUAL_NOTE:
            continue
        r.render = draw and bool(r.text_ko.strip()) and not r.needs_review
        r.erase = ("white" if r.kind == "bubble_text" else "lama") if r.render else "none"
console = Console()


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def save_image(img: Image.Image, path: Path, quality: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower()
    if ext in (".jpg", ".jpeg"):
        img.convert("RGB").save(path, quality=quality, subsampling=0)
    elif ext == ".webp":
        img.convert("RGB").save(path, quality=quality)
    else:
        img.save(path)


def _grow_to_columns(image: Image.Image, b: list[int], others: list[list[int]], g: float) -> list[int]:
    """보충 상자를 바로 옆 글자 열까지 넓힌다. 분할 모델 마스크는 연한 색 열을 덜 덮어, 덩어리 첫 열이
    상자 밖에 남았다(test 012쪽 「ひゃうぅ…」 갈색 열). 좌우로 글자 1.5개 폭까지, 다른 영역 상자는 넘지 않게
    보고, 그 안에서 찾은 세로 열을 덮도록 넓힌다. 위아래는 그대로 둔다."""
    from .columns import measure
    if g <= 0:
        return b
    reach = int(1.5 * g)
    lo, hi = max(0, b[0] - reach), min(image.width, b[2] + reach)
    for o in others:
        if min(o[3], b[3]) - max(o[1], b[1]) <= 0:
            continue                                  # 세로로 안 겹치는 상자는 상관없다
        if o[2] <= b[0]:
            lo = max(lo, o[2])
        elif o[0] >= b[2]:
            hi = min(hi, o[0])
    if lo >= b[0] and hi <= b[2]:
        return b
    cols, _ = measure(image, [lo, b[1], hi, b[3]])
    pad = int(0.3 * g)
    x1, x2 = b[0], b[2]
    for c in cols:
        if c.n >= 2:                                  # 글자 두 개 이상 든 열만
            x1, x2 = min(x1, lo + c.x1 - pad), max(x2, lo + c.x2 + pad)
    return [max(lo, x1), b[1], min(hi, x2), b[3]]


class NothingToResumeError(RuntimeError):
    """--claude-resume 인데 이 입력을 처리한 적이 없다(남은 Claude 작업도, 내보낼 렌더 결과도 없다)."""


class ClaudeBudgetError(RuntimeError):
    """Claude 사용 한도가 모자랄 것 같아 작업을 시작하지 않는다."""


class TranslatorError(ClaudeBudgetError):
    """외부 번역 모델을 부를 수 없다(CLI 없음, 로그인 안 됨, 사용 한도)."""


EDGE_AGREE = 0.8        # 양 끝의 짧은 열은 두 판독기가 이만큼 같은 글로 읽어야 보탠다


class Pipeline:
    """무거운 모델은 처음 필요할 때 한 번만 로드한다."""

    def __init__(self, cfg: Config, out_dir: Path | None = None, debug: bool = False, keep_work: bool = True):
        self.cfg = cfg
        self.debug = debug          # True 면 <작업폴더>/debug/ 에 상자를 겹쳐 그린 그림을 남긴다
        # False 면 중간 산출물(src·json·layout·clean·렌더 폴더)을 임시 작업 폴더에 만들고 결과만
        # 내보낸 뒤 지운다. 평소 번역에서 출력 폴더에 결과(zip 또는 이미지)만 남기기 위함.
        # 검수 탭·--rerender·--export-only 는 작업 폴더가 있어야 하므로 그때는 True 로 돈다.
        self.keep_work = keep_work
        self.out = out_dir or cfg.abs(cfg.paths.output)
        self.base_out = self.out          # named_dir 의 기준. self.out 은 입력마다 바뀐다.
        self.result_dir: Path | None = None   # 임시 작업 폴더로 돌 때 결과가 놓일 원래 자리(용어집도 여기서 찾는다)
        self._detector = None
        self._ocr = None
        self._moji = None                     # MojiFinder. 못 열면 False
        self._client = None
        self._eraser = None
        self._layout = None
        self._renderers: dict[str, object] = {}
        self._cover: Path | None = None       # zip 의 첫 이미지(표지). 라벨을 그리지 않는다
        self._covered: set[Path] = set()      # Claude 가 표지를 다시 그린 장(앞장 복사로 덮어쓰지 않는다)
        self._pending: dict[str, set[str]] = {}   # 한도 때문에 못 한 Claude 단계 {장 이름: {review, letter, cover}}
        self.resume = False                   # --claude-resume: claude_pending.json 에 남은 Claude 단계만 다시 한다
        self._resume: dict[str, set[str]] | None = None
        # --claude-wait: 작업 전 한도 어림이 모자라도 작업을 막지 않는다. 로컬 단계(탐지·번역·그리기)는 다 하고,
        # 한도가 모자란 Claude 단계만 claude_pending.json 에 미뤄 둔다(GUI 가 한도가 풀린 뒤 --claude-resume 으로 이어서 한다)
        self.defer_claude = False
        self._letters: list[tuple[Path, Page]] = []   # 책 끝에서 손글씨를 그릴 장(대사 다듬기 뒤에 한꺼번에)
        self._book: dict[Path, Page] = {}     # 이번에 검수한 장(대사 다듬기에 쓴다)
        self._memory: StoryMemory | None = None   # 번역에 이어 줄 앞쪽 대사와 이름표(run 마다 새로)
        self._glossary: dict = {}             # 합친 용어집. 표지를 다시 그릴 때 준다
        self._terms: list = []                # 단어집(terms.py). run 마다 새로 읽는다
        self._wordless: dict[Path, str] = {}  # 대사 없는 뒷장 {장: 이유}. 원본을 두고 번역·검수를 건너뛴다

    # ---- lazy loaders -------------------------------------------------
    @property
    def detector(self) -> Detector:
        if self._detector is None:
            console.print("[dim]탐지기 로드 중...[/dim]")
            self._detector = Detector(self.cfg.detector)
        return self._detector

    @property
    def ocr(self):
        if self._ocr is None:
            console.print(f"[dim]OCR({self.cfg.ocr.backend}) 로드 중...[/dim]")
            self._ocr = make_ocr(self.cfg)
        return self._ocr

    @property
    def client(self):
        if self._client is None:
            if self.cfg.llm.external_model:
                from .external import ExternalClient

                self._client = ExternalClient(self.cfg, wait=self.defer_claude,
                                              log=lambda s: console.print(f"  {s}", style="yellow", markup=False))
            else:
                self._client = make_client(self.cfg.llm)
        return self._client

    @property
    def eraser(self) -> Eraser:
        if self._eraser is None:
            self._eraser = Eraser(self.cfg)
        return self._eraser

    @property
    def layout_model(self):
        if self._layout is None:
            from .layout import KoharuLayout
            console.print("[dim]말풍선 분할 모델 로드 중...[/dim]")
            self._layout = KoharuLayout(self.cfg)
        return self._layout

    def _moji_found(self, image: Image.Image, page: Page) -> list[tuple[list[int], bool]]:
        """다른 글자 탐지 모델이 글자로 본 (상자, 말풍선 글로 봤나)들. 꺼져 있거나 모델을 못 열면 빈 목록."""
        lc = self.cfg.layout
        if not lc.moji or self._moji is False:
            return []
        try:
            if self._moji is None:
                from .moji import MojiFinder, moji_model_path
                self._moji = MojiFinder(moji_model_path(self.cfg))
            from .moji import BUBBLE
            return [(b, c == BUBBLE) for b, c in self._moji.find(image, lc.moji_threshold)]
        except Exception as e:  # noqa: BLE001
            self._moji = False
            page.warnings.append(f"moji 말풍선 찾기 실패, 이 단계 없이 계속합니다: {e}")
            return []

    def layout_items(self, src: Path, image: Image.Image, force: bool = False) -> list | None:
        """분할 결과. layout/<이름>.json 에 있으면 그것을, 없으면 모델을 돌려 저장한다. 꺼져 있거나 실패하면 None."""
        if not self.cfg.layout.enabled:
            return None
        from . import layout as L
        path = self.out / "layout" / f"{src.stem}.json"
        if not force:
            items = L.load(path)
            if items is not None:
                return items
        try:
            emit("stage", name="말풍선 분할")
            items = self.layout_model.predict(image)
        except Exception as e:  # noqa: BLE001 - 모델이 없거나 실패하면 예전 방식으로 그린다
            console.print(f"  [yellow]말풍선 분할 실패, 색으로 추정합니다: {e}[/yellow]")
            return None
        L.save(path, items)
        return items

    def _mark_layout_sfx(self, page: Page, items: list | None) -> None:
        if not (self.cfg.layout.sfx and items):
            return
        from .layout import mark_sfx
        n = mark_sfx(page, items, (page.height, page.width))
        if n:
            console.print(f"  분할 모델이 효과음으로 본 {n}개는 원본을 둡니다", style="dim")

    def wordless_reason(self, page: Page, items: list | None) -> str | None:
        """대사가 없는 장이면 이유('글자 없음' / '효과음 N곳뿐')를, 대사가 있으면 None.

        대사 = 글자(\\w)가 하나라도 읽혔고 분할 모델이 효과음으로 보지 않은 영역. '……' '!?' 뿐인 말풍선은
        옮길 말이 없으므로 대사로 치지 않는다. 효과음 판정은 layout.sfx 설정과 상관없이 하고,
        Page 를 바꾸지 않도록 복사본에 한다(뒤에 순서·분류 단계가 같은 판정을 다시 한다)."""
        import copy
        import re

        from .layout import OUTSIDE_NOTE, WHITE_NOTE, mark_sfx
        from .order import too_long_for_sfx

        p = copy.deepcopy(page)
        if items:
            mark_sfx(p, items, (p.height, p.width))
        # 보탠 말풍선 밖 글은 짧으면 효과음일 때가 많다. 그것만으로 대사 있는 장이라고 하지 않는다
        if any(r.category != "sfx" and re.search(r"\w", r.text_ja or "")
               and (r.notes not in (OUTSIDE_NOTE, WHITE_NOTE) or too_long_for_sfx(r.text_ja)) for r in p.regions):
            return None
        n = sum(r.category == "sfx" for r in p.regions)
        return f"효과음 {n}곳뿐" if n else "글자 없음"

    def _keep_original(self, src: Path, renderers: list[str]) -> None:
        """원본을 렌더 폴더에 그대로 복사한다. 내보내기가 렌더 폴더만 훑으므로(export._pairs) 빠지지 않게."""
        for name in renderers:
            dest = self.render_path(src, name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if src in self._covered and dest.exists():
                continue                    # Claude 가 다시 그린 표지는 원본으로 덮지 않는다
            shutil.copy2(src, dest)

    def _fill_outside(self) -> bool:
        """말풍선 밖 글을 보태는가. 두 판독이 있어야 그림을 거를 수 있어 hayai 일 때만 한다."""
        lc = self.cfg.layout
        return lc.enabled and lc.fill_outside and self.cfg.ocr.backend == "hayai"

    def _missed_regions(self, items: list, regions: list[Region], image: Image.Image) -> list[Region]:
        """탐지기가 놓친 글 덩어리를 분할 모델 글자 마스크로 찾아 새 영역으로 만든다(layout.missed_text).
        분할 모델의 말풍선이 그 자리를 덮으면 말풍선 안 글자, 아니면 그림 위 글자로 둔다."""
        from .layout import MISSED_NOTE, bubble_for, bubble_masks, glyph_px, missed_text
        shape = (image.height, image.width)
        boxes = missed_text(items, [r.box for r in regions], shape)
        if not boxes:
            return []
        g = glyph_px([it for it in items if it["cls"] == "text"]) or 0
        bubbles = bubble_masks(items, shape)
        out = []
        for b in boxes:
            b = _grow_to_columns(image, b, [r.box for r in regions], g)
            m = bubble_for(b, bubbles)
            bb = None
            if m is not None:
                ys, xs = np.nonzero(m)
                bb = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
            out.append(Region(id=len(regions) + len(out), kind="bubble_text" if bb else "free_text",
                              box=b, bubble_box=bb, notes=MISSED_NOTE))
        console.print(f"  탐지기가 놓친 글 {len(out)}곳을 분할 모델로 보탭니다", style="dim")
        return out

    def renderer(self, name: str):
        if name not in self._renderers:
            self._renderers[name] = make_renderer(name, self.cfg)
        return self._renderers[name]

    # ---- paths --------------------------------------------------------
    def json_path(self, src: Path) -> Path:
        return self.out / "json" / f"{src.stem}.json"

    def clean_path(self, src: Path) -> Path:
        return self.out / "clean" / f"{src.stem}.png"

    def render_path(self, src: Path, renderer: str) -> Path:
        return self.out / renderer / src.name

    def close(self) -> None:
        for r in self._renderers.values():
            if hasattr(r, "close"):
                r.close()
        self._renderers.clear()           # 닫은 렌더러를 다음 입력에서 재사용하지 않도록

    # ---- 앞장(표지) ----------------------------------------------------
    def find_front(self, images: list[Path]) -> dict[Path, str]:
        """번역하지 않고 원본을 둘 앞장 → 그렇게 본 근거."""
        if not self.cfg.frontmatter.skip or not images:
            return {}

        def detect(im):
            dets = self.detector.detect(im)
            return [d.label for d in dets], [d.box for d in dets]

        first_is_cover = self._cover is not None and images[0] == self._cover
        judge = self.cfg.frontmatter.judge
        if judge == "local" and self.cfg.llm.external_model:
            # 로컬 비전 모델이 없을 수 있다. 그림을 보내도 된다고 했으면(review.send) 외부 모델이, 아니면 규칙으로 가린다
            from .frontmatter import find_with_claude
            from .providers import sends_page

            other = self.cfg.model_copy(deep=True)
            other.review.backend, other.review.model = "claude", self.cfg.llm.external_model
            if sends_page(other):
                front = find_with_claude(images, other, log=lambda s: console.print(f"  {s}", markup=False))
                if front is not None:
                    return front
        elif judge == "local":
            from .frontmatter import find_with_local

            front = find_with_local(images, detect, self.cfg, log=lambda s: console.print(f"  {s}", markup=False))
            if front is not None:
                return front
        elif judge == "review" and self.cfg.review.enabled:
            from .frontmatter import find_with_claude
            from .providers import sends_page
            from .review import available

            if available(self.cfg) and sends_page(self.cfg):     # 글자만 보낼 때는 규칙으로 가린다
                front = find_with_claude(images, self.cfg, log=lambda s: console.print(f"  {s}", markup=False))
                if front is not None:
                    return front
        return find_frontmatter(images, detect, self.cfg.frontmatter, first_is_cover)

    def _read_columns(self, image: Image.Image, r: Region, ocr) -> tuple[str, str] | None:
        """여러 열 세로 글자를 열마다 읽어 이어 붙인 (판독, 재확인 판독). 열이 하나뿐이면 None."""
        cols, g = measure_columns(image, r.box)
        if len(cols) < 2:
            return None
        got = self._read_these(image, r, cols, g, ocr)
        real = drop_ghosts(cols, g)
        if len(real) < len(cols):
            # 바짝 붙은 진짜 열을 가짜로 볼 때도 있다. 둘 다 읽어 두 판독기가 더 잘 맞는 쪽을 쓴다
            boxes, again = r.cols, self._read_these(image, r, real, g, ocr)
            if ocr_agreement(*again) >= ocr_agreement(*got):
                cols, got = real, again
            else:
                r.cols = boxes
        return self._read_edges(image, r, cols, g, got, ocr)

    def _read_edges(self, image: Image.Image, r: Region, cols: list, g: float, got: tuple[str, str], ocr) -> tuple[str, str]:
        """양 끝의 짧은 열을 읽어 판독에 보탠다. 두 판독기가 같은 글로 읽을 때만 글로 본다(그림 조각은 서로 다르게 읽힌다)."""
        x1, y1, x2, y2 = r.box
        for c in short_edges(np.asarray(image.convert("RGB").crop((x1, y1, x2, y2))), cols, g):
            box = column_boxes(r.box, [*cols, c], g, image.width, image.height)[-1 if c.peak < cols[0].peak else 0]
            pair = ocr.read_pair(image.crop(tuple(box)))
            # 작은 점은 열로 재지 않아 끝의 말줄임표가 잘린다(ら……). 늘려 읽어 점만 늘면 그쪽을 쓴다
            longer = [box[0], box[1], box[2], min(y2, int(box[3] + 2.5 * g))]
            if longer[3] > box[3]:
                more = ocr.read_pair(image.crop(tuple(longer)))
                if only_dots_added(pair[0], more[0]):
                    box, pair = longer, more
            last = c.peak < min(k.peak for k in cols)
            letters = [sum(ch.isalnum() for ch in t) for t in pair]
            # 한 글자는 잡티도 글자로 읽히므로, 말이 끝나는 열(か!!」)이나 따옴표로 여는 말(「ん?」)에서
            # 둘 다 문장부호까지 읽었을 때만 받는다
            one = letters == [1, 1] and all(len(t.strip()) > 1 and (last or t.strip()[0] in "「『") for t in pair)
            if (letters[0] < 2 and not one) or ocr_agreement(*pair) < EDGE_AGREE:
                continue
            pair = (drop_added_close(*pair), pair[1])
            if last:
                r.cols, got = [*r.cols, box], (got[0] + pair[0], got[1] + pair[1])
            else:
                r.cols, got = [box, *r.cols], (pair[0] + got[0], pair[1] + got[1])
        return got

    def _read_these(self, image: Image.Image, r: Region, cols: list, g: float, ocr) -> tuple[str, str]:
        """정해 준 열들을 하나씩 읽어 이어 붙인다. 읽은 상자는 r.cols 에 남긴다."""
        r.cols = column_boxes(r.box, cols, g, image.width, image.height)
        # 열 상자는 큰 글자로만 재므로 앞뒤의 말줄임표가 잘린다. 짧은 열은 이웃 열 높이까지 늘려 한 번 더 읽는다.
        # 독백 끝의 말줄임표가 없으면 바로 뒤의 따옴표 대사에 붙어 번역에서 빠졌다(下の名前で……「んっ♡)
        top, bottom = min(b[1] for b in r.cols), max(b[3] for b in r.cols)
        pairs = []
        for x1, y1, x2, y2 in r.cols:
            pair = ocr.read_pair(image.crop((x1, y1, x2, y2)))
            if y1 - top > g or bottom - y2 > g:
                longer = ocr.read_pair(image.crop((x1, top, x2, bottom)))
                if only_dots_added(pair[0], longer[0]):
                    pair = longer
            pairs.append((drop_added_close(*pair), pair[1]))
        return "".join(p[0] for p in pairs), "".join(p[1] for p in pairs)

    def _read_upright(self, image: Image.Image, page: Page, ocr) -> None:
        """기운 가로 글(핸드폰 화면의 채팅, 간판)을 똑바로 세워 다시 읽고, 더 잘 맞으면 그 판독을 쓴다.

        30° 넘게 기운 글은 그대로 읽으면 거의 틀렸고(알림 '15件の通知があります' 가 엉뚱한 글이 됐다), 똑바른 상자에 옆줄
        글자가 섞여 앞에 붙기도 했다. 세우면 그 글줄만 잘라낸다."""
        def unsure(r: Region) -> bool:
            return r.ocr_conf is not None and r.ocr_conf < COLUMNS_RECHECK and not r.says

        if not any(unsure(r) for r in page.regions):
            return
        # 믿을 만하게 읽은 이웃도 함께 잰다(짧은 글은 이웃의 각도에 기댄다). 못 읽은 글은 글자 수를 모른다
        tilts = page_tilts(np.asarray(image.convert("L")), {
            r.id: (r.box, sum(c.isalnum() for c in r.text_ja) if r.ocr_conf >= self.cfg.ocr.min_confidence else None)
            for r in page.regions if r.ocr_conf is not None and not r.says})
        for r in page.regions:
            if r.id not in tilts or not unsure(r):
                continue
            t = tilts[r.id]
            pair = ocr.read_pair(upright(image, t, 0.5 * t.glyph))
            if upright_better(pair, (r.text_ja, r.ocr_alt), r.ocr_conf):
                (r.text_ja, r.ocr_alt), r.ocr_conf, r.cols = pair, round(ocr_agreement(*pair), 3), None

    def _read_rows(self, pixels: np.ndarray, image: Image.Image, r: Region, ocr, conf: float,
                   seg: list) -> float:
        """여백에 가로로 쓴 글이면 줄마다 읽어 r 의 판독과 말 묶음(r.says)을 채운다. 쓴 판독의 일치도를 돌려준다."""
        from .layout import bubble_for

        found = find_rows(pixels, r.box)
        # 말풍선 안의 글은 말풍선 식자가 맡는다. 탐지기는 외곽선 두른 여백 글도 말풍선이라 하므로 분할 모델로 확인한다
        # (색 있는 말풍선은 분할 모델도 놓친다. 그 안의 글은 외곽선이 얇다: 글자의 0.25배, 여백 글은 0.4배)
        if found is None or (r.kind == "bubble_text" and (
                found.on_white or found.halo < 0.3 * found.glyph or bubble_for(r.box, seg, 0.3) is not None)):
            return conf
        pairs = [ocr.read_pair(crop_region(image, row.box, 8)) for row in found.rows]
        text, alt = "".join(p[0] for p in pairs), "".join(p[1] for p in pairs)
        by_row = ocr_agreement(text, alt)
        # 통째로 읽은 두 글이 서로 맞는데 줄마다 읽은 글이 그와 다르면 가로쓰기가 아니다
        if by_row < (self.cfg.ocr.min_confidence if conf >= 0.9 else 0.9) or (
                conf >= 0.9 and not columns_fit((text, alt), (r.text_ja, r.ocr_alt), 0.0)):
            return conf
        says = group_says(found, [p[0] for p in pairs])
        if not says:
            return conf
        r.text_ja, r.ocr_alt, r.says, r.halo_px, r.cols = "".join(s.ja for s in says), alt, says, found.halo, None
        if r.kind == "bubble_text":
            r.kind, r.bubble_box = "free_text", None
        return by_row

    # ---- stages -------------------------------------------------------
    def analyze(self, src: Path, glossary: dict) -> Page:
        """탐지·OCR·순서·번역까지 수행해 Page 를 만든다 (이미지는 만들지 않음)."""
        image, page, layout_items = self.analyze_vision(src)
        return self.analyze_llm(image, page, layout_items, glossary)

    def analyze_vision(self, src: Path):
        """GPU(torch) 로 하는 앞부분: 탐지·분할·OCR. (이미지, Page, 분할 결과)

        LLM 호출과 번갈아 돌리면 두 프로세스가 VRAM 을 주고받느라 호출 하나가 3초에서 20초로 뛴다
        (실측 6쪽: 번갈아 20.9초/장, 몰아서 12.4초/장). 그래서 여러 장의 torch 작업을 먼저 몰아서 한다."""
        image = Image.open(src).convert("RGB")
        page = Page(source=str(src), width=image.width, height=image.height)
        t0 = time.time()

        emit("stage", name="탐지")
        lc = self.cfg.layout
        fill_bubbles = lc.enabled and lc.fill_bubbles
        dets, weak = (self.detector.detect_weak(image, lc.bubble_text_min) if fill_bubbles
                      else (self.detector.detect(image), []))
        regions = [
            Region(id=i, kind="bubble_text" if d.label == "text_bubble" else "free_text",
                   box=d.box, bubble_box=bubble, score=round(d.score, 3),
                   bubble_score=round(max((b.score for b in dets if b.label == "bubble" and b.box == bubble), default=0.0), 3))
            for i, (d, bubble) in enumerate(attach_bubbles(dets))
        ]
        # 분할은 탐지 직후에 한다(놓친 글 보충과 효과음 판정이 쓴다). 결과는 layout/ 에 남겨 그릴 때 다시 쓴다
        layout_items = self.layout_items(src, image, force=True)
        if layout_items is not None:
            page.models["layout"] = self.cfg.layout.repo
        # 옆 글과 합쳐지기 전에 본다. 흐린 말풍선은 손글씨일 때만 말풍선으로 둔다(그림 위 글은 조판한 글이었다). 합친 뒤에
        # 되돌리면 두 사람 말이 색으로 나뉘지 못하고 한 글이 됐다(C100 Blue 15쪽)
        if layout_items is not None and fill_bubbles:
            from .layout import FAINT_NOTE, faint_bubbles
            before = {id(r): (r.kind, r.box, r.notes) for r in regions}
            faint_bubbles(regions, layout_items, weak, np.asarray(image))
            gray = None
            for r in regions:
                if FAINT_NOTE not in r.notes:
                    continue
                gray = np.asarray(image.convert("L")) if gray is None else gray
                try:
                    crop = crop_region(image, r.box, self.cfg.ocr.crop_padding)
                    r.text_ja = self.ocr.read_pair(crop)[0] if hasattr(self.ocr, "read_pair") else self.ocr.read(crop)
                    hand = is_handwritten(gray, r)
                except Exception as e:  # noqa: BLE001
                    page.warnings.append(f"흐린 말풍선 확인 실패: {e}")
                    hand = False
                r.text_ja, r.handwritten = "", None         # 판독은 아래에서 다시 한다
                if not hand:
                    r.kind, r.box, r.notes = before[id(r)]
                    r.bubble_box, r.bubble_score = None, 0.0
        # 색이 다른 세로 열 묶음(나레이션 + 분홍 대사)이 한 상자로 잡혔으면 나눈다
        # 열마다 따로 잡힌 말풍선 밖 세로 글은 먼저 한 영역으로 합친다 (색이 다른 열은 바로 다음에 다시 나눈다)
        regions = split_by_color(image, merge_free_columns(regions))
        # 놓친 글 보충은 색 나누기 뒤에 본다. 색 나누기는 열이 적은 색 묶음을 버리는데, 그 열이 상자에서 빠진 채
        # 남았다(test 011쪽 「はいっ……」 — 탐지 상자 안에 있었지만 나눈 뒤 어느 영역에도 안 들었다)
        if layout_items is not None and fill_bubbles:
            from .layout import BUBBLE_NOTE, missed_bubbles
            found = self._moji_found(image, page)
            for box, bubble in missed_bubbles(layout_items, weak, [r.box for r in regions], np.asarray(image.convert("L")),
                                              [b for b, inner in found if inner]):
                regions.append(Region(id=len(regions), kind="bubble_text", box=box, bubble_box=bubble, notes=BUBBLE_NOTE))
            if lc.veil:
                from .veil import VEIL_NOTE, missed_veils
                cand = found + [(d.box, False) for d in sorted(weak, key=lambda d: -d.score) if d.label == "text_bubble"]
                for box in missed_veils(np.asarray(image), regions, cand):
                    regions.append(Region(id=len(regions), kind="bubble_text", box=box, notes=VEIL_NOTE))
        if layout_items is not None and self._fill_outside():
            from .inkplate import blot, white_groups
            from .layout import OUTSIDE_NOTE, WHITE_NOTE, missed_outside
            lum = np.asarray(image.convert("L"))
            for box in missed_outside(layout_items, [r.box for r in regions]):
                # 얼룩 글 옆의 다른 글까지 한 상자로 잡힌 것은 얼룩에 맞춰 줄인다(함께 읽으면 두 판독이 어긋난다)
                if lc.ink_plate and (m := blot(lum, box, alone=True)) is not None:
                    ys, xs = np.nonzero(m)
                    box = [max(box[0], int(xs.min())), max(box[1], int(ys.min())),
                           min(box[2], int(xs.max()) + 1), min(box[3], int(ys.max()) + 1)]
                regions.append(Region(id=len(regions), kind="free_text", box=box, notes=OUTSIDE_NOTE))
            for box in white_groups(lum, [r.box for r in regions]):
                regions.append(Region(id=len(regions), kind="free_text", box=box, notes=WHITE_NOTE))
        if layout_items is not None and self.cfg.layout.fill_missed:
            regions += self._missed_regions(layout_items, regions, image)
        clip_to_panel(regions, layout_items)
        for i, r in enumerate(regions):
            r.id = i
        # 번호를 휴리스틱 읽기 순서로 다시 매긴다. 비전 모델이 번호를 그대로 돌려줘도
        # 대체로 맞는 순서가 되고, 모델은 틀린 부분만 고치면 된다.
        from .order import heuristic_order
        by_id = {r.id: r for r in regions}
        for new_id, old_id in enumerate(heuristic_order(regions, page.width)):
            r = by_id[old_id]
            r.id = new_id
            page.regions.append(r)
        page.regions.sort(key=lambda r: r.id)
        page.models["detector"] = self.cfg.detector.repo
        t1 = time.time()

        emit("stage", name="OCR")
        ocr = self.ocr
        TOKENS.page, TOKENS.stage = src.name, "OCR"     # ocr.backend: llm 일 때만 토큰이 잡힌다
        pixels = np.asarray(image)
        from .layout import bubble_masks
        seg = bubble_masks(layout_items or [], pixels.shape[:2]) if self.cfg.ocr.free_rows else []
        for r in page.regions:
            crop = crop_region(image, r.box, self.cfg.ocr.crop_padding)
            try:
                if hasattr(ocr, "read_pair"):
                    r.text_ja, r.ocr_alt = ocr.read_pair(crop)
                    conf = ocr_agreement(r.text_ja, r.ocr_alt)
                    # 두 판독이 어긋난 세로 글은 열마다 따로 읽어 보고, 더 잘 맞으면 그쪽을 쓴다.
                    # free_columns 면 말풍선 밖 세로 글은 일치도와 상관없이 열마다 읽고, 크게 밀리지 않으면 쓴다
                    forced = self.cfg.ocr.free_columns and r.kind == "free_text"
                    if (forced or conf < self.cfg.ocr.min_confidence) and is_vertical_block(r.box):
                        by_col = self._read_columns(image, r, ocr)
                        if by_col:
                            col_conf = ocr_agreement(*by_col)
                            if col_conf > conf or (forced and col_conf >= conf - 0.05):
                                (r.text_ja, r.ocr_alt), conf = by_col, col_conf
                    elif conf < self.cfg.ocr.min_confidence:
                        # 열이 많아 옆으로 넓은 상자는 통째로 읽으면 말을 되풀이하거나 빠뜨린다(Takeda SS 117쪽: 12열)
                        by_col = self._read_columns(image, r, ocr)
                        x1, y1, x2, y2 = r.box
                        if by_col and (columns_fit(by_col, (r.text_ja, r.ocr_alt), conf) or (
                                columns_rescue(by_col, conf) and stands_in_columns(pixels[y1:y2, x1:x2]))):
                            (r.text_ja, r.ocr_alt), conf = by_col, ocr_agreement(*by_col)
                        else:
                            r.cols = None           # 가로로 쓴 글일 수 있다
                    elif conf < COLUMNS_RECHECK:
                        # 꽤 맞아 보여도 긴 글은 한 마디쯤 지어냈을 수 있다(C100 Blue 7쪽: 앞줄을 되풀이)
                        by_col = self._read_columns(image, r, ocr)
                        if by_col and columns_better(by_col, (r.text_ja, r.ocr_alt), conf):
                            (r.text_ja, r.ocr_alt), conf = by_col, ocr_agreement(*by_col)
                        else:
                            r.cols = None
                    if self.cfg.ocr.free_rows:
                        conf = self._read_rows(pixels, image, r, ocr, conf, seg)
                    r.ocr_conf = round(conf, 3)
                else:
                    r.text_ja = ocr.read(crop)
            except Exception as e:  # noqa: BLE001
                page.warnings.append(f"OCR 실패 (id={r.id}): {e}")
            r.ocr_backend = ocr.name
        if hasattr(ocr, "read_pair"):
            try:
                self._read_upright(image, page, ocr)
            except Exception as e:  # noqa: BLE001
                page.warnings.append(f"기운 글 다시 읽기 실패: {e}")
        if hasattr(ocr, "read_pair") and self.cfg.layout.veil:
            from .layout import BUBBLE_NOTE
            from .veil import VEIL_NOTE, look, read_veil, veiled
            for r in page.regions:
                if r.ocr_conf is None or r.says or r.kind != "bubble_text":
                    continue
                v = look(pixels, r)
                if v is None and r.notes == BUBBLE_NOTE and not reads_as_text(r.text_ja, r.ocr_conf):
                    # 말풍선 보충이 먼저 잡은 밝은 판 글. 이대로는 아래에서 버려진다(C101 008쪽 ビクーッ)
                    if v := veiled(pixels, r.box, light=True):
                        r.notes = VEIL_NOTE
                if v is None:
                    continue
                try:
                    (r.text_ja, r.ocr_alt), conf, r.readings = read_veil(ocr, pixels, v, (r.text_ja, r.ocr_alt))
                    r.ocr_conf, r.cols = round(conf, 3), None
                except Exception as e:  # noqa: BLE001
                    page.warnings.append(f"반투명 판 글 다시 읽기 실패 (id={r.id}): {e}")
        if fill_bubbles:
            from .layout import BUBBLE_NOTE
            from .veil import VEIL_NOTE
            added = (BUBBLE_NOTE, VEIL_NOTE)
            for r in page.regions:
                if r.notes in added and r.ocr_conf is not None and not reads_as_text(r.text_ja, r.ocr_conf):
                    if again := reread_tight(ocr, image, r.box):
                        (r.text_ja, r.ocr_alt), r.ocr_conf = again[0], round(again[1], 3)
            kept = [r for r in page.regions if r.notes not in added or reads_as_text(r.text_ja, r.ocr_conf)]
            if len(kept) < len(page.regions):
                page.regions = kept
                for i, r in enumerate(kept):
                    r.id = i
            if n := sum(r.notes in added for r in kept):
                console.print(f"  탐지기가 놓친 말풍선 글 {n}곳을 보탭니다", style="dim")
        if self._fill_outside():
            from .inkplate import blot
            from .layout import OUTSIDE_NOTE, WHITE_NOTE
            lum = np.asarray(image.convert("L"))

            def accepted(r: Region) -> bool:
                if reads_as_speech(r.text_ja, r.ocr_conf, lc.outside_min):
                    return True
                return (lc.ink_plate and r.notes == OUTSIDE_NOTE and reads_as_speech(r.text_ja, r.ocr_conf, lc.plate_min)
                        and blot(lum, r.box) is not None)

            kept = [r for r in page.regions if r.notes not in (OUTSIDE_NOTE, WHITE_NOTE) or accepted(r)]
            if len(kept) < len(page.regions):
                page.regions = kept
                for i, r in enumerate(kept):
                    r.id = i
            if n := sum(r.notes in (OUTSIDE_NOTE, WHITE_NOTE) for r in kept):
                console.print(f"  탐지기가 놓친 말풍선 밖 글 {n}곳을 보탭니다", style="dim")
        # 판독이 끝난 뒤에 넓힌다(줄표까지 읽히면 장음·한 일 자로 섞인다)
        for r in page.regions:
            ends = dash_ends(pixels, r.box) if r.kind == "free_text" and not r.says and sum(c.isalnum() for c in r.text_ja) >= 3 else None
            if ends:
                r.box, r.dashed = [r.box[0], ends[0], r.box[2], ends[1]], True
        page.models["ocr"] = ocr.name
        TOKENS.stage = ""
        page.timing = {"탐지": t1 - t0, "OCR": time.time() - t1}
        return image, page, layout_items

    def analyze_llm(self, image: Image.Image, page: Page, layout_items, glossary: dict) -> Page:
        """LLM 으로 하는 뒷부분: 읽기 순서·분류·글꼴·번역."""
        TOKENS.page = Path(page.source).name
        t2 = time.time()
        emit("stage", name="순서·분류")
        sub = {}
        # 외부 모델(CLI·Gemini)은 글만 다루므로 늘 칸 배치로 순서를 정하고 종류는 번역할 때 함께 묻는다
        outside = bool(self.cfg.llm.external_model) or self.cfg.llm.backend != "ollama"
        by_panel = outside or self.cfg.llm.order_by == "panel"
        ts = time.time()
        if by_panel:
            order_by_panels(page, layout_items)
        else:
            with TOKENS.scope(stage="순서"):
                order_and_classify(self.cfg, self.client, image, page)
        sub["순서"] = time.time() - ts
        ts = time.time()
        # order_by: vision 일 때만 비전 모델에 묻는다. 효과음 가려내기에는 획 굵기로 충분하다
        if self.cfg.render.match_style and by_panel:
            pixel_styles(np.array(image.convert("L")), page)
        elif self.cfg.render.match_style:
            with TOKENS.scope(stage="글꼴"):
                classify_styles(self.cfg, self.client, image, page)
        sub["글꼴"] = time.time() - ts
        # 번역 전에 글꼴 판정을 원문 획으로 보정한다 (번역 단계의 손글씨 효과음 판정이 이 값을 쓴다)
        if not by_panel:
            pixel_style_check(np.array(image.convert("L")), page)
        self._mark_layout_sfx(page, layout_items)     # 아래 cross_check 전에: 효과음은 이미 원본을 둔다
        if not by_panel:
            page.models["vision"] = self.cfg.llm.vision_model
        # 보탠 말풍선 밖 글은 열에 아홉이 짧은 소리다(8개 작품 200쪽에서 176곳 중 대사는 두세 곳). 짧은 것은 효과음으로 두어
        # 동작·사물 소리는 원본을 남기고, 말·신음은 손글씨로 그리게 한다(letter_local.ask_sounds 가 가린다)
        from .layout import OUTSIDE_NOTE, WHITE_NOTE
        from .order import too_long_for_sfx
        for r in page.regions:
            if r.notes == WHITE_NOTE:        # 그림을 가로지르는 큰 글씨라 말이어도 손글씨로 크게 그린다
                r.category, r.render, r.erase = "sfx", False, "none"
                r.sound = False if too_long_for_sfx(r.text_ja) else None
            if r.notes == OUTSIDE_NOTE and not too_long_for_sfx(r.text_ja):
                r.category, r.render, r.erase = "sfx", False, "none"
        if self.cfg.ocr.cross_check:
            cross_check(self.cfg, page)      # 지어낸 글은 번역 전에 거른다
        t3 = time.time()

        keep_printed(page)                   # 여백에 조판한 글은 짧아도 효과음 그림이 아니다
        dots_over_strokes(image, page)       # 점으로 잘못 읽은 손글씨 효과음은 원본을 둔다
        dedupe_overlap(page)                 # 겹친 두 상자가 같은 열을 나눠 읽은 중복을 뺀다
        merge_unquoted(page)                 # 색으로 나눴지만 한 문장이었던 조각은 다시 합친다
        emit("stage", name="번역")
        with TOKENS.scope(stage="번역"):
            translate_page(self.cfg, self.client, page, glossary, ask_kinds=by_panel, memory=self._memory)
        if why := getattr(self.client, "stopped", ""):      # 한도·로그인 문제다. 원문이 남은 책을 내보내지 않고 멈춘다
            raise TranslatorError(f"외부 번역({self.cfg.llm.external_model})을 이어 갈 수 없어 멈춥니다: {why}")
        t4 = time.time()
        pre = getattr(page, "timing", {}) or {}
        console.print(
            f"  탐지 {len(page.regions)}개 {pre.get('탐지', 0):.1f}s · OCR {pre.get('OCR', 0):.1f}s · 순서 {t3-t2:.1f}s"
            + ("(" + " ".join(f"{k} {v:.1f}" for k, v in sub.items()) + ")" if sub else "")
            + f" · 번역 {t4-t3:.1f}s"
        )
        if self.debug and (line := TOKENS.page_line(TOKENS.page)):
            console.print(f"  {line}", style="dim", markup=False)
        return page

    def render(self, src: Path, page: Page, renderers: list[str], force: bool = False) -> dict[str, Path]:
        image = Image.open(src).convert("RGB")
        page.layout = self.layout_items(src, image)
        cpath = self.clean_path(src)
        if cpath.exists() and not force:
            clean = Image.open(cpath).convert("RGB")
        else:
            emit("stage", name="지우기")
            clean = self.eraser.clean(image, page)
            cpath.parent.mkdir(parents=True, exist_ok=True)
            clean.save(cpath)

        results: dict[str, Path] = {}
        outputs: list[tuple[str, Image.Image]] = [("original", image)]
        for name in renderers:
            emit("stage", name=f"렌더링({name})")
            base = None
            if name == "pillow" and page.lettering:
                from .lettering import apply_cached, erase_cached

                base = erase_cached(self.cfg, self.eraser, image, clean, page)    # 손글씨 원문은 번역문을 쓰기 전에 지운다
            try:
                out = self.renderer(name).render(clean if base is None else base, image, page)
                if base is not None:            # 손글씨 식자(검수 때 그려 둔 SVG)를 얹는다. 깨진 SVG 면 원문을 남긴다
                    lettered = apply_cached(self.cfg, out, page)
                    out = lettered if lettered is not None else self.renderer(name).render(clean, image, page)
            except Exception as e:  # noqa: BLE001
                page.warnings.append(f"렌더러 {name} 실패: {e}")
                console.print(f"  [red]렌더러 {name} 실패: {e}[/red]")
                continue
            path = self.render_path(src, name)
            save_image(out, path, self.cfg.render.jpeg_quality)
            results[name] = path
            outputs.append((name, out))
            if self.debug:
                dpath = self.out / "debug" / f"{src.stem}{'' if name == self.cfg.render.default else '_' + name}.jpg"
                save_image(debug_image(out, page, self.cfg.abs(self.cfg.paths.font)), dpath, 88)
                results[f"debug({name})"] = dpath
        if len(outputs) > 2 and self.cfg.render.compare:
            sheet = compare_sheet(outputs, str(self.cfg.abs(self.cfg.paths.font)))
            spath = self.out / "compare" / f"{src.stem}.jpg"
            save_image(sheet, spath, 90)
            results["compare"] = spath
        return results

    # ---- zip / cbz ----------------------------------------------------
    def run_archive(self, archive: Path, renderers: list[str], rerender: bool = False, force: bool = False,
                    files: list[Path] | None = None, export_renderer: str | None = None) -> Path:
        """zip/cbz 안의 이미지를 처리하고, 같은 항목 이름으로 새 zip 을 만든다.
        작업 폴더: <out>/<zip이름><접미사>/ (src/ 에 풀고 json/ pillow/ 등 생성).
        결과: <out>/<zip이름><접미사>.zip"""
        t0 = time.time()
        emit("stage", name="압축 풀기")
        final = self.named_dir(archive)
        self._check_resume(final, export_renderer or renderers[0])
        work = self._work_dir(final)
        src_dir = work / "src"
        with zipfile.ZipFile(archive) as zf:
            names = zf.namelist()
            if not src_dir.exists() or force:
                shutil.rmtree(src_dir, ignore_errors=True)
                src_dir.mkdir(parents=True)
                zf.extractall(src_dir)
        self.out, self.result_dir = work, final
        images = [src_dir / n for n in names if Path(n).suffix.lower() in IMAGE_EXTS]
        # 표지는 압축 안 순서의 첫 이미지 (결과 zip 도 같은 순서로 만든다). 일부 파일만 골라도 표지는 그대로
        self._cover = images[0] if images else None
        if files:
            wanted = {Path(f).name for f in files}
            images = [p for p in images if p.name in wanted]
        out_zip = final.parent / (final.name + archive.suffix)
        try:
            try:
                self.run(src_dir, renderers, rerender=rerender, force=force, files=images, nest=False,
                         source=archive)
            finally:
                self._cover = None
            emit("stage", name="zip 만들기")
            export = export_renderer or renderers[0]
            export_result(work, export, out_zip, as_zip=True, order=names)
        except BaseException:
            self._abandon_work(work, final)
            raise
        self._discard_work(work, final)
        console.print(f"→ {out_zip}  (총 {time.time() - t0:.1f}s, {len(images)}장)", markup=False, style="bold")
        return out_zip

    def run_dir(self, input_dir: Path, renderers: list[str], rerender: bool = False, force: bool = False,
                files: list[Path] | None = None, out_dir: Path | None = None, as_zip: bool = False,
                export_renderer: str | None = None) -> Path:
        """폴더 입력. 작업 폴더를 남기면 결과는 <폴더>/<렌더러>/ 에 있고(예전과 같다),
        남기지 않으면 렌더 결과만 <폴더>/ 에 이미지로, --zip 이면 <폴더>.zip 으로 내보낸다."""
        final = out_dir or self.named_dir(input_dir)
        self._check_resume(final, export_renderer or renderers[0])
        work = self._work_dir(final)
        self.out, self.result_dir = work, final
        try:
            self.run(input_dir, renderers, rerender=rerender, force=force, files=files, nest=False)
            export = export_renderer or renderers[0]
            if as_zip:
                result = final.parent / (final.name + ".zip")
                export_result(work, export, result, as_zip=True)
            elif work is not final:
                result = final
                export_result(work, export, result, as_zip=False)
            else:
                result = final
        except BaseException:
            self._abandon_work(work, final)
            raise
        self._discard_work(work, final)
        return result

    def named_dir(self, source: Path) -> Path:
        """입력 이름 + 접미사로 된 전용 출력 폴더. 입력마다 결과가 섞이지 않게 한다."""
        name = source.stem if source.suffix else source.name
        return self.base_out / f"{name}{self.cfg.paths.output_suffix}"

    # ---- 작업 폴더 ------------------------------------------------------
    def _check_resume(self, final: Path, renderer: str) -> None:
        """이어서 하기인데 남은 작업 기록도 렌더 결과도 없으면, 작업 폴더를 만들기 전에 이유를 알리고 멈춘다."""
        if self.resume and not (final / "claude_pending.json").exists() and not (final / renderer).is_dir():
            raise NothingToResumeError(
                "이어서 할 작업이 없습니다. 아직 처리한 적이 없는 입력이면 '남은 AI 작업 이어서 하기'"
                f"(--claude-resume)를 끄고 실행하세요 (찾은 자리: {final})")

    def _work_dir(self, final: Path) -> Path:
        """중간 산출물을 둘 폴더. keep_work 면 결과 자리 그대로, 아니면 그 옆의 임시 폴더.
        임시 폴더를 결과와 같은 드라이브에 두는 이유: clean/ 의 PNG 가 책 한 권에 수 GB 라
        시스템 임시 폴더(C:)로 보내면 공간이 모자라거나 드라이브를 건너 복사하게 된다."""
        if self.keep_work or self.resume:       # 이어서 하기는 결과 자리에 남겨 둔 작업 폴더(_discard_work)를 쓴다
            return final
        final.parent.mkdir(parents=True, exist_ok=True)
        return Path(tempfile.mkdtemp(prefix=f".{final.name}.work_", dir=final.parent))

    def _discard_work(self, work: Path, final: Path) -> None:
        if work is final:
            return
        if (work / "claude_pending.json").exists():
            # 못 한 Claude 단계가 있으면 이어서 할 수 있게 작업 폴더를 결과 자리(<이름>_ko/)로 옮겨 둔다
            if not final.exists():
                shutil.move(str(work), str(final))
                console.print(f"  이어서 하려고 작업 폴더를 남깁니다: {final}", markup=False)
            else:
                console.print(f"[yellow]  이어서 하려면 이 작업 폴더가 필요합니다: {work}[/yellow]", markup=True)
            return
        shutil.rmtree(work, ignore_errors=True)
        if work.exists():
            console.print(f"[yellow]임시 작업 폴더를 지우지 못했습니다: {work}[/yellow]", markup=True)

    def _abandon_work(self, work: Path, final: Path) -> None:
        """실패하면 임시 작업 폴더를 지우지 않고 둔다 — 어디까지 됐는지 보고 --export-only 로 건질 수 있게."""
        if work is not final:
            console.print(f"[yellow]실패해서 중간 산출물을 남깁니다: {work}[/yellow]", markup=True)

    # ---- driver -------------------------------------------------------
    def run(self, input_dir: Path, renderers: list[str], rerender: bool = False, force: bool = False,
            files: list[Path] | None = None, nest: bool = True, source: Path | None = None) -> None:
        """source 는 사용자가 준 원래 입력(zip 이면 그 zip). 작품별 용어집을 그 옆에서 찾는다."""
        if nest:
            self.out = self.named_dir(input_dir)
        images = files or list_images(input_dir)
        # 작품 전용 용어집은 임시 작업 폴더가 아니라 결과 자리(<이름>_ko/)에서 찾는다
        paths = glossary_paths(self.cfg.abs(self.cfg.paths.glossary), source or input_dir,
                               self.result_dir or self.out)
        glossary = load_glossary(*paths)
        if len(paths) > 1:
            console.print("  용어집: " + ", ".join(str(p) for p in paths), markup=False, style="dim")
        emit("pages", total=len(images), out=str(self.out))
        TOKENS.reset()                  # 앞장 판정도 Claude 를 부를 수 있어 그 전에 비운다
        from .review import LIMITS, Budget
        LIMITS.clear()
        Budget.reset()
        self._pending, self._resume = {}, None
        self._wordless = {}
        self._letters, self._book, self._text_pages = [], {}, 0
        self._memory = StoryMemory(self.cfg, glossary, self.out / "auto_names.json", fresh=force)
        self._glossary = glossary
        self._terms = glossary["terms"]                      # 검수가 고친 글에도 단어집을 지킨다
        self._glossary_text = glossary_prompt(glossary)      # 글자만 보내는 검수에 함께 준다
        book = list(images)
        first = (list_images(input_dir) or [None])[0]
        if self.resume:
            self._resume = self._load_pending()
            if not self._resume:
                console.print("이어서 할 Claude 작업이 없습니다 (claude_pending.json 없음)")
                return
            self.cfg.review.enabled = True
            names = set(self._resume)
            cover_todo = first is not None and "cover" in self._resume.get(first.name, set())
            images = [p for p in images if p.name in names and self._resume[p.name] - {"cover"}]
            console.print(f"[magenta]남은 AI 작업 이어서: {len(images)}장"
                          + (" + 표지" if cover_todo else "") + "[/magenta]")
            if not self._budget_gate(len(images), cover_todo):
                self._save_pending()
                return
            t0 = time.time()
            try:
                if cover_todo:
                    self._redraw_cover(first, renderers)
                if images:
                    self._run_pages(images, glossary, renderers, True, False, {})
                    self._finish_book(book, glossary, renderers)
            finally:
                self.close()
                self._save_pending()
                self._report_tokens()
            console.print(f"[dim]처리 시간 {time.time() - t0:.1f}s[/dim]")
            return
        if self.cfg.llm.external_model and not rerender:
            from .external import check

            if why := check(self.cfg):               # 탐지·판독을 다 해 놓고 멈추지 않게 먼저 본다
                raise TranslatorError(why)
            console.print(f"[magenta]번역: {escape(self.cfg.llm.external_model)} — 대사가 그 회사로 전송됩니다[/magenta]")
        front = self.find_front(images)
        if front:
            console.print(f"  앞장 {len(front)}장은 번역하지 않고 원본을 둡니다", style="dim")
            for p, why in front.items():
                console.print(f"    {p.name}: {why}", style="dim", markup=False)
        console.print(f"[bold]{len(images)}장 처리, 렌더러: {', '.join(renderers)}[/bold]")
        cover_todo = (self.cfg.cover.enabled and first is not None and first in images and first in front)
        if self.cfg.cover.enabled and first is not None and first in images and first not in front:
            console.print("  첫 장이 앞장(표지)이 아니라고 판정돼 표지 다시 그리기는 건너뜁니다", style="dim")
        n_review = len([p for p in images if p not in front]) if self.cfg.review.enabled else 0
        if (n_review or cover_todo) and not self._budget_gate(n_review, cover_todo):
            raise ClaudeBudgetError("Claude 사용 한도가 모자랄 것 같아 작업을 시작하지 않습니다")
        t0 = time.time()
        try:
            if cover_todo:
                self._redraw_cover(first, renderers)    # 표지는 맨 앞에서: 한도가 차도 표지는 남는다
            self._run_pages(images, glossary, renderers, rerender, force, front)
            self._finish_book(book, glossary, renderers)
            if self._wordless:
                console.print(f"  대사 없는 뒷장 {len(self._wordless)}장은 원본을 뒀습니다: "
                              + ", ".join(p.name for p in self._wordless), style="dim", markup=False)
        finally:
            self.close()
            self._save_pending()
            self._report_tokens()
        console.print(f"[dim]처리 시간 {time.time() - t0:.1f}s ({len(images)}장, 장당 {(time.time() - t0) / max(1, len(images)):.1f}s)[/dim]")

    def _budget_gate(self, pages: int, cover: bool) -> bool:
        """작업 전에 한도를 어림한다. 모자랄 것 같으면 이유를 찍고 False."""
        from .providers import provider
        from .review import available, budget_ok, estimate_usd

        rm, cm = self.cfg.review.model, self.cfg.cover.model
        # 미리 어림할 수 있는 것은 Claude 몫뿐이다. 다른 CLI·로컬 모델이 맡은 단계는 뺀다
        pages = pages if provider(self.cfg, rm) == "claude" else 0
        cover = cover and provider(self.cfg, cm) == "claude"
        if not (pages or cover) or self.cfg.review.max_usage_pct <= 0 or not available(self.cfg, rm if pages else cm):
            return True
        est = estimate_usd(self.cfg, pages, cover)
        ok, why = budget_ok(self.cfg, est, rm if pages else cm)
        console.print(f"  Claude 예상 사용: 약 ${est:.2f}(API 정가 기준) — {why}", style="dim" if ok else "bold red",
                      markup=False)
        if not ok and self.defer_claude:
            console.print("  [yellow]한도가 모자라는 Claude 단계는 미뤄 두고 나머지를 먼저 처리합니다 "
                          "(한도가 풀리면 이어서 합니다)[/yellow]")
            return True
        if not ok:
            from .review import resets_at

            emit("limit", where="gate", reason=why, resets=resets_at(self.cfg))
            console.print("  [red]5시간 한도가 풀린 뒤 다시 실행하거나, review.max_usage_pct 를 올리거나, "
                          "AI 대사검수·표지를 끄고 실행하세요[/red]")
        return ok

    def _mark(self, src: Path, stage: str) -> None:
        self._pending.setdefault(src.name, set()).add(stage)

    def _unmark(self, src: Path, stage: str) -> None:
        left = self._pending.get(src.name)
        if left:
            left.discard(stage)
            if not left:
                del self._pending[src.name]

    def _pending_path(self) -> Path:
        return self.out / "claude_pending.json"

    def _load_pending(self) -> dict[str, set[str]]:
        import json

        p = self._pending_path()
        if not p.exists():
            return {}
        try:
            return {k: set(v) for k, v in json.loads(p.read_text(encoding="utf-8")).get("pages", {}).items()}
        except Exception:  # noqa: BLE001
            return {}

    def _save_pending(self) -> None:
        """못 한 Claude 단계를 작업 폴더에 남긴다(--claude-resume 이 읽는다). 다 했으면 지운다."""
        import json

        from . import lettering as LT
        from .review import Budget

        # 오류로 끊겨 책 끝 손글씨를 못 했으면 그것도 남긴다. 한도 때문이 아니므로 GUI 가 기다렸다 다시 돌게 하지는 않는다
        # (검수를 끄고 돈 손글씨는 Claude 작업이 아니라 남기지 않는다. 다시 그리기(--rerender)를 하면 이어서 그린다)
        crashed = [src for src, page in self._letters if self.cfg.review.enabled and (page.lettering or {}).get("sig") != LT.signature(LT.items(page))]
        for src in crashed:
            self._mark(src, "letter")
        self._letters = []
        p = self._pending_path()
        if self._resume is not None:                 # 이어서 하기: 이번에 못 한 것만 남긴다
            left = {k: v for k, v in self._pending.items() if v}
        else:
            left = self._pending
        if left:
            from .review import resets_at

            if not crashed:
                emit("limit", where="pending", pages=len(left), reason=Budget.reason() or "한도 어림",
                     resets=resets_at(self.cfg))
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({"reason": Budget.reason(), "pages": {k: sorted(v) for k, v in sorted(left.items())}},
                                    ensure_ascii=False, indent=1), encoding="utf-8")
            console.print(f"[yellow]! 검수·대사 다듬기·손글씨·표지 단계 {len(left)}장을 못 했습니다({Budget.reason() or ('작업이 끊김' if crashed else '한도 어림')}). "
                          f"한도가 풀린 뒤 GUI '남은 AI 작업 이어서 하기'(CLI --claude-resume)로 이어서 할 수 있습니다: "
                          f"{', '.join(sorted(left))}[/yellow]")
        elif p.exists():
            p.unlink()

    def _redraw_cover(self, src: Path, renderers: list[str]) -> None:
        """표지 제목을 Claude 가 SVG 로 다시 그려 결과 자리에 둔다(cover.py). 실패하면 원본(또는 그린 결과)을 둔다."""
        from .cover import redraw_cover
        from .review import available, blocked, budget_ok, estimate_usd, label

        cm = self.cfg.cover.model
        if not available(self.cfg, cm):
            console.print(f"[yellow]! 표지: {label(self.cfg, cm)} CLI 를 찾을 수 없어 건너뜁니다[/yellow]")
            return
        ok, why = budget_ok(self.cfg, estimate_usd(self.cfg, 0, True), cm)
        if not ok:
            console.print(f"  [yellow]! 표지: {escape(why)} — 건너뜁니다[/yellow]")
            self._mark(src, "cover")
            return
        emit("stage", name=f"{label(self.cfg, cm)} 표지")
        console.print(f"[magenta]{escape(src.name)} 표지 제목을 {label(self.cfg, cm)}({escape(cm)})가 다시 그립니다[/magenta]")
        image = Image.open(src).convert("RGB")
        items = self.layout_items(src, image)
        title_ja = title_ko = ""
        regions = []
        jpath = self.json_path(src)
        if jpath.exists():
            regions = [r for r in Page.load(jpath).regions if r.text_ja.strip()]
            if regions:
                big = max(regions, key=lambda r: r.w() * r.h())
                title_ja, title_ko = big.text_ja, big.text_ko
        out, rec = redraw_cover(self.cfg, self.eraser, src, image, items, title_ja, title_ko,
                                work=self.out if self.debug else None,
                                log=lambda s: console.print(f"  {s}", markup=False), regions=regions,
                                glossary=self._glossary)
        if out is None:
            console.print(f"  [yellow]! 표지를 다시 그리지 못해 그대로 둡니다: {escape(str(rec.get('error')))}[/yellow]")
            if blocked(self.cfg, cm):
                self._mark(src, "cover")
            return
        self._covered.add(src)
        for name in renderers:
            path = self.render_path(src, name)
            save_image(out, path, self.cfg.render.jpeg_quality)
            console.print(f"  → 표지({name}): {path}  제목: {rec.get('title_ko', '')}", markup=False)

    def _report_tokens(self) -> None:
        """이번 작업의 토큰 합계를 찍는다. Claude 검수 합계는 늘 찍고, 로컬 LLM 은 합계 한 줄(--debug 면 단계·모델별까지).
        --debug 면 작업 폴더에 호출별 tokens.csv 를 남긴다."""
        from .review import LIMITS, limits_line
        from .usage_history import record

        # 다음 작업의 예상 사용량을 이 실측으로 어림하도록 남긴다(logs/claude_usage.jsonl)
        record(self.cfg, TOKENS.rows, LIMITS, job=(self.result_dir or self.out).name,
               text_pages=self._text_pages)
        for i, ln in enumerate(TOKENS.claude_lines()):
            console.print(ln, style="bold magenta" if i == 0 else "dim", markup=False)
        if TOKENS.claude_lines() and (ll := limits_line()):
            console.print(ll, style="bold magenta", markup=False)
        for ln in TOKENS.cli_lines():
            console.print(ln, style="bold magenta", markup=False)
        lines = TOKENS.summary_lines()
        if lines:
            console.print(lines[0], style="dim", markup=False)
        if self.debug and TOKENS.rows:
            for ln in lines[1:]:
                console.print(ln, style="dim", markup=False)
            path = self.out / "tokens.csv"
            TOKENS.save_csv(path)
            console.print(f"  → 호출별 토큰: {path}", style="dim", markup=False)

    def _run_pages(self, images, glossary, renderers, rerender, force, front=None) -> None:
        """batch_pages 장씩 묶어 ① torch(탐지·분할·OCR) ② LLM ③ 지우기·그리기 순서로 돈다.

        장마다 torch 작업과 LLM 호출을 번갈아 하면, 우리 프로세스와 Ollama 가 같은 카드에서 VRAM 을
        주고받느라 호출 하나가 3초에서 20초로 뛴다 (실측 6쪽: 번갈아 20.9초/장, 몰아서 12.4초/장)."""
        total = len(images)
        front = front or {}
        n = max(1, self.cfg.perf.batch_pages)
        done = 0
        for start in range(0, total, n):
            chunk = images[start:start + n]
            prepared: dict[Path, tuple] = {}
            if not rerender:
                for src in chunk:
                    if src in front and not self.cfg.frontmatter.analyze:
                        continue
                    jpath = self.json_path(src)
                    if jpath.exists() and not force:
                        continue
                    emit("page", index=done + chunk.index(src), total=total, name=src.name)
                    emit("stage", name="탐지")
                    console.print(f"[cyan]{escape(src.name)}[/cyan] 탐지·OCR", markup=True)
                    prepared[src] = self.analyze_vision(src)
                    # 책 뒷부분에서 대사가 없는 장은 여기서 멈춘다 (LLM·지우기·그리기·Claude 검수 모두 건너뜀)
                    wl = self.cfg.wordless
                    if wl.skip and src not in front and start + chunk.index(src) >= total * wl.after:
                        why = self.wordless_reason(prepared[src][1], prepared[src][2])
                        if why:
                            self._wordless[src] = why
                            del prepared[src]
            self._run_chunk(chunk, prepared, glossary, renderers, rerender, force, front, done, total)
            done += len(chunk)

    def _run_chunk(self, images, prepared, glossary, renderers, rerender, force, front, done, total) -> None:
        """묶음 하나를 ② LLM → ③ 지우기·그리기 순서로 돈다. 두 단계를 장마다 번갈아 하지 않는 것이 핵심이다."""
        pages: dict[Path, Page] = {}
        story = [prepared[s][1] for s in images if s in prepared and s not in front]
        if story and self._memory is not None:
            TOKENS.page = ""
            with TOKENS.scope(stage="이름표"):
                added = self._memory.learn_names(self.client, story)
            if added:
                console.print("  이름표: " + ", ".join(f"{k} → {v}" for k, v in added.items()), style="dim", markup=False)
        for i, src in enumerate(images):
            emit("page", index=done + i, total=total, name=src.name)
            page = self._analyze_one(src, prepared, glossary, renderers, rerender, force, front)
            if page is not None:
                pages[src] = page
                if self._memory is not None:
                    self._memory.add(page)
        from . import letter_local as LL

        alone = self._resume is None and LL.alone(self.cfg)      # 검수 없이 로컬 모델만으로 하는 손글씨
        if alone and not self.cfg.review.letter_sounds:
            LL.ask_sounds(self.cfg, self.client, list(pages.values()))
        for i, src in enumerate(images):
            if src not in pages:
                continue
            emit("page", index=done + i, total=total, name=src.name)
            page, jpath = pages[src], self.json_path(src)
            # 앞장 판정을 켰는데 여기까지 온 첫 장은 표지가 아니라 본문이다. 라벨도 다른 장처럼 그린다
            apply_label_policy(page, self.cfg, is_cover=not self.cfg.frontmatter.skip and self._cover is not None
                               and src == self._cover)
            if alone:
                original = Image.open(src).convert("RGB")
                page.layout = self.layout_items(src, original)      # 글자 색을 잴 때 쓴다
                if self.cfg.layout.ink_plate:
                    from .inkplate import mark_plates
                    if n := mark_plates(page, np.asarray(original)):
                        console.print(f"  {src.name}: 검은 얼룩을 깐 글 {n}곳은 얼룩을 남기고 씁니다", style="dim", markup=False)
            if self.cfg.layout.veil:
                from .veil import mark_veils
                if n := mark_veils(page, np.asarray(Image.open(src).convert("RGB"))):
                    console.print(f"  {src.name}: 반투명 판 글 {n}곳은 판을 남기고 씁니다", style="dim", markup=False)
            if alone and (n := LL.mark(self.cfg, page, Image.open(src))):
                console.print(f"  {src.name}: 효과음·신음 {n}곳은 로컬 손글씨로 그립니다", style="dim", markup=False)
            # 지우기·렌더링 단계 경고는 이번 실행에서 다시 만들어지므로 옛것을 지운다
            # (안 지우면 --rerender 할 때마다 이미 고친 문제의 경고가 계속 쌓인다)
            page.warnings = [w for w in page.warnings if not w.startswith(
                ("렌더러", "anytext", "qwen", "LaMa", "말풍선 넓히기", "스타일 측정", "검수"))]
            outs = self.render(src, page, renderers, force=force or rerender)
            page.save(jpath)  # font_size, overflow 등 렌더 결과 반영
            console.print(f"[cyan]{escape(src.name)}[/cyan]")
            for w in page.warnings:
                console.print(f"  [yellow]! {w}[/yellow]")
            for name, p in outs.items():
                console.print(f"  → {name}: {p}", markup=False)
        if self.cfg.review.enabled and pages:
            if self._resume is not None:
                name = self.cfg.render.default if self.cfg.render.default in renderers else renderers[0]
                rv = {s: p for s, p in pages.items() if "review" in self._resume.get(s.name, set())}
                lt = [(s, p) for s, p in pages.items()
                      if "letter" in self._resume.get(s.name, set()) and s not in rv]
                if rv:
                    self._review_chunk(rv, renderers)
                if lt:
                    self._defer_letters(lt)
            else:
                self._review_chunk(pages, renderers)
        if self._polish_alone():
            self._book.update(pages)                 # 책 끝에서 대사만 다듬는다(_polish_book)
        if alone:
            self._defer_letters(list(pages.items()))

    def _review_chunk(self, pages: dict[Path, Page], renderers: list[str]) -> None:
        """그린 장들을 Claude CLI 로 검수한다. GPU 를 안 쓰므로 여러 장을 동시에 보내고(review.workers),
        고친 번역이 있는 장만 다시 그린다(지운 그림은 그대로 쓰므로 1초 안팎)."""
        from concurrent.futures import ThreadPoolExecutor

        from .providers import sends_page
        from .review import apply_review, available, blocked, budget_ok, estimate_usd, label, review_page, usage_line

        rc = self.cfg.review
        who = label(self.cfg)
        if not available(self.cfg):
            if not getattr(self, "_review_warned", False):
                console.print(f"[yellow]! 검수: {who} CLI 를 찾을 수 없어 건너뜁니다[/yellow]")
                self._review_warned = True
            return
        name = self.cfg.render.default if self.cfg.render.default in renderers else renderers[0]
        todo = []
        for src, page in pages.items():
            if rc.max_cost_usd > 0 and TOKENS.cost("claude") >= rc.max_cost_usd:
                console.print(f"[yellow]! AI 대사검수: 금액 한도 ${rc.max_cost_usd:.2f} 에 닿아 남은 장은 건너뜁니다[/yellow]")
                break
            rendered = self.render_path(src, name)
            if rendered.exists():
                todo.append((src, page, rendered))
        if not todo:
            return
        ok, why = budget_ok(self.cfg, estimate_usd(self.cfg, len(todo)))
        if not ok:
            console.print(f"[yellow]! {who} 검수: {escape(why)} — {len(todo)}장 건너뜁니다[/yellow]")
            for src, _, _ in todo:
                self._mark(src, "review")
            return
        text_only = not sends_page(self.cfg)
        if rc.extras and not text_only:
            from .review import add_layout_candidates

            for _, page, _ in todo:
                add_layout_candidates(page)     # 탐지기가 놓친 글자·효과음 덩어리도 검수 후보로
        emit("stage", name=f"{who} 검수")
        console.print(f"[magenta]{who} 검수 {len(todo)}장 ({rc.model or '기본 모델'}, 동시 {rc.workers})[/magenta]")

        def one(item):
            src, page, rendered = item
            return review_page(self.cfg, page, src, rendered, self._terms)

        if text_only:
            from .review_text import review_pages

            console.print("  글자만 보냅니다(판독이 의심되는 곳은 글자 조각만). 효과음·색·덜 지운 자국은 보지 않습니다", style="dim")
            got, usages, logs = review_pages(self.cfg, [(s, p) for s, p, _ in todo], self._glossary_text)
            results = [got[s] for s, _, _ in todo]
            self._text_pages += sum(not r.error for r in results)
            for stage, u in usages:
                console.print("  " + escape(usage_line(u, stage)))
            for ln in logs:
                console.print(f"  {ln}", markup=False, style="dim")
        else:
            with ThreadPoolExecutor(max_workers=max(1, rc.workers)) as ex:
                results = list(ex.map(one, todo))
        for (src, page, _), res in zip(todo, results):
            if res.error and (blocked(self.cfg) or res.error.startswith("건너뜀")):
                self._mark(src, "review")         # 한도 때문에 못 했다: 번역은 그대로 두고 나중에 이어서
                console.print(f"[cyan]{escape(src.name)}[/cyan] [yellow]{who} 검수 못 함(한도)[/yellow]")
                continue
            n = apply_review(self.cfg, page, res, original=src, terms=self._terms)
            line = usage_line(res.usage)
            console.print(f"[cyan]{escape(src.name)}[/cyan] " + escape(line or f"{who} 검수")
                          + f" · 고침 {len(page.review['fixes'])} · 색 {len(page.review['colors'])}"
                          + f" · 문제 {len(res.issues)}", markup=True)
            for f in page.review["fixes"]:
                console.print(f"  ✎ id={f['id']} {f['before']} → {f['after']}"
                              + (f"  [원문 {f['ja_before']} → {f['ja']}]" if f.get("ja") else "")
                              + (f"  ({f['why']})" if f["why"] else ""), markup=False, style="dim")
            for c in page.review["colors"]:
                hx = lambda v: "#%02x%02x%02x" % tuple(v) if v else "없음"   # noqa: E731
                console.print(f"  🎨 id={c['id']} 글자 {hx(c['fill'])} · 외곽선 {hx(c['outline'])}"
                              + (f"  ({c['why']})" if c["why"] else ""), markup=False, style="dim")
            for x in page.review.get("lettered", []):
                console.print(f"  ✍ id={x['id']} {x['ja']} → {x['ko']} ({x['style']})"
                              + (f"  {x['why']}" if x["why"] else ""), markup=False, style="dim")
            for w in page.warnings:
                if w.startswith("검수"):
                    console.print(f"  [yellow]! {escape(w)}[/yellow]")
            if n:
                self.render(src, page, renderers, force=False)     # 지운 그림은 그대로 두고 글만 다시 그린다
            page.save(self.json_path(src))
        self._book.update({src: page for src, page, _ in todo})
        self._defer_letters([(src, page) for src, page, _ in todo])

    # ---- 책 끝: 대사 다듬기 → 손글씨 -------------------------------------
    def _defer_letters(self, pages: list[tuple[Path, Page]]) -> None:
        """손글씨는 책 끝에서 한꺼번에 그린다(_finish_book)."""
        from . import lettering as LT

        queued = {src for src, _ in self._letters}
        for src, page in pages:
            rs = LT.items(page)
            if src not in queued and rs and (page.lettering or {}).get("sig") != LT.signature(rs):
                self._letters.append((src, page))

    def _finish_book(self, images: list[Path], glossary: dict, renderers: list[str]) -> None:
        """모든 장이 끝난 뒤 한 권 단위로 하는 일. 대사를 먼저 다듬어야 손글씨를 다듬은 글로 한 번만 그린다."""
        if self.cfg.review.enabled or self._polish_alone():
            self._polish_book(images, glossary, renderers)
        if self._letters:
            name = self.cfg.render.default if self.cfg.render.default in renderers else renderers[0]
            self._letter_book(self._letters, renderers, name)
            self._letters = []

    def _polish_alone(self) -> bool:
        """검수는 끄고 책 끝의 대사 다듬기만 하는 작업인가(review.polish_only)."""
        rc = self.cfg.review
        return rc.polish_only and not rc.enabled and self._resume is None

    def _defer_polish(self, book: list[tuple[Path, Page]]) -> None:
        """한도 때문에 못 한 다듬기를 이어서 하도록 남긴다. 이어서 할 때는 review 가 있는 장만 모으므로(앞장을 빼려고),
        검수하지 않은 장에는 빈 기록을 적어 둔다."""
        for src, page in book:
            if page.review is None:
                page.review = {}
                page.save(self.json_path(src))
        self._mark(book[0][0], "dialogue")

    def _polish_book(self, images: list[Path], glossary: dict, renderers: list[str]) -> None:
        """한 권 대사를 이어 읽고 말투·호칭·이름을 맞춘다(dialogue.py). 고친 장만 다시 그린다."""
        from . import dialogue
        from .providers import provider
        from .review import available, blocked, budget_ok, label, usage_line

        rc = self.cfg.review
        alone = self._polish_alone()
        if not (rc.apply_fixes and provider(self.cfg) != "ollama" and available(self.cfg)):
            if alone:                                 # 이것만 켠 작업이 말없이 지나가지 않게 이유를 알린다
                why = ("review.apply_fixes 가 꺼져 있어" if not rc.apply_fixes else
                       "로컬 모델로는 하지 않아(review.model 에 외부 모델을 고르세요)" if provider(self.cfg) == "ollama" else
                       f"{label(self.cfg)} CLI 를 찾을 수 없어")
                console.print(f"[yellow]! 대사 다듬기: {why} 건너뜁니다[/yellow]")
            return
        if self._resume is None and not self._book:
            return
        if self._resume is not None and not any(v & {"review", "dialogue"} for v in self._resume.values()):
            return                                    # 손글씨만 남았던 작업: 대사는 이미 다듬었다
        book: list[tuple[Path, Page]] = []
        for src in images:
            page = self._book.get(src)
            if page is None and src not in self._wordless and self.json_path(src).exists():
                page = Page.load(self.json_path(src))
            if page is not None and (page.review is not None or (alone and src in self._book)):     # 검수하지 않은 앞장은 뺀다
                book.append((src, page))
        text = dialogue.script([(s.stem, p) for s, p in book])
        if len(book) < 2 or not text:
            return
        if any("review" in v for v in self._pending.values()):   # 다 검수한 뒤에 해야 한 번으로 끝난다
            self._mark(book[0][0], "dialogue")
            console.print("[yellow]! 대사 다듬기: 검수가 남은 장이 있어 이어서 할 때 합니다[/yellow]")
            return
        ok, why = budget_ok(self.cfg, dialogue.estimate_usd(text))
        if not ok:
            console.print(f"[yellow]! 대사 다듬기: {escape(why)} — 건너뜁니다[/yellow]")
            self._defer_polish(book)
            return
        emit("stage", name="대사 다듬기")
        console.print(f"[magenta]대사 다듬기: 한 권 {len(book)}장을 이어 읽습니다[/magenta]")
        res = dialogue.polish(self.cfg, [(s.stem, p) for s, p in book], glossary)
        if res.usage:
            console.print("  " + escape(usage_line(res.usage, dialogue.STAGE)), style="dim")
        if res.error:
            if blocked(self.cfg):
                self._defer_polish(book)
            console.print(f"  [yellow]! 대사 다듬기 실패(번역은 그대로 둡니다): {escape(res.error)}[/yellow]")
            return
        if res.skipped:
            console.print(f"  [yellow]! 대사 다듬기를 하지 않았습니다: {escape(res.skipped)}[/yellow]")
            return
        for c in res.characters:
            console.print(f"  · {c.get('name')}: {c.get('speech')}", markup=False, style="dim")
        for src, page in book:
            got = res.changes.get(src.stem)
            if not got:
                continue
            for f in got:
                console.print(f"  ✎ {src.stem} id={f['id']} {f['before']} → {f['after']}  ({f['why']})",
                              markup=False, style="dim")
            self.render(src, page, renderers, force=False)       # 지운 그림은 그대로 두고 글만 다시 그린다
            page.save(self.json_path(src))
        console.print(f"  대사 {sum(map(len, res.changes.values()))}곳을 고쳤습니다")

    def _release_gpu(self) -> None:
        """로컬 모델이 GPU 에 다 올라가도록 우리 쪽 모델을 내린다. 다음에 필요하면 다시 올린다."""
        import gc

        self._detector = self._ocr = self._layout = None
        if self._eraser is not None:
            self._eraser._lama = None
        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass

    def _letter_book(self, pages: list[tuple[Path, Page]], renderers: list[str], name: str) -> None:
        """손글씨를 로컬 모델이 먼저 그리고, 실패했거나 큰 글씨가 있는 장은 Claude 가 그린다(review.letter_backend)."""
        from . import lettering as LT
        from . import letter_local as LL
        from .providers import provider, sends_page
        from .review import label

        rc = self.cfg.review
        if not rc.enabled or not sends_page(self.cfg):       # 검수를 껐거나 글자만 보낼 때는 로컬 모델만 그린다
            why = LL.ready(self.cfg)
            measured = bool(why and self.cfg.llm.external_model)      # gemma4 없이 쓰는 PC: 원문을 잰 값만으로 그린다
            left = pages if why and not measured else self._letter_local(pages, renderers, name, measured)
            why = "" if measured else why
            if left:
                console.print(f"[yellow]! 손글씨 {len(left)}장을 그리지 못해 그대로 둡니다{escape(f': {why}' if why else '')}[/yellow]")
            return
        claude = list(pages)
        if rc.letter_backend == "local" and provider(self.cfg) != "ollama":
            why = LL.ready(self.cfg)
            if why:
                console.print(f"[yellow]! 로컬 손글씨를 쓸 수 없어 {label(self.cfg)} 로 그립니다: {escape(why)}[/yellow]")
            else:
                big = [(s, p) for s, p in pages if LL.needs_claude(self.cfg, LT.items(p), p.width, p.height)]
                names = {s for s, _ in big}
                claude = big + self._letter_local([x for x in pages if x[0] not in names], renderers, name)
        n = max(1, self.cfg.perf.batch_pages)
        for i in range(0, len(claude), n):            # 원본·지운 그림을 장마다 들고 있으므로 조금씩 나눠 한다
            self._letter_chunk(claude[i:i + n], renderers, name)

    def _letter_local(self, pages: list[tuple[Path, Page]], renderers: list[str], name: str,
                      measured: bool = False) -> list[tuple[Path, Page]]:
        """로컬 모델로 그린다. ① 모두 배치(Ollama) ② 모두 지우고 그리기(LaMa) 순서로 돌아 GPU 를 주고받지 않는다.
        실패한 장을 돌려준다. measured 면 모델 없이 원문을 잰 값으로 배치한다."""
        from . import lettering as LT
        from . import letter_local as LL
        from .providers import sends_page
        from .review import label

        jobs = []
        for src, page in pages:
            rs = LT.items(page)
            if rs and self.render_path(src, name).exists():
                page.layout = self.layout_items(src, Image.open(src).convert("RGB"))   # 원문 글씨 굵기·기울기를 재는 데 쓴다(JSON 에는 안 남는다)
                jobs.append((src, page, rs))
            else:
                self._unmark(src, "letter")
        if not jobs:
            return []
        if not measured:
            self._release_gpu()
        emit("stage", name="로컬 식자")
        console.print(f"[magenta]손글씨 식자({'모델 없이' if measured else '로컬'}) {len(jobs)}장 ({sum(len(j[2]) for j in jobs)}곳)[/magenta]")
        done, failed = [], []
        try:
            for src, page, rs in jobs:
                svg, usages, err = LL.design(self.cfg, src, Image.open(src).convert("RGB"), rs, layout=page.layout, measured=measured,
                                             log=lambda s, n=src.name: console.print(f"  {n} {s}", markup=False))
                if svg is None:
                    console.print(f"  [yellow]! {escape(src.name)} 로컬 식자 실패{f" → {label(self.cfg)} 가 그립니다" if self.cfg.review.enabled and sends_page(self.cfg) else ""}: {escape(err)}[/yellow]")
                    failed.append((src, page))
                    continue
                page.lettering = {"svg": svg, "sig": LT.signature(rs), "usage": usages, "by": "local"}
                page.save(self.json_path(src))
                done.append((src, page))
        finally:
            if not measured:
                LL.unload(self.cfg)
        for src, page in done:
            self.render(src, page, renderers, force=False)
            page.save(self.json_path(src))
            self._unmark(src, "letter")
        return failed

    def _letter_chunk(self, pages: list[tuple[Path, Page]], renderers: list[str], name: str) -> None:
        """검수에서 손글씨로 그리기로 한 영역을 Claude 가 SVG 로 그린다(lettering.py). 지우기(LaMa)는 한 장씩,
        Claude 호출은 여러 장을 동시에 한다. SVG 는 page.lettering 에 남아 다시 그릴 때 그대로 쓴다."""
        for src, _ in pages:
            self._unmark(src, "letter")               # 한도 때문에 못 한 것만 아래에서 다시 적는다
        from concurrent.futures import ThreadPoolExecutor

        from . import lettering as LT

        jobs = []
        for src, page in pages:
            rs = LT.items(page)
            if not rs or (page.lettering or {}).get("sig") == LT.signature(rs):
                continue
            rendered = self.render_path(src, name)
            if not rendered.exists():
                continue
            original = Image.open(src).convert("RGB")
            cpath = self.clean_path(src)
            if name == "pillow" and cpath.exists():     # 번역문을 쓰기 전에 지운다(LT.erase_cached 와 같은 까닭)
                bare = LT.erase(self.cfg, self.eraser, original, Image.open(cpath).convert("RGB"), page, rs)
                erased = self.renderer(name).render(bare, original, page.model_copy(deep=True))
            else:
                erased = LT.erase(self.cfg, self.eraser, original, Image.open(rendered).convert("RGB"), page, rs)
            jobs.append((src, page, rs, original, erased))
        if not jobs:
            return
        from .review import blocked, budget_ok, label

        rounds = max(1, self.cfg.review.letter_rounds)
        ok, why = budget_ok(self.cfg, 0.06 * rounds * len(jobs))
        if not ok:
            console.print(f"[yellow]! 손글씨 식자: {escape(why)} — {len(jobs)}장 건너뜁니다[/yellow]")
            for src, *_ in jobs:
                self._mark(src, "letter")
            return
        emit("stage", name=f"{label(self.cfg)} 식자")
        console.print(f"[magenta]손글씨 식자 {len(jobs)}장 ({sum(len(j[2]) for j in jobs)}곳)[/magenta]")

        def one(job):
            src, page, rs, original, erased = job
            return LT.design(self.cfg, src, original, erased, rs,
                             log=lambda s, n=src.name: console.print(f"  {n} {s}", markup=False))

        with ThreadPoolExecutor(max_workers=max(1, self.cfg.review.workers)) as ex:
            outs = list(ex.map(one, jobs))
        for (src, page, rs, _, _), (svg, usages, err) in zip(jobs, outs):
            if svg is None and blocked(self.cfg):
                self._mark(src, "letter")
            if svg is None:
                page.warnings.append(f"검수: 손글씨 식자 실패 — {err}")
                console.print(f"  [yellow]! {escape(src.name)} 손글씨 식자 실패: {escape(err)}[/yellow]")
                continue
            page.lettering = {"svg": svg, "sig": LT.signature(rs), "usage": usages}
            self.render(src, page, renderers, force=False)        # 다른 글은 그대로, 손글씨를 지우고 얹는다
            page.save(self.json_path(src))

    def _analyze_one(self, src: Path, prepared, glossary, renderers, rerender, force, front) -> Page | None:
        """한 장의 Page 를 준비한다(번역까지). 그리지 않는 앞장이거나 건너뛸 장이면 None."""
        jpath = self.json_path(src)
        console.print(f"[cyan]{escape(src.name)}[/cyan]")
        if src in front:
            console.print(f"  앞장 — 그리지 않고 원본을 둠 ({front[src]})", style="dim")
            # 그리지는 않아도 제목 원문·번역문은 JSON 에 남긴다. 표지 식자는 사람이 직접
            # 하게 되는데(글자를 지울 수 없다) 그때 번역문이 있어야 쓸모가 있다.
            if self.cfg.frontmatter.analyze and not rerender:
                if jpath.exists() and not force:
                    console.print("  JSON 있음, 분석 건너뜀", style="dim")
                else:
                    page = self.analyze_llm(*prepared[src], glossary) if src in prepared \
                        else self.analyze(src, glossary)
                    page.save(jpath)
                    console.print(f"  → json: {jpath}", markup=False)
                    for w in page.warnings:
                        console.print(f"  [yellow]! {w}[/yellow]")
            else:
                emit("stage", name="앞장")
            self._keep_original(src, renderers)
            return None
        if src in self._wordless:
            # JSON 을 남기지 않으므로 다시 돌리면 다시 판정한다(탐지·OCR 몇 초). --force 를 줘도 같다
            emit("stage", name="대사 없음")
            console.print(f"  대사 없는 뒷장 — 번역·검수하지 않고 원본을 둠 ({self._wordless[src]})", style="dim")
            self._keep_original(src, renderers)
            return None
        if rerender:
            if not jpath.exists():
                console.print("  [yellow]JSON이 없어 건너뜀[/yellow]")
                return None
            return Page.load(jpath)
        if jpath.exists() and not force:
            console.print("  JSON 있음, 분석 건너뜀 (--force 로 다시)")
            return Page.load(jpath)
        page = self.analyze_llm(*prepared[src], glossary) if src in prepared else self.analyze(src, glossary)
        page.save(jpath)
        return page
