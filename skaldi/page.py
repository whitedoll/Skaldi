"""페이지 단위 결과 데이터 모델과 JSON 입출력."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

Kind = Literal["bubble_text", "free_text"]
Category = Literal["dialogue", "narration", "label", "sfx", "filler", "unknown"]
EraseMode = Literal["white", "lama", "none"]


class Say(BaseModel):
    """가로로 쓴 여백 글에서 한 사람이 이어서 한 말(rows.py)."""
    ja: str
    box: list[int]                            # 원문 자리(페이지 좌표)
    rgb: list[int]                            # 원문 글자 색
    glyph: float                              # 원문 글자 크기(줄 높이)


class Region(BaseModel):
    id: int
    kind: Kind                                # 탐지기 클래스 (말풍선 안 / 밖)
    box: list[int]                            # 글자 박스 [x1, y1, x2, y2]
    bubble_box: list[int] | None = None       # 감싸는 말풍선 박스
    score: float = 0.0
    bubble_score: float = 0.0                # 탐지기가 준 그 말풍선(bubble_box)의 점수
    text_ja: str = ""
    text_ko: str = ""
    said: list[tuple[str, str]] | None = None  # 여러 사람의 말이 든 상자를 번역할 때 나눈 (원문, 번역) 조각. 배치가 말마다 나눠 놓는다
    says: list[Say] | None = None             # 여백에 가로로 쓴 글을 줄마다 읽어 묶은 말들. 있으면 원문 자리에 왼쪽 맞춤으로 그린다(rows.py)
    halo_px: int = 0                          # says 일 때 원문 흰 외곽선 두께
    dashed: bool = False                      # 원문 위아래에 줄표가 붙은 글(――夏コミ会場――). 상자는 줄표까지 담고, 옮긴 글에도 줄표를 붙인다
    category: Category = "unknown"            # dialogue/narration은 그림, label은 JSON만, sfx·filler(뜻 없는 신음)는 무시
    order: int | None = None                  # 읽기 순서 (0부터)
    render: bool = True                       # 이미지에 그릴지
    erase: EraseMode = "white"
    font_size: int | None = None              # 렌더러가 실제 사용한 크기
    src_font_size: int | None = None          # 원문 글자 크기 추정값 (기준 크기로 쓴다)
    glyph_px: int | None = None               # 세로 열 폭으로 잰 원문 글자 크기. 있으면 src_font_size 보다 우선
    cols: list[list[int]] | None = None       # 여러 열을 열마다 읽었을 때의 열 상자(오른쪽 열부터)
    split_from: int | None = None             # 색으로 나눈 조각이면 원래 탐지 상자 번호 (따옴표 대사가 없으면 다시 합친다)
    text_color: str = "black"                 # 말풍선 배경이 어두우면 white (지우기 단계에서 결정)
    style: str = "gothic"                     # 글꼴 계열: gothic(고딕/인쇄체) | mincho(명조) | hand(손글씨)
    handwritten: bool | None = None           # 손으로 쓴 글씨인가(handwriting.py). None 이면 아직 안 쟀다
    weight: str = "regular"                   # regular | bold (획 두께로 측정)
    weight_ratio: float | None = None         # 획 폭 / 글자 크기 (굵기 판정값)
    text_rgb: list[int] | None = None         # 원문 획 색 (측정값). None 이면 text_color 규칙
    outline_rgb: list[int] | None = None      # 원문 외곽선 색 (있을 때)
    color_fix: list[int] | None = None        # Claude 검수가 원본을 보고 정한 글자 색. 있으면 측정값보다 우선
    outline_fix: list[int] | None = None      # 같은 검수의 외곽선 색(없으면 글자 색의 반대 밝기)
    plate: bool = False                       # 검은 붓 얼룩을 깐 손글씨 대사(inkplate.py). 얼룩은 남기고 그 안에 쓴다
    veil: bool = False                        # 반투명 판에 쓴 외곽선 글씨(veil.py). 판은 남기고 획만 지우고 원문 색으로 쓴다
    lettering: str | None = None              # 'svg' 면 Pillow 대신 Claude 가 SVG 로 그린다(손글씨 외침·효과음, lettering.py)
    sound: bool | None = None                 # 효과음 분류 가운데 동작·사물 소리(もにゅ, ズプ)인가. None 이면 아직 안 물었다(letter_local.ask_sounds)
    needs_review: bool = False                # 원문이 불명확하거나 번역 모델이 뜻을 못 잡음 → 원본 유지
    body_box: list[int] | None = None         # 말풍선 안쪽에 실제로 글자가 들어가는 사각형 (픽셀 측정값)
    target_box: list[int] | None = None       # 글자를 넣을 영역 (말풍선 넓히기 등으로 조정된 값)
    angle: float = 0.0                        # 원문 글자 기울기(도, 반시계 +). 0 이면 똑바로 그린다
    rot_box: list[float] | None = None        # 기운 글자의 배치 상자: [중심x, 중심y, 폭, 높이] (세운 좌표의 크기)
    writing: str = "auto"                     # auto(가로쓰기) | hcols(긴 세로 글을 원문 자리 근처에 가로로). 예전 JSON 에는 vertical·vcols 도 있다
    placed: list[list[int]] | None = None     # render.free_place 로 옮겨 놓은 자리들(말 하나에 상자 하나). 그릴 때마다 다시 정한다
    poly: list[list[int]] | None = None       # 겹친 말풍선에서 폴리곤 배치를 고른 경우의 글자 자리 다각형 [[x, y], ...]
    group: int | None = None                  # 겹친 말풍선을 나눠 쓴 묶음 번호. 같은 묶음은 글자 크기를 맞춘다
    widened: bool = False                     # 말풍선을 넓혔는지
    overflow: bool = False                    # 최소 크기에서도 넘침
    refused: bool = False                     # 번역 거부·순화 감지
    ocr_backend: str = ""
    ocr_conf: float | None = None             # 두 OCR 판독의 일치도(0~1). 낮으면 헛읽기이거나 글자가 아니다
    readings: list[str] = Field(default_factory=list)   # 흘려 쓴 글이 다르게 읽힌 것들(veil.read_veil). 번역 모델에 함께 보낸다
    ocr_alt: str = ""                         # 재확인용 OCR(CharSpot)이 읽은 글
    notes: str = ""

    def w(self) -> int:
        return self.box[2] - self.box[0]

    def h(self) -> int:
        return self.box[3] - self.box[1]


class Page(BaseModel):
    version: int = 1
    source: str                               # 원본 이미지 경로
    width: int
    height: int
    regions: list[Region] = Field(default_factory=list)
    models: dict[str, str] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    review: dict | None = None                # Claude 검수 결과: 고친 번역(전·후·이유), 문제, 토큰·비용
    lettering: dict | None = None             # 손글씨 식자 SVG 와 그 대상 서명(같으면 다시 그릴 때 Claude 를 안 부른다)
    layout: list | None = Field(default=None, exclude=True)   # 분할 모델 결과(layout/<이름>.json 에 따로 둔다)
    timing: dict[str, float] = Field(default_factory=dict, exclude=True)   # 단계별 소요(로그 출력용, 저장하지 않음)

    def ordered(self) -> list[Region]:
        """읽기 순서대로 정렬. 순서가 없으면 id 순."""
        return sorted(self.regions, key=lambda r: (r.order if r.order is not None else 10_000, r.id))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Page":
        return cls.model_validate(json.loads(path.read_text(encoding="utf-8")))
