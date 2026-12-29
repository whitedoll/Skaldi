"""config.yaml 로딩. 프로젝트 루트 기준 경로를 절대 경로로 바꿔 준다."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, ValidationError, field_validator

ROOT = Path(__file__).resolve().parent.parent


class PathsCfg(BaseModel):
    models_dir: Path = Path("models")
    font: Path = Path("fonts/NanumSquareRoundB.ttf")
    glossary: Path = Path("glossary.yaml")
    output: Path = Path("output")
    output_suffix: str = "_ko"      # 입력 이름 뒤에 붙여 출력 폴더·zip 이름을 만든다


class DetectorCfg(BaseModel):
    repo: str = "ogkalu/comic-text-and-bubble-detector"
    threshold: float = 0.3
    input_size: int = 640
    device: str = "cuda"


class OcrCfg(BaseModel):
    backend: str = "hayai"              # hayai(Hayai + CharSpot 재확인) | llm
    # Hayai 는 저장소의 파이썬 코드를 실행한다. 내용을 확인한 판으로 고정해 두고, 바꿀 때는 코드를 다시 확인한다
    hayai_repo: str = "JustANormalTinkerer/hayai-ocr-v2.7-supernova"
    hayai_revision: str = "d57661b3e03e3b60f2814a1c039b31e06091f8b0"
    charspot_repo: str = "muscgab/manga-ocr-charspot-base"
    charspot_revision: str = "7c923948cd77515fdec9c09c1d11d77ca318ac2c"
    crop_padding: int = 4
    cross_check: bool = True            # 두 모델이 전혀 다르게 읽은 글자는 번역하지 않고 원본을 둔다
    cross_check_min: float = 0.3        # 두 판독의 일치도가 이 값 미만이면 원본 유지(needs_review)
    min_confidence: float = 0.8         # 일치도가 이보다 낮은 세로 글은 열마다 따로 읽어 본다
    free_rows: bool = False             # 여백에 가로로 쓴 여러 줄 글을 줄마다 읽고 말마다 원문 색으로 쓴다(rows.py)
    free_columns: bool = False          # 말풍선 밖 세로 글은 일치도와 상관없이 열마다 따로 읽어 본다

    @field_validator("backend")
    @classmethod
    def _old_backend(cls, v: str) -> str:
        """예전 설정 파일의 baberu 는 없어졌다. 지금 기본 모델로 읽는다."""
        return "hayai" if v == "baberu" else v


class LlmCfg(BaseModel):
    backend: str = "ollama"
    ollama_host: str = "http://127.0.0.1:11434"
    vision_model: str = "hf.co/unsloth/gemma-4-26B-A4B-it-qat-GGUF:UD-Q4_K_XL"
    translate_model: str = "hf.co/unsloth/gemma-4-26B-A4B-it-qat-GGUF:UD-Q4_K_XL"
    translate_fallbacks: list[str] = Field(default_factory=list)
    temperature: float = 0.1
    # 읽기 순서·분류를 정하는 방식. panel: 칸 배치로 순서를 정하고 종류는 번역 호출에서 함께 묻는다(그림 호출 없음)
    # vision: 비전 모델이 페이지 그림을 보고 정한다
    order_by: Literal["panel", "vision"] = "panel"
    page_long_side: int = 1536
    gemini_model: str = "gemini-2.5-flash"
    gemini_api_key_env: str = "GEMINI_API_KEY"


class TranslateCfg(BaseModel):
    source_lang: str = "일본어"
    target_lang: str = "한국어"
    context_lines: int = 30     # 앞쪽 대사·번역을 이만큼까지 함께 보내 이름·말투를 잇는다 (0이면 쪽마다 따로)
    name_table: bool = True     # 새 인물 이름이 보이면 한국어 표기를 정해 작품 끝까지 같은 표기를 쓰게 한다


class EraseCfg(BaseModel):
    bubble_padding: int = 6
    flood_fill: bool = True
    flood_tolerance: int = 40
    lama: bool = True
    lama_dilate: int = 8
    lama_model: str = "lama_large"  # lama_large(만화용 LaMa, MIT 라이선스 가중치) | big_lama(simple-lama-inpainting)
    lama_repo: str = "dreMaz/AnimeMangaInpainting"   # lama_large 가중치를 받을 Hugging Face 저장소
    lama_large_size: int = 2048     # lama_large 를 돌릴 페이지 긴 변 상한. lama_size 는 big_lama 에만 쓰인다
    bubble_wipe: bool = True        # 바탕이 평평한 말풍선은 테두리 안쪽을 통째로 바탕색으로 칠한다(layout.erase 필요).
                                    # 글자 둘레 옅은 자국·작은 말풍선 테두리가 지워지는 것을 막는다
    widen_bubbles: bool = True      # 번역문이 자연스럽게 안 들어가는 좁은 말풍선을 가로로 넓힌다
    widen_max_lines: int = 3        # 이 줄 수 이내로 들어가도록 넓힌다
    widen_max_ratio: float = 0.6    # 원래 폭 대비 최대 확장 비율
    widen_min_font_ratio: float = 0.8  # 이 비율 이상 크기로 들어가면 넓히지 않음
    lama_size: int = 0              # (big_lama 일 때만) LaMa 를 돌릴 페이지 긴 변(px). 0 이면 원래 크기. 1024 쯤으로 줄여
                                    # 돌리면 흰 외곽선 띠처럼 두꺼운 자리에서 흰 얼룩·회색 줄이 덜 남는다(메운 자리만 원래
                                    # 크기로 되돌려 붙임). 대신 메운 자리가 흐려진다. lama_large 는 lama_large_size 를 쓴다
    lama_feather: int = 0           # 메운 자리와 원본의 경계를 이 폭(px)만큼 흐리게 섞는다 (0이면 딱 잘라 붙임)
    free_halo: str = "keep"         # 흰 외곽선을 두른 말풍선 밖 세로 글: keep(외곽선 띠는 두고 글자만 흰색으로 덮음)
                                    # | lama(외곽선 띠까지 LaMa 로 지움 — 가로로 다시 쓸 때 세로 띠가 남지 않는다)


class RenderCfg(BaseModel):
    default: str = "pillow"
    font_ratio: float = 0.018
    min_font_ratio: float = 0.011
    line_spacing: float = 1.15
    bubble_inner_margin: float = 0.08
    bubble_fit: float = 0.7             # 말풍선 곡선에 얼마나 맞출지. 1=글자가 절대 안 나감,
                                        # 0=본체 사각형 그대로(모서리가 크게 삐져나옴)
    stroke_ratio: float = 0.12          # 그림 위 글자(나레이션)의 외곽선 두께 비율
    bubble_stroke_ratio: float = 0.05   # 말풍선 안 글자의 외곽선 두께 비율 (0이면 없음)
    jpeg_quality: int = 95
    compare: bool = True
    vertical_for_narrow: bool = False   # 좁고 긴 상자는 세로쓰기
    # 번역문을 세로로 쓰는 것을 허용할지. false 면 말풍선 갈래·라벨·말풍선 밖 세로 글까지 모두 가로로 쓴다
    # (Config.apply_vertical_policy). 예전 설정 파일과 같게 하려고 코드 기본은 true, config.yaml 은 false
    vertical_text: bool = True
    narrow_ratio: float = 2.5           # 높이/폭 이 이 값 이상이면 '좁고 긴' 상자
    overlap_layout: str = "auto"        # 겹친 말풍선 글자 자리: auto(네모·폴리곤 중 작은 글자가 더 큰 쪽, 같으면 네모) | rect | poly
    vertical_short_len: int = 8         # short 모드에서 세로 한 열로 쓸 수 있는 글자 수 (한글·영숫자만 셈)
    group_floor: float = 0.85           # 한 구름 묶음의 글자 크기를 맞출 때 기준 크기의 이 배 밑으로는 내리지 않음
    free_vertical: str = "vertical"     # 말풍선 밖 긴 세로 글(나레이션·대사)을 어떻게 쓸지:
                                        # vertical(true, 원문 열 자리에 세로로) | horizontal(원문 자리 근처를 이웃까지만
                                        # 조금 넓혀 가로로) | off(false, 예전처럼 높이의 0.6 배까지 넓혀 가로로)
    free_vertical_min_len: float = 16   # 가장 긴 열이 이 글자 수 이상일 때만 위 방식을 쓴다(짧으면 늘 가로쓰기)
    free_line_chars: int = 7            # horizontal 에서 한 줄에 원문 글자 크기로 이만큼은 들어가게 넓히려 한다
                                        # (이웃 글자·페이지 끝까지만)
    # 말풍선 밖 대사·나레이션을 사람이 식자하듯 놓는다: 원문보다 조금 큰 가로 덩어리로 만들어 근처의 빈 그림 위로 옮기고,
    # 한 상자의 여러 사람 말은 나눠 쓴다(placement.py). 끄면 원문 상자 안에 맞춘다. 세로로 쓰는 글에는 안 쓰인다
    free_place: bool = False
    free_grow: float = 1.2              # free_place 일 때 글자 크기 목표 = 원문 글자 크기의 이 배 (자리가 없으면 줄인다)
    avoid_faces: bool = True            # free_place 일 때 얼굴을 찾아 그 위에는 되도록 놓지 않는다(faces.py, CPU)
    face_repo: str = "deepghs/anime_face_detection"
    face_revision: str = "784dc4c0bb692351ddcdbe6131a050b17d3025d5"
    face_file: str = "face_detect_v1.4_s/model.onnx"
    free_group_floor: float = 0.7       # 원문 크기가 같은 세로 글끼리 크기를 맞출 때, 원문 크기의 이 배 밑으로는 안 내림
    bubble_group_floor: float = 0.8     # 원문 크기가 같은 말풍선 대사끼리 크기를 맞출 때, 기준 크기의 이 배 밑으로는 안 내림 (0이면 끔)
    overlap_vertical: str = "short"     # 좌우로 붙은 말풍선을 나눠 좁고 길어진 자리: short(한 열에 드는 짧은 웃음·외침만 세로)
                                        # | all(여러 열 세로쓰기도 더 크게 들어가면) | off(항상 가로)
    match_size: bool = True             # 원문 글자 크기를 재서 기준 크기로 쓴다. 끄면 페이지 높이 비례
    src_font_scale: float = 0.79        # 원문 글자 크기 추정 계수. 올리면 전체적으로 크게 그린다
    min_src_ratio: float = 0.8          # 원문 글자 크기의 이 배 밑으로는 줄이지 않는다(안 들어가면 단어 중간에서도
                                        # 줄을 바꾸고, 그래도 넘칠 때만 더 줄인다). 0 이면 끔
    bubble_grow: float = 1.0            # 말풍선 대사는 원문 크기의 이 배까지 키워 말풍선을 채운다(안 들어가면 줄인다). 1 이면 원문 크기까지
    word_src_ratio: float = 0.7         # 단어 중간을 끊기 전에 원문 크기의 이 배까지는 단어 단위로 줄여 본다
                                        # (min_src_ratio 보다 작아야 쓰인다. 0 이면 바로 끊는다)
    match_style: bool = True            # 원문 글꼴 계열(고딕/명조/손글씨)을 따라감. 끄면 모두 기본 고딕
    match_weight: bool = True           # 원문 굵기(굵은 글씨)를 따라감. 끄면 모두 보통 굵기
    # 그릴 때 위 두 판정(계열·굵기)을 글꼴에 반영할지. 끄면 한 페이지가 모두 기본 고딕 한 가지가 된다.
    # 판정 자체는 손글씨 효과음 가려내기에도 쓰이므로 이 스위치는 그리기에만 영향을 준다
    match_font: bool = False
    hand_dialogue: bool = True          # match_font 를 꺼도 말풍선 안 손글씨 대사는 손글씨 글꼴로 그린다(handwriting.py)
    match_color: bool = True            # 원문 획·외곽선 색을 따라감
    fonts: dict[str, str] = Field(default_factory=dict)        # {gothic, gothic_bold, mincho, mincho_bold, hand, hand_bold}
    font_scale: dict[str, float] = Field(default_factory=dict) # 폰트별 크기 보정 (손글씨체는 작게 보여서 키움)
    bold_stroke_ratio: float = 0.19     # 획 두께/글자 크기 가 이 값 이상이면 bold
    fake_bold_ratio: float = 0.025      # 진짜 굵은 자형이 없는 폰트에서 획을 덧대는 두께 비율
    fake_bold_styles: list[str] = Field(default_factory=lambda: ["hand"])
    follow_angle: bool = True           # 원문이 기울어 있으면 번역문도 같은 각도로 돌려 그림
    draw_labels: bool = True            # 라벨(제목·이름표·간판·화면 글자)도 번역해 그림
    cover_labels: bool = False          # zip 의 첫 이미지(표지)의 라벨도 그릴지. 표지 제목은 원본을 둔다
    label_vertical: str = "stack"       # 원문이 세로 한 열인 라벨: stack(세로쓰기) | sideways(가로 한 줄을 90° 돌림)
                                        # | off(다른 글자처럼 가로쓰기)
    supersample_below: int = 35         # 이 크기(px) 미만 글자는 크게 그려 줄여서 계단 현상을 줄임

    @field_validator("free_vertical", mode="before")
    @classmethod
    def _free_mode(cls, v: Any) -> str:
        """예전 설정의 true/false 도 받는다."""
        if v is True:
            return "vertical"
        if v is False or v is None:
            return "off"
        v = str(v).strip().lower()
        if v not in ("vertical", "horizontal", "off"):
            raise ValueError(f"render.free_vertical 은 vertical | horizontal | off 중 하나: {v}")
        return v


class LayoutCfg(BaseModel):
    """말풍선·글자·효과음 분할 모델(koharu-layout-rfdetr-seg). 판정 근거는 layout.py 참고."""
    enabled: bool = True                # 장당 약 2.4초(번역 모델과 같은 GPU 에서)
    sfx: bool = True                    # 효과음으로 분할된 글자는 번역해 그리지 않고 원본을 둔다
    body: bool = False                  # 말풍선 본체를 모델 윤곽으로도 재어 넓은 쪽을 쓴다(효과는 거의 중립)
    erase: bool = True                  # 지울 픽셀을 모델 글자 근처로 줄인다(비치는 그림 선·손을 안 지운다)
    # 탐지기가 놓친 글 덩어리를 모델 글자 마스크로 찾아 영역으로 보탠다. 손글씨 효과음도 잡혀서 auto(None)는
    # 가로쓰기(render.free_vertical: horizontal)일 때만 켠다. true/false 로 적으면 그 값을 따른다
    fill_missed: bool | None = None
    # 탐지기가 놓친 작은 손글씨 말풍선을, 분할 모델이 글자로 봤고 말풍선 안이라는 근거도 있을 때만 보탠다(layout.missed_bubbles)
    fill_bubbles: bool = True
    # 두 모델이 모두 놓친 손글씨 말풍선(あっ, はぁ)을 만화 글자 탐지 모델(moji)로 한 번 더 찾는다. CPU 로 장당 약 0.5초
    moji: bool = True
    moji_repo: str = "adambarbato/moji-detect-rfdetr"
    moji_revision: str = "5c5ed4b8447ab9306efb01cb6b3c859c4899e9b4"
    moji_threshold: float = 0.25        # 모델 카드 권장값
    bubble_text_min: float = 0.05       # 이때 살펴볼 탐지 후보의 최저 점수. 이 점수만으로 받지는 않는다

    @field_validator("fill_missed", mode="before")
    @classmethod
    def _fill_auto(cls, v: Any) -> Any:
        return None if isinstance(v, str) and v.strip().lower() == "auto" else v
    repo: str = "mayocream/koharu-layout-rfdetr-seg-2xl-1152"
    bubble_threshold: float = 0.5       # 모델 카드 권장값
    text_threshold: float = 0.25
    sfx_threshold: float = 0.2
    panel_threshold: float = 0.3        # 칸은 읽기 순서를 정하는 데만 쓴다(llm.order_by: panel)


class FrontMatterCfg(BaseModel):
    """표지·속표지 같은 앞장을 번역에서 뺀다. 판정 근거는 frontmatter.py 참고."""
    skip: bool = True
    analyze: bool = True            # 앞장도 OCR·번역해서 JSON 에는 남긴다 (그리지는 않는다).
                                    # 표지 제목을 사람이 직접 식자할 때 쓴다. false 면 장당 약 40초 절약
    max_pages: int = 4              # 앞에서 이만큼까지만 검사한다 (그 뒤는 무조건 본문)
    max_bubble_text: int = 1        # 말풍선 안 글자가 이 개수 이하일 때만 앞장 후보
    logo_area: float = 0.05         # 페이지 면적 대비 이 이상인 '말풍선 밖 글자' = 제목 로고
    sat_margin: float = 0.05        # 본문 채도 중앙값보다 이만큼 높으면 컬러 페이지
    ratio_margin: float = 0.08      # 종횡비가 본문과 이만큼 다르면 판형이 다른 장
    # 누가 본문 시작을 가리나. local: 로컬 비전 모델(llm.vision_model)이 앞 judge_pages 장을 본다 | review: 검수를 켰을 때
    # 검수 모델(Claude 등)이 본다 | rule: 위 규칙만. local·review 가 실패하면 규칙으로 물러난다
    judge: Literal["local", "review", "rule"] = "local"
    judge_pages: int = 8
    judge_image_side: int = 640     # 장마다 보내는 이미지 긴 변(px)


class WordlessCfg(BaseModel):
    """책 뒷부분의 대사 없는 장(그림만, 또는 효과음만)은 번역·검수하지 않고 원본을 둔다.

    그림만 있는 장은 보통 책 절반을 넘긴 뒤(권말 일러스트·후기 컷 등)에 나온다. 탐지·분할·OCR 만 돌려
    판정하고, 대사가 없으면 Ollama·지우기·그리기·Claude 검수를 모두 건너뛴다. 효과음은 분할 모델 판정
    (layout.mark_sfx)으로 가린다. 분할 모델이 효과음으로 못 본 손글씨를 OCR 이 헛읽으면 대사로 쳐서
    그 장은 평소처럼 처리한다(놓치는 쪽보다 처리하는 쪽으로 틀린다)."""
    skip: bool = True
    after: float = 0.5              # 책 앞에서부터 이 비율을 넘긴 장만 본다 (0 이면 모든 장, 0.5 면 뒤 절반)


class AnyTextCfg(BaseModel):
    repo: str = "tolgacangoz/anytext"
    controlnet_repo: str = "tolgacangoz/anytext-controlnet"
    steps: int = 20
    crop_size: int = 512


class ReviewCfg(BaseModel):
    """Claude CLI(claude -p)로 장마다 번역·깔끔함을 검수한다(review.py). 구독 사용량(또는 API 요금)을 쓴다."""
    enabled: bool = False
    command: str = "claude"             # claude CLI 실행 파일
    codex_command: str = "codex"        # OpenAI Codex CLI 실행 파일(model 이 codex:… 일 때)
    agy_command: str = "agy"            # Google Antigravity CLI 실행 파일(model 이 agy:… 일 때)
    model: str = "sonnet"               # sonnet | opus | haiku 또는 전체 모델 이름. 다른 CLI 는 앞에 이름을 붙인다:
                                        # codex:gpt-5.6-luna, agy:gemini-4-neon-medium, ollama:모델(providers.py). test 011쪽: sonnet $0.08·30초,
                                        # opus 는 약 2배 비용에 조금 더 꼼꼼했다
    effort: str = ""                    # low | medium | high. 빈 값이면 CLI 기본. 낮추면 생각 토큰이 줄어 싸고 빠르다
    send: Literal["auto", "text", "page"] = "text"   # 검수에 무엇을 보내나. text: 글자만, 판독이 의심되는 곳만 글자 조각
                                        # (review_text.py) | page: 페이지 그림도 | auto: Claude 는 page, 다른 CLI 는 text.
                                        # 로컬(ollama)은 밖으로 나가지 않으므로 늘 page. GUI '보내는 것', CLI --review-send
    polish_only: bool = False           # enabled 가 꺼져 있어도 책 끝의 한 권 대사 다듬기(dialogue.py)만 model 에 맡긴다. 원문·번역
                                        # 글만 한 번 보낸다. enabled 면 늘 다듬으므로 쓰이지 않는다. GUI '한 권 대사 다듬기만', CLI --polish-only
    max_crops: int = 4                  # text 일 때 장마다 그림 조각을 확인하는 곳의 상한(0 이면 조각도 안 보낸다)
    apply_fixes: bool = True            # 고친 번역을 반영해 다시 그린다. false 면 JSON(review)·로그에만 남긴다
    check_colors: bool = True           # 글자·외곽선 색이 원본과 눈에 띄게 다르면 원본 색으로 고친다
    extras: bool = True                 # 효과음·신음 손글씨 변환(GUI '효과음·신음 손글씨 변환', CLI --sfx). 켜면 원본으로 남긴
                                        # 영역(효과음·판독 불일치)과 분할 모델이 잡은 놓친 글자까지 검수해 번역할 외침·신음은
                                        # 붓펜 손글씨로 그린다(lettering.py). 끄면 대사·나레이션만 검수한다
    find_missed: bool = True            # 어느 상자에도 안 든 글자를 Claude 가 찾아 보탠다
    letter_rounds: int = 1              # 손글씨 SVG 를 그린 뒤 보여 주고 고치게 하는 횟수(1 이면 한 번 그리고 끝, 기본).
                                        # 2 면 장마다 Claude 호출이 하나 늘어 사용량이 약 2배(GUI·CLI --letter-rounds)
    letter_backend: str = "local"       # 손글씨를 누가 그리나: local(로컬 모델이 먼저, 실패하거나 큰 글씨가 있는 장만 Claude) | claude
                                        # GUI '손글씨를 로컬 모델로', CLI --letter-local/--no-letter-local
    letter_sounds: bool = False         # 검수 없이 로컬만으로 그릴 때 동작·사물 소리(もにゅ, ズプ)도 번역할까. false 면 원본을 두고
                                        # 신음·외침·말만 그린다. 그림을 보는 page 검수에는 쓰이지 않는다(검수가 정한다)
    letter_bubble_sounds: bool = True   # 말풍선 안의 소리(くぽっ, レロ)는 letter_sounds 가 false 여도 번역해 그린다
    letter_local_model: str = "hf.co/unsloth/gemma-4-26B-A4B-it-qat-GGUF:UD-Q4_K_XL"   # 굵기·기울기는 원문을 재서 맞춘다. qwen3.8 27B Q2 와 모양이 비슷하고 두 배 빠르다
    letter_local_ctx: int = 8192        # 늘리면 GPU 에 덜 올라가 느려진다
    letter_claude_area: float = 0.02    # 영역 하나가 페이지의 이 비율 이상인 장은 Claude 가 그린다(실측 396장 중 11%). 0 이면 끔
    max_usage_pct: float = 90           # 5시간·주간 사용률이 이를 넘을 것 같으면 Claude 단계를 시작하지 않거나 멈춘다(0 이면 끔)
    usd_per_pct: float = 0.30           # 사용률 1%p 에 드는 금액 어림(API 정가 기준, Pro 실측 0.30~0.35). 작업 중 실측으로 바뀐다
    week_ratio: float = 0.25            # 5시간 1%p 가 주간에서는 이만큼 움직인다(어림)
    letter_lama_size: int = 1024        # (big_lama 일 때만) 손글씨로 다시 그릴 자리를 지울 때 페이지 긴 변
    letter_reference: str = "refs/lettering_ref.webp"   # 따라 할 식자 예시 그림(없으면 안 보낸다). 마음에 드는 한국어판
                                        # 효과음 식자 페이지를 넣어 두면 그 느낌을 따른다
    image_long_side: int = 1568         # 보내는 이미지 긴 변(px). 줄이면 입력 토큰이 준다
    workers: int = 3                    # 동시에 검수할 장 수(GPU 를 안 쓰므로 여러 장을 함께 보낸다)
    timeout: int = 300                  # 한 장 제한 시간(초)
    max_cost_usd: float = 0.0           # 한 작업에서 금액(API 정가 기준)이 이를 넘으면 남은 장 검수를 멈춘다. 0이면 제한 없음
    # Claude 대신 로컬 비전 모델(Ollama)로 같은 단계(검수·손글씨·표지·앞장)를 돌린다 — 비교용(bench_claude_local.py)
    backend: str = "claude"             # claude | ollama
    local_model: str = ""               # backend=ollama 일 때 쓸 모델(비전 지원 필요)
    local_ctx: int = 16384              # 이미지 3장(긴 변 1568)이 들어가야 한다
    local_predict: int = 8192           # 출력 상한(반복 폭주 끊기). SVG 는 길다
    local_keep_alive: str = "5m"        # 0 이면 호출마다 내린다(LaMa 와 VRAM 을 나눠 쓸 때)
    local_text_only: bool = False       # 이미지를 빼고 글만 보낸다(비전 없는 모델 비교용)


class CoverCfg(BaseModel):
    """표지 제목 로고를 Claude CLI 가 SVG 로 다시 그린다(cover.py). claude CLI 설정(review.command)을 같이 쓴다."""
    enabled: bool = False
    model: str = "sonnet"               # nashio 3권 시험: sonnet 이 opus 보다 나았다(opus 는 배지를 덮었고 2.5배 비쌌다)
    effort: str = ""
    rounds: int = 2                     # 그린 결과를 보여 주고 고치게 하는 횟수(1 이면 한 번 그리고 끝). 회당 sonnet 약 $0.06
                                        # (표지는 한 장뿐이라 2회를 기본으로 둔다)
    min_area: float = 0.005             # 분할 모델 글자 중 상자가 페이지의 이 비율 이상인 것만 지우고 다시 그린다. 0.02 면 부제 줄이
                                        # 따로 잡힐 때 빠졌다(shuumatsu 표지). 그림 속 작은 글자·작가명은 이보다 작다
    locate: str = "vlm"                 # 지울 자리 찾기: vlm(로컬 비전 모델이 글자 자리를 찾고 그 안의 획을 지움) | seg(분할 모델만)
                                        # 분할 모델은 장식 로고 제목을 35장 중 10장 통째로 놓쳤다. vlm 이 실패하면 seg 로 물러난다
    locate_model: str = "qwen3-vl:30b-a3b-instruct"   # gemma4 26B 보다 자리와 글자를 잘 맞힌다(cover_locate.py). 권당 한 번 모델을 바꾼다
    locate_long_side: int = 1024        # 비전 모델에 보내는 이미지 긴 변
    lama_size: int = 1024               # (big_lama 일 때만) 지울 때 페이지 긴 변. 제목처럼 큰 자리는 줄여 메워야 얼룩이 덜 남는다
    lama_feather: int = 3
    image_long_side: int = 1568         # Claude 에 보내는 이미지 긴 변
    fonts_dir: str = "fonts"            # SVG 에 쓸 수 있는 글꼴(이 폴더의 ttf)
    timeout: int = 600


class PerfCfg(BaseModel):
    batch_pages: int = 4                # 이만큼씩 묶어 탐지·OCR → LLM → 그리기 순서로 돈다.
                                        # 장마다 번갈아 하면 우리 프로세스와 Ollama 가 VRAM 을 주고받느라
                                        # LLM 호출이 3초에서 20초로 뛴다 (실측 6쪽: 20.9초/장 → 12.4초/장).
                                        # 1 이면 옛 방식(한 장씩). 크게 잡으면 그만큼 이미지를 메모리에 들고 있는다


class Config(BaseModel):
    paths: PathsCfg = PathsCfg()
    detector: DetectorCfg = DetectorCfg()
    ocr: OcrCfg = OcrCfg()
    llm: LlmCfg = LlmCfg()
    translate: TranslateCfg = TranslateCfg()
    erase: EraseCfg = EraseCfg()
    render: RenderCfg = RenderCfg()
    frontmatter: FrontMatterCfg = FrontMatterCfg()
    wordless: WordlessCfg = WordlessCfg()
    layout: LayoutCfg = LayoutCfg()
    perf: PerfCfg = PerfCfg()
    review: ReviewCfg = ReviewCfg()
    cover: CoverCfg = CoverCfg()
    anytext: AnyTextCfg = AnyTextCfg()

    def set_free_horizontal(self, on: bool) -> None:
        """말풍선 밖 긴 세로 글 가로쓰기를 켜고 끈다(GUI 체크박스·CLI --free-horizontal).

        켜면 함께 검증한 지우기 설정까지 맞춘다 — 가로로 쓰면서 흰 외곽선 띠를 남기면 세로 열 모양 얼룩이
        남고(free_halo=lama), 원래 해상도로 메우면 두꺼운 띠 자리에 흰 얼룩·회색 줄이 남는다(lama_size 1024 —
        big_lama 일 때만 쓰인다. lama_large 는 원래 크기에서도 얼룩이 없어 lama_large_size 로 돈다).
        메운 자리 경계도 살짝 흐린다(lama_feather 2). 놓친 글 보충(layout.fill_missed: auto)도 이 스위치를 따른다.
        그래서 config.yaml 에 이 스위치만 켜면 예전 config_horizontal.yaml 프리셋과 같아진다.
        설정 파일에 이미 다른 값을 적어 두었으면 그 값을 따른다. 끄면 쓰기 방식만 세로로 되돌린다."""
        if on:
            self.render.free_vertical = "horizontal"
            if self.erase.free_halo == "keep":
                self.erase.free_halo = "lama"
            if self.erase.lama_size <= 0:
                self.erase.lama_size = 1024
            if self.erase.lama_feather <= 0:
                self.erase.lama_feather = 2
        elif self.render.free_vertical == "horizontal":
            self.render.free_vertical = "vertical"

    def fill_missed(self) -> bool:
        """놓친 글 보충을 할지. layout.fill_missed 가 auto 면 가로쓰기일 때만."""
        v = self.layout.fill_missed
        return (self.render.free_vertical == "horizontal") if v is None else bool(v)

    def apply_vertical_policy(self) -> None:
        """render.vertical_text 가 false 면 세로쓰기를 낳는 설정을 모두 가로로 돌린다.

        말풍선 밖 긴 세로 글은 가로쓰기와 같은 방식(set_free_horizontal)으로 바꾸되, 놓친 글 보충(fill_missed)은
        따로 켜 두지 않았으면 끈 채로 둔다 — 세로를 없애려는 것이지 손글씨 효과음까지 번역하려는 게 아니다.
        CLI·GUI 의 다른 스위치를 다 적용한 뒤 마지막에 부른다(--no-free-horizontal 이 세로로 되돌리지 않게)."""
        rc = self.render
        if rc.vertical_text:
            return
        rc.overlap_vertical = "off"
        rc.label_vertical = "off"
        rc.vertical_for_narrow = False
        if rc.free_vertical == "vertical":
            if self.layout.fill_missed is None:
                self.layout.fill_missed = False
            self.set_free_horizontal(True)

    def set_match_font(self, on: bool) -> None:
        """원문 글꼴 따라가기(계열·굵기)를 켜고 끈다. 끄면 한 페이지가 모두 같은 글꼴이 된다.
        판정(match_style)은 효과음 가려내기에도 쓰여 건드리지 않고 그리기 스위치만 바꾼다."""
        self.render.match_font = on

    def abs(self, p: Path) -> Path:
        """상대 경로를 프로젝트 루트 기준 절대 경로로."""
        p = Path(p)
        return p if p.is_absolute() else ROOT / p


def _merge(base: dict, over: dict) -> dict:
    """over 의 값으로 base 를 덮는다. 둘 다 dict 인 키는 안쪽까지 섞는다."""
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def unknown_keys(data: Any, model: type[BaseModel] = Config, at: str = "") -> list[str]:
    """설정에 적혔지만 쓰이지 않는 항목(오타 등)의 자리. pydantic 은 모르는 항목을 말없이 버린다."""
    out: list[str] = []
    for k, v in (data or {}).items():
        field = model.model_fields.get(k)
        if field is None:
            out.append(f"{at}{k}")
        elif isinstance(field.annotation, type) and issubclass(field.annotation, BaseModel) and isinstance(v, dict):
            out += unknown_keys(v, field.annotation, f"{at}{k}.")
    return out


def check_text(text: str) -> tuple[str, list[str]]:
    """편집한 config.yaml 글이 쓸 만한지 본다. (오류 문구, 모르는 항목들). 오류가 없으면 빈 문자열."""
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as e:
        mark = getattr(e, "problem_mark", None)
        where = f"{mark.line + 1}번째 줄: " if mark else ""
        return f"YAML 문법 오류 — {where}{getattr(e, 'problem', e)}", []
    if not isinstance(data, dict):
        return "내용이 비었거나 '항목: 값' 꼴이 아닙니다", []
    try:
        Config.model_validate(data)
    except ValidationError as e:
        return "값 오류 — " + "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()), []
    return "", unknown_keys(data)


def _read_yaml(path: Path, seen: tuple[Path, ...] = ()) -> dict[str, Any]:
    """설정 파일을 읽는다. 맨 위에 `base: config.yaml` 이 있으면 그 파일을 먼저 읽고 이 파일의 값으로 덮는다.
    그래서 프리셋 파일에는 바꾸는 값만 적으면 된다(경로는 이 파일이 있는 폴더 기준)."""
    path = path.resolve()
    if path in seen:
        raise ValueError(f"설정 파일 base 가 돌고 돈다: {path}")
    data: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    base = data.pop("base", None)
    if base:
        bp = Path(base)
        bp = bp if bp.is_absolute() else path.parent / bp
        data = _merge(_read_yaml(bp, seen + (path,)), data)
    return data


def load_config(path: Path | None = None) -> Config:
    path = path or ROOT / "config.yaml"
    data = _read_yaml(path) if path.exists() else {}
    return Config.model_validate(data)
