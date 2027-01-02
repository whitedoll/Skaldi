"""OCR 백엔드: Hayai + CharSpot 재확인(기본) 또는 LLM 비전."""
from __future__ import annotations

import os
import re
import warnings
from difflib import SequenceMatcher
from pathlib import Path

from PIL import Image

from .config import Config
from .order import filler_allowed


class HayaiBackend:
    """Hayai 로 읽고 CharSpot 으로 한 번 더 읽는다.

    둘은 구조가 달라(Hayai 는 문장을 이어 쓰고, CharSpot 은 글자를 하나씩 찾는다) 같은 자리에서 똑같이 틀리는
    일이 드물다. 우리 만화 235조각에서 둘이 같게 읽은 215개 중 틀린 것은 1개였다. 그래서 두 판독의 일치도를
    확신도로 쓴다(Hayai 는 확신도를 돌려주지 않는다)."""

    name = "hayai"

    def __init__(self, cfg: Config):
        from .charspot import CharSpot

        hayai_dir, charspot_dir = ocr_model_dirs(cfg)
        self.model, self.processor = _load_hayai(hayai_dir)
        self.checker = CharSpot(charspot_dir)

    def read(self, crop: Image.Image) -> str:
        crop = crop.convert("RGB")
        text = self.model.ocr(crop, self.processor, max_patches="auto", max_new_tokens=256)
        return tidy_marks(squeeze_runs(text.strip()))

    def read_pair(self, crop: Image.Image) -> tuple[str, str]:
        """(Hayai 판독, CharSpot 판독). 번역에는 앞의 것을 쓴다."""
        text, alt = self.read(crop), tidy_marks(squeeze_runs(self.checker.read(crop).strip()))
        if alt.count("♥") > alt.count("♡"):
            text = text.replace("♡", "♥")      # Hayai 는 속이 찬 하트도 ♡ 로 적는다
        # 세로로 쓴 영문 이름의 I 를 장음으로 읽는다(YOSHI君 → YOSHー君)
        text = re.sub(r"([A-Z]{2,})ー", lambda m: m[1] + "I" if m[1] + "I" in alt else m[0], text)
        return text, alt


_HAYAI_FILES = ["*.py", "*.json", "model.safetensors"]
_CHARSPOT_FILES = ["config.json", "vocab.json", "model.onnx", "NOTICE.md"]


def ocr_model_dirs(cfg: Config) -> tuple[Path, Path]:
    """(Hayai 폴더, CharSpot 폴더). 없으면 내려받는다.

    Hayai 는 저장소의 파이썬 코드를 실행하므로 내용을 확인한 판(revision)으로 고정한다."""
    from huggingface_hub import snapshot_download

    root, oc = cfg.abs(cfg.paths.models_dir), cfg.ocr
    hayai, charspot = root / "hayai-ocr", root / "charspot"
    if not all((hayai / f).exists() for f in ("config.json", "modeling_hayai.py", "processing_hayai.py",
                                              "tokenizer.json", "model.safetensors")):
        snapshot_download(oc.hayai_repo, revision=oc.hayai_revision, local_dir=str(hayai),
                          allow_patterns=_HAYAI_FILES)
    if not all((charspot / f).exists() for f in ("config.json", "vocab.json", "model.onnx")):
        snapshot_download(oc.charspot_repo, revision=oc.charspot_revision, local_dir=str(charspot),
                          allow_patterns=_CHARSPOT_FILES)
    return hayai, charspot


def _load_hayai(model_dir: Path):
    # 조각마다 크기가 달라 torch.compile 은 이득 없이 첫 실행만 느려진다. 모델 코드를 부르기 전에 꺼야 한다
    os.environ.setdefault("HAYAI_DISABLE_COMPILE", "1")
    import torch
    from transformers import AutoConfig, AutoModel, AutoProcessor

    config = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
    if not getattr(config, "vision_config", None):
        # 비어 있으면 모델 코드가 구글 저장소에서 설정을 받으려 해 인터넷이 없으면 실패한다. 내용은 기본값과 같다
        config.vision_config = {"model_type": "siglip2_vision_model"}
    cuda = torch.cuda.is_available()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # 반정밀도로 올리면 VRAM 이 1GB 에서 0.6GB 로 준다(읽은 글은 300조각에서 사실상 같았다)
        model = AutoModel.from_pretrained(model_dir, config=config, trust_remote_code=True,
                                          dtype=torch.float16 if cuda else torch.float32)
        processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
    return model.to("cuda" if cuda else "cpu").eval(), processor


class LlmBackend:
    name = "llm"

    def __init__(self, cfg: Config):
        from .llm import OllamaClient

        self.client = OllamaClient(cfg.llm)
        self.model = cfg.llm.vision_model

    def read(self, crop: Image.Image) -> str:
        schema = {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}
        prompt = (
            "이 이미지는 만화 말풍선 하나를 잘라낸 것이다. 안에 있는 일본어 글자를 있는 그대로 읽어라. "
            "번역하지 말고, 후리가나(작은 글자)는 빼고, 줄바꿈 없이 한 줄로 이어서 text 필드에 넣어라. "
            "글자가 없으면 빈 문자열."
        )
        data = self.client.chat_json(self.model, prompt, images=[crop], schema=schema)
        return str(data.get("text", "")).strip()


def make_ocr(cfg: Config):
    if cfg.ocr.backend == "llm":
        return LlmBackend(cfg)
    return HayaiBackend(cfg)


def crop_region(image: Image.Image, box: list[int], pad: int) -> Image.Image:
    x1, y1, x2, y2 = box
    x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
    x2, y2 = min(image.width, x2 + pad), min(image.height, y2 + pad)
    return image.crop((x1, y1, x2, y2))


# ---- 두 판독 비교 -------------------------------------------------------

OCR_MISMATCH = "OCR 불일치"          # notes 접두사. 이 영역은 번역하지 않고 원본을 둔다

_KEEP = re.compile(r"[぀-ヿ一-鿿ｦ-ﾟA-Za-z0-9]")
# 일치도를 잴 때 빼는 글자. っ·ー·작은 글자는 어느 판독에나 흔해 엉뚱한 판독끼리도 겹친다
_WEAK = re.compile(r"[ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮーｰ]")


def _norm(text: str) -> str:
    """가나·한자·영숫자만 남기고(っ·ー·작은 글자 제외) 세 번 이상 이어진 같은 글자는 둘로 줄인다(ぉぉぉぉ)."""
    return re.sub(r"(.)\1{2,}", r"\1\1", _WEAK.sub("", "".join(_KEEP.findall(text))))


def tidy_marks(text: str) -> str:
    """이어진 반각 점(Hayai 의 말줄임표)을 전각으로 바꾼다. 신음·효과음 규칙(order.py)은 전각 점만 글자가 아닌 것으로 본다."""
    return re.sub(r"\.{2,}", lambda m: "．" * len(m.group(0)), text)


def squeeze_runs(text: str, keep: int = 12) -> str:
    """같은 글자가 keep 번 넘게 이어지면 keep 번으로 줄인다. 신음을 수십 자로 읽은 판독을 그대로 번역 모델에
    넣으면 번역 모델도 반복에 빠져 호출이 통째로 실패한다(test02 320쪽에서 181초를 썼다)."""
    return re.sub(r"(.)\1{%d,}" % keep, lambda m: m.group(1) * keep, text)


def ocr_agreement(a: str, b: str) -> float:
    """두 판독의 일치도(0~1). 글자 순서까지 본 닮은 정도다. 둘 다 점·기호뿐이면 1."""
    na, nb = _norm(a), _norm(b)
    if not na and not nb:
        return 1.0
    return SequenceMatcher(None, na, nb, autojunk=False).ratio()


REREAD_PADDING = 2      # 보탠 말풍선 글의 두 판독이 어긋나면 여백을 이만큼으로 줄여 다시 읽는다
REREAD_SURE = 0.8       # 다시 읽은 것은 이만큼 맞아야 받는다


def reread_tight(ocr, image: Image.Image, box: list[int]) -> tuple[tuple[str, str], float] | None:
    """여백을 줄여 다시 읽은 (두 판독, 일치도). 이번에도 어긋나면 None.

    한 글자 외침은 っ·♡ 를 빼면 견줄 글자가 하나뿐이라 한쪽만 틀려도 일치도가 0 이다. 여백에 테두리가 들면 CharSpot 이
    お 를 ば 로 읽었다(Hanamaru 25쪽 おッ♡). 240쪽에서 버린 27곳 중 2곳(おッ, あッ)이 살아났고 잘못 받은 것은 없었다.
    여백을 아예 없애면 획이 잘려 엉뚱한 글(トニクン)까지 받았다."""
    pair = ocr.read_pair(crop_region(image, box, REREAD_PADDING))
    conf = ocr_agreement(*pair)
    return (pair, conf) if conf >= REREAD_SURE and reads_as_text(pair[0], conf) else None


def reads_as_text(text: str, conf: float | None, least: float = 0.5) -> bool:
    """약한 근거로 보탠 자리가 정말 글자로 읽혔나. 기호뿐이거나(♡, 〜) 두 판독이 어긋나면 아니다.
    가로 막대로만 된 글자는 검열 막대를 읽은 것이다(두 모델이 똑같이 'ニー' 로 읽었다)."""
    return bool(_norm(text).strip("ニ二一三ミ")) and (conf is None or conf >= least)


def reads_as_speech(text: str, conf: float | None, least: float) -> bool:
    """보탠 말풍선 밖 글로 받을 만한가. 일본어 글자가 없으면 시계 숫자 같은 그림이고(11212), 기호도 없는 한 글자는
    흩뿌린 비명의 낱글자라(オ オ オ) 하나씩 옮기면 어색하다."""
    return (reads_as_text(text, conf, least) and len(text.strip()) > 1
            and bool(re.search(r"[ぁ-ゖァ-ヺ一-鿿]", text)))


def only_dots_added(text: str, longer: str) -> bool:
    """longer 가 text 의 앞뒤에 말줄임표만 더한 글인가."""
    marks = "．。…・ "
    return len(longer) > len(text) and bool(text.strip(marks)) and longer.strip(marks) == text.strip(marks)


COLUMNS_SAME = 0.75     # 넓은 상자를 열마다 읽은 글이 통째로 읽은 글과 이만큼은 같아야 믿는다


def columns_fit(by_col: tuple[str, str], whole: tuple[str, str], conf: float) -> bool:
    """세로로 길지 않은 상자를 열마다 읽은 판독(by_col)을 통째로 읽은 것(whole, 일치도 conf) 대신 써도 되는가.

    가로로 쓴 글을 열마다 읽으면 두 모델이 똑같이 뒤섞인 글을 내놓아 서로의 일치도만으로는 못 가린다(작가 후기가
    0.9 를 넘었다). 통째로 읽은 두 글 중 하나와 글자 순서까지 맞는지도 본다. 실측 142곳: 0.87 이상은 모두 바로 읽은
    세로 글이었고, 0.67 이하에는 뒤섞인 가로 글이 많았다."""
    return (ocr_agreement(*by_col) > conf
            and max(ocr_agreement(by_col[0], w) for w in whole) >= COLUMNS_SAME)


def columns_rescue(by_col: tuple[str, str], conf: float) -> bool:
    """통째 판독이 아예 실패했을 때(일치도 conf) 열마다 읽은 판독을 믿을 만한가. 분명한 세로글에만 묻는다.

    열이 열 줄을 넘으면 통째로 읽은 두 글이 다 엉망이라 columns_fit 이 바로 읽은 글까지 버렸다(Takeda SS 2편 013쪽:
    통째 0.09, 열마다 0.98, 둘의 비슷함 0.61). 모든 책의 넓은 상자에서 견주니 바로 읽은 세로글은 0.98 이상,
    뒤섞인 가로글은 0.92 이하, 글자가 아닌 그림은 0.43 이하였다."""
    return conf < 0.5 and ocr_agreement(*by_col) >= COLUMNS_SURE


# 긴 글은 한두 마디를 지어내거나 빠뜨려도 일치도가 0.8 을 넘는다. 이 값 미만이면 열마다 읽어 견준다
COLUMNS_RECHECK = 0.96
COLUMNS_SURE = 0.95     # 이때 열마다 읽은 두 판독끼리 이만큼은 맞아야 바꾼다


def columns_better(by_col: tuple[str, str], whole: tuple[str, str], conf: float) -> bool:
    """통째 판독이 꽤 맞는데도(일치도 conf) 열마다 읽은 판독으로 바꿀 만한가.

    통째로 읽으면 앞줄의 말을 되풀이하며 다음 말을 덮어쓴다(「うぐっ♥お前のせい…だぞ → 「うぐつなりましたね♥」,
    일치도 0.84). 옛 결과 7104곳 중 0.8~0.95 인 375곳에서 견주어 정했다."""
    return ocr_agreement(*by_col) >= COLUMNS_SURE and columns_fit(by_col, whole, conf)


def upright_better(turned: tuple[str, str], whole: tuple[str, str], conf: float) -> bool:
    """기운 글을 세워 읽은 판독(turned)을 그대로 읽은 것(whole, 일치도 conf) 대신 쓸 만한가.

    결과 3810쪽에서 기운 글로 잰 64곳을 두 가지로 읽어 견주어 정했다. 원래 0.96 이상이던 글은 세워도 나아지지 않고
    끝의 ♡ 를 レ 로 읽는 일만 있었다. 원래 꽤 맞던 글은 내용이 크게 달라지면 줄을 빠뜨린 것이다. 말줄임표로만 읽힌 것은
    그림이었다."""
    new = ocr_agreement(*turned)
    if conf >= COLUMNS_RECHECK or new < REREAD_SURE or new <= conf or len(_norm(turned[0])) < 2:
        return False
    return conf < REREAD_SURE or ocr_agreement(turned[0], whole[0]) >= COLUMNS_SAME


def drop_added_close(text: str, alt: str) -> str:
    """한 열만 읽을 때 Hayai 가 여는 따옴표의 짝을 맞추려고 끝에 지어낸 닫는 따옴표를 뺀다(CharSpot 에는 없다)."""
    if text[:1] in ("「", "『") and text[-1:] in ("」", "』") and not re.search("[」』]", alt):
        return text[:-1]
    return text


_ONLY_DOTS = re.compile(r"^[\s．。…・‥\.､、,，]+$")


def dots_over_strokes(image: Image.Image, page, limit: float = 0.22) -> None:
    """점(．．．)으로만 읽혔는데 원문에 큰 획이 있으면 손글씨 효과음을 잘못 읽은 것이다. 원본을 둔다.

    말풍선을 가로지르는 큰 손글씨 효과음('オオッ' 'イグッ')이 점으로 읽히면 원문을 지우고 '...' 를 그리게 된다
    (예전 OCR 에서 Kamaboko 異世界 23곳). 진짜 말없음표
    말풍선은 점이 작다. 글자 상자 짧은 변 대비 가장 큰 획 덩어리: 말없음표 0.19 이하, 효과음 0.26 이상
    (다른 작품에서 점으로 읽힌 0.25 이상 8곳도 모두 효과음이었다)."""
    import cv2
    import numpy as np

    arr = None
    for r in page.regions:
        if not r.text_ja.strip() or not _ONLY_DOTS.match(r.text_ja) or r.category == "sfx":
            continue
        if arr is None:
            arr = np.asarray(image.convert("L"))
        x1, y1, x2, y2 = r.box
        g = arr[max(0, y1):y2, max(0, x1):x2]
        if g.size == 0:
            continue
        h, w = g.shape
        n, _, st, _ = cv2.connectedComponentsWithStats((g < 128).astype(np.uint8), connectivity=8)
        sizes = [max(st[i][2], st[i][3]) for i in range(1, n) if st[i][4] >= 6
                 and not (st[i][0] == 0 or st[i][1] == 0 or st[i][0] + st[i][2] >= w or st[i][1] + st[i][3] >= h)]
        ratio = max(sizes) / min(h, w) if sizes else 0.0
        if ratio >= limit:
            r.category, r.render, r.erase = "sfx", False, "none"
            r.notes = (r.notes + f" 점 판독+큰 획({ratio:.2f})→효과음").strip()


def cross_check(cfg: Config, page) -> None:
    """Hayai 와 CharSpot 이 전혀 다르게 읽은 글자(r.ocr_conf 가 낮다)는 번역하지 않고 원본을 둔다.

    글자가 아닌 그림이나 알아볼 수 없는 손글씨다. Hayai 는 이런 데서도 그럴듯한 글을 지어낸다. 실측 300조각:
    맞게 읽은 223개는 일치도가 모두 0.5 이상, 글자가 아닌 그림은 16개 중 13개가 0 이고 나머지는 점·기호였다.
    번역 모델은 지어낸 글도 멀쩡한 문장으로 보므로 번역 전에 걸러야 한다."""
    for r in page.regions:
        if r.category not in ("dialogue", "narration", "label", "unknown") or not r.text_ja.strip():
            continue
        if r.ocr_conf is None or r.ocr_conf >= cfg.ocr.cross_check_min:
            continue
        if filler_allowed(r.text_ja) or filler_allowed(r.ocr_alt):
            # 두 판독이 어긋나고 한쪽이 신음 글자로만 되어 있으면 손글씨 신음이다. 원본을 둔다
            r.category, r.render, r.erase = "filler", False, "none"
            r.notes = f"신음 판독(일치 {r.ocr_conf:.2f}) CharSpot:{r.ocr_alt[:16]}"
            continue
        r.needs_review, r.render, r.erase = True, False, "none"
        r.notes = f"{OCR_MISMATCH}({r.ocr_conf:.2f}) CharSpot:{r.ocr_alt or '(글자 없음)'}"
        page.warnings.append(f"OCR 불일치로 원본 유지 (id={r.id}): {r.text_ja[:20]} / CharSpot {r.ocr_alt[:20]}")
