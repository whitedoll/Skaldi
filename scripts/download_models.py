"""로컬 모델·코드·폰트를 미리 내려받는다 (파이프라인은 없으면 자동으로 받지만, 미리 받아 두면 빠르다).

  python scripts/download_models.py            # 탐지기, OCR(Hayai·CharSpot), 분할 모델, 얼굴 찾기, LaMa, 폰트
  python scripts/download_models.py --anytext  # AnyText 코드와 가중치까지 (약 2GB)
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from skaldi.config import load_config  # noqa: E402

ANYTEXT_CODE_BASE = "https://raw.githubusercontent.com/huggingface/diffusers/main/examples/research_projects/anytext"
ANYTEXT_CODE_FILES = ["README.md", "anytext.py", "anytext_controlnet.py"]
ANYTEXT_OCR_FILES = ["RNN.py", "RecCTCHead.py", "RecModel.py", "RecMv1_enhance.py", "RecSVTR.py",
                     "common.py", "en_dict.txt"]
FONT_URL = "https://raw.githubusercontent.com/innks/NanumSquareRound/master/NanumSquareRoundB.ttf"


def fetch(url: str, dest: Path) -> None:
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  ↓ {url}")
    urllib.request.urlretrieve(url, dest)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--anytext", action="store_true", help="AnyText 가중치까지 내려받기")
    args = ap.parse_args()
    cfg = load_config()
    models = cfg.abs(cfg.paths.models_dir)

    print("[폰트]")
    fetch(FONT_URL, cfg.abs(cfg.paths.font))

    print("[탐지기]")
    from huggingface_hub import snapshot_download

    snapshot_download(cfg.detector.repo, allow_patterns=["*.json", "*.safetensors"])

    print("[OCR(Hayai·CharSpot)]")
    from skaldi.ocr import ocr_model_dirs

    ocr_model_dirs(cfg)                                 # 약 630MB + 180MB

    print("[말풍선·글자 분할(koharu)]")
    from huggingface_hub import hf_hub_download

    hf_hub_download(cfg.layout.repo, "model.safetensors",
                    local_dir=str(models / "koharu-layout"))

    if cfg.layout.moji:
        print("[놓친 말풍선 찾기(moji)]")
        from skaldi.moji import moji_model_path

        moji_model_path(cfg)                            # 약 122MB

    if cfg.render.avoid_faces:
        print("[얼굴 찾기]")
        from skaldi.faces import face_model_path

        face_model_path(cfg)                            # 약 45MB

    print("[LaMa]")
    if cfg.erase.lama_model == "big_lama":
        from simple_lama_inpainting import SimpleLama

        SimpleLama()
    else:
        from skaldi.lama import weights_path

        weights_path(models, cfg.erase.lama_repo)       # dreMaz/AnimeMangaInpainting (약 205MB)

    if args.anytext:
        print("[AnyText 코드]")
        code = models / "anytext_code"
        for f in ANYTEXT_CODE_FILES:
            fetch(f"{ANYTEXT_CODE_BASE}/{f}", code / f)
        for f in ANYTEXT_OCR_FILES:
            fetch(f"{ANYTEXT_CODE_BASE}/ocr_recog/{f}", code / "ocr_recog" / f)

        print("[AnyText 가중치]")
        snapshot_download(cfg.anytext.controlnet_repo, allow_patterns=["*.json", "*fp16*"])
        snapshot_download(cfg.anytext.repo, allow_patterns=["*.json", "*.txt", "*.py", "*fp16*",
                                                            "text_embedding_module/*"])
    print("완료")


if __name__ == "__main__":
    main()
