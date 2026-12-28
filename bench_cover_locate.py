"""표지 글자 영역 찾기 비교: 로컬 비전 모델(Ollama)에게 표지 제목·부제·문구 상자를 묻는다.

분할 모델(koharu-layout)이 표지 제목 로고를 3분의 1쯤 놓쳐서, 상자를 낼 줄 아는 비전 모델이 대신 찾을 수
있는지 본다. 모델마다 학습된 좌표 형식으로 묻는다 — 둘 다 0~1000 정규화:
  Qwen3-VL  bbox_2d [x1, y1, x2, y2]
  Gemma 4   box_2d  [ymin, xmin, ymax, xmax]

  python bench_cover_locate.py              # 모든 모델 × 모든 표지(이미 한 것은 건너뜀)
  python bench_cover_locate.py --sheet      # 모델 호출 없이 비교 그림만 다시 만든다
결과: output/bench_cover_locate/<모델>/<표지>.json, sheet_<표지>.jpg
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output" / "bench_cover_locate"

MODELS = {
    # 기본 태그(qwen3-vl:8b, :30b)는 생각 전용판이라 think=False 를 무시하고 1500 토큰을 생각에 다 써서 답이 비었다
    "qwen3vl8b": ("qwen3-vl:8b-instruct", "qwen"),
    "qwen3vl30b": ("qwen3-vl:30b-a3b-instruct", "qwen"),
    "gemma26b": ("hf.co/unsloth/gemma-4-26B-A4B-it-GGUF:UD-Q2_K_XL", "gemma"),
    "gemma26b_q4": ("hf.co/unsloth/gemma-4-26B-A4B-it-qat-GGUF:UD-Q4_K_XL", "gemma"),     # 지금 번역에 쓰는 모델
}

# 분할 모델이 놓친 10장 + 일부만 잡은 2장 + 잘 잡은 5장(대조군). 작업 폴더 이름의 일부로 찾는다
COVERS = {
    "m00_bokkinmura": "[2t]", "m04_shoushika": "[Armadillo Daiji]", "m06_dosukebe": "[Echigawa Ryuuka]",
    "m08_chichi": "[Hakaishin]", "m09_aoharu": "[Haruhisky]", "m10_nikujoku": "[Honebuto Danshaku]",
    "m11_joukyou": "[J No Kakusei]", "m23_joshikou": "[Pirukusu]", "m25_seishoujo": "[rinaka moruchi]",
    "m29_houkago": "[Samazuka Mashio]", "p15_meisuke": "[Meisuke]", "p32_coolkei": "[shuumatsu]",
    "h01_suieibu": "[8000]", "h12_isekai": "[Kamaboko]", "h18_yokkyuu": "[nashio.]",
    "h21_gakuen": "[Nitake Yutamaro]", "h38_jichikai": "[Tsusauto]",
}

TASK = """This is the front cover of a Japanese comic book.
Find every block of Japanese lettering printed on the cover as cover design: the title logo (even when it is
heavily stylized, outlined, gradient or hand-drawn), subtitle, volume/episode number text, catch copy and banner text,
and the author name. Do NOT include small rating badges (R18, ADULT ONLY), publisher logos, or text that is part of
the artwork itself (speech in comic panels, writing on bodies or objects).
One block = one visually connected group of lettering (one line or one column of a logo). Give a tight box around
each block, including its outline/glow.
"""

QWEN_FMT = """Output a JSON array only. Each item: {"bbox_2d": [x1, y1, x2, y2], "label": "title|subtitle|copy|author", "text": "<the Japanese text>"}.
Coordinates are relative, 0-1000 on both axes."""

GEMMA_FMT = """Output a JSON array only. Each item: {"box_2d": [ymin, xmin, ymax, xmax], "label": "title|subtitle|copy|author", "text": "<the Japanese text>"}.
Coordinates are normalized to a 1000x1000 grid."""

COLORS = {"title": (255, 0, 0), "subtitle": (255, 140, 0), "copy": (0, 170, 0), "author": (0, 90, 255)}


def find_cover(key: str) -> Path | None:
    for lay in sorted((ROOT / "output").glob("*/layout")):
        if key not in lay.parent.name:
            continue
        js = sorted(lay.glob("*.json"))
        if js:
            return next((lay.parent / "src").glob(js[0].stem + ".*"), None)
    return None


def b64(img: Image.Image, long_side: int) -> str:
    im = img.copy()
    im.thumbnail((long_side, long_side))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def parse(text: str) -> list:
    s = text.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1].rsplit("```", 1)[0]
    i, j = s.find("["), s.rfind("]")
    if i < 0 or j < i:
        return []
    try:
        data = json.loads(s[i:j + 1])
    except json.JSONDecodeError:
        return []
    return [d for d in data if isinstance(d, dict)]


def to_pixels(items: list, kind: str, w: int, h: int) -> list[dict]:
    out = []
    for d in items:
        b = d.get("bbox_2d") if kind == "qwen" else d.get("box_2d")
        if not (isinstance(b, list) and len(b) == 4 and all(isinstance(v, (int, float)) for v in b)):
            continue
        if kind == "qwen":
            x1, y1, x2, y2 = b
        else:
            y1, x1, y2, x2 = b
        box = [int(x1 / 1000 * w), int(y1 / 1000 * h), int(x2 / 1000 * w), int(y2 / 1000 * h)]
        box = [max(0, min(w, box[0])), max(0, min(h, box[1])), max(0, min(w, box[2])), max(0, min(h, box[3]))]
        if box[2] - box[0] < 3 or box[3] - box[1] < 3:
            continue
        out.append({"box": box, "label": str(d.get("label", "")), "text": str(d.get("text", ""))})
    return out


def run_model(name: str, model: str, kind: str, long_side: int) -> None:
    import ollama

    client = ollama.Client()
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    for cid, key in COVERS.items():
        f = d / f"{cid}.json"
        if f.exists():
            continue
        src = find_cover(key)
        if src is None:
            print(f"  {cid}: 원본 없음")
            continue
        img = Image.open(src).convert("RGB")
        w, h = img.size
        prompt = TASK + (QWEN_FMT if kind == "qwen" else GEMMA_FMT)
        t = time.time()
        try:
            r = client.chat(model=model, think=False, keep_alive="10m",
                            messages=[{"role": "user", "content": prompt, "images": [b64(img, long_side)]}],
                            options={"temperature": 0, "num_ctx": 8192, "num_predict": 1500})
            text = r["message"]["content"]
        except Exception as e:  # noqa: BLE001
            text = f"ERROR {e}"
        sec = time.time() - t
        boxes = to_pixels(parse(text), kind, w, h)
        f.write_text(json.dumps({"model": model, "seconds": round(sec, 1), "size": [w, h], "raw": text,
                                 "boxes": boxes}, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"  {name} {cid}: {len(boxes)}개 상자, {sec:.1f}초", flush=True)


def seg_boxes(key: str, w: int, h: int) -> list[dict]:
    """분할 모델이 이미 찾은 큰 글자(지우기 대상, 페이지의 0.5% 이상)."""
    for lay in sorted((ROOT / "output").glob("*/layout")):
        if key in lay.parent.name:
            items = json.loads(sorted(lay.glob("*.json"))[0].read_text(encoding="utf-8"))["items"]
            return [{"box": [int(v) for v in it["box"]], "label": "title", "text": ""} for it in items
                    if it["cls"] == "text" and (it["box"][2] - it["box"][0]) * (it["box"][3] - it["box"][1]) >= 0.005 * w * h]
    return []


def draw(img: Image.Image, boxes: list[dict], caption: str) -> Image.Image:
    a = np.asarray(img).copy()
    t = max(3, img.width // 250)
    for b in boxes:
        x1, y1, x2, y2 = b["box"]
        cv2.rectangle(a, (x1, y1), (x2, y2), COLORS.get(b["label"], (200, 0, 200)), t)
    im = Image.fromarray(a)
    im.thumbnail((560, 760))
    tile = Image.new("RGB", (560, 800), "white")
    tile.paste(im, (0, 36))
    try:
        font = ImageFont.truetype(str(ROOT / "fonts" / "NanumSquareRoundB.ttf"), 20)
    except OSError:
        font = None
    ImageDraw.Draw(tile).text((6, 6), caption, fill="black", font=font)
    return tile


def sheets() -> None:
    for cid, key in COVERS.items():
        src = find_cover(key)
        if src is None:
            continue
        img = Image.open(src).convert("RGB")
        w, h = img.size
        tiles = [draw(img, seg_boxes(key, w, h), f"{cid} 분할 모델")]
        for name in MODELS:
            f = OUT / name / f"{cid}.json"
            if f.exists():
                r = json.loads(f.read_text(encoding="utf-8"))
                tiles.append(draw(img, r["boxes"], f"{name} {len(r['boxes'])}개 {r['seconds']}초"))
        sheet = Image.new("RGB", (560 * len(tiles), 800), "white")
        for i, t in enumerate(tiles):
            sheet.paste(t, (560 * i, 0))
        sheet.save(OUT / f"sheet_{cid}.jpg", quality=88)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    ap.add_argument("--long-side", type=int, default=1024)
    ap.add_argument("--sheet", action="store_true", help="모델 호출 없이 비교 그림만")
    a = ap.parse_args()
    if not a.sheet:
        for name in a.models:
            model, kind = MODELS[name]
            print(f"== {name} ({model})", flush=True)
            run_model(name, model, kind, a.long_side)
    sheets()


if __name__ == "__main__":
    main()
