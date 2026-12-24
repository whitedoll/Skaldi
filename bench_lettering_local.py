"""손글씨 식자(lettering.design)를 로컬 비전 모델에게 시켜, 작업 폴더에 남은 Claude 의 SVG 와 비교한다.

검수 단계는 거치지 않는다. Claude 가 이미 정한 영역·번역·색을 그대로 주고 SVG 만 그리게 하므로 '그리는 실력'만 본다.
지운 그림은 LaMa 대신 OpenCV 로 메워 GPU 를 Ollama 만 쓴다(모든 모델에 같은 그림). 작업 폴더는 읽기만 한다.
번역 작업(python -m skaldi)이 돌고 있으면 끝날 때까지 기다리고, 도중에 시작되면 이쪽 모델을 내리고 비켜 준다.

사용: python bench_lettering_local.py --model 이름=모델 ... --page "작품 폴더 일부:쪽" ... [--sheet-only]
결과: output/bench_lettering_local/report.md, sheet_*.png (글자만 회색 바탕에 그린 비교표), <모델>/<쪽>.json
"""
from __future__ import annotations

import argparse
import collections
import html
import json
import re
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import psutil
from PIL import Image, ImageDraw, ImageFont

from skaldi import layout as L_
from skaldi import lettering as LT
from skaldi.config import ROOT, load_config
from skaldi.page import Page

OUT = ROOT / "output" / "bench_lettering_local"
FONT = str(ROOT / "fonts" / "NanumSquareRoundEB.ttf")
CJK = re.compile(r"[\u3131-\uD7A3\u3040-\u30ff\u4e00-\u9fffA-Za-z0-9♡♥❤]")


def pipeline_busy() -> bool:
    for p in psutil.process_iter(["cmdline"]):
        c = p.info["cmdline"] or []
        if any(a == "-m" and b == "skaldi" for a, b in zip(c, c[1:])):
            return True
    return False


def wait_idle(quiet: int = 120) -> None:
    """번역 작업이 quiet 초 동안 계속 없을 때까지 기다린다."""
    since, told = None, False
    while True:
        if pipeline_busy():
            since = None
            if not told:
                print(time.strftime("%H:%M"), "번역 작업이 끝나기를 기다립니다", flush=True)
                told = True
        elif since is None:
            since = time.time()
        if since is not None and (not told or time.time() - since >= quiet):
            return
        time.sleep(10)


def find_page(spec: str) -> tuple[Path, Page, Path]:
    key, stem = spec.rsplit(":", 1)
    work = next(p for p in sorted((ROOT / "output").iterdir()) if key in p.name and (p / "json" / f"{stem}.json").exists())
    page = Page.load(work / "json" / f"{stem}.json")
    page.layout = L_.load(work / "layout" / f"{stem}.json")      # JSON 에는 안 남으므로 저장된 분할 결과를 붙인다
    src = next(p for p in (work / "src").rglob("*") if p.stem == stem)
    return work, page, src


def pid(spec: str) -> str:
    return re.sub(r"[^\w-]+", "_", spec)


def measure(svg: str, rs, size, files) -> dict:
    """SVG 를 재 본다: 글자가 다 있는가, 원문 자리를 채우는가, 자리 밖으로 나갔는가."""
    w, h = size
    try:
        LT.compose(Image.new("RGB", size, "white"), svg, files)
        ink = LT._render_alpha(svg, files)
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "why": f"그릴 수 없는 SVG: {e}"[:160]}
    if ink.shape != (h, w):
        ink = cv2.resize(ink.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    want = collections.Counter(c for r in rs for c in r.text_ko if CJK.match(c))
    body = html.unescape("".join(re.findall(r">([^<]*)<", svg)))
    got = collections.Counter(c for c in body if CJK.match(c))
    found = sum(min(n, got[c]) for c, n in want.items()) / max(1, sum(want.values()))
    allowed = np.zeros((h, w), bool)
    iou = []
    for r in rs:
        x1, y1, x2, y2 = r.box
        px, py = int(0.25 * (x2 - x1)) + 4, int(0.25 * (y2 - y1)) + 4
        a = (max(0, x1 - px), max(0, y1 - py), min(w, x2 + px), min(h, y2 + py))
        allowed[a[1]:a[3], a[0]:a[2]] = True
        ys, xs = np.nonzero(ink[a[1]:a[3], a[0]:a[2]])
        if not len(xs):
            iou.append(0.0)
            continue
        b = (xs.min() + a[0], ys.min() + a[1], xs.max() + a[0] + 1, ys.max() + a[1] + 1)
        i = max(0, min(x2, b[2]) - max(x1, b[0])) * max(0, min(y2, b[3]) - max(y1, b[1]))
        iou.append(float(i / ((x2 - x1) * (y2 - y1) + (b[2] - b[0]) * (b[3] - b[1]) - i)))
    n = int(ink.sum())
    return {"ok": True, "text": round(found, 3), "fit": round(float(np.mean(iou)), 3), "empty": sum(v == 0 for v in iou),
            "outside": round(float((ink & ~allowed).sum() / n), 3) if n else 1.0, "sideways": LT.sideways(svg)}


def call(cfg, model: str, src: Path, original, erased, rs) -> tuple:
    """design 한 번. 도중에 번역 작업이 시작되면 이 모델을 내려 비켜 주고 끝난 뒤 다시 한다."""
    while True:
        wait_idle()
        done, yielded = threading.Event(), threading.Event()

        def watch() -> None:
            while not done.wait(5):
                if pipeline_busy():
                    if model not in (cfg.llm.vision_model, cfg.llm.translate_model):   # 번역 작업이 쓰는 모델이면 내리지 않는다
                        yielded.set()
                        subprocess.run(["ollama", "stop", model], capture_output=True)
                    return

        threading.Thread(target=watch, daemon=True).start()
        t0 = time.time()
        logs: list[str] = []
        svg, usages, err = LT.design(cfg, src, original, erased, rs, log=logs.append)
        done.set()
        if not yielded.is_set():
            return svg, usages, err, round(time.time() - t0, 1)


def run(args, files) -> None:
    pages = []
    for spec in args.page:
        _, page, src = find_page(spec)
        rs = [r for r in LT.items(page) if not LT.is_plain(r)]
        original = Image.open(src).convert("RGB")
        a = np.asarray(original)
        erased = Image.fromarray(cv2.inpaint(a, LT.erase_mask(a, rs, page.layout), 5, cv2.INPAINT_TELEA))
        pages.append((spec, src, rs, original, erased))
    for m in args.model:
        label, model = m.split("=", 1)
        cfg = load_config()
        rc = cfg.review
        rc.backend, rc.local_model, rc.local_keep_alive = "ollama", model, "10m"
        rc.letter_rounds, rc.timeout, rc.local_predict = 1, args.timeout, args.predict
        (OUT / label).mkdir(parents=True, exist_ok=True)
        for spec, src, rs, original, erased in pages:
            f = OUT / label / f"{pid(spec)}.json"
            if f.exists():
                continue
            svg, usages, err, secs = call(cfg, model, src, original, erased, rs)
            rec = {"model": model, "seconds": secs, "error": err, "usage": usages, "svg": svg}
            rec["measure"] = measure(svg, rs, original.size, files) if svg else {"ok": False, "why": err}
            f.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
            print(time.strftime("%H:%M"), label, spec, f"{secs:.0f}s", json.dumps(rec["measure"], ensure_ascii=False), flush=True)
        subprocess.run(["ollama", "stop", model], capture_output=True)


def sheet(args, files) -> None:
    """영역마다 한 줄: 원문 글자 | Claude | 모델들. 그림은 넣지 않고 글자만 회색 바탕에 그린다."""
    labels = [m.split("=", 1)[0] for m in args.model]
    cw, ch, head = 230, 260, 34
    f1, f2 = ImageFont.truetype(FONT, 18), ImageFont.truetype(FONT, 14)
    f3 = ImageFont.truetype(str(ROOT / "fonts" / "NotoSansKR-VF.ttf"), 14)       # 가나·한글이 다 있는 글꼴
    rows, summary = [], collections.defaultdict(list)
    for spec in args.page:
        _, page, src = find_page(spec)
        rs = [r for r in LT.items(page) if not LT.is_plain(r)]
        original = Image.open(src).convert("RGB")
        a = np.asarray(original)
        ims = {}
        for lb in ["Claude", *labels]:
            p = OUT / lb / f"{pid(spec)}.json"
            rec = {"svg": page.lettering["svg"], "seconds": (page.lettering.get("usage") or [{}])[0].get("seconds"),
                   "measure": measure(page.lettering["svg"], rs, original.size, files)} if lb == "Claude" else (
                   json.loads(p.read_text(encoding="utf-8")) if p.exists() else None)
            if rec is None:
                continue
            summary[lb].append(rec)
            if rec["measure"]["ok"]:
                ims[lb] = LT.compose(Image.new("RGB", original.size, (150, 150, 150)), rec["svg"], files)
        for r in rs:
            mask = LT.erase_mask(a, [r], page.layout) > 0
            only = Image.fromarray(np.where(mask[..., None], a, 150).astype(np.uint8))
            rows.append([f"{spec.rsplit(':', 1)[1]}쪽 {r.text_ja} → {r.text_ko}", LT._crop(only, r.box, 0.25)]
                        + [LT._crop(ims[lb], r.box, 0.25) if lb in ims else None for lb in ["Claude", *labels]])
    cols = ["원문", "Claude", *labels]
    for n in range(0, len(rows), 6):
        part = rows[n:n + 6]
        im = Image.new("RGB", (cw * len(cols), head + (ch + 24) * len(part)), "white")
        d = ImageDraw.Draw(im)
        for i, c in enumerate(cols):
            d.text((i * cw + 6, 7), c, font=f1, fill="black")
        for j, (title, *cells) in enumerate(part):
            y = head + j * (ch + 24)
            d.text((6, y + 3), title, font=f3, fill="black")
            for i, c in enumerate(cells):
                if c is None:
                    d.text((i * cw + 70, y + 130), "실패·없음", font=f2, fill=(200, 0, 0))
                    continue
                s = min((cw - 8) / c.width, (ch - 6) / c.height)
                c = c.resize((max(1, int(c.width * s)), max(1, int(c.height * s))))
                im.paste(c, (i * cw + (cw - c.width) // 2, y + 24))
        im.save(OUT / f"sheet_{n // 6 + 1}.png")
    L = ["# 손글씨 식자: Claude ↔ 로컬 모델\n", "| 모델 | 그릴 수 있는 SVG | 글자 포함률 | 자리 맞음(IoU) | 빈 영역 | 자리 밖 잉크 | 눕힌 글 | 초/쪽 |",
         "|---|---|---|---|---|---|---|---|"]
    for lb, recs in summary.items():
        ok = [r["measure"] for r in recs if r["measure"]["ok"]]
        avg = lambda k: sum(m[k] for m in ok) / max(1, len(ok))   # noqa: E731
        L.append(f"| {lb} | {len(ok)}/{len(recs)} | {avg('text') * 100:.0f}% | {avg('fit'):.2f} | {sum(m['empty'] for m in ok)} | "
                 f"{avg('outside') * 100:.0f}% | {sum(m['sideways'] for m in ok)} | "
                 f"{sum(r.get('seconds') or 0 for r in recs) / len(recs):.0f} |")
    (OUT / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", default=[], help="이름=Ollama 모델")
    ap.add_argument("--page", action="append", required=True, help="작품 폴더 이름 일부:쪽")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--predict", type=int, default=6000)
    ap.add_argument("--sheet-only", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    files = LT._font_files(load_config())
    if not args.sheet_only:
        run(args, files)
    sheet(args, files)


if __name__ == "__main__":
    main()
