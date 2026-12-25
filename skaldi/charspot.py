"""CharSpot(글자마다 상자를 찾아 읽는 OCR)을 ONNX Runtime CPU 로 돌린다. Hayai 판독의 재확인용이다.

전처리(칸 수에 맞춘 축소, 가장자리 중앙값으로 채우기)와 글자표 구성은 manga-ocr-charspot 의
core.py·backends/onnx.py 에서 필요한 부분만 가져와 줄인 것이다. 원본: https://huggingface.co/muscgab
(Apache License 2.0). 바꾼 점: 이미지 한 장만 받고, 글자별 상자·점수는 돌려주지 않으며, 속이 찬 하트를 가린다.

CPU 로 돌리는 까닭: 한 조각에 0.03초면 충분하고, 번역 모델(11GB)과 VRAM 을 다투지 않는다."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image

CELL = 16           # 모델 입력의 한 칸(px)
_PATCH = 14         # 칸 수를 셀 때 쓰는 원본 크기 단위
_COMBOS = [a + b for a in "!?" for b in "!?"] + [a + b + c for a in "!?" for b in "!?" for c in "!?"]


def _grid(height: int, width: int, budget: int) -> tuple[float, int, int]:
    """칸 수가 budget 을 넘지 않는 가장 큰 배율과, 그때의 세로·가로 칸 수."""
    lo, hi = 1e-4, 1000.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if math.ceil(height * mid / _PATCH) * math.ceil(width * mid / _PATCH) <= budget:
            lo = mid
        else:
            hi = mid
    return lo * CELL / _PATCH, math.ceil(height * lo / _PATCH), math.ceil(width * lo / _PATCH)


def _preprocess(img: Image.Image, budget: int) -> np.ndarray:
    """RGB 이미지 → float32 [1, 3, H, W] (0~255, H·W 는 16 의 배수)."""
    s, gh, gw = _grid(img.height, img.width, budget)
    rw = max(1, min(gw * CELL, round(img.width * s)))
    rh = max(1, min(gh * CELL, round(img.height * s)))
    small = np.asarray(img.resize((rw, rh), Image.Resampling.BICUBIC), np.uint8)
    border = np.concatenate([small[0], small[-1], small[:, 0], small[:, -1]])
    arr = np.empty((gh * CELL, gw * CELL, 3), np.uint8)
    arr[:] = np.median(border, axis=0).astype(np.uint8)
    arr[:rh, :rw] = small
    return arr.transpose(2, 0, 1)[None].astype(np.float32)


def _solid_heart(gray: np.ndarray, box) -> bool:
    """하트 상자 안이 속까지 칠해졌는가. 두 OCR 모델 모두 ♥ 를 ♡ 로 적으므로 그림에서 직접 가린다.

    하트 상자의 아래 두 귀퉁이는 하트 바깥이다. 한가운데가 바깥과 같은 밝기면 빈 하트, 다르면 속이 찬 하트다."""
    x1, y1, x2, y2 = (int(round(float(v))) for v in box)
    g = gray[max(0, y1):y2, max(0, x1):x2]
    h, w = g.shape
    if h < 6 or w < 6:
        return False
    outside = np.concatenate([g[int(h * .85):, :max(1, int(w * .2))].ravel(), g[int(h * .85):, int(w * .8):].ravel()])
    middle = g[int(h * .35):int(h * .6), int(w * .38):int(w * .62)]
    spread = float(np.percentile(g, 95) - np.percentile(g, 5))
    return spread > 40 and abs(float(np.median(middle)) - float(np.median(outside))) > spread * 0.5


class CharSpot:
    def __init__(self, model_dir: Path):
        import onnxruntime as ort

        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        n_cls = int(cfg["n_cls"])
        chars = json.loads((model_dir / "vocab.json").read_text(encoding="utf-8"))["characters"]
        self.chars = chars + [""] * (n_cls - len(chars)) + _COMBOS
        self.budget = int(cfg["input"]["budget_cells"])
        self.reject = cfg.get("rej_id")             # '글자 아님' 번호
        so = ort.SessionOptions()
        so.intra_op_num_threads = min(8, os.cpu_count() or 1)
        so.inter_op_num_threads = 1
        so.add_session_config_entry("session.force_spinning_stop", "1")   # 쉬는 동안 CPU 를 붙잡지 않는다
        self.sess = ort.InferenceSession(str(model_dir / "model.onnx"), so, providers=["CPUExecutionProvider"])

    def read(self, crop: Image.Image) -> str:
        x = _preprocess(crop.convert("RGB"), self.budget)
        boxes, _, ids, order = self.sess.run(None, {"img": x})
        gray = x[0].mean(0)
        out = []
        for k in order.tolist():
            if int(ids[k]) == self.reject:
                continue
            ch = self.chars[int(ids[k])]
            out.append("♥" if ch == "♡" and _solid_heart(gray, boxes[k]) else ch)
        return "".join(out)
