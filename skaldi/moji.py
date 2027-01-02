"""만화 글자 탐지 모델(adambarbato/moji-detect-rfdetr, Apache-2.0)을 CPU 로 돌린다. 놓친 말풍선 글 보충에만 쓴다.

글자를 말풍선·나레이션 상자·그림 속 글자·말풍선 밖 글·효과음으로 나눠 주는데, 말풍선으로 본 것만 받는다. 7개 작품
105쪽에서 지금 모델들이 놓친 손글씨 말풍선(あっ, はぁ) 7곳을 더 찾았고 1곳이 그림이었다. 효과음까지 받으면 그림이 많이
섞이고, 반대로 분할 모델이 잡는 효과음을 놓치기도 해서 갈아 끼우지는 않는다."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from PIL import Image

FILENAME = "model.onnx"
SIZE = 704                          # 모델 입력 한 변(px). 비율을 지키지 않고 정사각형으로 줄인다
BUBBLE, CLASSES = 0, 5
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def moji_model_path(cfg) -> Path:
    """모델 파일. 없으면 내려받는다(약 122MB)."""
    root, lc = cfg.abs(cfg.paths.models_dir) / "moji-detect", cfg.layout
    path = root / FILENAME
    if not path.exists():
        from huggingface_hub import hf_hub_download

        hf_hub_download(lc.moji_repo, FILENAME, revision=lc.moji_revision, local_dir=str(root))
    return path


class MojiFinder:
    def __init__(self, path: Path):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = min(8, os.cpu_count() or 1)
        so.add_session_config_entry("session.force_spinning_stop", "1")   # 쉬는 동안 CPU 를 붙잡지 않는다
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])

    def bubbles(self, img: Image.Image, conf: float) -> list[list[int]]:
        """말풍선 글로 본 글자 상자 [x1, y1, x2, y2] 들. 점수가 높은 것부터, 겹친 것은 하나만."""
        return [b for b, c in self.find(img, conf) if c == BUBBLE]

    def find(self, img: Image.Image, conf: float) -> list[tuple[list[int], int]]:
        """종류를 가리지 않은 (글자 상자, 종류) 들."""
        from .detect import iou

        W, H = img.size
        a = np.asarray(img.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR), np.float32) / 255
        dets, logits = self.sess.run(["dets", "labels"], {"input": ((a - MEAN) / STD).transpose(2, 0, 1)[None]})
        p = 1 / (1 + np.exp(-logits[0][:, :CLASSES]))
        cls, score = p.argmax(1), p.max(1)
        kept: list[tuple[list[int], int]] = []      # 다른 종류로 더 뚜렷하게 본 자리도 뺀다
        for i in np.argsort(-score):
            if score[i] < conf:
                break
            cx, cy, w, h = dets[0][i]
            b = [max(0, int((cx - w / 2) * W)), max(0, int((cy - h / 2) * H)),
                 min(W, int((cx + w / 2) * W)), min(H, int((cy + h / 2) * H))]
            if b[2] > b[0] and b[3] > b[1] and all(iou(b, k) <= 0.6 for k, _ in kept):
                kept.append((b, int(cls[i])))
        return kept
