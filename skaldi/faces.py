"""만화 얼굴 찾기(deepghs/anime_face_detection, YOLOv8s ONNX)를 CPU 로 돌린다. 말풍선 밖 글을 놓을 때 얼굴을 피하려고 쓴다.

Takeda SS 115~118쪽에서 긴 변 1024 로 줄여 돌리면 얼굴 20개를 모두 찾고 쪽당 0.05초가 걸렸다."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

SIZE = 1024             # 긴 변을 이만큼 줄여 넣는다(px)


def face_model_path(cfg) -> Path:
    """모델 파일. 없으면 내려받는다."""
    root, rc = cfg.abs(cfg.paths.models_dir) / "anime-face", cfg.render
    path = root / rc.face_file
    if not path.exists():
        from huggingface_hub import hf_hub_download

        hf_hub_download(rc.face_repo, rc.face_file, revision=rc.face_revision, local_dir=str(root))
    return path


class FaceFinder:
    def __init__(self, path: Path):
        import onnxruntime as ort

        self.sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    def find(self, img: Image.Image, conf: float = 0.3) -> list[list[int]]:
        """얼굴 상자 [x1, y1, x2, y2] 목록."""
        W, H = img.size
        k = SIZE / max(W, H)
        w, h = max(1, round(W * k)), max(1, round(H * k))
        a = np.full((-(-h // 32) * 32, -(-w // 32) * 32, 3), 114, np.uint8)
        a[:h, :w] = np.asarray(img.convert("RGB").resize((w, h), Image.BILINEAR))
        out = self.sess.run(None, {"images": (a.transpose(2, 0, 1)[None] / 255).astype(np.float32)})[0][0].T
        out = out[out[:, 4] > conf]
        if not len(out):
            return []
        b = np.c_[out[:, :2] - out[:, 2:4] / 2, out[:, 2:4]] / k
        keep = cv2.dnn.NMSBoxes(b.tolist(), out[:, 4].astype(float).tolist(), conf, 0.5)
        found = []
        for i in np.array(keep).ravel():
            x, y, bw, bh = b[i]
            found.append([max(0, int(x)), max(0, int(y)), min(W, int(x + bw)), min(H, int(y + bh))])
        return found
