"""만화용 LaMa(lama_large) 지우기 모델.

가중치는 dreMaz/AnimeMangaInpainting 의 lama_large_512px.ckpt(Hugging Face, MIT 라이선스 표기)다. 원본 big-lama
(advimman/lama, Apache-2.0)를 만화·애니 그림 30만 장으로 더 학습시킨 것이라, 일반 사진으로 학습한 big-lama
(simple-lama-inpainting)보다 망점·속도선·말풍선 테두리를 잘 이어 메운다.

big-lama 는 원래 크기로 돌리면 큰 자리에서 원문 글자가 유령처럼 남고(Munashimujou 005쪽), 1024 로 줄여 돌리면
메운 자리가 흐려졌다(Sei Shoujo Gakuen 2: 2880px 쪽을 1/2.8 로 줄였다 키움). lama_large 는 긴 변 2048 에서
둘 다 없었다(같은 마스크로 비교).

아래 신경망 구조는 원본 LaMa 의 FFCResNetGenerator(big-lama 설정: ngf 64, 내려가기 3번, 잔차 블록 18개,
전역 비율 0.75, LFU 없음)를 이 프로젝트에서 다시 쓴 것이다. 원본 LaMa 코드는
Copyright 2021 Samsung Research, Apache License 2.0 — 고지 전문은 THIRD_PARTY_NOTICES.md 에 있다.
가중치 키 이름이 원본과 같아서 체크포인트를 그대로 불러온다.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

REPO = "dreMaz/AnimeMangaInpainting"
FILENAME = "lama_large_512px.ckpt"


# ---- 신경망 (원본 LaMa 의 FFC 구조) ----------------------------------------------

class FourierUnit(nn.Module):
    """주파수 영역에서 1×1 합성곱. 페이지 전체를 한 번에 보는 '전역' 갈래의 핵심."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv_layer = nn.Conv2d(in_ch * 2, out_ch * 2, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch * 2)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        dtype = x.dtype
        # FFT 는 bf16 을 받지 않으므로 float32 로 한다(합성곱은 autocast 그대로)
        with torch.autocast(device_type=x.device.type, enabled=False):
            f = torch.fft.rfftn(x.float(), dim=(-2, -1), norm="ortho")
        f = torch.stack((f.real, f.imag), dim=-1)                   # b c h w' 2
        f = f.permute(0, 1, 4, 2, 3).contiguous().view(b, -1, h, f.shape[3])
        f = self.relu(self.bn(self.conv_layer(f)))                  # autocast 면 여기서 bf16 으로 돈다
        f = f.float().view(b, -1, 2, h, f.shape[-1]).permute(0, 1, 3, 4, 2).contiguous()
        with torch.autocast(device_type=x.device.type, enabled=False):
            out = torch.fft.irfftn(torch.complex(f[..., 0], f[..., 1]), s=(h, w), dim=(-2, -1), norm="ortho")
        return out.to(dtype)


class SpectralTransform(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(in_ch, out_ch // 2, kernel_size=1, bias=False),
                                   nn.BatchNorm2d(out_ch // 2), nn.ReLU(inplace=True))
        self.fu = FourierUnit(out_ch // 2, out_ch // 2)
        self.conv2 = nn.Conv2d(out_ch // 2, out_ch, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        return self.conv2(x + self.fu(x))


class FFC(nn.Module):
    """지역(local) 갈래와 전역(global) 갈래를 나눠 섞는 합성곱."""

    def __init__(self, in_ch: int, out_ch: int, k: int, ratio_gin: float, ratio_gout: float,
                 stride: int = 1, padding: int = 0, dilation: int = 1):
        super().__init__()
        in_g = int(in_ch * ratio_gin); in_l = in_ch - in_g
        out_g = int(out_ch * ratio_gout); out_l = out_ch - out_g
        self.ratio_gout = ratio_gout

        def conv(i: int, o: int) -> nn.Module:
            if i == 0 or o == 0:
                return nn.Identity()
            return nn.Conv2d(i, o, k, stride, padding, dilation, bias=False, padding_mode="reflect")

        self.convl2l = conv(in_l, out_l)
        self.convl2g = conv(in_l, out_g)
        self.convg2l = conv(in_g, out_l)
        self.convg2g = nn.Identity() if in_g == 0 or out_g == 0 else SpectralTransform(in_g, out_g)

    def forward(self, x):
        x_l, x_g = x if isinstance(x, tuple) else (x, 0)
        out_l, out_g = 0, 0
        if self.ratio_gout != 1:
            out_l = self.convl2l(x_l) + self.convg2l(x_g)
        if self.ratio_gout != 0:
            out_g = self.convl2g(x_l) + self.convg2g(x_g)
        return out_l, out_g


class FFC_BN_ACT(nn.Module):  # noqa: N801  원본과 같은 이름(가중치 키와는 상관없다)
    def __init__(self, in_ch: int, out_ch: int, k: int, ratio_gin: float, ratio_gout: float,
                 stride: int = 1, padding: int = 0, dilation: int = 1):
        super().__init__()
        self.ffc = FFC(in_ch, out_ch, k, ratio_gin, ratio_gout, stride, padding, dilation)
        out_g = int(out_ch * ratio_gout)
        self.bn_l = nn.Identity() if ratio_gout == 1 else nn.BatchNorm2d(out_ch - out_g)
        self.bn_g = nn.Identity() if ratio_gout == 0 else nn.BatchNorm2d(out_g)
        self.act_l = nn.Identity() if ratio_gout == 1 else nn.ReLU(inplace=True)
        self.act_g = nn.Identity() if ratio_gout == 0 else nn.ReLU(inplace=True)

    def forward(self, x):
        x_l, x_g = self.ffc(x)
        return self.act_l(self.bn_l(x_l)), self.act_g(self.bn_g(x_g))


class FFCResnetBlock(nn.Module):
    def __init__(self, dim: int, ratio: float):
        super().__init__()
        self.conv1 = FFC_BN_ACT(dim, dim, 3, ratio, ratio, padding=1)
        self.conv2 = FFC_BN_ACT(dim, dim, 3, ratio, ratio, padding=1)

    def forward(self, x):
        x_l, x_g = x
        y_l, y_g = self.conv2(self.conv1((x_l, x_g)))
        return x_l + y_l, x_g + y_g


class ConcatTuple(nn.Module):
    def forward(self, x):
        x_l, x_g = x
        return x_l if not torch.is_tensor(x_g) else torch.cat((x_l, x_g), dim=1)


class LamaGenerator(nn.Module):
    """big-lama 설정의 FFCResNetGenerator. 입력은 [가린 그림(0~1) 3채널, 마스크 1채널], 출력은 0~1 RGB."""

    def __init__(self, ngf: int = 64, n_down: int = 3, n_blocks: int = 18, ratio: float = 0.75):
        super().__init__()
        layers: list[nn.Module] = [nn.ReflectionPad2d(3), FFC_BN_ACT(4, ngf, 7, 0, 0)]
        for i in range(n_down):
            ch = ngf * 2 ** i
            layers.append(FFC_BN_ACT(ch, ch * 2, 3, 0, ratio if i == n_down - 1 else 0, stride=2, padding=1))
        dim = ngf * 2 ** n_down
        layers += [FFCResnetBlock(dim, ratio) for _ in range(n_blocks)]
        layers.append(ConcatTuple())
        for i in range(n_down):
            ch = ngf * 2 ** (n_down - i)
            layers += [nn.ConvTranspose2d(ch, ch // 2, 3, stride=2, padding=1, output_padding=1),
                       nn.BatchNorm2d(ch // 2), nn.ReLU(inplace=True)]
        layers += [nn.ReflectionPad2d(3), nn.Conv2d(ngf, 3, 7), nn.Sigmoid()]
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


# ---- 불러오기·돌리기 --------------------------------------------------------------

def weights_path(models_dir: Path, repo: str = REPO) -> Path:
    """가중치 파일 경로. 없으면 Hugging Face 에서 받는다(약 205MB, 처음 한 번)."""
    p = models_dir / "lama-large" / FILENAME
    if not p.exists():
        from huggingface_hub import hf_hub_download

        hf_hub_download(repo, FILENAME, local_dir=str(p.parent))
    return p


class LamaLarge:
    """img(H×W×3 uint8 RGB)와 mask(H×W, 0 이 아니면 메울 자리)를 받아 메운 그림(H×W×3 uint8)을 돌려준다.
    그림 전체를 돌려주므로 마스크 밖을 원본으로 되돌리는 건 부르는 쪽 몫이다(erase.Eraser._blend)."""

    def __init__(self, path: Path, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        net = LamaGenerator()
        state = torch.load(str(path), map_location="cpu", weights_only=True)
        state = state.get("gen_state_dict", state)
        bad = net.load_state_dict(state, strict=True)
        if bad.missing_keys or bad.unexpected_keys:
            raise RuntimeError(f"lama_large 가중치가 맞지 않습니다: {bad}")
        # 가중치는 float32 로 둔다. bf16 으로 바꾸면 결과가 어두워진다 — 계산만 autocast 로 bf16
        self.net = net.eval().to(self.device)

    def to(self, device: str) -> "LamaLarge":
        self.device = device
        self.net.to(device)
        return self

    @torch.inference_mode()
    def __call__(self, img: np.ndarray, mask: np.ndarray) -> np.ndarray:
        h, w = mask.shape
        ph, pw = (-h) % 8, (-w) % 8                 # 8 의 배수로 반사 덧대기(늘이지 않는다)
        im = torch.from_numpy(np.array(img, dtype=np.uint8)).permute(2, 0, 1)[None].float().div_(255)
        m = torch.from_numpy((mask > 0).astype(np.float32))[None, None]
        if ph or pw:
            im = nn.functional.pad(im, (0, pw, 0, ph), mode="reflect")
            m = nn.functional.pad(m, (0, pw, 0, ph), mode="reflect")
        im, m = im.to(self.device), m.to(self.device)
        x = torch.cat((im * (1 - m), m), dim=1)
        if self.device.startswith("cuda") and torch.cuda.is_bf16_supported():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = self.net(x)
        else:
            out = self.net(x)
        out = out.float()[0, :, :h, :w].clamp_(0, 1).mul_(255).round_().byte().permute(1, 2, 0)
        return out.cpu().numpy()
