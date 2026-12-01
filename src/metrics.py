"""Reconstruction metrics (PSNR / SSIM / LPIPS), matching the implementations
behind the paper numbers:
  * images (FLUX, Qwen): per-image PSNR on [0,1], cv2 Gaussian-window SSIM per channel,
    LPIPS(alex, spatial map mean);
  * videos (Wan): whole-video PSNR, skimage SSIM on every `ssim_stride`-th frame,
    LPIPS(alex) averaged over frames.

Outputs/references are either a PIL.Image or a (C, F, H, W) float video tensor
in [-1, 1] (the Wan convention); both are normalized to (F, 3, H, W) in [0, 1].
Used by the search (scoring rollouts) and by inference/evaluate.py.
"""
import math

import numpy as np
import torch


def to_frames(x):
    """PIL.Image or (C,F,H,W) [-1,1] tensor -> (F,3,H,W) float tensor in [0,1]."""
    if torch.is_tensor(x):
        if x.ndim != 4:
            raise ValueError(f"expected (C,F,H,W) video tensor, got shape {tuple(x.shape)}")
        return ((x.detach().float().permute(1, 0, 2, 3) + 1) / 2).clamp(0, 1).cpu()
    arr = np.array(x.convert("RGB")).astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


class LpipsScorer:
    def __init__(self, device="cuda", spatial=True):
        import lpips
        self.net = lpips.LPIPS(net="alex", spatial=spatial).to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, a, b, frames=None):
        """Mean LPIPS over frames (a, b: (F,3,H,W) in [0,1]); `frames` subselects."""
        if frames is not None:
            a, b = a[frames], b[frames]
        vals = []
        for i in range(0, len(a), 8):
            x = (a[i:i + 8] * 2 - 1).to(self.device)
            y = (b[i:i + 8] * 2 - 1).to(self.device)
            vals.append(self.net(x, y).flatten())
        return float(torch.cat(vals).mean())


def psnr(a, b):
    """PSNR over the whole clip on [0,1] (single frame -> the image PSNR)."""
    mse = float(((a - b) ** 2).mean())
    if mse < 1e-10:
        return 100.0
    return 20 * math.log10(1 / math.sqrt(mse))


def ssim_image(a, b):
    """cv2 Gaussian-window SSIM, per channel then averaged ((3,H,W) in [0,1])."""
    import cv2
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())

    def one(x, y):
        mu1 = cv2.filter2D(x, -1, window)[5:-5, 5:-5]
        mu2 = cv2.filter2D(y, -1, window)[5:-5, 5:-5]
        s1 = cv2.filter2D(x ** 2, -1, window)[5:-5, 5:-5] - mu1 ** 2
        s2 = cv2.filter2D(y ** 2, -1, window)[5:-5, 5:-5] - mu2 ** 2
        s12 = cv2.filter2D(x * y, -1, window)[5:-5, 5:-5] - mu1 * mu2
        return float((((2 * mu1 * mu2 + C1) * (2 * s12 + C2))
                      / ((mu1 ** 2 + mu2 ** 2 + C1) * (s1 + s2 + C2))).mean())

    xa, xb = a.numpy().astype(np.float64), b.numpy().astype(np.float64)
    return float(np.mean([one(xa[c], xb[c]) for c in range(xa.shape[0])]))


def ssim_video(a, b, stride=4):
    """skimage SSIM on every stride-th frame, (F,3,H,W) in [0,1] scored at 255-scale."""
    from skimage.metrics import structural_similarity as ssim_fn
    x = (a.permute(0, 2, 3, 1).numpy() * 255.0)
    y = (b.permute(0, 2, 3, 1).numpy() * 255.0)
    return float(np.mean([ssim_fn(x[i], y[i], channel_axis=2, data_range=255)
                          for i in range(0, x.shape[0], stride)]))


class Metrics:
    """Full PSNR/SSIM/LPIPS report for a finished rollout / saved output."""

    def __init__(self, device="cuda", lpips_spatial=True, ssim_stride=4):
        self.lpips = LpipsScorer(device, spatial=lpips_spatial)
        self.ssim_stride = ssim_stride

    def __call__(self, out, ref):
        a, b = to_frames(out), to_frames(ref)
        if len(a) == 1:
            ss = ssim_image(a[0], b[0])
        else:
            ss = ssim_video(a, b, self.ssim_stride)
        return {"psnr": round(psnr(a, b), 4), "ssim": round(ss, 6),
                "lpips": round(self.lpips(a, b), 6)}
