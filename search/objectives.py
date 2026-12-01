"""Search objectives (stage 1 only). The search minimizes
`Objective(out, ref, prompt)`; maximizing objectives (psnr, hps) return their
negation. LPIPS/PSNR reuse the shared metric implementations in src/metrics.py,
so the search optimizes exactly what the evaluation later reports.
"""
from src.metrics import LpipsScorer, psnr, to_frames


class Objective:
    """name: lpips (minimize) | psnr (maximize) | hps (maximize, image+prompt).

    frame_stride: score LPIPS on every k-th frame during the search (videos);
    the driver re-scores the winner on all frames."""

    def __init__(self, name, device="cuda", lpips_spatial=True, frame_stride=1):
        self.name = name
        self.frame_stride = int(frame_stride)
        if name == "lpips":
            self.lpips = LpipsScorer(device, spatial=lpips_spatial)
        elif name == "hps":
            import hpsv2  # noqa: F401 — fail early if the extra is missing
            self._hpsv2 = hpsv2
        elif name != "psnr":
            raise ValueError(f"unknown objective '{name}' (lpips | psnr | hps)")

    def __call__(self, out, ref, prompt=None):
        """Lower is better (maximizing objectives are negated)."""
        if self.name == "hps":
            return -float(self._hpsv2.score(out, prompt, hps_version="v2.1")[0])
        a, b = to_frames(out), to_frames(ref)
        frames = list(range(0, len(a), self.frame_stride)) if self.frame_stride > 1 else None
        if self.name == "lpips":
            return self.lpips(a, b, frames)
        return -psnr(a if frames is None else a[frames], b if frames is None else b[frames])
