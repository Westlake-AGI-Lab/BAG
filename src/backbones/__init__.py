"""Backbone registry. A backbone wraps one diffusion pipeline and exposes:

  encode(prompt)                          -> reusable conditioning (text encoders run once)
  rollout(cond, controller, seed, ...)    -> the sample (PIL image / (C,F,H,W) video tensor),
                                             with compute/reuse driven by the CacheController
  save_output(out, path) / load_output(path)
  output_ext                              -> reference/result file extension

The forward patch is shared by all three stages: the search replays masks through it,
the final recording rollout logs the 6-dim states through it, and deployment runs the
gate through it — so training features and inference features match by construction.
"""


def build_backbone(cfg, device="cuda"):
    name = cfg["backbone"]
    if name == "flux":
        from .flux import FluxBackbone
        return FluxBackbone(cfg, device)
    if name == "wan":
        from .wan import WanBackbone
        return WanBackbone(cfg, device)
    if name == "qwen":
        from .qwen import QwenBackbone
        return QwenBackbone(cfg, device)
    raise ValueError(f"unknown backbone '{name}' (flux | wan | qwen)")


def output_io(name):
    """(output_ext, load_fn) for a backbone's saved outputs, WITHOUT loading the
    diffusion pipeline — for metrics/evaluation code that only reads files."""
    if name in ("flux", "qwen"):
        from PIL import Image
        return "png", lambda p: Image.open(p).convert("RGB")
    if name == "wan":
        import torch
        return "pt", lambda p: torch.load(p, map_location="cpu", weights_only=True).float()
    raise ValueError(f"unknown backbone '{name}' (flux | wan | qwen)")
