"""Prompt-list loading. Two formats:
  .json — [{"idx": int, "prompt": str, "tag": str (optional)}, ...]
  .txt  — one prompt per line; idx = line number, tag = ""
`idx` names the reference/output files ({idx:04d}.png / .pt) and, when
`seed_per_prompt` is on, offsets the seed (Wan protocol: seed = base + idx).
"""
import glob
import json
import os


def load_prompts(path):
    if path.endswith(".json"):
        with open(path) as f:
            items = json.load(f)
        return [{"idx": int(it["idx"]), "prompt": it["prompt"], "tag": it.get("tag", "")}
                for it in items]
    with open(path) as f:
        lines = [l.strip() for l in f]
    return [{"idx": i, "prompt": p, "tag": ""} for i, p in enumerate(lines) if p]


def prompt_filename(idx, ext):
    return f"{idx:04d}.{ext}"


def find_reference(ref_dir, idx, exts=("png", "pt", "mp4")):
    """Existing reference file for a prompt idx: `{idx:04d}.{ext}`, or any
    `{idx:04d}_*.{ext}` (suffixed naming schemes). Returns a path or None."""
    for ext in exts:
        exact = os.path.join(ref_dir, prompt_filename(idx, ext))
        if os.path.exists(exact):
            return exact
        hits = sorted(glob.glob(os.path.join(ref_dir, f"{idx:04d}_*.{ext}")))
        if hits:
            return hits[0]
    return None
