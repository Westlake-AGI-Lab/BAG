#!/usr/bin/env python
"""Reconstruction metrics (PSNR / SSIM / LPIPS) against the same-seed
full-compute references, plus NFE / latency aggregation. Reads saved outputs
only — the diffusion pipeline is never loaded.

  python inference/evaluate.py --config configs/flux/inference.yaml \
      --results outputs/flux_drawbench/b13 --references outputs/flux_drawbench/b50

References must come from the same machine as the results (outputs are only
reproducible within one machine). Writes metrics.json (per-prompt + summary)
into the results directory.
"""
import glob
import json
import os
import re
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import base_parser, load_config
from src.metrics import Metrics
from src.prompts import find_reference
from src.backbones import output_io


def main():
    ap = base_parser("BAG evaluation: reconstruction vs full compute")
    ap.add_argument("--results", required=True, help="directory of generated outputs")
    ap.add_argument("--references", required=True, help="directory of full-compute outputs")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                    help="device for LPIPS (cuda | cpu)")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)

    ext, load = output_io(cfg.backbone)
    metrics = Metrics(device=args.device, lpips_spatial=cfg.get("lpips_spatial", True))
    files = sorted(glob.glob(os.path.join(args.results, f"*.{ext}")))
    if not files:
        raise FileNotFoundError(f"no *.{ext} in {args.results}")

    per, missing = {}, []
    for f in files:
        m = re.match(r"(\d+)", os.path.basename(f))
        if not m:
            continue
        idx = int(m.group(1))
        if str(idx) in per:
            raise RuntimeError(f"duplicate result file for idx {idx}")
        ref_path = find_reference(args.references, idx, (ext,))
        if ref_path is None:
            missing.append(idx)
            continue
        per[str(idx)] = metrics(load(f), load(ref_path))
        if len(per) % 20 == 0:
            print(f"{len(per)}/{len(files)} scored", flush=True)
    if missing:
        raise FileNotFoundError(f"missing references in {args.references} for idx {missing}")
    if not per:
        raise FileNotFoundError(f"no matching references found in {args.references}")

    summary = {k: {"mean": round(float(np.mean([v[k] for v in per.values()])), 6),
                   "std": round(float(np.std([v[k] for v in per.values()])), 6)}
               for k in ("psnr", "ssim", "lpips")}
    # NFE / latency from the generation-time schedule records, if present
    sched = {}
    for f in glob.glob(os.path.join(os.path.dirname(args.results.rstrip("/")),
                                    f"schedules_{os.path.basename(args.results.rstrip('/'))}_shard*.json")):
        with open(f) as fh:
            sched.update(json.load(fh))
    if sched:
        if set(sched) != set(per):
            raise RuntimeError(f"schedule/result idx mismatch: {len(sched)} scheduled vs {len(per)} scored")
        summary["nfe_mean"] = round(float(np.mean([v["n_compute"] for v in sched.values()])), 3)
        lat = [v["denoise_s"] for v in sched.values() if np.isfinite(v.get("denoise_s", float("nan")))]
        if lat:
            summary["denoise_s_mean"] = round(float(np.mean(lat)), 3)
            summary["denoise_s_median"] = round(float(np.median(lat)), 3)

    out = os.path.join(args.results, "metrics.json")
    with open(out, "w") as f:
        json.dump({"summary": summary, "n": len(per), "per_prompt": per}, f, indent=1)
    print(json.dumps(summary, indent=1))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
