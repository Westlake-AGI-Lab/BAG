#!/usr/bin/env python
"""Stage 3 — budget-exact generation with the trained gate.

The gate decides compute-or-reuse at every step under the budget-exact rules
(Alg. 2): step 0 always computes, a run with as many steps left as budget
computes them all, an exhausted budget only reuses — realized NFE == B exactly.

Single prompt:
  python inference/generate.py --config configs/flux/inference.yaml \
      --prompt "a photo of an astronaut riding a horse" --budget 13
Prompt file (sharded across GPUs by scripts/generate_*.sh):
  python inference/generate.py --config configs/flux/inference.yaml \
      --budget 13 --shard 0 --num-shards 4

Per shard, a schedules_b{B}_shard{S}.json records each prompt's realized
computed steps, NFE, and cuda-synced denoise seconds.
"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import base_parser, load_config
from src.features import CacheController
from src.gate import load_checkpoint
from src.prompts import load_prompts, prompt_filename
from src.backbones import build_backbone


def _check_rollout(ctl, T, B, enforce):
    """Fail fast if the backbone did not run the expected forward schedule."""
    if len(ctl.realized) != T:
        raise RuntimeError(f"rollout ran {len(ctl.realized)}/{T} steps")
    if not math.isfinite(ctl.denoise_s):
        raise RuntimeError("rollout timer did not close (denoise_s is not finite)")
    if enforce and ctl.n_compute != B:
        raise RuntimeError(f"realized NFE {ctl.n_compute} != budget {B}")


def main():
    ap = base_parser("BAG stage 3: budget-exact generation")
    ap.add_argument("--budget", type=int, default=None, help="NFE budget B (default: config)")
    ap.add_argument("--prompt", default=None, help="generate for this one prompt")
    ap.add_argument("--output", default=None, help="output file for --prompt mode")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)

    T = int(cfg.steps)
    B = int(cfg.budget) if args.budget is None else int(args.budget)
    gate = load_checkpoint(cfg.checkpoint, threshold=cfg.get("threshold"))
    backbone = build_backbone(cfg)
    enforce = bool(cfg.get("enforce_budget", True))
    save_tensor = bool(cfg.get("save_tensor", True))
    gen_kw = dict(cfg.get("generation") or {})  # e.g. height/width/guidance_scale overrides

    def run(prompt, seed):
        ctl = CacheController(T, B, gate=gate, enforce_budget=enforce, record=False)
        out = backbone.rollout(backbone.encode(prompt), ctl, seed, **gen_kw)
        _check_rollout(ctl, T, B, enforce)
        return out, ctl

    if args.prompt is not None:
        out, ctl = run(args.prompt, int(cfg.seed))
        path = args.output or f"bag_b{B}.{backbone.output_ext}"
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        backbone.save_output(out, path)
        print(f"saved {path} | NFE {ctl.n_compute}/{T} steps, computed {ctl.computed_steps}, "
              f"denoise {ctl.denoise_s:.2f}s")
        return

    items = load_prompts(cfg.prompts)[args.shard::args.num_shards]
    out_dir = os.path.join(cfg.output_dir, f"b{B}")
    os.makedirs(out_dir, exist_ok=True)
    sched_path = os.path.join(cfg.output_dir, f"schedules_b{B}_shard{args.shard}.json")
    if os.path.exists(sched_path):
        with open(sched_path) as f:
            schedules = json.load(f)
    else:
        schedules = {}
    run_cfg = {"backbone": cfg.backbone, "steps": T, "budget": B, "seed": int(cfg.seed),
               "seed_per_prompt": bool(cfg.get("seed_per_prompt", False)),
               "checkpoint": os.path.basename(cfg.checkpoint),
               "prompts": os.path.basename(cfg.prompts),
               "threshold": gate.threshold, "enforce_budget": enforce, "generation": gen_kw}
    cfg_path = os.path.join(out_dir, "run_config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            prev_cfg = json.load(f)
        if prev_cfg != run_cfg:
            raise RuntimeError(f"{out_dir} has outputs from a different config; use a new output_dir")
    else:
        if schedules:
            raise RuntimeError(f"{out_dir} has schedules without run_config.json; use a new output_dir")
        tmp_cfg = f"{cfg_path}.s{args.shard}.tmp"
        with open(tmp_cfg, "w") as f:
            json.dump(run_cfg, f, indent=1, sort_keys=True)
        os.replace(tmp_cfg, cfg_path)
    for n, item in enumerate(items):
        idx = item["idx"]
        path = os.path.join(out_dir, prompt_filename(idx, backbone.output_ext))
        done = os.path.exists(path) or (backbone.output_ext == "pt" and not save_tensor)
        if str(idx) in schedules and done:
            continue
        seed = int(cfg.seed) + (idx if cfg.get("seed_per_prompt", False) else 0)
        out, ctl = run(item["prompt"], seed)
        backbone.save_output(out, path)
        schedules[str(idx)] = {"computed_steps": ctl.computed_steps, "n_compute": ctl.n_compute,
                               "denoise_s": round(ctl.denoise_s, 3)}
        tmp = sched_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(schedules, f)
        os.replace(tmp, sched_path)
        if n % 10 == 0:
            print(f"[b{B} s{args.shard}] {n + 1}/{len(items)} idx{idx} "
                  f"NFE {ctl.n_compute}/{B}", flush=True)
    print(f"[b{B} s{args.shard}] DONE {len(items)} prompts", flush=True)


if __name__ == "__main__":
    main()
