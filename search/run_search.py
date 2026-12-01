#!/usr/bin/env python
"""Stage 1 — offline reference-schedule search (one shard).

For every (prompt, budget) cell of this shard, find the schedule that best
preserves the same-seed full-compute output at exactly B evaluations, then roll
the winner out once more with state recording, saving only what the paper's
pipeline needs:
  results_shard{S}.json — per cell: the searched mask, its scores, search stats
  states_shard{S}.csv   — per step of the final rollout: the 6-dim state + label
  references/           — full-compute outputs (generated here if missing)
  searef_shard{S}.json  — (only with a sea_probe start) per-prompt SeaCache runs

Sharding is by prompt: shard S handles prompts[S::num_shards], walking budgets
in ascending order so each budget can warm-start from the previous one.
Every cell is resumable — finished cells are skipped on restart.

Usage:
  python search/run_search.py --config configs/flux/search.yaml --shard 0 --num-shards 8
  scripts/search_flux.sh   # all-GPU launcher
"""
import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import base_parser, load_config, save_config
from src.features import CacheController
from src.metrics import Metrics
from src.prompts import find_reference, load_prompts, prompt_filename
from src.backbones import build_backbone
from search.objectives import Objective
from search.optimizer import run_cell_search
from search.schedule import build_starts, sea_init_from_runs

STATE_COLS = ["idx", "tag", "B", "step", "b_rem", "steps_rem", "staleness", "dx_rel", "x_rel", "y"]


def _load_json(path):
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def _save_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def ensure_reference(backbone, cond, item, seed, ref_dir, steps):
    """Load the prompt's full-compute reference, generating it if missing."""
    path = find_reference(ref_dir, item["idx"], (backbone.output_ext,))
    if path is None:
        ctl = CacheController(steps, steps, schedule=[1] * steps)
        out = backbone.rollout(cond, ctl, seed)
        path = os.path.join(ref_dir, prompt_filename(item["idx"], backbone.output_ext))
        backbone.save_output(out, path)
        return out, path, True
    return backbone.load_output(path), path, False


def main():
    ap = base_parser("BAG stage 1: offline reference-schedule search")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)

    T = int(cfg.steps)
    budgets = sorted(int(b) for b in cfg.budgets)
    out_dir = cfg.output_dir
    os.makedirs(out_dir, exist_ok=True)
    ref_dir = cfg.get("reference_dir") or os.path.join(out_dir, "references")
    os.makedirs(ref_dir, exist_ok=True)
    if args.shard == 0:
        save_config(cfg, os.path.join(out_dir, "search_config.yaml"))

    items = load_prompts(cfg.prompts)[args.shard::args.num_shards]
    if cfg.get("max_prompts"):  # smoke runs
        items = items[: int(cfg.max_prompts)]

    res_path = os.path.join(out_dir, f"results_shard{args.shard}.json")
    done = _load_json(res_path)
    csv_path = os.path.join(out_dir, f"states_shard{args.shard}.csv")
    write_header = not os.path.exists(csv_path)

    probe_cfg = next((s for s in cfg.search.starts if s["type"] == "sea_probe"), None)
    sea_path = os.path.join(out_dir, f"searef_shard{args.shard}.json")
    searef = _load_json(sea_path) if probe_cfg else {}

    backbone = build_backbone(cfg)
    objective = Objective(cfg.objective, lpips_spatial=cfg.get("lpips_spatial", True),
                          frame_stride=cfg.get("objective_frame_stride", 1))
    metrics = Metrics(lpips_spatial=cfg.get("lpips_spatial", True))
    print(f"[shard {args.shard}/{args.num_shards}] {len(items)} prompts x {budgets} "
          f"| objective={cfg.objective} | {len(done)} cells done", flush=True)

    with open(csv_path, "a", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=STATE_COLS, extrasaction="ignore")
        if write_header:
            wr.writeheader()

        for item in items:
            idx, prompt, tag = item["idx"], item["prompt"], item["tag"]
            if all(f"{idx}_{B}" in done for B in budgets):
                continue
            seed = int(cfg.seed) + (idx if cfg.get("seed_per_prompt", False) else 0)
            cond = backbone.encode(prompt)
            t0 = time.time()
            ref, _, generated = ensure_reference(backbone, cond, item, seed, ref_dir, T)
            if generated:
                print(f"[s{args.shard}] idx{idx} reference generated ({time.time()-t0:.0f}s)", flush=True)

            memo, n_gen, n_calls = {}, [0], [0]

            def ev(m):
                n_calls[0] += 1
                key = tuple(int(i) for i in np.flatnonzero(m))
                if key in memo:
                    return memo[key]
                out = backbone.rollout(cond, CacheController(T, int(m.sum()), schedule=list(m)), seed)
                s = objective(out, ref, prompt)
                memo[key] = s
                n_gen[0] += 1
                return s

            sea_runs = None
            if probe_cfg is not None:
                if str(idx) not in searef:
                    runs = backbone.seacache_probe(cond, seed, probe_cfg["thresholds"], steps=T)
                    searef[str(idx)] = [{"thresh": r["thresh"], "steps": r["steps"],
                                         "steps_equiv": r["steps_equiv"],
                                         **metrics(r["video"], ref)} for r in runs]
                    _save_json(sea_path, searef)
                sea_runs = searef[str(idx)]

            prev_mask = None
            for B in budgets:
                key = f"{idx}_{B}"
                if key in done:
                    prev_mask = np.zeros(T, np.int64)
                    prev_mask[done[key]["computed_steps"]] = 1
                    continue
                tc = time.time()
                n_gen0, n_calls0 = n_gen[0], n_calls[0]
                rng = np.random.RandomState((int(cfg.get("rng_seed", 0)) + idx * 1000 + B) % 2 ** 32)
                starts = build_starts(T, B, cfg.search.starts, rng, prev_mask)
                if sea_runs is not None:
                    starts[probe_cfg.get("name", "sea")] = sea_init_from_runs(sea_runs, B, T, ev)
                mask, score, info = run_cell_search(
                    ev, T, B, starts, cfg.search, rng,
                    reference_start=cfg.search.get("burst", {}).get("reference_start"))

                # final rollout: record the per-step states along the searched schedule
                ctl = CacheController(T, B, schedule=list(mask), record=True)
                out = backbone.rollout(cond, ctl, seed)
                mets = metrics(out, ref)
                if cfg.get("save_samples", True):
                    sdir = os.path.join(out_dir, "samples", f"b{B}")
                    os.makedirs(sdir, exist_ok=True)
                    backbone.save_output(out, os.path.join(sdir, prompt_filename(idx, backbone.output_ext)))
                for row in ctl.rows:
                    wr.writerow({"idx": idx, "tag": tag, "B": B, **{
                        k: (round(v, 6) if isinstance(v, float) and np.isfinite(v) else v)
                        for k, v in row.items()}})
                fh.flush()

                done[key] = {"idx": idx, "tag": tag, "prompt": prompt, "B": B, "seed": seed,
                             "objective": cfg.objective, "score": round(score, 6),
                             "computed_steps": ctl.computed_steps, **mets, **info,
                             "n_gen": n_gen[0] - n_gen0, "n_calls": n_calls[0] - n_calls0,
                             "seconds": round(time.time() - tc, 1)}
                _save_json(res_path, done)
                prev_mask = mask
                tag_str = f"({tag[:8]})" if tag else ""
                print(f"[s{args.shard}] idx{idx:4d}{tag_str} B{B:2d} "
                      f"{cfg.objective} {score:.4f} (start {info['best_start']} "
                      f"{info['start_scores'][info['best_start']]:.4f}) "
                      f"psnr {mets['psnr']:.2f} | {done[key]['n_gen']}gen "
                      f"{done[key]['seconds']:.0f}s | {len(done)} cells", flush=True)
    print(f"DONE_SHARD_{args.shard}", flush=True)


if __name__ == "__main__":
    main()
