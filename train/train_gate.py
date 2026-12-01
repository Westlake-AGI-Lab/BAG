#!/usr/bin/env python
"""Stage 2 — distill the searched schedules into the gate (~1 min on one GPU).

Reads the per-step states recorded along the search's final rollouts
(outputs/*/states_shard*.csv), derives the three budget features from the raw
counters, z-scores with training-prompt statistics, and fits the gate by
class-balanced BCE.
Two validation modes:
  val_split > 0 — prompt-level held-out split, early stop on val AUC (FLUX / Qwen)
  val_split = 0 — train on all prompts for a fixed number of epochs (Wan)

Usage: python train/train_gate.py --config configs/flux/train.yaml
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import base_parser, load_config
from src.gate import Gate, save_checkpoint

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def load_bank(patterns, steps):
    """Load + dedup the state bank; derive the budget features."""
    files = sorted(sum((glob.glob(p) for p in patterns), []))
    if not files:
        raise FileNotFoundError(f"no state files match {patterns} — run the search first")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    for c in df.columns:
        if c != "tag":
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.drop_duplicates(subset=["idx", "B", "step"], keep="last")
    df = df[df.step > 0].reset_index(drop=True)  # step 0 is forced, never a decision
    df["budget_frac"] = df.B / steps
    df["budget_pressure"] = df.b_rem / df.steps_rem.clip(lower=1)
    df["b_rem_frac"] = df.b_rem / df.B
    return df


def main():
    args = base_parser("BAG stage 2: gate distillation").parse_args()
    cfg = load_config(args.config, args.overrides)
    torch.manual_seed(int(cfg.get("train_seed", 0)))

    net = Gate(cfg.gate)
    cols = net.cols
    df = load_bank(cfg.states, int(cfg.steps))
    print(f"bank: {len(df)} rows, {df.idx.nunique()} prompts, budgets {sorted(df.B.unique())}, "
          f"pos-rate {df.y.mean():.3f} | gate {net.n_params} params, cols {cols}", flush=True)

    rows = np.arange(len(df))
    val_split = float(cfg.get("val_split", 0.2))
    if val_split > 0:  # prompt-level split
        if df.idx.nunique() < 2:
            raise ValueError("need at least 2 prompts for val_split > 0 (use --set val_split=0)")
        from sklearn.model_selection import GroupShuffleSplit
        tr, va = next(GroupShuffleSplit(1, test_size=val_split,
                                        random_state=int(cfg.get("split_seed", 0)))
                      .split(rows, groups=df.idx))
        print(f"split: {len(tr)} train rows ({len(set(df.idx.values[tr]))} prompts) "
              f"/ {len(va)} val rows ({len(set(df.idx.values[va]))} prompts)", flush=True)
    else:
        tr, va = rows, None

    med = df.iloc[tr][cols].median()
    mu = df.iloc[tr][cols].fillna(med).mean()
    sd = df.iloc[tr][cols].fillna(med).std() + 1e-9

    def feat(r):
        return torch.tensor(((df.iloc[r][cols].fillna(med) - mu) / sd).values.astype(np.float32),
                            device=DEV)

    y = df.y.values.astype(np.float32)
    Xtr, Ytr = feat(tr), torch.tensor(y[tr], device=DEV)
    pw = float((y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1))
    lf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, device=DEV))
    opt = torch.optim.AdamW(net.to(DEV).parameters(), lr=float(cfg.get("lr", 1e-3)),
                            weight_decay=float(cfg.get("weight_decay", 0.0)))
    bs, epochs = int(cfg.get("batch_size", 8192)), int(cfg.get("epochs", 300))
    patience = int(cfg.get("patience", 30))

    from sklearn.metrics import roc_auc_score
    if va is not None:
        Xva, yva = feat(va), y[va]
    best, best_state, best_ep, bad = -1.0, None, 0, 0
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xtr), device=DEV)
        for i in range(0, len(Xtr), bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            lf(net(Xtr[b]).squeeze(-1), Ytr[b]).backward()
            opt.step()
        if va is None:
            continue
        net.eval()
        with torch.no_grad():
            auc = roc_auc_score(yva, torch.sigmoid(net(Xva).squeeze(-1)).cpu().numpy())
        if auc > best + 1e-4:
            best, best_state, best_ep, bad = auc, \
                {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, ep, 0
        else:
            bad += 1
            if bad >= patience:
                print(f"early stop at epoch {ep} (best val AUC {best:.4f} @ep{best_ep})", flush=True)
                break
    if va is not None and best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        train_auc = None
        try:
            train_auc = float(roc_auc_score(y[tr], torch.sigmoid(net(Xtr).squeeze(-1)).cpu().numpy()))
        except Exception:
            pass

    out = cfg.checkpoint
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    gate_cfg = dict(cfg.gate)
    gate_cfg["threshold"] = float(cfg.get("threshold", 0.5))
    save_checkpoint(out, net.cpu(), gate_cfg,
                    mu[cols].values, sd[cols].values, med[cols].values,
                    meta={"backbone": cfg.get("backbone", ""), "steps": int(cfg.steps),
                          "n_rows": len(df), "n_prompts": int(df.idx.nunique()),
                          "budgets": [int(b) for b in sorted(df.B.unique())],
                          "val_auc": None if va is None else float(best),
                          "train_auc": train_auc, "pos_weight": pw})
    tail = (f"val AUC {best:.4f} @ep{best_ep}" if va is not None
            else f"train AUC {train_auc:.4f}" if train_auc is not None else "train AUC n/a")
    print(f"saved {out} ({net.n_params} params) | {tail}", flush=True)


if __name__ == "__main__":
    main()
