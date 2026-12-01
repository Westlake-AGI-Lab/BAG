"""The BAG gate: a tiny branch-and-fuse MLP, its checkpoint format, and a runner
that turns raw per-step features into a probability at inference.

Architecture (config-driven):
  * FLUX / Qwen — one trunk over all six features: 6->8->8, head 8->32->1 (449 params)
  * Wan         — one branch per signal group: budget 3->8->8 and trajectory 3->8->8,
                  fused by a 16->32->1 head                               (785 params)

Checkpoint (format "bag-gate-v1") stores everything inference needs: the gate config,
the ordered feature columns, the network state, and the z-score statistics
(mu/sd, plus the training-median used as the NaN fallback at step 0).
"""
from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn

from .config import to_dict

CKPT_FORMAT = "bag-gate-v1"


class Branch(nn.Module):
    """depth x (Linear -> ReLU -> Dropout). dropout=0 makes the Dropout a no-op."""

    def __init__(self, d_in, hidden, depth, dropout):
        super().__init__()
        layers, prev = [], d_in
        for _ in range(depth):
            layers += [nn.Linear(prev, hidden), nn.ReLU(), nn.Dropout(dropout)]
            prev = hidden
        self.net = nn.Sequential(*layers)
        self.d_out = prev

    def forward(self, x):
        return self.net(x)


class Gate(nn.Module):
    """Branches over feature groups -> concat -> MLP head -> one logit.

    gate_cfg:
      branches:                # ordered {name: {features: [...], hidden: int, depth: int}}
        all: {features: [budget_frac, budget_pressure, b_rem_frac, dx_rel, x_rel, staleness],
              hidden: 8, depth: 2}
      head_hidden: [32]
      dropout: 0.05
    """

    def __init__(self, gate_cfg):
        super().__init__()
        drop = float(gate_cfg.get("dropout", 0.0))
        self.cols, self.slices = [], OrderedDict()
        self.branches = nn.ModuleDict()
        fused = 0
        for name, br in gate_cfg["branches"].items():
            feats = list(br["features"])
            a = len(self.cols)
            self.cols += feats
            self.slices[name] = (a, len(self.cols))
            branch = Branch(len(feats), int(br.get("hidden", 8)), int(br.get("depth", 2)), drop)
            self.branches[name] = branch
            fused += branch.d_out
        layers, prev = [], fused
        for h in gate_cfg.get("head_hidden", [32]):
            layers += [nn.Linear(prev, int(h)), nn.ReLU(), nn.Dropout(drop)]
            prev = int(h)
        layers += [nn.Linear(prev, 1)]
        self.head = nn.Sequential(*layers)

    def forward(self, x):
        z = torch.cat([self.branches[n](x[:, a:b]) for n, (a, b) in self.slices.items()], -1)
        return self.head(z)

    @property
    def n_params(self):
        return sum(p.numel() for p in self.parameters())


class GateRunner:
    """Frozen gate + its normalization, callable on one raw feature dict.

    Runs on CPU by default: the net is <1K parameters, and keeping it off the GPU
    avoids a device sync inside the sampling loop.
    """

    def __init__(self, net, cols, mu, sd, med, threshold=0.5, device="cpu"):
        self.net = net.to(device).eval()
        self.cols = list(cols)
        self.mu = np.asarray(mu, np.float32)
        self.sd = np.asarray(sd, np.float32)
        self.med = np.asarray(med, np.float32)
        self.threshold = float(threshold)
        self.device = device

    def __call__(self, raw):
        vals = np.array([raw.get(c, np.nan) for c in self.cols], np.float32)
        nan = ~np.isfinite(vals)
        vals[nan] = self.med[nan]                       # step-0 fallback (training median)
        z = torch.tensor((vals - self.mu) / self.sd, device=self.device).unsqueeze(0)
        with torch.no_grad():
            return float(torch.sigmoid(self.net(z).squeeze()))


def save_checkpoint(path, net, gate_cfg, mu, sd, med, meta=None):
    torch.save({
        "format": CKPT_FORMAT,
        "gate": to_dict(gate_cfg),
        "cols": list(net.cols),
        "state": net.state_dict(),
        "mu": np.asarray(mu, np.float32),
        "sd": np.asarray(sd, np.float32),
        "med": np.asarray(med, np.float32),
        "meta": meta or {},
    }, path)


def load_checkpoint(path, threshold=None, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    assert ck.get("format") == CKPT_FORMAT, f"{path} is not a {CKPT_FORMAT} checkpoint"
    net = Gate(ck["gate"])
    net.load_state_dict(ck["state"])
    thr = threshold if threshold is not None else ck["gate"].get("threshold", 0.5)
    return GateRunner(net, ck["cols"], ck["mu"], ck["sd"], ck["med"], threshold=thr, device=device)
