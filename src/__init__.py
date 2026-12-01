"""BAG: Budget-Aware Gating for diffusion caching — shared core.

Everything the three stages (search/, train/, inference/) have in common:
the 6-dim state and the budget-exact compute-or-reuse decision (features.py),
the gate network and checkpoint I/O (gate.py), reconstruction metrics
(metrics.py), config and prompt loading, and the backbone forward patches
(backbones/). Search-only code (start pools, objectives, the optimizer)
lives in search/ instead.
"""

__version__ = "1.0.0"
