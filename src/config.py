"""Minimal YAML config loader with attribute access and CLI dot-overrides.

Usage:
    cfg = load_config("configs/flux/search.yaml", overrides=["search.sa.iters=100", "budgets=[9,13]"])
    cfg.search.sa.iters            # 100
    cfg.get("save_samples", True)  # dict-style access with default
"""
import argparse
import copy
import os

import yaml


class Config(dict):
    """dict with recursive attribute access: cfg.a.b.c == cfg["a"]["b"]["c"]."""

    def __getattr__(self, k):
        try:
            v = self[k]
        except KeyError as e:
            raise AttributeError(f"config has no key '{k}'") from e
        return Config(v) if isinstance(v, dict) and not isinstance(v, Config) else v

    __setattr__ = dict.__setitem__

    def get(self, k, default=None):
        v = super().get(k, default)
        return Config(v) if isinstance(v, dict) and not isinstance(v, Config) else v


def _set_dotted(d, key, value):
    parts = key.split(".")
    for p in parts[:-1]:
        d = d.setdefault(p, {})
    d[parts[-1]] = yaml.safe_load(value)  # parse numbers/bools/lists like YAML would


def load_config(path, overrides=None):
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    for ov in overrides or []:
        if "=" not in ov:
            raise ValueError(f"override '{ov}' is not of the form key.sub=value")
        k, v = ov.split("=", 1)
        _set_dotted(cfg, k.strip(), v)
    return Config(cfg)


def to_dict(obj):
    if isinstance(obj, dict):
        return {k: to_dict(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_dict(v) for v in obj]
    return copy.deepcopy(obj)


def save_config(cfg, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(to_dict(cfg), f, sort_keys=False)


def base_parser(description):
    """Shared CLI: --config plus repeatable --set key.sub=value overrides."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", required=True, help="path to a YAML config")
    p.add_argument("--set", dest="overrides", action="append", default=[],
                   metavar="KEY=VALUE", help="override a config entry, e.g. --set search.sa.iters=100")
    return p
