"""Cache-schedule (binary mask) utilities: start-pool generators, budget repair,
and warm-start growth. A schedule is a length-T 0/1 numpy array, step 0 always 1.

The search config lists its start pool as `starts: [{type: ..., ...}, ...]`; every
generator here is one `type`. The paper's FLUX pool is
  fixed_steps(warm_prior) + fixed_steps(seacache_typical) + front + uniform +
  decay(tau=2,3,4) + ushape + random x2 + warm_prev(even fill)
and the Wan / Qwen pool is
  sea_probe + warmup(B/2) + warmup(2B/3) + uniform + warm_prev(random fill, else warmup(5)).
"""
import numpy as np


def mk(steps, T):
    """Mask from a list of step indices; step 0 always computed."""
    m = np.zeros(T, dtype=np.int64)
    for s in steps:
        if 0 <= int(s) < T:
            m[int(s)] = 1
    m[0] = 1
    return m


def repair_budget(m, B, rng, mode="random"):
    """Adjust a mask to exactly B computed steps (step 0 pinned).

    random : drop/add uniformly random steps (paper's FLUX search)
    gap    : shape-preserving — drop from the tightest gap, add at the widest
             gap's midpoint (used by the HPS-objective variant)
    """
    m = m.copy()
    m[0] = 1
    if mode == "gap":
        while int(m.sum()) > B:
            c = np.flatnonzero(m)
            i = int(np.argmin(np.diff(c))) + 1  # right end of the tightest gap; never step 0
            m[c[i]] = 0
        while int(m.sum()) < B:
            c = np.flatnonzero(m)
            gaps = np.diff(np.append(c, len(m)))
            j = int(np.argmax(gaps))
            m[c[j] + int(gaps[j]) // 2] = 1
        return m
    T = len(m)
    comp = [i for i in range(1, T) if m[i] == 1]
    while len(comp) > B - 1:
        m[comp.pop(rng.randint(len(comp)))] = 0
    empties = [i for i in range(1, T) if m[i] == 0]
    while int(m.sum()) < B:
        m[empties.pop(rng.randint(len(empties)))] = 1
    return m


def grow_even(prev, B, rng):
    """Warm start for the next budget: insert the extra computes evenly over the
    empty slots of the previous budget's best mask (paper's FLUX ladder)."""
    m = prev.copy()
    empties = [i for i in range(1, len(m)) if m[i] == 0]
    need = B - int(m.sum())
    if need > 0 and empties:
        add = np.round(np.linspace(0, len(empties) - 1, min(need, len(empties)))).astype(int)
        for j in sorted(set(add.tolist())):
            m[empties[j]] = 1
    return repair_budget(m, B, rng, mode="random")


def grow_random(prev, B, rng):
    """Warm start, Wan style: insert the extra computes at random empty slots."""
    m = prev.copy()
    holes = [h for h in range(1, len(m)) if m[h] == 0]
    need = B - int(m.sum())
    if need > 0:
        for j in rng.choice(len(holes), size=min(need, len(holes)), replace=False):
            m[holes[int(j)]] = 1
    return repair_budget(m, B, rng, mode="random")


# ----------------------------------------------------------------- start generators
def start_front(T, B, rng, **kw):
    return mk(range(B), T)


def start_uniform(T, B, rng, **kw):
    m = mk(np.round(np.linspace(0, T - 1, B)).astype(int), T)
    return repair_budget(m, B, rng, mode="random")  # rounding collisions


def start_decay(T, B, rng, tau=3.0, **kw):
    """Exponential-gap walk: dense early, sparse late."""
    s, pos = [0], 0.0
    while len(s) < B:
        pos += 1 + rng.exponential(tau)
        if pos >= T:
            break
        s.append(int(round(pos)))
    return repair_budget(mk(s, T), B, rng, mode="random")


def start_ushape(T, B, rng, **kw):
    h = B // 2
    return repair_budget(mk(list(range(h)) + list(range(T - (B - h), T)), T), B, rng, mode="random")


def start_random(T, B, rng, **kw):
    return repair_budget(mk([0] + list(rng.choice(range(1, T), B - 1, replace=False)), T),
                         B, rng, mode="random")


def start_fixed_steps(T, B, rng, steps=(), **kw):
    """A named seed schedule given explicitly in the config (e.g. a typical
    SeaCache schedule), adjusted to exactly B."""
    return repair_budget(mk(steps, T), B, rng, mode="random")


def start_warmup(T, B, rng, k=5, k_frac=None, **kw):
    """K consecutive warmup computes + a tapered tail ending at the last step
    (Wan's warmup family; K = k, or k_frac * B when k_frac is given)."""
    K = int(round(k_frac * B)) if k_frac is not None else int(k)
    K = max(1, min(K, B))
    m = np.zeros(T, dtype=np.int64)
    m[:K] = 1
    rest = B - K
    if rest > 0:
        gaps = np.linspace(1.0, 2.5, rest)
        pos = K - 1 + np.cumsum(gaps / gaps.sum() * (T - K))
        for p in pos:
            m[min(int(round(p)), T - 1)] = 1
        i = T - 1
        while m.sum() < B:  # fix rounding collisions from the tail
            if not m[i]:
                m[i] = 1
            i -= 1
    return m


STATIC_STARTS = {
    "front": start_front,
    "uniform": start_uniform,
    "decay": start_decay,
    "ushape": start_ushape,
    "random": start_random,
    "fixed_steps": start_fixed_steps,
    "warmup": start_warmup,
}


def build_starts(T, B, start_cfgs, rng, prev_mask=None):
    """Instantiate the config's start pool. Returns {name: mask}.

    Dynamic starts (sea_probe / any type needing rollouts) are NOT built here —
    the search driver adds them, since they need the evaluator. `warm_prev`
    entries are skipped when there is no previous-budget mask (their `fallback`
    entry, if any, is built instead)."""
    out = {}
    for sc in start_cfgs:
        typ = sc["type"]
        name = sc.get("name", typ)
        if typ == "sea_probe":
            continue  # handled by the driver (needs rollouts)
        if typ == "warm_prev":
            if prev_mask is not None and int(prev_mask.sum()) < B:
                grow = grow_random if sc.get("fill", "even") == "random" else grow_even
                out[name] = grow(prev_mask, B, rng)
            elif "fallback" in sc:
                fb = dict(sc["fallback"])
                fb_name = fb.pop("name", fb["type"])
                out[fb_name] = STATIC_STARTS[fb.pop("type")](T, B, rng, **fb)
            continue
        kw = {k: v for k, v in sc.items() if k not in ("type", "name", "repeat")}
        for r in range(int(sc.get("repeat", 1))):
            out[f"{name}{r}" if sc.get("repeat", 1) > 1 else name] = \
                STATIC_STARTS[typ](T, B, rng, **kw)
    return {k: m for k, m in out.items() if int(m.sum()) == B}


def sea_init_from_runs(sea_runs, B, T, ev):
    """The prompt's OWN realized SeaCache schedule, adjusted to exactly B:
    nearest run with >= B computes, greedily trimmed with the evaluator (or the
    largest run greedily grown when none reaches B). Wan / Qwen search's `sea` start."""
    cand = [s for s in sea_runs if len(s["steps"]) >= B]
    if cand:
        s = min(cand, key=lambda z: len(z["steps"]))
        m = mk(s["steps"], T)
        while m.sum() > B:
            pos = np.flatnonzero(m)
            # drop from the densest region first (smallest span between left & right neighbors)
            span = {int(pos[i]): int((pos[i + 1] if i + 1 < len(pos) else T) - pos[i - 1])
                    for i in range(1, len(pos))}
            dens = sorted(span, key=span.__getitem__)
            best = None
            for c in dens[:4]:
                t = m.copy()
                t[c] = 0
                l = ev(t)
                if best is None or l < best[0]:
                    best = (l, c)
            m[best[1]] = 0
        return m
    s = max(sea_runs, key=lambda z: len(z["steps"]))
    m = mk(s["steps"], T)
    while m.sum() < B:
        comp = np.where(m)[0]
        gaps = sorted(zip(np.diff(np.append(comp, T)), comp), reverse=True)[:4]
        best = None
        for gap, c in gaps:
            if gap < 2:
                continue
            mid = c + int(gap) // 2
            t = m.copy()
            t[mid] = 1
            l = ev(t)
            if best is None or l < best[0]:
                best = (l, mid)
        m[best[1]] = 1
    return m
