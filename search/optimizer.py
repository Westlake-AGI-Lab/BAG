"""Matched-NFE local search over cache schedules (stage 1's optimizer).

One engine, config-driven, covering both paper profiles:

  FLUX profile:       score the start pool -> simulated annealing from the top-K starts
                      -> greedy refinement.
  Wan / Qwen profile: score the start pool -> greedy refinement (with plateau stop and a
                relocate kick when a sweep stalls) -> a runner-up close to the winner
                gets a second refinement track -> if the result still does not beat
                the reference start by a margin, an annealing burst fires, followed
                by a re-polish.

Every phase has an independent evaluation budget and is switchable from the config
(`search:` block). Scores are "lower is better" (objectives negate when maximizing);
the evaluator the driver passes in is memoized, so re-visited masks are free.
"""
import numpy as np


def sa_neighbor(m, rng, moves):
    """One SA proposal. Returns a new mask or None (invalid proposal — skip).

    moves: {relocate: p1, shift: p2, shift_range: r, double: p3} — relocate one
    computed step to a random empty slot / shift one by +-1..r / two relocations.
    """
    x = m.copy()
    T = len(x)
    comp = [i for i in range(1, T) if x[i] == 1]
    holes = [i for i in range(1, T) if x[i] == 0]
    if not comp or not holes:
        return None
    r = rng.rand()
    if r < moves.get("relocate", 0.6):
        x[comp[rng.randint(len(comp))]] = 0
        x[holes[rng.randint(len(holes))]] = 1
    elif r < moves.get("relocate", 0.6) + moves.get("shift", 0.25):
        rr = int(moves.get("shift_range", 3))
        i = comp[rng.randint(len(comp))]
        j = i + rng.choice([d for d in range(-rr, rr + 1) if d != 0])
        if not (1 <= j < T) or x[j] == 1:
            return None
        x[i] = 0
        x[j] = 1
    else:
        for _ in range(2):
            comp = [i for i in range(1, T) if x[i] == 1]
            holes = [i for i in range(1, T) if x[i] == 0]
            x[comp[rng.randint(len(comp))]] = 0
            x[holes[rng.randint(len(holes))]] = 1
    return x


def anneal(ev, seeds, B, cfg, rng, best=None):
    """Simulated annealing from one or more seed masks (shared incumbent).

    seeds: [(score, mask), ...]. cfg: iters, t0, t_end, patience (on the shared
    incumbent; null disables), moves. Returns (best_mask, best_score).
    """
    bl, bm = best if best is not None else min(seeds, key=lambda z: z[0])
    bm = bm.copy()
    iters = int(cfg["iters"])
    t0, te = float(cfg["t0"]), float(cfg["t_end"])
    patience = cfg.get("patience")
    for cl, cur in [(s, m.copy()) for s, m in seeds]:
        since = 0
        for it in range(iters):
            temp = t0 * (te / t0) ** (it / max(1, iters - 1))
            cand = sa_neighbor(cur, rng, cfg.get("moves", {}))
            if cand is None or int(cand.sum()) != B:
                continue
            l = ev(cand)
            if l < cl or rng.rand() < np.exp(-(l - cl) / max(temp, 1e-9)):
                cur, cl = cand, l
            if l < bl - 1e-6:
                bl, bm, since = l, cand.copy(), 0
            else:
                since += 1
            if patience is not None and since >= patience:
                break
    return bm, bl


def refine(ev, mask, score, cfg, rng):
    """Greedy first-improvement refinement (FLUX coord-descent / Wan hill-climb).

    cfg: cap (evaluation budget), tol (required improvement), near_range (try
    moving a computed step to the +-1..near_range empty slots), near_order
    ("neg_first": -r..-1,1..r, FLUX; "pos_first": +1,-1,..., Wan), n_random
    (extra random empty targets per step), plateau (stop after this many
    consecutive non-improving evaluations; null disables), kick_on_stall (2
    random relocation attempts when a full sweep finds nothing), restart_sweep
    (re-scan from a fresh shuffle after each accepted move, Wan style).
    Returns (mask, score, evals_used)."""
    T = len(mask)
    cap, tol = int(cfg["cap"]), float(cfg["tol"])
    near, n_rand = int(cfg.get("near_range", 4)), int(cfg.get("n_random", 4))
    if cfg.get("near_order", "neg_first") == "pos_first":
        offsets = [s * k for k in range(1, near + 1) for s in (1, -1)]
    else:
        offsets = list(range(-near, 0)) + list(range(1, near + 1))
    plateau = cfg.get("plateau")
    used, since = 0, 0

    def stop():
        return used >= cap or (plateau is not None and since >= plateau)

    while not stop():
        improved = False
        comp = [i for i in range(1, T) if mask[i] == 1]
        rng.shuffle(comp)
        for i in comp:
            if stop():
                break
            empties = [j for j in range(1, T) if mask[j] == 0]
            near_t = [i + d for d in offsets if 1 <= i + d < T and mask[i + d] == 0]
            extra = (list(rng.choice(empties, min(n_rand, len(empties)), replace=False))
                     if empties and n_rand else [])
            for j in dict.fromkeys(near_t + [int(e) for e in extra]):
                t = mask.copy()
                t[i] = 0
                t[j] = 1
                l = ev(t)
                used += 1
                if l < score - tol:
                    mask, score, improved, since = t, l, True, 0
                    break
                since += 1
                if stop():
                    break
            if improved and cfg.get("restart_sweep", False):
                break
        if not improved:
            if cfg.get("kick_on_stall", False) and not stop():
                kicked = False
                for _ in range(2):
                    comp = [c for c in range(1, T) if mask[c] == 1]
                    holes = [h for h in range(1, T) if mask[h] == 0]
                    if not comp or not holes:
                        break
                    t = mask.copy()
                    t[comp[rng.randint(len(comp))]] = 0
                    t[holes[rng.randint(len(holes))]] = 1
                    l = ev(t)
                    used += 1
                    if l < score - tol:
                        mask, score, since, kicked = t, l, 0, True
                        break
                    since += 1
                if not kicked:
                    break
            else:
                break
    return mask, score, used


def run_cell_search(ev, T, B, starts, cfg, rng, reference_start=None):
    """Full search for one (prompt, budget) cell.

    starts: {name: mask} — already includes any dynamic starts the driver built.
    cfg: the config's `search:` block (sa / refine / dual_track / burst).
    reference_start: name of the start whose score gates the burst (e.g. "sea");
    falls back to the best start.
    Returns (mask, score, info dict)."""
    scored = sorted(((ev(m), k, m) for k, m in starts.items()), key=lambda z: z[0])
    info = {"start_scores": {k: round(float(l), 5) for l, k, _ in scored},
            "best_start": scored[0][1], "sa_used": False, "burst_used": False}
    ref_l = dict((k, l) for l, k, _ in scored).get(reference_start, scored[0][0])

    bl, bm = scored[0][0], scored[0][2].copy()
    sa_cfg = cfg.get("sa", {})
    if sa_cfg.get("enabled", False):
        info["sa_used"] = True
        k = int(sa_cfg.get("from_top_k", 3))
        bm, bl = anneal(ev, [(l, m) for l, _, m in scored[:k]], B, sa_cfg, rng, best=(bl, bm))

    rf_cfg = cfg["refine"]
    winner = info["best_start"]
    bm, bl, used = refine(ev, bm, bl, rf_cfg, rng)

    dt_cfg = cfg.get("dual_track", {})
    if dt_cfg.get("enabled", False) and len(scored) > 1:
        l2, n2, m2 = scored[1]
        cap = int(rf_cfg["cap"])
        if l2 - scored[0][0] < float(dt_cfg.get("margin", 0.01)) and used < cap:
            sub = dict(rf_cfg, cap=max(10, (cap - used) // int(dt_cfg.get("cap_divisor", 3))))
            m2r, l2r, _ = refine(ev, m2.copy(), l2, sub, rng)
            if l2r < bl:
                bm, bl, winner = m2r, l2r, n2
                bm, bl, _ = refine(ev, bm, bl, dict(rf_cfg, cap=max(10, cap - used)), rng)
    info["won_start"] = winner

    bu_cfg = cfg.get("burst", {})
    if bu_cfg.get("enabled", False) and bl > ref_l - float(bu_cfg.get("margin", 0.003)):
        info["burst_used"] = True
        bm, bl = anneal(ev, [(bl, bm)], B, bu_cfg, rng)
        bm, bl, _ = refine(ev, bm, bl, dict(rf_cfg, cap=int(bu_cfg.get("repolish_cap", 40))), rng)

    return bm, float(bl), info
