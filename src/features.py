"""The BAG state and the compute-or-reuse decision — one implementation for every stage.

The gate reads six scalars at step t (Eq. 3 of the paper):
  budget state      budget_frac     = B / T
                    budget_pressure = (B - c) / (T - t)
                    b_rem_frac      = (B - c) / B
  trajectory state  staleness       = t - t_last                    (steps since last compute)
                    dx_rel          = |x_t - x_last| / |x_last|     (drift since last compute)
                    x_rel           = |x_t - x_{t-1}| / |x_{t-1}|   (step-to-step change)

where x_t is the backbone's token tensor at step t and t_last the last computed step.
The CacheController tracks this state across one sampling run and produces the decision,
either from a fixed schedule (offline search) or from the gate under the budget-exact
rules (deployment). Both the search's final recording rollout and deployment go through
the same code path, so the distillation examples match what the gate sees at inference.
"""
EPS = 1e-12

# canonical feature names; per-backbone column ORDER comes from the gate config
BUDGET_FEATURES = ("budget_frac", "budget_pressure", "b_rem_frac")
TRAJECTORY_FEATURES = ("staleness", "dx_rel", "x_rel")


class CacheController:
    """Per-run cache bookkeeping + the compute-or-reuse decision.

    Exactly one of `schedule` / `gate` must be given:
      schedule : 0/1 list of length num_steps — offline search replay
      gate     : GateRunner (src.gate) — deployment under the budget-exact rules
    """

    def __init__(self, num_steps, budget, schedule=None, gate=None,
                 enforce_budget=True, record=False):
        assert (schedule is None) != (gate is None), "give exactly one of schedule / gate"
        if schedule is not None:
            assert len(schedule) == num_steps, "schedule length must equal num_steps"
        self.T = num_steps
        self.B = int(budget)
        self.schedule = list(schedule) if schedule is not None else None
        self.gate = gate
        self.enforce_budget = enforce_budget
        self.record = record
        # run state
        self.computes_used = 0
        self.last_compute_step = 0
        self.prev_x = None          # x at the previous step
        self.x_last_compute = None  # x at the last computed step
        self.realized = []          # per-step decisions
        self.rows = []              # per-step feature records (record=True)
        self.denoise_s = float("nan")  # set by the backbone (cuda-synced denoise time)

    # ------------------------------------------------------------------ features
    def features(self, x, step):
        """Raw (un-normalized) 6-dim state at `step`, computed BEFORE the decision.

        x: the backbone's token tensor for this step (any float tensor; only norms are
        taken). At step 0 the two drift features are NaN (no anchor yet); the gate
        runner falls back to its training-median for NaN entries, and step 0 is forced
        to compute anyway.
        """
        x_src = x
        x = x.detach().float()
        if x.data_ptr() == x_src.data_ptr():
            x = x.clone()  # keep our snapshot safe from in-place ops in the forward
        if self.x_last_compute is not None:
            dx_rel = float((x - self.x_last_compute).norm() / (self.x_last_compute.norm() + EPS))
        else:
            dx_rel = float("nan")
        if self.prev_x is not None:
            x_rel = float((x - self.prev_x).norm() / (self.prev_x.norm() + EPS))
        else:
            x_rel = float("nan")
        b_rem = self.B - self.computes_used
        steps_rem = self.T - step
        raw = {
            "budget_frac": self.B / self.T,
            "budget_pressure": b_rem / max(steps_rem, 1),
            "b_rem_frac": b_rem / self.B,
            "staleness": float(step - self.last_compute_step),
            "dx_rel": dx_rel,
            "x_rel": x_rel,
            # bookkeeping columns (raw integers; budget features re-derivable from them)
            "b_rem": b_rem,
            "steps_rem": steps_rem,
        }
        return raw, x

    # ------------------------------------------------------------------ decision
    def decide(self, x, step, have_cache=None):
        """One decision for step `step`. Updates all internal state; returns bool."""
        if have_cache is None:
            have_cache = self.computes_used > 0
        if self.schedule is not None and not self.record:
            # fast replay path (search rollouts): no feature computation at all
            compute = bool(self.schedule[step]) or (not have_cache) or step == 0
            self.realized.append(bool(compute))
            if compute:
                self.computes_used += 1
                self.last_compute_step = step
            return compute
        raw, x = self.features(x, step)

        if self.schedule is not None:
            # offline replay: the mask decides; steps without a cache must compute
            compute = bool(self.schedule[step]) or (not have_cache) or step == 0
        elif not self.enforce_budget:
            # guard-off ablation: gate alone, realized NFE may drift off B
            compute = True if step == 0 else self.gate(raw) > self.gate.threshold
        else:
            # budget-exact rules (Alg. 2): forced endpoints, gate decides in between
            b_rem, steps_rem = raw["b_rem"], raw["steps_rem"]
            if step == 0 or b_rem >= steps_rem:
                compute = True                      # spend the remainder
            elif b_rem <= 0:
                compute = False                     # budget exhausted
            else:
                compute = self.gate(raw) > self.gate.threshold

        if self.record:
            self.rows.append({"step": step, **{k: raw[k] for k in
                              ("b_rem", "steps_rem", "staleness", "dx_rel", "x_rel")},
                              "y": int(compute)})
        self.realized.append(bool(compute))
        self.prev_x = x
        if compute:
            self.computes_used += 1
            self.last_compute_step = step
            self.x_last_compute = x
        return compute

    # ------------------------------------------------------------------ results
    @property
    def computed_steps(self):
        return [i for i, c in enumerate(self.realized) if c]

    @property
    def n_compute(self):
        return int(sum(self.realized))
