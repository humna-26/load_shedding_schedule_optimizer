"""Synthetic instance generator and feasibility sanity check."""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

from .model import SLOTS_PER_DAY, Instance, Params

# Shortfall may never exceed this fraction of sheddable (non-critical) load.
MAX_SHORTFALL_OF_NONCRITICAL = 0.6
INDUSTRIAL_FRAC = 0.20
CONSUMERS_PER_MW = 800.0

# Hour-of-day load shapes (index = hour 0..23), normalised to mean 1 below.
_RAW_CURVES = {
    # flat, slightly higher during the day
    "critical": [0.90, 0.88, 0.87, 0.87, 0.88, 0.90, 0.95, 1.00, 1.05, 1.08, 1.10, 1.10,
                 1.10, 1.10, 1.08, 1.05, 1.05, 1.05, 1.05, 1.00, 0.98, 0.95, 0.93, 0.90],
    # flatter curve, working-hours plateau
    "industrial": [0.80, 0.80, 0.80, 0.80, 0.80, 0.85, 0.95, 1.05, 1.10, 1.10, 1.10, 1.10,
                   1.05, 1.10, 1.10, 1.10, 1.05, 1.00, 0.95, 0.90, 0.85, 0.85, 0.80, 0.80],
    # low at night, small morning bump, strong evening peak (18-21h)
    "residential": [0.55, 0.50, 0.48, 0.47, 0.48, 0.55, 0.70, 0.85, 0.90, 0.85, 0.80, 0.80,
                    0.82, 0.80, 0.78, 0.80, 0.90, 1.10, 1.35, 1.50, 1.50, 1.35, 1.05, 0.75],
}
DAILY_CURVES: dict[str, np.ndarray] = {
    k: np.asarray(v) / np.mean(v) for k, v in _RAW_CURVES.items()
}


def daily_curve(cls: str) -> np.ndarray:
    """Return the 24-value hour-of-day multiplier (mean 1) for a feeder class."""
    return DAILY_CURVES[cls]


def generate_instance(
    n: int,
    D: int = 1,
    seed: int = 0,
    shortfall_frac: float = 0.15,
    critical_frac: float = 0.08,
    **params,
) -> Instance:
    """Generate a deterministic synthetic instance.

    Extra keyword arguments (max_consec, min_gap, max_daily) go into Params.
    Runs `sanity_check` and emits a RuntimeWarning if the instance looks
    infeasible; it never raises for that reason.
    """
    if n < 2:
        raise ValueError("n must be >= 2")
    if D < 1:
        raise ValueError("D must be >= 1")
    p = Params(**params)
    rng = np.random.default_rng(seed)
    H = SLOTS_PER_DAY * D

    # Base load: lognormal, median ~2.5 MW, heavy right tail, clipped to [0.5, 20].
    base = np.clip(rng.lognormal(mean=np.log(2.5), sigma=0.8, size=n), 0.5, 20.0)

    # Classes. At least one critical if critical_frac > 0, at least one sheddable.
    n_crit = int(round(critical_frac * n))
    if critical_frac > 0:
        n_crit = max(n_crit, 1)
    n_crit = min(n_crit, n - 1)
    n_ind = min(int(round(INDUSTRIAL_FRAC * n)), n - n_crit)
    perm = rng.permutation(n)
    cls = ["residential"] * n
    for i in perm[:n_crit]:
        cls[i] = "critical"
    for i in perm[n_crit:n_crit + n_ind]:
        cls[i] = "industrial"

    # One-day hourly profile with small multiplicative noise, tiled over D days.
    curves = np.stack([DAILY_CURVES[c] for c in cls])            # [n, 24]
    noise = rng.lognormal(mean=0.0, sigma=0.05, size=(n, SLOTS_PER_DAY))
    L = np.tile(base[:, None] * curves * noise, (1, D))           # [n, H]

    # Consumers proportional to average load, with noise.
    consumers = np.maximum(
        1, np.rint(L.mean(axis=1) * CONSUMERS_PER_MW * rng.lognormal(0.0, 0.2, size=n))
    ).astype(np.int64)

    # Shortfall: fraction of total demand with mild per-slot variation,
    # then clipped so it never exceeds 60% of sheddable load.
    S = shortfall_frac * L.sum(axis=0) * rng.uniform(0.9, 1.1, size=H)
    noncrit = np.array([c != "critical" for c in cls])
    cap = MAX_SHORTFALL_OF_NONCRITICAL * L[noncrit].sum(axis=0)
    S = np.minimum(S, cap)

    inst = Instance(n=n, D=D, H=H, L=L, S=S, cls=cls, consumers=consumers,
                    params=p, seed=seed)

    report = sanity_check(inst)
    if not report.ok:
        warnings.warn(
            "generated instance may be infeasible: " + "; ".join(report.issues),
            RuntimeWarning,
            stacklevel=2,
        )
    return inst


@dataclass
class SanityReport:
    """Result of `sanity_check`.

    ok        : False if any necessary condition for feasibility fails
    issues    : human-readable description of each failed condition
    max_ratio : worst (required / available) ratio over all checks; > 1 means
                provably infeasible, close to 1 means very tight
    """

    ok: bool
    issues: list[str] = field(default_factory=list)
    max_ratio: float = 0.0


def max_shed_slots(H: int, params: Params) -> int:
    """Upper bound on shed slots for one feeder over H slots.

    Combines the run pattern (at most max_consec on, then >= max(min_gap, 1) off)
    with the daily cap.
    """
    k, g = params.max_consec, max(params.min_gap, 1)
    period = k + g
    by_pattern = (H // period) * k + min(H % period, k)
    by_daily = (H // SLOTS_PER_DAY) * params.max_daily
    return min(by_pattern, by_daily)


def _top_k_sum(L: np.ndarray, k: int) -> float:
    """Sum over rows of each row's k largest values."""
    if k <= 0 or L.size == 0:
        return 0.0
    k = min(k, L.shape[1])
    return float(np.sort(L, axis=1)[:, -k:].sum())


def sanity_check(inst: Instance) -> SanityReport:
    """Quick *necessary* conditions for feasibility (not sufficient).

    1. Per slot: S[t] <= sheddable load at t.
    2. Per day: sum of S over the day <= what sheddable feeders can deliver if
       each is shed in its max_daily highest-load hours of that day.
    3. Per window of (max_consec + max(min_gap,1)) slots: each feeder can be
       shed in at most max_consec of them, so sum of S over the window must be
       <= sum over feeders of their max_consec largest loads in the window.
    4. Horizon: total required MWh <= sum over feeders of the top
       `max_shed_slots(H)` loads.
    """
    p = inst.params
    Lnc = inst.L[inst.noncritical_mask]
    S = inst.S
    issues: list[str] = []
    ratios: list[float] = []

    def ratio(req: float, avail: float) -> float:
        if req <= 0:
            return 0.0
        return float("inf") if avail <= 0 else req / avail

    # 1. per slot
    ncl = Lnc.sum(axis=0)
    r = np.array([ratio(s, a) for s, a in zip(S, ncl)])
    ratios.append(float(r.max(initial=0.0)))
    for t in np.flatnonzero(r > 1):
        issues.append(f"slot {t}: S={S[t]:.2f} MW > sheddable load {ncl[t]:.2f} MW")

    # 2. per day
    for d in range(inst.D):
        sl = slice(d * SLOTS_PER_DAY, (d + 1) * SLOTS_PER_DAY)
        req, avail = float(S[sl].sum()), _top_k_sum(Lnc[:, sl], p.max_daily)
        ratios.append(ratio(req, avail))
        if req > avail + 1e-9:
            issues.append(f"day {d}: needs {req:.1f} MWh but daily cap allows "
                          f"at most {avail:.1f} MWh")

    # 3. sliding windows
    w = p.max_consec + max(p.min_gap, 1)
    if w <= inst.H:
        worst_t, worst_r = -1, 0.0
        for t in range(inst.H - w + 1):
            rr = ratio(float(S[t:t + w].sum()), _top_k_sum(Lnc[:, t:t + w], p.max_consec))
            if rr > worst_r:
                worst_t, worst_r = t, rr
        ratios.append(worst_r)
        if worst_r > 1 + 1e-9:
            issues.append(f"window starting at slot {worst_t} (length {w}): run/gap "
                          f"constraints cannot cover shortfall (ratio {worst_r:.2f})")

    # 4. horizon
    req, avail = float(S.sum()), _top_k_sum(Lnc, max_shed_slots(inst.H, p))
    ratios.append(ratio(req, avail))
    if req > avail + 1e-9:
        issues.append(f"horizon: needs {req:.1f} MWh but at most {avail:.1f} MWh "
                      f"can be shed")

    return SanityReport(ok=not issues, issues=issues, max_ratio=max(ratios, default=0.0))
