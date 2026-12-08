"""Command-line runner: generate an instance, run solvers, print a table.

    python -m loadshed.run --n 50 --D 1 --seed 0 --solvers all --lam 1.0
    python -m loadshed.run --n 200 --D 7 --solvers greedy,static --csv results.csv
    python -m loadshed.run --n 50 --solvers greedy,ilp --time-limit 30 \
        --solver-opts "fairness=range,ilp.num_workers=8"

--solver-opts: comma list of key=value. A plain key goes to every selected
solver whose constructor accepts it; "solver.key=value" targets one solver
(an error if that solver does not accept the key). --lam is also passed to
every solver that has a `lam` parameter, unless overridden there.
ILP without --time-limit gets DEFAULT_TIME_LIMITS["ilp"] seconds.
"""
from __future__ import annotations

import argparse
import csv
import inspect
import math
import os
import sys

from .evaluate import evaluate
from .generator import generate_instance, sanity_check
from .solvers import SOLVERS

DEFAULT_TIME_LIMITS = {"ilp": 60.0}

COLUMNS = [  # (header, metric key, format)
    ("solver", None, "{}"),
    ("feasible", "feasible", "{}"),
    ("gini", "gini", "{:.4f}"),
    ("weighted_gini", "weighted_gini", "{:.4f}"),
    ("max_shed_h", "max_shed_hours", "{}"),
    ("overshoot_mw", "overshoot_mw", "{:.2f}"),
    ("objective", "objective", "{:.4f}"),
    ("runtime_s", "runtime_s", "{:.3f}"),
]
EXTRA_COLUMNS = [("status", "status", "{}"), ("gap", "gap", "{:.4f}")]   # shown if any solver sets them


def _coerce(v: str):
    low = v.strip().lower()
    if low in ("true", "false"):
        return low == "true"
    if low == "none":
        return None
    for typ in (int, float):
        try:
            return typ(v)
        except ValueError:
            pass
    return v.strip()


def parse_solver_opts(spec: str | None) -> dict[str | None, dict]:
    """'a=1,ilp.fairness=range' -> {None: {'a': 1}, 'ilp': {'fairness': 'range'}}"""
    out: dict[str | None, dict] = {}
    if not spec:
        return out
    for item in spec.split(","):
        if not item.strip():
            continue
        if "=" not in item:
            raise SystemExit(f"bad --solver-opts item {item!r} (expected key=value)")
        key, val = item.split("=", 1)
        key = key.strip()
        target, key = key.split(".", 1) if "." in key else (None, key)
        out.setdefault(target, {})[key] = _coerce(val)
    return out


def build_solver(name: str, opts: dict[str | None, dict], lam: float | None = None):
    cls = SOLVERS[name]
    accepted = inspect.signature(cls.__init__).parameters
    kw = {}
    if lam is not None and "lam" in accepted:
        kw["lam"] = lam
    kw.update({k: v for k, v in opts.get(None, {}).items() if k in accepted})
    for k, v in opts.get(name, {}).items():
        if k not in accepted:
            raise SystemExit(f"solver {name!r} has no option {k!r}")
        kw[k] = v
    return cls(**kw)


def parse_solvers(spec: str) -> list[str]:
    if spec.strip().lower() == "all":
        return list(SOLVERS)
    names = [s.strip() for s in spec.split(",") if s.strip()]
    unknown = [s for s in names if s not in SOLVERS]
    if unknown:
        raise SystemExit(f"unknown solver(s) {unknown}; available: {sorted(SOLVERS)}")
    return names


def run(n: int, D: int, seed: int, solvers: list[str], lam: float = 1.0,
        time_limit: float | None = None,
        solver_opts: dict[str | None, dict] | None = None) -> list[dict]:
    """Run each solver on one generated instance; return one row dict per solver.

    Rows contain n, D, seed, solver, lam, all `evaluate` keys, and the
    solver's meta "status" / "gap" (empty / None if it has none)."""
    inst = generate_instance(n, D=D, seed=seed)
    opts = solver_opts or {}
    unknown = [k for k in opts.get(None, {})
               if not any(k in inspect.signature(SOLVERS[s].__init__).parameters
                          for s in solvers)]
    if unknown:
        raise SystemExit(f"no selected solver accepts option(s) {unknown}")
    rows = []
    for name in solvers:
        tl = time_limit if time_limit is not None else DEFAULT_TIME_LIMITS.get(name)
        sol = build_solver(name, opts, lam).solve(inst, time_limit=tl, seed=seed)
        m = evaluate(inst, sol, lam=lam)
        rows.append({"n": n, "D": D, "seed": seed, "solver": name, "lam": lam, **m,
                     "status": sol.meta.get("status", ""), "gap": sol.meta.get("gap")})
    return rows


def format_table(rows: list[dict]) -> str:
    def cell(r, key, fmt):
        v = r["solver"] if key is None else r[key]
        if v is None:
            return "-"
        if isinstance(v, float) and math.isinf(v):
            return "inf"
        return fmt.format(v)

    cols = list(COLUMNS)
    if any(r.get("status") for r in rows):
        cols += EXTRA_COLUMNS
    body = [[cell(r, k, f) for _, k, f in cols] for r in rows]
    heads = [h for h, _, _ in cols]
    widths = [max(len(h), *(len(b[j]) for b in body)) if body else len(h)
              for j, h in enumerate(heads)]
    line = lambda cells: "  ".join(  # noqa: E731
        c.ljust(w) if j == 0 else c.rjust(w) for j, (c, w) in enumerate(zip(cells, widths)))
    out = [line(heads), "  ".join("-" * w for w in widths)]
    out += [line(b) for b in body]
    return "\n".join(out)


def append_csv(path: str, rows: list[dict]) -> None:
    if not rows:
        return
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m loadshed.run", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=50, help="number of feeders")
    ap.add_argument("--D", type=int, default=1, help="number of days")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--solvers", default="all",
                    help=f"'all' or comma list of: {','.join(SOLVERS)}")
    ap.add_argument("--lam", type=float, default=1.0, help="overshoot weight in objective")
    ap.add_argument("--time-limit", type=float, default=None,
                    help=f"seconds per solver (default: none; ilp {DEFAULT_TIME_LIMITS['ilp']:g})")
    ap.add_argument("--solver-opts", default=None,
                    help='e.g. "fairness=range,lam=1" or "ilp.num_workers=8"')
    ap.add_argument("--csv", default=None, help="append result rows to this CSV file")
    a = ap.parse_args(argv)

    names = parse_solvers(a.solvers)
    opts = parse_solver_opts(a.solver_opts)
    inst = generate_instance(a.n, D=a.D, seed=a.seed)
    rep = sanity_check(inst)
    print(f"instance n={a.n} D={a.D} H={inst.H} seed={a.seed} | {inst.params} | "
          f"sum S={inst.S.sum():.1f} MWh | sanity ok={rep.ok} max_ratio={rep.max_ratio:.3f}")
    if a.time_limit is None:
        for nm in names:
            if nm in DEFAULT_TIME_LIMITS:
                print(f"note: {nm} uses default time limit {DEFAULT_TIME_LIMITS[nm]:g}s")
    rows = run(a.n, a.D, a.seed, names, lam=a.lam, time_limit=a.time_limit, solver_opts=opts)
    print(format_table(rows))
    if a.csv:
        append_csv(a.csv, rows)
        print(f"appended {len(rows)} row(s) to {a.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
