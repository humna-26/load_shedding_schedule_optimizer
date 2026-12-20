"""Load-shedding planner: a Streamlit front end for the `loadshed` package.

    streamlit run dashboard/app.py          (from the repository root)

Pages (sidebar navigation): How it works, Plan, Compare, About this grid,
Project results. Everything is computed by the real package: generate_instance,
sanity_check, every registered solver with every constructor option,
evaluate / check_feasibility / temporal_violations / runs, FlipChecker for
manual changes, the CLI helpers from loadshed.run, and the experiment scripts
(aggregate, plot, tuning, run_experiments, run_v2).
"""
from __future__ import annotations

import inspect
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from loadshed import (CLASSES, Instance, Params, Solution, check_feasibility,  # noqa: E402
                      evaluate, generate_instance, objective, runs, sanity_check, shed_hours)
from loadshed.evaluate import COVER_TOL, temporal_violations  # noqa: E402
from loadshed.generator import MAX_SHORTFALL_OF_NONCRITICAL, daily_curve, max_shed_slots  # noqa: E402
from loadshed.run import _coerce, build_solver, format_table, parse_solver_opts  # noqa: E402
from loadshed.solvers import SOLVERS, FlipChecker  # noqa: E402
from loadshed.solvers.greedy import TIEBREAKS  # noqa: E402
from loadshed.solvers.ilp import (FAIRNESS_MODES, ILPSolver, default_h_ref,  # noqa: E402
                                  model_objective_value)
from loadshed.solvers.local_search import DEFAULT_WEIGHTS, MOVES, LocalSearchSolver  # noqa: E402

st.set_page_config(page_title="Load-shedding planner", layout="wide",
                   initial_sidebar_state="expanded")

RED, INK, MUTE = "#e8251a", "#0c0d0e", "#5b646c"
CLASS_COL = {"critical": "#5b646c", "industrial": "#257de0", "residential": "#f47230"}
CLASS_NAME = {"critical": "Critical (hospitals etc.)", "industrial": "Industrial",
              "residential": "Residential"}

# Friendly name, one-line description, colour. Keys are the registry names.
METHODS = {
    "greedy": ("Fair greedy", "Fast. Every hour it cuts the areas that have lost the least "
               "power so far.", "#257de0"),
    "static": ("Fixed list", "Unfair on purpose, for comparison. Always cuts the biggest "
               "areas first.", "#ec4647"),
    "round_robin": ("Take turns", "Simple baseline. Goes around the list of areas in a "
                    "circle.", "#008a17"),
    "random": ("Random", "Baseline. Picks areas at random every hour.", "#6a4ce2"),
    "local_search": ("Improve step by step", "Starts from the fair greedy plan and keeps "
                     "making small changes that make it fairer (simulated annealing). Runs "
                     "for the time you give it.", "#f47230"),
    "ilp": ("Exact optimiser", "A mathematical solver (OR-Tools CP-SAT) searches for the best "
            "possible plan. It can only prove the best on very small grids.", "#00b894"),
    "ilp_range_8w": ("Exact optimiser, 8 cores (range)", "The exact optimiser on 8 CPU cores, "
                     "measuring fairness as the gap between the most and least cut areas.",
                     "#00b894"),
    "ilp_gini_8w": ("Exact optimiser, 8 cores (Gini)", "The exact optimiser on 8 CPU cores, "
                    "measuring fairness with the Gini score.", "#f2a600"),
    "multistart": ("Many tries in parallel", "Runs a method several times at once on separate "
                   "CPU cores and keeps the best plan.", "#9887ef"),
    "ls_sa_x8": ("Improve step by step, 8 tries", "8 copies of 'Improve step by step' in "
                 "parallel; keeps the best.", "#f47230"),
    "ls_hill_x8": ("Hill climbing, 8 tries", "Like 'Improve step by step' but only accepts "
                   "changes that do not make things worse. 8 copies in parallel.", "#ee7fac"),
}
# Colours for the experiment variant names used in results*/ (Project results page).
VARIANT_COL = {"ilp_gini": "#f2a600", "ilp_range": "#00b894", "ls_sa": "#f47230",
               "ls_hill": "#ee7fac"}
BASIC = ["greedy", "static", "round_robin", "random"]
TIMED = [m for m in SOLVERS if m not in BASIC]


def name(m: str) -> str:
    return METHODS.get(m, (m,))[0]


def colour(m: str) -> str:
    return METHODS.get(m, (None, None, INK))[2]


# ------------------------------------------------------------------ styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter+Tight:wght@600;700&family=Inter:wght@400;500;600&display=swap');

:root { --red:#e8251a; --ink:#0c0d0e; --mute:#5b646c; --line:#dbe1e6;
        --ease:cubic-bezier(.2,.7,.2,1); }
.block-container, [data-testid="stMainBlockContainer"] { padding-top:3.6rem; max-width:1400px; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stMainBlockContainer"] { animation: rise .35s var(--ease); }
@keyframes rise { from {opacity:0; transform:translateY(6px);} to {opacity:1; transform:none;} }
@keyframes pop  { from {opacity:0; transform:translateY(-6px) scale(.98);} to {opacity:1; transform:none;} }
@keyframes fade { from {opacity:0;} to {opacity:1;} }
h1, h2, h3, h4 { letter-spacing:-.01em; }

/* ---- sidebar and navigation ---- */
[data-testid="stSidebar"] { border-right:1px solid #2c343b; }
[data-testid="stSidebarHeader"] { padding-bottom:0; }
[data-testid="stSidebarNav"] { padding-top:.2rem; }
[data-testid="stSidebarNav"]::before { content:"Load-shedding planner"; display:block;
  font:700 18px/1.2 "Inter Tight", Inter, sans-serif; color:#fff; padding:0 1rem 1rem 2.4rem;
  background: linear-gradient(#ff4a3d,#ff4a3d) 1.1rem .3em / 10px 10px no-repeat; }
[data-testid="stSidebarNavLink"] { border-radius:8px; margin:2px .5rem; padding:.45rem .7rem;
  transition: background-color .2s var(--ease), transform .2s var(--ease), color .2s; }
[data-testid="stSidebarNavLink"]:hover { background:#232a30; transform:translateX(3px); }
[data-testid="stSidebarNavLink"][aria-current="page"],
[data-testid="stSidebarNavLink"].active { background:#2a1716; box-shadow: inset 3px 0 0 #ff4a3d; }
[data-testid="stSidebarNavLink"] span { font-weight:500; }
[data-testid="stSidebarNavSeparator"] { border-color:#2c343b; }
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h4 { color:#fff; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color:#9aa4ad; }

/* ---- buttons ---- */
.stButton > button, .stDownloadButton > button, [data-testid="stPageLink"] a {
  transition: transform .18s var(--ease), box-shadow .18s var(--ease),
              background-color .18s, border-color .18s, color .18s; font-weight:500; }
.stButton > button:hover, .stDownloadButton > button:hover {
  transform: translateY(-1px); box-shadow: 0 6px 16px rgba(12,13,14,.12); }
.stButton > button:active, .stDownloadButton > button:active { transform: translateY(0) scale(.99); }
.stButton > button[kind="primary"] { box-shadow: 0 2px 8px rgba(232,37,26,.28); }
.stButton > button[kind="primary"]:hover { box-shadow: 0 8px 22px rgba(232,37,26,.35); }

/* ---- dropdowns, inputs, sliders ---- */
[data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="textarea"],
[data-testid="stNumberInputContainer"] {
  transition: border-color .2s var(--ease), box-shadow .2s var(--ease), background-color .2s; }
[data-baseweb="select"] > div:hover, [data-baseweb="input"]:hover,
[data-testid="stNumberInputContainer"]:hover { border-color: var(--red) !important; }
[data-baseweb="select"] > div:focus-within, [data-baseweb="input"]:focus-within {
  box-shadow: 0 0 0 3px rgba(232,37,26,.15); }
[data-baseweb="select"] svg { transition: transform .25s var(--ease); }
[data-baseweb="select"] [aria-expanded="true"] svg { transform: rotate(180deg); }
[data-baseweb="popover"] > div { animation: pop .2s var(--ease); transform-origin: top center;
  box-shadow: 0 14px 32px rgba(12,13,14,.16) !important; border-radius: 10px !important; }
[data-baseweb="popover"] li[role="option"] { transition: background-color .15s, padding-left .15s; }
[data-baseweb="popover"] li[role="option"]:hover { padding-left: 1.1rem; }
[data-testid="stSlider"] [role="slider"] { transition: transform .15s var(--ease), box-shadow .15s; }
[data-testid="stSlider"] [role="slider"]:hover { transform: scale(1.15);
  box-shadow: 0 0 0 6px rgba(232,37,26,.15); }
[data-testid="stWidgetLabel"] p { word-break: normal; overflow-wrap: normal; }

/* ---- cards: metrics, charts, expanders, tables ---- */
[data-testid="stMetric"] { background:#fff; padding:14px 16px; border-radius:12px;
  border:1px solid var(--line); border-top:3px solid var(--ink);
  transition: transform .2s var(--ease), box-shadow .2s var(--ease), border-color .2s; }
[data-testid="stMetric"]:hover { transform: translateY(-2px);
  box-shadow: 0 10px 24px rgba(12,13,14,.08); border-top-color: var(--red); }
[data-testid="stMetricValue"] { font-family:"Inter Tight",sans-serif; font-weight:600; }
[data-testid="stPlotlyChart"] { background:#fff; border:1px solid var(--line); border-radius:12px;
  padding:6px; transition: box-shadow .25s var(--ease); }
[data-testid="stPlotlyChart"]:hover { box-shadow: 0 10px 26px rgba(12,13,14,.07); }
[data-testid="stExpander"] details { background:#fff; border-radius:12px;
  transition: border-color .2s, box-shadow .2s var(--ease); }
[data-testid="stExpander"] details:hover { border-color:#c4ccd3; box-shadow: 0 6px 18px rgba(12,13,14,.06); }
[data-testid="stExpander"] summary { transition: color .2s; }
[data-testid="stExpander"] summary:hover { color: var(--red); }
[data-testid="stExpander"] summary svg { transition: transform .25s var(--ease); }
[data-testid="stExpanderDetails"] { animation: fade .3s var(--ease); }
[data-testid="stSidebar"] [data-testid="stExpander"] details { background:#1a1f24; }
[data-testid="stDataFrame"] { border-radius:12px; overflow:hidden; }
button[data-baseweb="tab"] { transition: color .2s; }
button[data-baseweb="tab"]:hover { color: var(--red); }
[data-testid="stAlert"] { border-radius:12px; animation: fade .3s var(--ease); }

/* ---- page parts ---- */
.topbar { display:flex; align-items:center; justify-content:space-between; gap:12px; flex-wrap:wrap;
  background:linear-gradient(100deg,#0c0d0e 0%,#1b2126 100%); color:#eef0f2;
  padding:14px 20px; border-radius:14px; margin-bottom:18px; }
.topbar b { font:600 20px "Inter Tight",sans-serif; }
.topbar span { color:#9aa4ad; font-size:14px; }
.topbar .chips { display:flex; gap:8px; flex-wrap:wrap; }
.topbar .chips em { font-style:normal; font-size:13px; background:#242b31; color:#dfe5ea;
  padding:4px 10px; border-radius:20px; }
.pill { display:inline-block; padding:3px 11px; border-radius:20px; font-size:14px;
  font-weight:600; vertical-align:middle; }
.ok { background:#d9f2e3; color:#0b5d2a; } .bad { background:#fde0de; color:#9b1a12; }
.how { color:#4b535a; font-size:15px; margin:-4px 0 10px; }
.hero { background:#0c0d0e; color:#eef0f2; border-radius:18px; padding:clamp(22px,4vw,44px);
  position:relative; overflow:hidden; margin-bottom:22px; }
.hero h1 { color:#fff; font-size:clamp(30px,4vw,48px); line-height:1.05; margin:0 0 12px;
  max-width:18ch; }
.hero p { color:#b7c0c7; font-size:17px; max-width:58ch; margin:0; }
.hero .cells { position:absolute; right:clamp(16px,4vw,48px); top:50%; transform:translateY(-50%);
  display:grid; grid-template-columns:repeat(12,14px); gap:4px; opacity:.95; }
.hero .cells i { width:14px; height:14px; border-radius:3px; background:#2a3036;
  animation: blink 6s ease-in-out infinite; }
.hero .cells i.r { background:#ff3b2f; }
@keyframes blink { 0%,100% {opacity:1;} 50% {opacity:.55;} }
@media (max-width: 900px) { .hero .cells { display:none; } }
.steps { display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:14px;
  margin:6px 0 18px; }
.step { background:#fff; border:1px solid var(--line); border-radius:14px; padding:18px;
  transition: transform .2s var(--ease), box-shadow .2s var(--ease), border-color .2s; }
.step:hover { transform:translateY(-3px); box-shadow:0 12px 28px rgba(12,13,14,.08);
  border-color:#c4ccd3; }
.step b { display:block; font:600 18px "Inter Tight",sans-serif; margin:6px 0 4px; }
.step small { color:var(--red); font-weight:600; font-size:13px; }
.step p { color:#4b535a; margin:0; font-size:15px; }
.rule { display:flex; gap:14px; align-items:center; background:#fff; border:1px solid var(--line);
  border-radius:12px; padding:12px 14px; margin-bottom:10px; transition: border-color .2s, transform .2s; }
.rule:hover { border-color:#c4ccd3; transform:translateX(3px); }
.rule .c { display:flex; gap:3px; flex:none; }
.rule .c i { width:14px; height:14px; border-radius:3px; background:#dfe6ec; }
.rule .c i.s { background:#ff3b2f; } .rule .c i.x { background:#ff3b2f; outline:2px solid #0c0d0e; outline-offset:-2px; }
.rule .c i.k { background:#8796a2; }
.rule div b { display:block; font-weight:600; } .rule div span { color:#4b535a; font-size:15px; }
.mcard { background:#fff; border:1px solid var(--line); border-left:4px solid var(--c);
  border-radius:12px; padding:12px 14px; height:100%; transition: transform .2s var(--ease), box-shadow .2s; }
.mcard:hover { transform:translateY(-2px); box-shadow:0 10px 24px rgba(12,13,14,.07); }
.mcard b { display:block; font-weight:600; margin-bottom:2px; } .mcard span { color:#4b535a; font-size:14px; }

@media (prefers-reduced-motion: reduce) { *, *::before, *::after { animation:none !important;
  transition:none !important; } }
</style>""", unsafe_allow_html=True)


def fmt(v, d=4) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    if isinstance(v, float) and math.isinf(v):
        return "no valid plan"
    return f"{v:.{d}f}" if isinstance(v, float) else str(v)


def how(text: str):
    st.markdown(f'<p class="how">{text}</p>', unsafe_allow_html=True)


def show(fig, h=None):
    fig.update_layout(template="plotly_white", font=dict(family="Inter, sans-serif", size=13),
                      margin=dict(l=10, r=10, t=30, b=10), hoverlabel=dict(font_size=13),
                      legend=dict(orientation="h", y=-0.2), paper_bgcolor="#ffffff")
    if h:
        fig.update_layout(height=h)
    st.plotly_chart(fig, width="stretch")


def topbar(title: str):
    st.markdown(f"""<div class="topbar"><div><b>{title}</b></div><div class="chips">
<em>{inst.n} areas</em><em>{inst.D} day(s)</em><em>shortage {inst.S.sum():,.0f} MWh</em>
<em>max {inst.params.max_consec} h in a row</em><em>max {inst.params.max_daily} h a day</em>
</div></div>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ state
ss = st.session_state
ss.setdefault("runs", {})
ss.setdefault("active", None)
ss.setdefault("edit_hist", [])
ss.setdefault("bg_proc", None)
ss.setdefault("pick_ver", 0)


def set_active(label):
    """Show this plan; a fresh radio key makes the widget follow."""
    ss.active = label
    ss.pick_ver += 1


@st.cache_data(show_spinner=False)
def make_grid(n, D, seed, shortfall_frac, critical_frac, max_consec, min_gap, max_daily):
    import warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        inst = generate_instance(n, D=D, seed=seed, shortfall_frac=shortfall_frac,
                                 critical_frac=critical_frac, max_consec=max_consec,
                                 min_gap=min_gap, max_daily=max_daily)
    return inst, [str(x.message) for x in w]


def grid_to_json(inst: Instance) -> str:
    return json.dumps({"n": inst.n, "D": inst.D, "H": inst.H, "L": inst.L.round(6).tolist(),
                       "S": inst.S.round(6).tolist(), "cls": inst.cls,
                       "consumers": inst.consumers.tolist(),
                       "params": {"max_consec": inst.params.max_consec,
                                  "min_gap": inst.params.min_gap,
                                  "max_daily": inst.params.max_daily},
                       "seed": inst.seed})


def grid_from_json(text: str) -> Instance:
    d = json.loads(text)
    return Instance(n=int(d["n"]), D=int(d["D"]), H=int(d["H"]), L=np.array(d["L"]),
                    S=np.array(d["S"]), cls=d["cls"], consumers=np.array(d["consumers"]),
                    params=Params(**d.get("params", {})), seed=d.get("seed"))


# ------------------------------------------------------------------ method settings
LABELS = {
    "tiebreak": "When areas are tied, cut first", "continue_bonus":
    "Prefer extending an outage already running", "swap": "Try swaps that improve fairness",
    "max_swaps": "Max swaps per hour", "fairness": "Fairness measure",
    "num_workers": "CPU threads (empty = all)", "warm_start": "Start from the fair greedy plan",
    "feasibility_only": "Stop at the first valid plan", "load_scale": "Load rounding scale",
    "max_deterministic_time": "Repeatable work budget (optional)",
    "keep_best": "Return the better of this and the greedy plan",
    "repair_hint": "Repair the starting plan", "hint_conflict_limit": "Starting-plan conflict limit",
    "coverage_slack_int": "Coverage slack", "init": "Start from the plan of",
    "mode": "Search style", "T0": "Start temperature (empty = automatic)",
    "cooling": "Cooling ('auto' or a factor)", "cool_every": "Cool every N steps",
    "T_end_ratio": "Final temperature ratio", "accept0": "Early acceptance of worse moves",
    "max_iters": "Max steps (empty = time only)", "restarts": "Restarts",
    "unmet_penalty": "Penalty for uncovered shortage", "trace_every_s": "Progress sample, s",
    "shift_window": "Shift window, hours", "p_add_anywhere": "Chance to add a cut anywhere",
    "p_unmet_slot": "Chance to focus on an uncovered hour", "k": "Parallel copies",
    "base": "Method to run in parallel", "base_opts": "Settings for that method",
}
# What each setting does, shown when hovering the help icon.
DESCR = {
    # fair greedy
    "tiebreak": "When two areas have lost the same number of hours, which to cut first: the "
                "one using less power or the one using more.",
    "continue_bonus": "If an area is already in an outage, keep it off for one more hour "
                      "instead of switching off a new area. Fewer, longer outages and fewer "
                      "switching operations.",
    "swap": "After choosing who to cut this hour, try swapping an area for one that has "
            "lost fewer hours, if that makes the plan fairer.",
    "max_swaps": "Most swaps tried in each hour. Only used when swaps are switched on.",
    # exact optimiser
    "fairness": "How the optimiser measures fairness. Gini compares every pair of areas "
                "(most accurate, slower on big grids). Range only looks at the gap between "
                "the most and least cut area (much faster).",
    "num_workers": "How many CPU threads the optimiser may use. Leave empty to use all of "
                   "them. More threads usually finds better plans in the same time.",
    "warm_start": "Give the optimiser the fair greedy plan as a starting point, so it has a "
                  "good plan from the first second.",
    "feasibility_only": "Stop as soon as any plan that keeps all the rules is found, without "
                        "trying to make it fair.",
    "load_scale": "The optimiser works in whole numbers, so loads are multiplied by this and "
                  "rounded. Higher is more precise but can be slower.",
    "max_deterministic_time": "A work limit instead of a clock limit, so the same run gives "
                              "the same answer every time. Use it with 1 CPU thread. Leave "
                              "empty to use the time limit only.",
    "keep_best": "Compare the optimiser's plan with the fair greedy plan and return whichever "
                 "scores better.",
    "repair_hint": "Let the optimiser fix small rule problems in the starting plan before "
                   "searching. Automatic turns it on only when 1 CPU thread is used.",
    "hint_conflict_limit": "How long the optimiser spends repairing the starting plan before "
                           "it gives up and searches normally.",
    "coverage_slack_int": "Allow each hour's cut to fall short of the shortage by this many "
                          "rounding units. Keep at 0 unless the optimiser rejects plans "
                          "because of rounding.",
    # improve step by step (local search)
    "init": "Which method builds the plan that the search starts improving.",
    "mode": "Annealing sometimes accepts a slightly worse change so it can escape dead ends. "
            "Hill climbing only accepts changes that do not make the plan worse.",
    "T0": "How willing the search is to accept worse changes at the start. Leave empty to "
          "set it automatically from 'Early acceptance of worse moves'.",
    "cooling": "How quickly the search becomes strict. 'auto' spreads it over the time "
               "limit. A number such as 0.999 multiplies the temperature by that factor "
               "every few steps.",
    "cool_every": "With a number for cooling, the temperature is lowered every this many "
                  "steps.",
    "T_end_ratio": "How strict the search is by the end, as a fraction of the starting "
                   "temperature. Smaller means it only accepts improvements at the end.",
    "accept0": "At the start, roughly what share of worse changes are accepted. Higher "
               "explores more; lower behaves more like hill climbing.",
    "max_iters": "Stop after this many changes have been tried. Leave empty to run until "
                 "the time limit.",
    "restarts": "Split the time into this many fresh starts from the initial plan, and keep "
                "the best result.",
    "unmet_penalty": "How heavily the search is punished for leaving part of the shortage "
                     "uncovered. Higher keeps it from breaking coverage.",
    "move_weights": "How often each kind of change is tried: remove a cut, swap two areas, "
                    "shift a cut to another hour, or add a cut.",
    "trace_every_s": "How often, in seconds, progress is recorded for the 'Best score found "
                     "over time' chart.",
    "shift_window": "When moving one area's cut to another hour, how many hours away it may "
                    "move.",
    "p_add_anywhere": "Chance of adding an extra cut to a random hour even when every hour is "
                      "already covered.",
    "p_unmet_slot": "When some hours are not covered, the chance of working on one of those "
                    "hours rather than a random one.",
    # parallel tries
    "k": "How many copies run at the same time, each on its own CPU core with a different "
         "random seed. The best plan is kept.",
    "base": "Which method each parallel copy runs.",
    "base_opts": "Settings for that method, written as name=value pairs separated by "
                 "commas, for example mode=hill,accept0=0.05.",
}
MOVE_DESCR = {"remove": "Turn one cut off, if the hour stays covered.",
              "swap": "Swap a cut area for one that has lost fewer hours.",
              "shift": "Move one area's cut to a nearby hour.",
              "add": "Add a cut, mostly to hours that are not covered."}
CHOICES = {"tiebreak": list(TIEBREAKS), "fairness": list(FAIRNESS_MODES), "mode": ["sa", "hill"],
           "init": [s for s in SOLVERS if s not in ("local_search", "multistart", "ls_sa_x8",
                                                    "ls_hill_x8")],
           "base": [s for s in SOLVERS if s not in ("multistart", "ls_sa_x8", "ls_hill_x8")]}
CHOICE_TEXT = {"load_asc": "smaller load", "load_desc": "bigger load", "sa": "annealing",
               "hill": "hill climbing", "gini": "Gini", "range": "range (max minus min hours)"}


def params_of(m: str) -> list[inspect.Parameter]:
    cls = SOLVERS[m]
    if not any("__init__" in vars(b) for b in cls.__mro__[:-1] if b.__name__ != "Solver"):
        return []   # baselines have no settings
    sig_ = inspect.signature(cls.__init__).parameters.values()
    ps = [p for p in sig_ if p.name != "self" and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)]
    if any(p.kind == p.VAR_KEYWORD for p in sig_):   # forwards to its parent solver
        parent = ILPSolver if issubclass(cls, ILPSolver) else LocalSearchSolver
        fixed = {"ilp_range_8w": {"fairness"}, "ilp_gini_8w": {"fairness"},
                 "ls_sa_x8": {"mode"}, "ls_hill_x8": {"mode"}}.get(m, set())
        own = {p.name for p in ps}
        ps += [p for p in inspect.signature(parent.__init__).parameters.values()
               if p.name not in own | fixed | {"self"}]
    return [p for p in ps if p.name != "lam"]   # λ is set once in the sidebar


def settings(m: str, prefix: str) -> dict:
    """A widget per constructor argument, two per row. Returns changed values only."""
    kw = {}
    ps = params_of(m)
    if not ps:
        st.caption("This method has no settings.")
        return kw
    cols = st.columns(2)
    for j, p in enumerate(ps):
        d, key, col = p.default, f"{prefix}_{m}_{p.name}", cols[j % 2]
        lbl, tip = LABELS.get(p.name, p.name), DESCR.get(p.name)
        if p.name == "move_weights":
            with col:
                st.markdown("Move mix", help=DESCR["move_weights"])
                w = {mv: st.number_input(f"How often: {mv}", 0.0, 10.0,
                                         float(DEFAULT_WEIGHTS[mv]), 0.05, key=f"{key}_{mv}",
                                         help=MOVE_DESCR[mv]) for mv in MOVES}
            if w != DEFAULT_WEIGHTS:
                kw["move_weights"] = w
            continue
        if p.name == "base_opts":
            txt = col.text_input(lbl, "", key=key, help=tip,
                                 placeholder="mode=hill")
            if txt.strip():
                kw["base_opts"] = parse_solver_opts(txt).get(None, {})
            continue
        if p.name in CHOICES:
            opts = CHOICES[p.name]
            v = col.selectbox(lbl, opts, index=opts.index(d) if d in opts else 0, key=key,
                              help=tip, format_func=lambda o: CHOICE_TEXT.get(o, name(o)))
        elif p.name == "repair_hint":
            v = col.selectbox(lbl, ["automatic", "yes", "no"], key=key, help=tip)
            v = None if v == "automatic" else v == "yes"
        elif isinstance(d, bool):
            v = col.checkbox(lbl, d, key=key, help=tip)
        elif isinstance(d, int):
            v = int(col.number_input(lbl, value=d, step=1, key=key, help=tip))
        elif isinstance(d, float):
            v = float(col.number_input(lbl, value=d, format="%.6g", key=key, help=tip))
        else:   # None or text defaults: free text, read like the command line does
            txt = col.text_input(lbl, "" if d is None else str(d), key=key, help=tip,
                                 placeholder="empty")
            v = None if not txt.strip() else _coerce(txt)
        if v != d:
            kw[p.name] = v
    return kw


def solve(m: str, kw: dict, time_limit, seed: int) -> str:
    args = dict(kw)
    if "lam" in inspect.signature(SOLVERS[m].__init__).parameters or m in (
            "ilp_range_8w", "ilp_gini_8w"):
        args["lam"] = lam
    sol = SOLVERS[m](**args).solve(inst, time_limit=time_limit, seed=seed)
    label = name(m) + (" (custom settings)" if kw else "")
    ss.runs[label] = {"sol": sol, "metrics": evaluate(inst, sol, lam=lam), "method": m}
    ss.edit_hist = []
    set_active(label)
    return label


# ------------------------------------------------------------------ charts
def row_order(inst: Instance) -> np.ndarray:
    rank = {"critical": 0, "industrial": 1, "residential": 2}
    return np.array(sorted(range(inst.n), key=lambda i: (rank[inst.cls[i]], -inst.L[i].mean())))


def hour_labels(inst, short=False):
    sep = " d" if short else " day "
    return [f"{t % 24:02d}:00" + (f"{sep}{t // 24 + 1}" if inst.D > 1 else "")
            for t in range(inst.H)]


def board(inst: Instance, x: np.ndarray, h=None):
    order = row_order(inst)
    L = inst.L[order]
    # powered cells use 0..0.97 of their band, so the busiest hour never reaches red
    z = np.where(x[order], 2.0, 0.97 * L / np.maximum(L.max(axis=1, keepdims=True), 1e-9))
    crit = np.array([inst.cls[i] == "critical" for i in order])
    z[crit] = -1.0
    state = np.where(x[order], "power cut", "power on").astype(object)
    state[crit] = "critical, never cut"
    hrs = x.sum(axis=1)[order]
    ylab = [f"Area {i} ({inst.cls[i]}, {hrs[k]} h cut)" for k, i in enumerate(order)]
    scale = [[0, "#dfe6ec"], [0.333, "#dfe6ec"], [0.3334, "#2a3036"], [0.6666, "#8796a2"],
             [0.6667, RED], [1, RED]]
    fig = go.Figure(go.Heatmap(
        z=z, zmin=-1, zmax=2, colorscale=scale, showscale=False, y=ylab, x=hour_labels(inst),
        customdata=np.dstack([L.round(2), state]), xgap=0.5, ygap=0.5,
        hovertemplate="%{y}<br>%{x}<br>%{customdata[1]}, load %{customdata[0]} MW<extra></extra>"))
    for d in range(1, inst.D):
        fig.add_vline(x=d * 24 - 0.5, line_color="#ffffff", line_width=2)
    fig.update_yaxes(autorange="reversed", showticklabels=False, title="areas")
    fig.update_xaxes(nticks=min(inst.H, 12))
    fig.update_layout(plot_bgcolor="#0f1215",
                      height=h or int(min(820, max(300, 60 + inst.n * 7))))
    return fig


def coverage_chart(inst, x):
    cut = (inst.L * x).sum(axis=0)
    t = hour_labels(inst, short=True)
    fig = go.Figure()
    fig.add_bar(x=t, y=cut, name="power actually cut (MW)", marker_color=RED, opacity=0.85)
    fig.add_scatter(x=t, y=inst.S, name="power that must be cut (MW)", mode="lines",
                    line=dict(color=INK, width=2, shape="hvh"))
    miss = cut < inst.S - COVER_TOL
    if miss.any():
        fig.add_scatter(x=[t[k] for k in np.flatnonzero(miss)], y=inst.S[miss], mode="markers",
                        name="hour not covered", marker=dict(color="#f2a600", size=11, symbol="x"))
    fig.update_layout(barmode="overlay", yaxis_title="MW")
    return fig


# ================================================================== pages
def page_home():
    cells = "".join(f'<i class="{"r" if (r * 5 + c * 3) % 7 in (0, 3) else ""}"></i>'
                    for r in range(6) for c in range(12))
    st.markdown(f"""<div class="hero"><h1>Plan power cuts that are fair to everyone</h1>
<p>When there is not enough electricity, some areas must be switched off each hour. This is
load shedding. This planner decides which areas to switch off, and when, so the shortage is
covered, the safety rules are kept, and the hours without power are shared as evenly as
possible.</p><div class="cells">{cells}</div></div>""", unsafe_allow_html=True)

    st.markdown("### How to use it")
    st.markdown("""<div class="steps">
<div class="step"><small>Step 1</small><b>Set up a grid</b><p>Use the panel on the left: how
many areas, how big the shortage is, and the outage rules. The defaults work.</p></div>
<div class="step"><small>Step 2</small><b>Make a plan</b><p>Open <i>Plan</i>, pick a method and
press <i>Make a plan</i>. 'Fair greedy' finishes instantly.</p></div>
<div class="step"><small>Step 3</small><b>Read the result</b><p>Red cells on the board are
power cuts. Check the fairness score and whether every hour is covered.</p></div>
<div class="step"><small>Step 4</small><b>Compare methods</b><p>Open <i>Compare</i> to run
several methods on the same grid and rank them.</p></div></div>""", unsafe_allow_html=True)
    c1, c2, _ = st.columns([1, 1, 3])
    c1.page_link(PAGES["plan"], label="Start planning", icon=":material/arrow_forward:")
    c2.page_link(PAGES["compare"], label="Compare methods", icon=":material/arrow_forward:")

    a, b = st.columns([1.1, 1], gap="large")
    with a:
        st.markdown("### The rules every plan must keep")
        p = inst.params
        rules = [
            ("s s . . s s . . s s . .", "Cover the shortage",
             "Every hour, enough power is cut to cover what is missing."),
            (". . . . . . . . . . . .", "Never cut critical areas",
             "Hospitals and other critical areas always keep power."),
            (". . s s x . . . . . . .", f"At most {p.max_consec} hours in a row",
             "An outage cannot run longer than this. The outlined hour breaks the rule."),
            (". s s . x . . . . . . .", f"At least {p.min_gap} hours back on",
             "Between two outages an area gets power back for at least this long."),
            ("s s . . s s . . s s . .", f"At most {p.max_daily} hours a day",
             "No area loses more than this many hours in one calendar day."),
        ]
        cls_ = {"s": "s", "x": "x", ".": ""}
        html = "".join(
            f'<div class="rule"><div class="c">'
            + "".join(f'<i class="{cls_[ch] if k != 1 else ""}"></i>' for ch in pat.split())
            + f'</div><div><b>{t}</b><span>{d}</span></div></div>'
            for k, (pat, t, d) in enumerate(rules))
        st.markdown(html, unsafe_allow_html=True)
        st.caption("The small strips show one area over 12 hours: red is a power cut.")
    with b:
        st.markdown("### How fairness is measured")
        st.markdown("""
The planner counts how many hours each area spent without power, then scores how evenly
those hours are spread with the **Gini score**:

- **0** means every area lost exactly the same number of hours.
- **Higher** means some areas lose much more than others.

The **overall score** adds a penalty for cutting more power than needed, so a plan
cannot look fair just by cutting everyone a lot. Lower is better.
""")
        st.markdown("### The methods")
        for m in ["greedy", "local_search", "ilp", "static", "round_robin", "random"]:
            st.markdown(f'<div class="mcard" style="--c:{colour(m)};margin-bottom:8px">'
                        f'<b>{name(m)}</b><span>{METHODS[m][1]}</span></div>',
                        unsafe_allow_html=True)
        st.caption("Parallel versions of the slower methods are on the Plan page too.")


def page_plan():
    topbar("Plan")
    left, right = st.columns([1.15, 2], gap="large")
    with left:
        st.markdown("### Choose a method")
        m = st.selectbox("Method", list(SOLVERS), index=list(SOLVERS).index("greedy"),
                         format_func=name, key="run_method")
        st.caption(METHODS.get(m, ("", ""))[1])
        tl = None
        if m in TIMED:
            tl = float(st.slider("Time to spend, seconds", 1, 120, 10, key=f"tl_{m}",
                                 help="This method keeps improving until the time runs out."))
        with st.expander("Advanced settings"):
            seed_ = int(st.number_input("Random seed for the method", 0, 10**6,
                                        int(inst.seed or 0), key="run_seed"))
            kw = settings(m, "run")
        if st.button("Make a plan", type="primary", width="stretch"):
            with st.spinner(f"Planning with {name(m)}" + (f", up to {tl:g} s" if tl else "")):
                try:
                    solve(m, kw, tl, seed_)
                except Exception as e:  # noqa: BLE001
                    st.error(f"The method stopped with an error: {e}")
        if ss.runs:
            st.markdown("### Your plans")
            labels = list(ss.runs)
            ss.active = st.radio("Show plan", labels, key=f"pick_{ss.pick_ver}",
                                 index=labels.index(ss.active) if ss.active in labels else 0)
            if st.button("Remove all plans"):
                ss.runs, ss.edit_hist = {}, []
                set_active(None)
                st.rerun()

    with right:
        if not ss.runs:
            st.markdown("### No plan yet")
            how("Pick a method on the left and press <b>Make a plan</b>. "
                "'Fair greedy' is a good start: it finishes instantly.")
            show(board(inst, np.zeros((inst.n, inst.H), bool)))
            how("This is the grid with nobody cut yet. Each row is an area, each column an "
                "hour. Light rows are critical areas that are never cut.")
            return
        R = ss.runs[ss.active]
        sol = R["sol"]
        mt = evaluate(inst, sol, lam=lam)   # re-score so a changed λ is reflected
        ok, viol = check_feasibility(inst, sol)
        pill = ("<span class='pill ok'>all rules kept</span>" if ok else
                f"<span class='pill bad'>{len(viol)} rule problem(s)</span>")
        st.markdown(f"### {ss.active} {pill}", unsafe_allow_html=True)
        c = st.columns(4)
        c[0].metric("Fairness (Gini)", fmt(mt["gini"]),
                    help="0 = every area lost the same hours. Lower is fairer.")
        c[1].metric("Hours without power, per area",
                    f"{mt['min_shed_hours']} to {mt['max_shed_hours']} h",
                    help="Fewest and most hours cut, over areas that can be cut.")
        c[2].metric("Extra power cut",
                    f"{100 * mt['overshoot_mw'] / max(inst.S.sum(), 1e-9):.1f}%",
                    help="How much more was cut than needed. Lower wastes less.")
        c[3].metric("Overall score", fmt(mt["objective"]),
                    help="Fairness + λ × extra cut share. Lower is better.")

        st.markdown("#### Who loses power, and when")
        how("Each row is an area, each column an hour. <b>Red</b> = power cut. "
            "Grey = power on (lighter = using more power). Light rows = critical areas, "
            "never cut. Hover over a cell for details.")
        show(board(inst, sol.x))

        a, b = st.columns(2)
        with a:
            st.markdown("#### Is the shortage covered every hour?")
            how("The black line is how much power must be cut. Red bars should reach it. "
                "Bars above the line are extra, unneeded cuts.")
            show(coverage_chart(inst, sol.x), 300)
        with b:
            st.markdown("#### How evenly are outages shared?")
            how("How many areas lost each number of hours. One tall bar means "
                "everyone was treated the same.")
            hrs = shed_hours(sol)[nc_mask]
            fig = go.Figure(go.Histogram(x=hrs, marker_color=INK,
                                         xbins=dict(size=1, start=hrs.min() - .5)))
            fig.update_layout(xaxis_title="hours without power", yaxis_title="areas",
                              bargap=0.15)
            show(fig, 300)

        if viol:
            st.markdown("#### Rule problems")
            kinds = pd.Series([v.split(":")[0] for v in viol]).value_counts()
            plain = {"coverage": "hour with too little power cut",
                     "protection": "critical area cut", "max_consec": "outage too long",
                     "min_gap": "power back too briefly",
                     "max_daily": "too many outage hours in a day", "shape": "wrong shape"}
            st.dataframe(pd.DataFrame({"problem": [plain.get(k, k) for k in kinds.index],
                                       "count": kinds.values}), hide_index=True)
            with st.expander("Full list of problems"):
                st.code("\n".join(viol[:2000]))

        with st.expander("More numbers"):
            c = st.columns(4)
            c[0].metric("Fairness weighted by people", fmt(mt["weighted_gini"]),
                        help="Gini where each area counts by its number of consumers.")
            c[1].metric("Extra power cut", f"{mt['overshoot_mw']:.1f} MWh")
            c[2].metric("Shortage not covered", f"{mt['unmet_mw']:.2f} MWh")
            c[3].metric("Total power cut", f"{mt['total_shed_mwh']:.1f} MWh")
            c = st.columns(4)
            c[0].metric("Score ignoring extra cuts", fmt(objective(inst, sol, lam=0.0)))
            c[1].metric("Separate outages", sum(len(runs(r)) for r in sol.x))
            c[2].metric("Time taken", f"{mt['runtime_s']:.3f} s")
            c[3].metric("Rule problems", mt["n_violations"])
            st.markdown("**Burden by type of area**")
            sh, mwh = shed_hours(sol), (inst.L * sol.x).sum(axis=1)
            rows = []
            for cl in CLASSES:
                k = np.array([c_ == cl for c_ in inst.cls])
                if k.any():
                    rows.append({"type": CLASS_NAME[cl], "areas": int(k.sum()),
                                 "average hours cut": round(float(sh[k].mean()), 2),
                                 "MWh cut per 1000 people":
                                     round(1000 * mwh[k].sum() / max(inst.consumers[k].sum(), 1), 3)})
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            v = np.sort(shed_hours(sol)[nc_mask].astype(float))
            cum = np.concatenate([[0], np.cumsum(v)]) / max(v.sum(), 1e-12)
            p = np.linspace(0, 1, len(cum))
            fig = go.Figure()
            fig.add_scatter(x=p, y=cum, name="this plan", line=dict(color=RED, width=2))
            fig.add_scatter(x=[0, 1], y=[0, 1], name="perfectly fair",
                            line=dict(color=MUTE, dash="dot"))
            fig.update_layout(title="Fairness curve (Lorenz): closer to the dotted line is fairer",
                              xaxis_title="share of areas", yaxis_title="share of outage hours")
            show(fig, 300)

        meta = sol.meta
        with st.expander("Under the hood (method details)"):
            tr = meta.get("trace") or meta.get("trace_model") or (
                meta.get("child_meta") or {}).get("trace")
            if tr:
                arr = np.array([(e, o) for e, o in tr if o is not None and math.isfinite(o)])
                if len(arr):
                    fig = go.Figure(go.Scatter(x=arr[:, 0], y=arr[:, 1], mode="lines+markers",
                                               line=dict(color=RED, shape="hv")))
                    fig.update_layout(title="Best score found over time",
                                      xaxis_title="seconds", yaxis_title="score")
                    show(fig, 260)
            if isinstance(meta.get("moves"), dict):
                st.markdown("Changes tried and accepted")
                st.dataframe(pd.DataFrame(meta["moves"]).T, width="stretch")
            if "objectives" in meta:
                st.markdown("Score of each parallel try")
                st.bar_chart(pd.Series(meta["objectives"], name="score"))
            if R["method"].startswith("ilp") and "H_ref" in meta:
                st.markdown(
                    f"Solver status **{meta.get('status')}**, optimality gap "
                    f"{fmt(meta.get('gap'))}, {meta.get('n_vars')} variables, "
                    f"{meta.get('n_constraints')} constraints. Plan returned from: "
                    f"**{meta.get('source')}**. Model score of this plan: "
                    f"{model_objective_value(inst.L, inst.S, nc_mask, sol.x, meta['H_ref'], meta.get('fairness', 'gini'), lam):.6f} "
                    f"(reference hours {meta['H_ref']:.1f}; default would be "
                    f"{default_h_ref(inst.L, inst.S, nc_mask):.1f}).")
            clean = {k: v for k, v in meta.items() if k not in ("trace", "trace_model",
                                                                "child_meta")}
            st.json(json.loads(json.dumps(clean, default=lambda o: o.tolist()
                                          if hasattr(o, "tolist") else str(o))))

        st.markdown("#### Look at one area and try a change")
        how("Pick an area to see its load and outages. Then switch one hour on or off: "
            "the whole plan is checked again against the rules.")
        fc_, ed_ = st.columns([1.4, 1], gap="large")
        fc = FlipChecker(sol.x, inst.params, nc_mask)
        with fc_:
            opts_i = list(row_order(inst))
            first_nc = next((k for k, j in enumerate(opts_i) if inst.cls[j] != "critical"), 0)
            i = int(st.selectbox("Area", opts_i, index=first_nc, key="insp_i",
                                 format_func=lambda i: f"Area {i}, {inst.cls[i]}, "
                                                       f"{inst.L[i].mean():.1f} MW on average"))
            row = sol.x[i]
            fig = go.Figure(go.Bar(x=hour_labels(inst, short=True), y=inst.L[i],
                                   marker_color=np.where(row, RED, "#8796a2")))
            fig.update_layout(yaxis_title="MW", title="Load of this area; red hours are cut")
            show(fig, 260)
            rr = runs(row)
            tv = temporal_violations(row, inst.params, i)
            outages = ", ".join(f"{s % 24:02d}:00 for {ln} h" for s, ln in rr) or "none"
            st.markdown(f"Outages: {outages}.  \n"
                        + ("Rule problems: " + "; ".join(tv) if tv else
                           "This area keeps all the outage rules."))
        with ed_:
            t = int(st.slider("Hour to change", 0, inst.H - 1, 18 % inst.H, key="ed_t",
                              format="slot %d"))
            allowed = fc.can_flip(i, t)
            now = "cut" if sol.x[i, t] else "on"
            st.markdown(f"Area {i} at {t % 24:02d}:00 is **{now}**. Changing it "
                        f"**{'keeps' if allowed else 'breaks'}** this area's outage rules.")
            b1, b2 = st.columns(2)
            if b1.button("Switch this hour", width="stretch", type="primary"):
                x2 = sol.x.copy()
                x2[i, t] = not x2[i, t]
                ss.edit_hist.append((ss.active, sol))
                new = Solution(x2, solver_name="manual change", runtime_s=0.0,
                               meta={"changed_from": ss.active})
                ss.runs["Manual change"] = {"sol": new, "metrics": evaluate(inst, new, lam=lam),
                                            "method": "manual"}
                set_active("Manual change")
                st.rerun()
            if b2.button("Undo", width="stretch", disabled=not ss.edit_hist):
                lbl, prev = ss.edit_hist.pop()
                if lbl == "Manual change":
                    ss.runs[lbl]["sol"] = prev
                    ss.runs[lbl]["metrics"] = evaluate(inst, prev, lam=lam)
                else:
                    ss.runs.pop("Manual change", None)
                set_active(lbl)
                st.rerun()
            st.download_button("Download this plan (CSV)",
                               pd.DataFrame(sol.x.astype(int),
                                            index=[f"area {k}" for k in range(inst.n)]).to_csv(),
                               file_name="plan.csv", width="stretch")


def page_compare():
    topbar("Compare methods")
    how("Pick some methods and press <b>Compare</b>. They all plan the same grid, and the "
        "table ranks them by overall score (lower is better).")
    picks = st.multiselect("Methods", list(SOLVERS), default=BASIC, format_func=name,
                           key="cmp_pick")
    slow = [p for p in picks if p in TIMED]
    tl_c = 5.0
    if slow:
        tl_c = float(st.slider("Time for each slower method, seconds", 1, 120, 5, key="cmp_tl"))
        st.caption(f"This will take about {len(slow) * tl_c:g} seconds.")
    with st.expander("Advanced settings"):
        cseed = int(st.number_input("Random seed for the methods", 0, 10**6, int(inst.seed or 0),
                                    key="cmp_seed"))
        optstr = st.text_input("Method settings, command-line style", "", key="cmp_opts",
                               placeholder="fairness=range, local_search.mode=hill")
        st.caption("Same syntax as `python -m loadshed.run --solver-opts`. A plain key goes to "
                   "every method that has it; `method.key=value` targets one method.")
    if st.button("Compare", type="primary", disabled=not picks):
        try:
            opts = parse_solver_opts(optstr.replace(" ", ""))
        except SystemExit as e:
            st.error(str(e))
            opts = None
        if opts is not None:
            rows, bar = [], st.progress(0.0)
            for k, m_ in enumerate(picks):
                bar.progress(k / len(picks), f"Running {name(m_)}")
                try:
                    sol = build_solver(m_, opts, lam).solve(
                        inst, time_limit=tl_c if m_ in TIMED else None, seed=cseed)
                    mt = evaluate(inst, sol, lam=lam)
                    rows.append({"n": inst.n, "D": inst.D, "seed": inst.seed, "solver": m_,
                                 "lam": lam, **mt, "status": sol.meta.get("status", ""),
                                 "gap": sol.meta.get("gap")})
                    ss.runs[f"{name(m_)} (from Compare)"] = {"sol": sol, "metrics": mt,
                                                             "method": m_}
                except (SystemExit, Exception) as e:  # noqa: BLE001
                    st.error(f"{name(m_)}: {e}")
            bar.empty()
            ss.cmp_rows = rows
    rows = ss.get("cmp_rows")
    if not rows:
        return
    df = pd.DataFrame(rows)
    nice = pd.DataFrame({
        "method": [name(s) for s in df.solver],
        "rules kept": np.where(df.feasible, "yes", "no"),
        "fairness (Gini)": df.gini.round(4),
        "hours cut, min to max": [f"{a} to {b}" for a, b in zip(df.min_shed_hours,
                                                                df.max_shed_hours)],
        "extra power cut": [f"{100 * o / max(inst.S.sum(), 1e-9):.1f}%" for o in df.overshoot_mw],
        "overall score": df.objective.round(4),
        "time, s": df.runtime_s.round(3)}).sort_values("overall score")
    st.markdown("#### Ranking")
    st.dataframe(nice, hide_index=True, width="stretch")
    a, b = st.columns(2)
    with a:
        st.markdown("#### Overall score")
        how("Lower is better. Log scale, so small gaps near the bottom still show.")
        fig = go.Figure(go.Bar(x=[name(s) for s in df.solver],
                               y=df.objective.replace(np.inf, np.nan),
                               marker_color=[colour(s) for s in df.solver],
                               text=[fmt(v) for v in df.objective], textposition="outside"))
        fig.update_layout(yaxis_type="log")
        show(fig, 330)
    with b:
        st.markdown("#### Fairness against wasted power")
        how("Bottom left is best: fair, and little extra power cut.")
        fig = go.Figure()
        for _, r in df.iterrows():
            fig.add_scatter(x=[r.gini], y=[100 * r.overshoot_mw / max(inst.S.sum(), 1e-9)],
                            mode="markers+text", text=[name(r.solver)],
                            textposition="top center", showlegend=False,
                            marker=dict(size=13, color=colour(r.solver)))
        fig.update_layout(xaxis_title="fairness (Gini)", yaxis_title="extra power cut, %")
        show(fig, 330)
    st.markdown("#### The plans side by side")
    cols = st.columns(2)
    for k, s in enumerate(df.solver):
        R = ss.runs.get(f"{name(s)} (from Compare)")
        if R:
            with cols[k % 2]:
                st.markdown(f"**{name(s)}**, Gini {R['metrics']['gini']:.4f}")
                show(board(inst, R["sol"].x, h=280))
    st.caption("Each compared plan is also listed on the Plan page.")
    with st.expander("Command-line table and download"):
        st.code(format_table(rows))
        st.download_button("Download results (CSV)", df.to_csv(index=False),
                           file_name="compare.csv")


def page_grid():
    topbar("About this grid")
    counts = pd.Series(inst.cls).value_counts()
    c = st.columns(4)
    c[0].metric("Critical areas (never cut)", int(counts.get("critical", 0)))
    c[1].metric("Industrial areas", int(counts.get("industrial", 0)))
    c[2].metric("Residential areas", int(counts.get("residential", 0)))
    c[3].metric("People served", f"{int(inst.consumers.sum()):,}")
    if rep.ok:
        st.success(f"Quick check passed: the shortage looks possible to cover. At the tightest "
                   f"point it needs {100 * rep.max_ratio:.0f}% of what the rules allow.")
    else:
        st.error("Quick check failed: no plan can cover this shortage under these rules. "
                 "Try a smaller shortage or looser outage rules.")
        for s_ in rep.issues:
            st.markdown(f"- {s_}")
    st.caption(f"Under these rules one area can be cut at most "
               f"{max_shed_slots(inst.H, inst.params)} hours over the whole period. "
               "The quick check tests necessary conditions only: passing it does not "
               "guarantee a plan exists.")
    a, b = st.columns(2)
    with a:
        st.markdown("#### Demand, and how much must be cut")
        how("Total demand, the part that may be cut (not critical), and the shortage.")
        t = hour_labels(inst, short=True)
        fig = go.Figure()
        fig.add_scatter(x=t, y=inst.total_load, name="total demand", line=dict(color=INK))
        fig.add_scatter(x=t, y=inst.noncritical_load, name="may be cut", line=dict(color=MUTE))
        fig.add_scatter(x=t, y=inst.S, name="must be cut", line=dict(color=RED, width=2))
        fig.update_layout(yaxis_title="MW")
        show(fig, 320)
    with b:
        st.markdown("#### Daily demand pattern by type of area")
        how("Homes peak in the evening; industry is flat in working hours; critical areas "
            "are nearly constant. 1.0 = the area's average.")
        fig = go.Figure()
        for cl in CLASSES:
            fig.add_scatter(x=[f"{h:02d}:00" for h in range(24)], y=daily_curve(cl),
                            name=CLASS_NAME[cl], line=dict(color=CLASS_COL[cl], width=2))
        fig.update_layout(yaxis_title="multiple of average")
        show(fig, 320)
    with st.expander("More: shortage tightness and the area list"):
        ratio = inst.S / np.maximum(inst.noncritical_load, 1e-9)
        fig = go.Figure(go.Scatter(x=hour_labels(inst, short=True), y=ratio,
                                   line=dict(color=RED, width=2)))
        fig.add_hline(y=MAX_SHORTFALL_OF_NONCRITICAL, line_dash="dot", line_color=MUTE,
                      annotation_text="the generator never goes above this")
        fig.update_layout(title="Share of cuttable power that must be cut, per hour",
                          yaxis_title="share")
        show(fig, 280)
        st.dataframe(pd.DataFrame({"area": range(inst.n), "type": inst.cls,
                                   "average MW": inst.L.mean(axis=1).round(3),
                                   "peak MW": inst.L.max(axis=1).round(3),
                                   "people": inst.consumers}),
                     hide_index=True, width="stretch")


def page_results():
    st.markdown("""<div class="topbar"><div><b>Project results</b></div>
<div class="chips"><em>every method on many grids</em><em>results_v2 holds the final numbers</em>
</div></div>""", unsafe_allow_html=True)
    dirs = sorted(p.name for p in ROOT.iterdir() if p.is_dir() and p.name.startswith("results"))
    rd = st.selectbox("Results folder", dirs, key="exp_dir",
                      index=dirs.index("results_v2") if "results_v2" in dirs else 0)
    rpath, figdir = ROOT / rd, ROOT / rd.replace("results", "figures")
    s1, s2, s3, s4, s5 = st.tabs(["Summary", "Charts", "Explore the data", "Tables",
                                  "Re-run (advanced)"])

    with s1:
        f = rpath / "summary.md"
        st.markdown(f.read_text(encoding="utf-8") if f.exists() else
                    "No summary yet. Build it under 'Re-run (advanced)'.")
        tf = rpath / "tuning_summary.md"
        if tf.exists():
            with st.expander("How the method settings were tuned"):
                st.markdown(tf.read_text(encoding="utf-8"))

    with s2:
        figs = sorted(figdir.glob("*.png")) if figdir.exists() else []
        if not figs:
            st.info(f"No charts in {figdir.name}/.")
        cols = st.columns(2)
        for k, p in enumerate(figs):
            cols[k % 2].image(str(p), caption=p.name, width="stretch")

    with s3:
        try:
            from experiments.aggregate import load as load_results
            raw = load_results(str(rpath))
        except Exception as e:  # noqa: BLE001
            raw = None
            st.info(f"No run data here ({e}).")
        if raw is not None:
            how("Pick an experiment and a measure; the chart shows the average per setting, "
                "with error bars for the spread between grids.")
            c1, c2, c3 = st.columns(3)
            ex = c1.selectbox("Experiment", sorted(raw.experiment.unique()), key="ex_e")
            d = raw[raw.experiment == ex]
            measures = {"overall score": "objective", "fairness (Gini)": "gini",
                        "fairness weighted by people": "weighted_gini",
                        "extra power cut, MWh": "overshoot_mw",
                        "shortage not covered, MWh": "unmet_mw", "time, s": "runtime_s",
                        "optimality gap": "gap", "most hours cut": "max_shed_h"}
            ml = c2.selectbox("Measure", list(measures), key="ex_m")
            metric = measures[ml]
            xs = [k for k in ("n", "lam", "D", "budget_s", "seed") if d[k].nunique() > 1] or ["n"]
            xk = c3.selectbox("Across", xs, key="ex_x",
                              format_func=lambda k: {"n": "number of areas", "lam": "λ",
                                                     "D": "days", "budget_s": "time budget",
                                                     "seed": "grid"}[k])
            variants = sorted(d.variant.unique())
            sel = st.multiselect("Methods", variants, default=variants[:10], key="ex_v")
            dd = d[d.variant.isin(sel) & d.feasible]
            g = dd.groupby(["variant", xk])[metric].agg(["mean", "std"]).reset_index()
            fig = go.Figure()
            for v in sel:
                q = g[g.variant == v]
                if len(q):
                    fig.add_scatter(x=q[xk], y=q["mean"], name=v, mode="lines+markers",
                                    error_y=dict(array=q["std"].fillna(0), thickness=1),
                                    line=dict(color=VARIANT_COL.get(v.split("[")[0], colour(v.split("[")[0])),
                                              width=2))
            logy = metric in ("objective", "runtime_s", "gini") and (g["mean"] > 0).all()
            fig.update_layout(xaxis_title=xk, yaxis_title=ml,
                              xaxis_type="log" if xk == "n" else None,
                              yaxis_type="log" if logy else None)
            show(fig, 420)
            with st.expander(f"The {len(dd)} rows behind this chart"):
                st.dataframe(dd.drop(columns=["extra"]), width="stretch")

    with s4:
        files = (sorted((rpath / "tables").glob("*.csv")) if (rpath / "tables").exists() else []) \
            + sorted(rpath.glob("*.csv"))
        if files:
            pk = st.selectbox("Table", files, key="tbl",
                              format_func=lambda p: str(p.relative_to(rpath)))
            st.dataframe(pd.read_csv(pk), width="stretch", hide_index=True)
            st.download_button("Download", pk.read_bytes(), file_name=pk.name)
        else:
            st.info("No tables in this folder.")

    with s5:
        def run_py(args: list[str], timeout=900) -> str:
            r = subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True,
                               text=True, timeout=timeout, encoding="utf-8", errors="replace",
                               env={**os.environ, "PYTHONIOENCODING": "utf-8"})
            return (r.stdout + ("\n" + r.stderr if r.stderr.strip() else "")).strip()

        st.markdown("#### Rebuild from the saved data")
        how(f"Recreates the summary and tables in {rd}/ and the charts in {figdir.name}/ "
            "from the saved runs. Nothing is re-solved; takes a few seconds.")
        c1, c2, c3 = st.columns(3)
        if c1.button("Rebuild summary", width="stretch"):
            with st.spinner("Working"):
                st.code(run_py(["-m", "experiments.aggregate", rd])[-6000:])
        if c2.button("Redraw charts", width="stretch"):
            with st.spinner("Working"):
                st.code(run_py(["-m", "experiments.plot", rd, figdir.name])[-6000:])
        if c3.button("Rebuild tuning summary", width="stretch",
                     disabled=not (rpath / "tuning.csv").exists()):
            with st.spinner("Working"):
                st.code(run_py(["-m", "experiments.tuning", rd])[-6000:])

        st.markdown("#### Run the experiments again")
        how("Quick mode is a short test run that writes to separate *_quick folders, so the "
            "real results are not touched. A full run takes hours.")
        runner = st.radio("Experiment set", ["Final (run_v2)", "First round (run_experiments)"],
                          horizontal=True, key="runner")
        mod = "experiments.run_v2" if runner.startswith("Final") else "experiments.run_experiments"
        choices = (["e1", "e1mc", "e4", "e5", "e6a", "tune-greedy", "tune-ls", "all"]
                   if mod.endswith("v2") else ["e1", "e2", "e3", "e4", "e5", "e6", "all"])
        which = st.multiselect("Experiments", choices, default=[choices[0]], key="which")
        c1, c2 = st.columns(2)
        quick = c1.checkbox("Quick test run", True, key="quick")
        jobs = int(c2.number_input("Parallel jobs", 1, 64, max(1, (os.cpu_count() or 2) // 2),
                                   key="jobs"))
        args = ["-m", mod, *which, "--jobs", str(jobs)] + (["--quick"] if quick else [])
        st.code("python " + " ".join(args))
        if not quick:
            st.warning("Not in quick mode: this adds to the real results folders and takes hours.")
        c1, c2 = st.columns(2)
        if c1.button("Show what would run", width="stretch", disabled=not which):
            with st.spinner("Planning"):
                st.code(run_py(args + ["--dry-run"], timeout=300)[-8000:])
        proc = ss.bg_proc
        busy = proc is not None and proc["p"].poll() is None
        if c2.button("Start in background", width="stretch", type="primary",
                     disabled=busy or not which):
            log = ROOT / "dashboard" / "last_run.log"
            p = subprocess.Popen([sys.executable, *args], cwd=ROOT,
                                 stdout=open(log, "w", encoding="utf-8"),
                                 stderr=subprocess.STDOUT,
                                 env={**os.environ, "PYTHONIOENCODING": "utf-8"})
            ss.bg_proc = {"p": p, "log": log, "cmd": " ".join(args), "t0": time.time()}
            st.rerun()
        if proc is not None:
            state = "running" if busy else f"finished (exit code {proc['p'].returncode})"
            st.markdown(f"Background run: **{state}**, {(time.time() - proc['t0']) / 60:.1f} min.")
            b1, b2 = st.columns(2)
            b1.button("Refresh", width="stretch")
            if busy and b2.button("Stop", width="stretch"):
                proc["p"].terminate()
                st.rerun()
            try:
                st.code(proc["log"].read_text(encoding="utf-8", errors="replace")[-6000:]
                        or "(no output yet)")
            except OSError:
                pass


# ================================================================== navigation and the grid
PAGES = {
    "home": st.Page(page_home, title="How it works", icon=":material/menu_book:",
                    default=True),
    "plan": st.Page(page_plan, title="Plan", icon=":material/bolt:", url_path="plan"),
    "compare": st.Page(page_compare, title="Compare", icon=":material/leaderboard:",
                       url_path="compare"),
    "grid": st.Page(page_grid, title="About this grid", icon=":material/hub:", url_path="grid"),
    "results": st.Page(page_results, title="Project results", icon=":material/insights:",
                       url_path="results"),
}
nav = st.navigation({"Start here": [PAGES["home"]],
                     "Planner": [PAGES["plan"], PAGES["compare"], PAGES["grid"]],
                     "Research": [PAGES["results"]]}, position="sidebar")

with st.sidebar:
    st.markdown("## Your grid")
    st.caption("A made-up power grid to plan for. The defaults work; change anything "
               "and the grid is rebuilt.")
    src = st.radio("Grid source", ["Create one", "Load a saved file"], horizontal=True, key="src")
    if src == "Create one":
        n = st.slider("Number of areas (feeders)", 5, 500, 50, 5, key="g_n",
                      help="Each feeder is a power line that serves one area.")
        D = st.slider("Days to plan", 1, 7, 1, key="g_D")
        sf = st.slider("Power shortage, % of demand", 1, 40, 15, key="g_sf",
                       help="How much of the demand cannot be supplied and must be cut.")
        cf = st.slider("Critical areas, % (never cut)", 0, 50, 8, key="g_cf",
                       help="Areas like hospitals that must always keep power.")
        seed = st.number_input("Grid number (seed)", 0, 10**6, 200, key="g_seed",
                               help="Change it to get a different random grid of the same size.")
        with st.expander("Outage rules", expanded=True):
            mc = st.slider("Longest outage in a row, hours", 1, 6, 2, key="g_mc")
            mg = st.slider("Power back for at least, hours", 0, 6, 2, key="g_mg",
                           help="After an outage ends, the area keeps power this long before "
                                "it can be cut again.")
            md = st.slider("Most outage hours per day", 0, 24, 6, key="g_md")
        try:
            inst, gen_warn = make_grid(int(n), int(D), int(seed), sf / 100, cf / 100,
                                       int(mc), int(mg), int(md))
        except ValueError as e:
            st.error(str(e))
            st.stop()
    else:
        up = st.file_uploader("Grid file (.json)", type="json", key="up")
        if up is None:
            st.info("Load a file saved with 'Save this grid'.")
            st.stop()
        try:
            inst, gen_warn = grid_from_json(up.getvalue().decode("utf-8")), []
        except Exception as e:  # noqa: BLE001
            st.error(f"That file is not a valid grid: {e}")
            st.stop()
    st.download_button("Save this grid", grid_to_json(inst),
                       file_name=f"grid_{inst.n}areas_{inst.D}days_{inst.seed}.json",
                       mime="application/json", width="stretch")
    with st.expander("Scoring weight (advanced)"):
        lam = st.number_input("Weight of extra power cut (λ)", 0.0, 100.0, 1.0, step=0.1,
                              key="lam")
        st.caption("Score = fairness (Gini) + λ × extra power cut ÷ shortage. "
                   "Higher λ cares more about not cutting too much.")

# the list of plans belongs to one grid
sig = (inst.n, inst.D, inst.seed, float(inst.S.sum()), inst.params)
if ss.get("sig") != sig:
    ss.sig, ss.runs, ss.edit_hist = sig, {}, []
    ss.pop("cmp_rows", None)
    set_active(None)

rep = sanity_check(inst)
nc_mask = inst.noncritical_mask
for w in gen_warn:
    st.warning("This grid may be impossible to plan: " + w)

nav.run()
