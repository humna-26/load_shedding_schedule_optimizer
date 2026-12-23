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
import sys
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
                      evaluate, generate_instance, runs, sanity_check, shed_hours)
from loadshed.evaluate import COVER_TOL, temporal_violations  # noqa: E402
from loadshed.generator import MAX_SHORTFALL_OF_NONCRITICAL, daily_curve, max_shed_slots  # noqa: E402
from loadshed.run import _coerce, parse_solver_opts  # noqa: E402
from loadshed.solvers import SOLVERS, FlipChecker  # noqa: E402
from loadshed.solvers.greedy import TIEBREAKS  # noqa: E402
from loadshed.solvers.ilp import FAIRNESS_MODES, ILPSolver  # noqa: E402
from loadshed.solvers.local_search import DEFAULT_WEIGHTS, MOVES, LocalSearchSolver  # noqa: E402

st.set_page_config(page_title="Load-shedding planner", layout="wide",
                   initial_sidebar_state="expanded")

RED, INK, MUTE = "#e8251a", "#0c0d0e", "#5b646c"
CLASS_COL = {"critical": "#5b646c", "industrial": "#257de0", "residential": "#f47230"}
CLASS_NAME = {"critical": "Critical (hospitals etc.)", "industrial": "Industrial",
              "residential": "Residential"}

# The methods offered in the dashboard: the same seven as in the presentation.
# key: (friendly name, one-line description, colour)
METHODS = {
    "greedy": ("Greedy", "Fast. Every hour it switches off the areas that have lost the least "
               "power so far.", "#257de0"),
    "local_search": ("Simulated annealing", "Starts from the greedy plan and keeps making small "
                     "changes that improve it. Sometimes accepts a worse change so it does not "
                     "get stuck. Runs for the time you give it.", "#f47230"),
    "hill": ("Hill climbing", "Like simulated annealing, but only keeps changes that do not make "
             "the plan worse. Simpler, and gets stuck sooner.", "#ee7fac"),
    "ilp": ("Exact solver (ILP)", "Turns the problem into one big maths puzzle and lets a solver "
            "(OR-Tools) search for the best plan. Only finishes on very small grids.", "#00b894"),
    "round_robin": ("Taking turns", "Simple baseline. Goes around the list of areas in a "
                    "circle.", "#008a17"),
    "random": ("Random", "Baseline. Picks areas at random every hour.", "#6a4ce2"),
    "static": ("Static list", "Unfair on purpose, for comparison. Always cuts the same big "
               "areas first.", "#ec4647"),
}
# Which solver in the code runs each method, and its fixed settings.
SOLVER_OF = {"hill": ("local_search", {"mode": "hill"})}


def solver_of(m: str) -> tuple[str, dict]:
    return SOLVER_OF.get(m, (m, {}))


BASIC = ["greedy", "static", "round_robin", "random"]
TIMED = ["local_search", "hill", "ilp"]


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
.stats { display:grid; grid-template-columns:repeat(auto-fit,minmax(130px,1fr)); gap:12px;
  margin:4px 0 22px; }
.stat { background:#fff; border:1px solid var(--line); border-radius:12px; padding:14px 16px;
  transition: transform .2s var(--ease), box-shadow .2s var(--ease); }
.stat:hover { transform:translateY(-2px); box-shadow:0 10px 24px rgba(12,13,14,.08); }
.stat small { display:block; color:#4b535a; font-size:14px; font-weight:500; }
.stat b { display:block; font:600 28px/1.15 "Inter Tight",sans-serif; color:var(--ink);
  margin:6px 0 4px; overflow-wrap:break-word; }
.stat span { display:block; color:#6b747c; font-size:13px; line-height:1.35; }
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


def stat_cards(items):
    """Score cards that wrap instead of cutting text off with '...'."""
    cards = "".join(f'<div class="stat"><small>{label}</small><b>{value}</b><span>{note}</span></div>'
                    for label, value, note in items)
    st.markdown(f'<div class="stats">{cards}</div>', unsafe_allow_html=True)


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
# The few settings shown under "Advanced settings". All others keep the default values
# that were tuned and used in the experiments.
SIMPLE_SETTINGS = {
    "greedy": ["tiebreak", "continue_bonus"],
    "local_search": ["init", "accept0", "restarts"],
    "hill": ["init", "restarts"],
    "ilp": ["fairness", "num_workers", "warm_start", "keep_best"],
}
SIMPLE_LABELS = {
    "tiebreak": "If two areas have lost the same hours, switch off first",
    "continue_bonus": "Keep an area that is already off, off for one more hour",
    "init": "Start from the plan made by",
    "accept0": "How often to accept a worse change at the start",
    "restarts": "Number of fresh starts",
    "fairness": "How to measure fairness",
    "num_workers": "Processor cores to use (empty = all)",
    "warm_start": "Give it the greedy plan as a starting point",
    "keep_best": "If the greedy plan is better, use that instead",
}
SIMPLE_HELP = {
    "tiebreak": "Only matters when two areas are tied on hours lost.",
    "continue_bonus": "Gives fewer, longer outages and less switching on and off.",
    "init": "The method that makes the first plan, which is then improved step by step.",
    "accept0": "0.1 means about 1 worse change in 10 is accepted at the start. Higher tries "
               "more new ideas. 0 makes it behave like hill climbing.",
    "restarts": "Splits the time into this many separate tries and keeps the best plan.",
    "fairness": "Gini is the real fairness score but slow on big grids. The gap between "
                "the most and least cut area is quicker to work with.",
    "num_workers": "More cores usually find a better plan in the same time.",
    "warm_start": "The solver then has a good plan from the very first second.",
    "keep_best": "So the result is never worse than greedy.",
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
    "warm_start": "Give the optimiser the greedy plan as a starting point, so it has a "
                  "good plan from the first second.",
    "feasibility_only": "Stop as soon as any plan that keeps all the rules is found, without "
                        "trying to make it fair.",
    "load_scale": "The optimiser works in whole numbers, so loads are multiplied by this and "
                  "rounded. Higher is more precise but can be slower.",
    "max_deterministic_time": "A work limit instead of a clock limit, so the same run gives "
                              "the same answer every time. Use it with 1 CPU thread. Leave "
                              "empty to use the time limit only.",
    "keep_best": "Compare the optimiser's plan with the greedy plan and return whichever "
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
           "init": ["greedy", "round_robin", "random", "static"],
           "base": [s for s in SOLVERS if s not in ("multistart", "ls_sa_x8", "ls_hill_x8")]}
CHOICE_TEXT = {"load_asc": "the one using less power", "load_desc": "the one using more power",
               "sa": "annealing", "hill": "hill climbing", "gini": "Gini (accurate, slower)",
               "range": "Gap between most and least cut (faster)"}


def params_of(m: str) -> list[inspect.Parameter]:
    keep = SIMPLE_SETTINGS.get(m)
    m, preset = solver_of(m)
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
    ps = [p for p in ps if p.name != "lam" and p.name not in preset]   # λ is set in the sidebar
    return [p for p in ps if keep is None or p.name in keep]


def settings(m: str, prefix: str) -> dict:
    """A widget per constructor argument, two per row. Returns changed values only."""
    kw = {}
    ps = params_of(m)
    if not ps:
        return kw
    cols = st.columns(2)
    for j, p in enumerate(ps):
        d, key, col = p.default, f"{prefix}_{m}_{p.name}", cols[j % 2]
        lbl = SIMPLE_LABELS.get(p.name, LABELS.get(p.name, p.name))
        tip = SIMPLE_HELP.get(p.name, DESCR.get(p.name))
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


def make_solver(m: str, kw: dict | None = None):
    real, preset = solver_of(m)
    args = {**preset, **(kw or {})}
    if "lam" in inspect.signature(SOLVERS[real].__init__).parameters:
        args["lam"] = lam
    return SOLVERS[real](**args)


def solve(m: str, kw: dict, time_limit, seed: int) -> str:
    sol = make_solver(m, kw).solve(inst, time_limit=time_limit, seed=seed)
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
press <i>Make a plan</i>. 'Greedy' finishes instantly.</p></div>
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
        for m in METHODS:
            st.markdown(f'<div class="mcard" style="--c:{colour(m)};margin-bottom:8px">'
                        f'<b>{name(m)}</b><span>{METHODS[m][1]}</span></div>',
                        unsafe_allow_html=True)


def page_plan():
    topbar("Plan")
    left, right = st.columns([1.15, 2], gap="large")
    with left:
        st.markdown("### Choose a method")
        m = st.selectbox("Method", list(METHODS), index=0,
                         format_func=name, key="run_method")
        st.caption(METHODS.get(m, ("", ""))[1])
        tl = None
        if m in TIMED:
            tl = float(st.slider("Time to spend, seconds", 1, 120, 10, key=f"tl_{m}",
                                 help="This method keeps improving until the time runs out."))
        with st.expander("Advanced settings"):
            st.caption("Optional. The defaults are the settings we used in our experiments.")
            kw = settings(m, "run")
            seed_ = int(st.number_input("Random seed (change it to get a different result)", 0,
                                        10**6, int(inst.seed or 0), key="run_seed",
                                        help="Only changes methods that use chance, such as "
                                             "Random and Simulated annealing."))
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
                "'Greedy' is a good start: it finishes instantly.")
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
        how(f"Made in {sol.runtime_s:.2f} seconds.")
        g, lo, hi = mt["gini"], mt["min_shed_hours"], mt["max_shed_hours"]
        verdict = ("perfectly fair" if g < 0.0005 else "very fair" if g < 0.02 else
                   "fair" if g < 0.08 else "uneven" if g < 0.25 else "unfair")
        stat_cards([
            ("Fairness (Gini)", f"{g:.3f}" if math.isfinite(g) else "n/a",
             f"{verdict} · 0 is perfect"),
            ("Hours without power", f"{lo} h" if lo == hi else f"{lo} to {hi} h",
             "same for every area" if lo == hi else "fewest to most, per area"),
            ("Extra power cut", f"{100 * mt['overshoot_mw'] / max(inst.S.sum(), 1e-9):.1f}%",
             "cut more than needed"),
            ("Overall score",
             f"{mt['objective']:.3f}" if math.isfinite(mt["objective"]) else "no valid plan",
             "lower is better"),
        ])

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
            st.markdown("#### How many hours did each area lose?")
            hrs = shed_hours(sol)[nc_mask].astype(int)
            if hrs.min() == hrs.max():
                how(f"All {len(hrs)} areas lost exactly <b>{hrs.min()} hours</b>. "
                    "Everyone was treated the same: perfectly fair.")
            else:
                how(f"Areas lost between <b>{hrs.min()}</b> and <b>{hrs.max()} hours</b>. "
                    "Each bar counts the areas that lost that many hours. "
                    "The fewer bars, the fairer the plan.")
            hours = np.arange(hrs.min(), hrs.max() + 1)
            counts = np.bincount(hrs - hrs.min(), minlength=len(hours))
            fig = go.Figure(go.Bar(x=[f"{h} h" for h in hours], y=counts, marker_color=RED,
                                   text=[f"{c} areas" if c else "" for c in counts],
                                   textposition="outside", cliponaxis=False,
                                   hovertemplate="%{y} areas lost %{x}<extra></extra>"))
            fig.update_layout(xaxis_title="hours without power",
                              yaxis_title="number of areas", bargap=0.35,
                              yaxis_range=[0, counts.max() * 1.2])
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
            if b1.button("Switch", width="stretch", type="primary"):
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
    picks = st.multiselect("Methods", list(METHODS), default=BASIC, format_func=name,
                           key="cmp_pick")
    slow = [p for p in picks if p in TIMED]
    tl_c = 5.0
    if slow:
        tl_c = float(st.slider("Time for each slower method, seconds", 1, 120, 5, key="cmp_tl"))
        st.caption(f"This will take about {len(slow) * tl_c:g} seconds.")
    with st.expander("Advanced settings"):
        cseed = int(st.number_input("Random seed for the methods", 0, 10**6, int(inst.seed or 0),
                                    key="cmp_seed"))
    if st.button("Compare", type="primary", disabled=not picks):
        rows, bar = [], st.progress(0.0)
        for k, m_ in enumerate(picks):
            bar.progress(k / len(picks), f"Running {name(m_)}")
            try:
                sol = make_solver(m_).solve(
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


FIGURES = {   # report charts: plain title, what to look for
    "F1_objective_vs_n.png": ("Score as the grid gets bigger",
        "Lower is better. The red line (ls_sa) is lowest at every size."),
    "F1mc_objective_vs_n_8cores.png": ("Score as the grid gets bigger, with 8 processor cores",
        "With 8 cores the exact solver keeps up on small grids; from 200 areas annealing wins."),
    "F5_cumulative_gini_by_day.png": ("Fairness day by day over a week",
        "Greedy is fair every single day; annealing is uneven at first but fairest by day 7."),
    "F2_pareto_gini_overshoot.png": ("Fairness against wasted power (changing λ)",
        "A bigger λ wastes less power but is a little less fair."),
    "F4_ilp_proof_time.png": ("How long the exact solver needs on small grids",
        "The time explodes as areas are added; from 12 areas it never finishes."),
    "F3_runtime_and_model_size.png": ("How long each method takes",
        "Greedy stays under a second even at 1,000 areas."),
    "F6_burden_by_class.png": ("Who loses power: hospitals, industry and homes",
        "Hospitals are never cut; homes and industry share the cuts."),
    "F7_paired_differences.png": ("Simulated annealing against each other method, grid by grid",
        "Each dot is one grid. Below zero means annealing did better there."),
    "F8_tuning.png": ("How we chose each method's settings",
        "Settings were picked on practice grids before the test grids were used."),
}
LEGEND_KEY = ("In these charts: <b>ls_sa</b> = Simulated annealing, "
              "<b>ls_hill</b> = Hill climbing, <b>ilp_gini / ilp_range</b> = Exact solver (ILP), "
              "<b>greedy</b> = Greedy, <b>round_robin</b> = Taking turns, "
              "<b>static</b> = Static list.")
RESULT_METHODS = {   # experiment name -> name shown on this page
    "static": "Static list", "random": "Random", "round_robin": "Taking turns",
    "greedy": "Greedy", "ilp": "Exact solver (ILP)", "ls_hill": "Hill climbing",
    "ls_sa": "Simulated annealing",
}


def page_results():
    st.markdown("""<div class="topbar"><div><b>Project results</b></div>
<div class="chips"><em>7 methods</em><em>grids of 10 to 1,000 areas</em><em>10 test grids per size</em>
</div></div>""", unsafe_allow_html=True)
    how("We ran every method on many made-up grids, with the same time limit for each, "
        "and compared their scores. Lower score = fairer and less wasted power.")

    q = ROOT / "results_v2" / "tables" / "e1_quality.csv"
    if not q.exists():
        st.info("The results file results_v2/tables/e1_quality.csv is missing.")
        return
    df = pd.read_csv(q)
    df["score"] = df.objective.astype(str).str.split("±").str[0].astype(float)
    df["solver"] = df.solver.replace({"ilp_gini": "ilp", "ilp_range": "ilp"})
    df = df[df.solver.isin(RESULT_METHODS)].groupby(["n", "solver"], as_index=False).score.min()

    at100 = df[df.n == 100].set_index("solver").score
    times = at100["greedy"] / at100["ls_sa"] if {"greedy", "ls_sa"} <= set(at100.index) else None
    stat_cards([
        ("Best method", "Simulated annealing", "first at every grid size"),
        ("Better than greedy", f"{times:.1f}×" if times else "n/a", "lower score at 100 areas"),
        ("Exact solver (ILP)", "≤ 10 areas", "too slow on bigger grids"),
        ("Fairest on a single day", "Greedy", "annealing wins over a week"),
    ])

    st.markdown("#### Compare the methods")
    sizes = sorted(df.n.unique())
    n_pick = st.select_slider("Grid size (number of areas)", sizes,
                              value=100 if 100 in sizes else sizes[0], key="res_n")
    d = df[df.n == n_pick].sort_values("score", ascending=False)
    best = d.iloc[-1]
    how(f"Average score over the test grids with {n_pick} areas. "
        f"Best: <b>{RESULT_METHODS[best.solver]}</b> ({best.score:.3f}).")
    fig = go.Figure(go.Bar(
        y=[RESULT_METHODS[s] for s in d.solver], x=d.score, orientation="h",
        marker_color=[RED if s == best.solver else "#9aa4ad" for s in d.solver],
        text=[f"{v:.3f}" for v in d.score], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:.4f}<extra></extra>"))
    fig.update_layout(xaxis_title="score (lower is better)", xaxis_range=[0, d.score.max() * 1.18],
                      bargap=0.35)
    show(fig, 380)

    st.markdown("#### Charts from our report")
    figdir = ROOT / "figures_v2"
    figs = [f for f in FIGURES if (figdir / f).exists()]
    if figs:
        pick = st.selectbox("Chart", figs, format_func=lambda f: FIGURES[f][0], key="res_fig")
        how(FIGURES[pick][1])
        st.image(str(figdir / pick), width="stretch")
        how(LEGEND_KEY)

    with st.expander("Download the raw numbers"):
        tables = sorted((ROOT / "results_v2" / "tables").glob("*.csv"))
        if tables:
            pk = st.selectbox("Table", tables, format_func=lambda p: p.name, key="tbl")
            st.dataframe(pd.read_csv(pk), width="stretch", hide_index=True)
            st.download_button("Download", pk.read_bytes(), file_name=pk.name)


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
