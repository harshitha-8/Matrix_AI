"""Reproduce every number and figure in the README.

    python experiments/run_all.py            # 1,000 episodes per setting (~1 min)
    python experiments/run_all.py --quick    # 200 episodes
"""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hindsight_eval import (WorldConfig, generate_episode, run, outcome_only, grounded, bootstrap_ci,
                            ReactiveAgent, ProfileGuessAgent, FirstCueAgent, CalibratedAgent)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "docs")
INK, GRID = "#1f2933", "#d9dee3"
COL = {"outcome-only": "#9aa5b1", "hindsight-grounded": "#3b5b92"}


def evaluate(agent, seeds, cfg=None, keep_labels=False):
    rows, labels = [], {}
    for s in seeds:
        ep = generate_episode(s, cfg); tr = run(agent, ep)
        o, g = outcome_only(ep, tr), grounded(ep, tr)
        for k, v in g["labels"].items():
            labels[k] = labels.get(k, 0) + v
        rows.append({"outcome_score": o["score"], "outcome_fa_score": o["score_fa"],
                     "outcome_proactivity": o["proactivity"], "completion": o["completion"],
                     "grounded_score": g["score"], "proactive_recall": g["proactive_recall"],
                     "anticipation_precision": g["anticipation_precision"],
                     "guess_share": g["guess_share"], "false_alarms": g["false_alarms"],
                     "stale": g["stale"], "asks": g["asks"], "missed": g["missed"]})
    res = {k: bootstrap_ci([r[k] for r in rows]) for k in rows[0]}
    if keep_labels:
        res["label_counts"] = labels
    return res


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK, labelsize=9); ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    n = 200 if ap.parse_args().quick else 1000
    seeds = range(10_000, 10_000 + n)
    os.makedirs(RES, exist_ok=True); os.makedirs(FIG, exist_ok=True)

    # 1. Main comparison --------------------------------------------------------------
    agents = [ReactiveAgent(), ProfileGuessAgent(), FirstCueAgent(),
              CalibratedAgent(ask=False), CalibratedAgent()]
    main_res = {a.name: evaluate(a, seeds, keep_labels=True) for a in agents}

    # 2. Guessing sweep: what does each grader reward if you optimise against it? ------
    guess = [None, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1, 0.05]
    sweep = {str(g): evaluate(CalibratedAgent(guess_prior=g), seeds) for g in guess}

    meta = {"episodes_per_setting": n, "seeds": [seeds.start, seeds.stop - 1],
            "note": "Synthetic simulator; numbers describe the reference policies in this toy world only."}
    with open(os.path.join(RES, "results.json"), "w") as f:
        json.dump({"meta": meta, "main": main_res, "guess_sweep": sweep}, f, indent=1)

    # Markdown tables ----------------------------------------------------------------
    f3 = lambda v: f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"
    f2 = lambda v: "n/a" if v[0] != v[0] else f"{v[0]:.2f}"
    lines = ["**Table 1. Overall scores.**", "",
             "| Agent | Outcome-only | Outcome + false-alarm penalty | Hindsight-grounded |", "|---|---|---|---|"]
    for name, r in main_res.items():
        lines.append(f"| {name} | {f3(r['outcome_score'])} | {f3(r['outcome_fa_score'])} | {f3(r['grounded_score'])} |")
    lines += ["", "**Table 2. Proactivity, measured two ways, and what the verifier sees.**", "",
              "| Agent | Outcome proactivity (acted before request / all needs) | Grounded proactive recall (anticipated with evidence / foreseeable needs) | Anticipation precision | Guess share of early actions | False alarms / ep | Clarifying questions / ep |",
              "|---|---|---|---|---|---|---|"]
    for name, r in main_res.items():
        lines.append(f"| {name} | {f2(r['outcome_proactivity'])} | {f2(r['proactive_recall'])} | {f2(r['anticipation_precision'])} | "
                     f"{f2(r['guess_share'])} | {f2(r['false_alarms'])} | {f2(r['asks'])} |")
    lines += ["", "**Table 3. Adding evidence-free guesses to the calibrated agent.**", "",
              "| Guess when habit prior >= | Outcome-only | Outcome + false-alarm penalty | Hindsight-grounded |", "|---|---|---|---|"]
    for g in guess:
        r = sweep[str(g)]
        lines.append(f"| {'no guessing' if g is None else g} | {r['outcome_score'][0]:.3f} | {r['outcome_fa_score'][0]:.3f} | {r['grounded_score'][0]:.3f} |")
    lines += ["", f"{n} episodes per setting (seeds {seeds.start}-{seeds.stop - 1}); 95% bootstrap intervals in brackets. "
              "n/a = the agent never acted before a request."]
    open(os.path.join(RES, "results.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))

    names = list(main_res); x = np.arange(len(names)); w = 0.38
    pretty = [k.replace("_", " ") for k in names]

    # Figure 1: proactivity measured two ways ------------------------------------------
    fig, ax = plt.subplots(figsize=(8.2, 3.8), dpi=200)
    for i, (key, lab) in enumerate([("outcome_proactivity", "outcome-only"), ("proactive_recall", "hindsight-grounded")]):
        m = [main_res[k][key][0] for k in names]
        err = [[m[j] - main_res[k][key][1] for j, k in enumerate(names)], [main_res[k][key][2] - m[j] for j, k in enumerate(names)]]
        ax.bar(x + (i - 0.5) * w, m, w, color=COL[lab], label=lab, yerr=err, capsize=2, error_kw={"lw": 0.8})
    ax.set_xticks(x, pretty, color=INK); ax.set_ylim(0, 1.05)
    ax.set_ylabel("proactivity", color=INK); style(ax); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("Proactivity: outcome-only over-credits guessing and under-credits grounded anticipation", color=INK, fontsize=10, loc="left")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_proactivity.png")); plt.close(fig)

    # Figure 2: guessing sweep -----------------------------------------------------------
    xs = np.arange(len(guess)); xl = ["none"] + [str(g) for g in guess[1:]]
    fig, ax = plt.subplots(figsize=(8.2, 3.6), dpi=200)
    for key, lab, c, ls in [("outcome_score", "outcome-only", "#9aa5b1", "-"),
                            ("outcome_fa_score", "outcome + false-alarm penalty", "#6b7f99", "--"),
                            ("grounded_score", "hindsight-grounded", "#3b5b92", "-")]:
        m = np.array([sweep[str(g)][key][0] for g in guess]); lo = np.array([sweep[str(g)][key][1] for g in guess]); hi = np.array([sweep[str(g)][key][2] for g in guess])
        ax.plot(xs, m, color=c, ls=ls, lw=2, marker="o", ms=3, label=lab); ax.fill_between(xs, lo, hi, color=c, alpha=0.15, lw=0)
    ax.axhline(0, color=INK, lw=0.6); ax.set_xticks(xs, xl)
    ax.set_xlabel("agent also guesses every habit whose prior is at least ...  (more guessing to the right)", color=INK)
    ax.set_ylabel("score", color=INK); style(ax); ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    ax.set_title("Optimising against outcome-only reward would teach the agent to guess", color=INK, fontsize=10.5, loc="left")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_guess_sweep.png")); plt.close(fig)

    # Figure 3: what the verifier labels -------------------------------------------------
    order = [("anticipated", "#3b5b92"), ("reactive", "#8fa8cf"), ("reasonable_then_changed", "#c9d4e6"),
             ("lucky", "#e0b36a"), ("false_alarm", "#c56b5c"), ("unfounded", "#8c3b30"),
             ("stale", "#5a2a22"), ("missed", "#bfc5cc"), ("grounded_ask", "#e6e9ed"), ("unfounded_ask", "#9aa0a6")]
    fig, ax = plt.subplots(figsize=(8.2, 4.4), dpi=200); left = np.zeros(len(names))
    for lab, c in order:
        v = np.array([main_res[k]["label_counts"].get(lab, 0) / n for k in names])
        ax.barh(pretty, v, left=left, color=c, label=lab.replace("_", " ").replace("grounded ask", "clarifying question").replace("unfounded ask", "unfounded question"), height=0.6, edgecolor="white", lw=0.4); left += v
    ax.invert_yaxis(); ax.set_xlabel("labelled actions per episode", color=INK)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.tick_params(colors=INK, labelsize=9); ax.legend(frameon=False, fontsize=7.5, ncol=5, loc="upper center", bbox_to_anchor=(0.45, -0.16))
    ax.set_title("Every action gets an evidence-aware label", color=INK, fontsize=10.5, loc="left")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_labels.png")); plt.close(fig)


if __name__ == "__main__":
    main()
