"""Reproduce the collective-metacognition tables and figures.

    python experiments/run_collective.py
"""
from __future__ import annotations
import json, os, sys
from dataclasses import replace, asdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from collective_eval import (CrowdConfig, simulate, AGGREGATORS, accuracy, error_correlation,
                             effective_crowd_size, metacognitive_auroc, confident_consensus_errors,
                             label_free_report, collective_confidence, risk_coverage, majority)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "docs")
INK, GRID = "#1f2933", "#d9dee3"
C = {"single agent": "#bfc5cc", "majority": "#9aa5b1", "confidence_weighted": "#6b7f99",
     "surprisingly_popular": "#3b5b92"}
SEEDS = range(5)


def measure(cfg: CrowdConfig) -> dict:
    r = simulate(cfg); rho = error_correlation(r)
    out = {k: accuracy(f(r), r) for k, f in AGGREGATORS.items()}
    out.update({"single agent": float((r.answers == r.truth[:, None]).mean()), "error_corr": rho,
                "n_eff": effective_crowd_size(rho, cfg.n_agents), "meta_auroc": metacognitive_auroc(r),
                "consensus_errors": confident_consensus_errors(r)})
    out.update(label_free_report(r))
    return out


def sweep(param, values, base=CrowdConfig()):
    res = {}
    for v in values:
        runs = [measure(replace(base, **{param: v}, seed=s)) for s in SEEDS]
        res[v] = {k: (float(np.mean([x[k] for x in runs])), float(np.std([x[k] for x in runs])))
                  for k in runs[0]}
    return res


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK, labelsize=8.5); ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)


def lines(ax, res, keys, xs):
    for k in keys:
        m = np.array([res[x][k][0] for x in xs]); s = np.array([res[x][k][1] for x in xs])
        ax.plot(xs, m, color=C[k], lw=2, marker="o", ms=3, label=k.replace("_", " "))
        ax.fill_between(xs, m - s, m + s, color=C[k], alpha=0.15, lw=0)


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    os.makedirs(RES, exist_ok=True); os.makedirs(FIG, exist_ok=True)
    agg = ["single agent", "majority", "confidence_weighted", "surprisingly_popular"]

    div_x = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]; div = sweep("diversity", div_x)
    soc_x = [0.0, 0.25, 0.5, 0.75, 0.9, 1.0]; soc = sweep("social_accuracy", soc_x)
    bms_x = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]; bms = sweep("base_meta_sensitivity", bms_x)

    # Figure: three mechanisms -------------------------------------------------------
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.7), dpi=200)
    lines(axs[0], div, agg, div_x)
    ax2 = axs[0].twinx(); ax2.plot(div_x, [div[x]["n_eff"][0] for x in div_x], color="#c56b5c", lw=1.6, ls="--")
    ax2.set_ylabel("effective crowd size (of 50)", color="#c56b5c", fontsize=8.5); ax2.tick_params(colors="#c56b5c", labelsize=8)
    for s in ("top",): ax2.spines[s].set_visible(False)
    axs[0].set_xlabel("persona diversity (0 = full persona collapse)", color=INK, fontsize=8.5)
    axs[0].set_title("A. Collapse shrinks the crowd", color=INK, fontsize=10, loc="left")
    lines(axs[1], soc, ["majority", "surprisingly_popular"], soc_x)
    axs[1].set_xlabel("social accuracy of meta-predictions", color=INK, fontsize=8.5)
    axs[1].set_title("B. Predicting the crowd erases the signal", color=INK, fontsize=10, loc="left")
    lines(axs[2], bms, ["majority", "confidence_weighted"], bms_x)
    axs[2].set_xlabel("does the base model know when it is wrong? (sensitivity)", color=INK, fontsize=8.5)
    axs[2].set_title("C. Confidence helps only with metacognition", color=INK, fontsize=10, loc="left")
    for ax in axs:
        style(ax); ax.set_ylim(0, 1.03)
    axs[0].set_ylabel("accuracy of the crowd's answer", color=INK, fontsize=8.5)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8.5, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(os.path.join(FIG, "fig_collective_mechanisms.png")); plt.close(fig)

    # Selective answering under collapse vs diversity --------------------------------
    rc = {}
    fig, ax = plt.subplots(figsize=(6.2, 3.5), dpi=200)
    for d, col in [(0.0, "#c56b5c"), (0.3, "#6b7f99"), (0.8, "#3b5b92")]:
        covs, errs = [], []
        for s in SEEDS:
            r = simulate(replace(CrowdConfig(), diversity=d, seed=s))
            curve = risk_coverage(majority(r), collective_confidence(r), r)
            covs = [c for c, _ in curve]; errs.append([e for _, e in curve])
        m = np.mean(errs, 0); rc[str(d)] = {"coverage": covs, "error": m.tolist()}
        ax.plot(covs, m, color=col, lw=2, marker="o", ms=3, label=f"diversity {d}")
    ax.set_xlabel("share of questions answered (rest abstained)", color=INK, fontsize=8.5)
    ax.set_ylabel("error rate of answered questions", color=INK, fontsize=8.5)
    style(ax); ax.legend(frameon=False, fontsize=8.5)
    ax.set_title("Abstention helps less when the crowd shares one hallucination", color=INK, fontsize=9.5, loc="left")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_collective_abstention.png")); plt.close(fig)

    # Do the label-free signals track the labelled ones? ----------------------------
    rng = np.random.default_rng(7); rows = []
    for i in range(300):
        cfg = CrowdConfig(diversity=float(rng.uniform(0, 1)), expert_share=float(rng.uniform(0, 0.4)),
                          social_accuracy=float(rng.uniform(0, 1)), base_accuracy=float(rng.uniform(0.4, 0.85)),
                          base_meta_sensitivity=float(rng.uniform(0, 3)), n_questions=200, seed=1000 + i)
        m = measure(cfg); m["sp_gain"] = m["surprisingly_popular"] - m["majority"]; rows.append(m)
    col = lambda k: np.array([r[k] for r in rows])
    validity = {
        "answer_homogeneity vs effective crowd size": spearman(col("answer_homogeneity"), col("n_eff")),
        "answer_homogeneity vs error correlation": spearman(col("answer_homogeneity"), col("error_corr")),
        "agreement vs confident consensus errors": spearman(col("agreement"), col("consensus_errors")),
        "surprise vs surprisingly-popular gain over majority": spearman(col("surprise"), col("sp_gain")),
        "sp_disagreement vs surprisingly-popular gain over majority": spearman(col("sp_disagreement"), col("sp_gain")),
    }

    # Tables ---------------------------------------------------------------------------
    f = lambda v: f"{v[0]:.3f}"
    out = ["**Table 4. Persona collapse (diversity sweep, 50 agents, 400 questions, mean of 5 seeds).**", "",
           "| Diversity | Single agent | Majority | Confidence-weighted | Surprisingly popular | Effective crowd size | Confident consensus errors | Answer homogeneity (label-free) |",
           "|---|---|---|---|---|---|---|---|"]
    for x in div_x:
        r = div[x]
        out.append(f"| {x} | {f(r['single agent'])} | {f(r['majority'])} | {f(r['confidence_weighted'])} | {f(r['surprisingly_popular'])} | "
                   f"{r['n_eff'][0]:.1f} | {f(r['consensus_errors'])} | {f(r['answer_homogeneity'])} |")
    out += ["", "**Table 5. Meta-predictions that mirror the crowd (social accuracy sweep).**", "",
            "| Social accuracy | Majority | Surprisingly popular | Surprise (label-free) |", "|---|---|---|---|"]
    for x in soc_x:
        r = soc[x]; out.append(f"| {x} | {f(r['majority'])} | {f(r['surprisingly_popular'])} | {f(r['surprise'])} |")
    out += ["", "**Table 6. Shared metacognition (does the base model know when it is wrong?).**", "",
            "| Base-model sensitivity | Majority | Confidence-weighted | Metacognitive AUROC |", "|---|---|---|---|"]
    for x in bms_x:
        r = bms[x]; out.append(f"| {x} | {f(r['majority'])} | {f(r['confidence_weighted'])} | {f(r['meta_auroc'])} |")
    out += ["", "**Table 7. Do label-free diagnostics track the labelled quantities? (Spearman rank correlation over 300 random crowds.)**", "",
            "| Label-free signal vs labelled quantity | Spearman ρ |", "|---|---|"]
    out += [f"| {k} | {v:+.2f} |" for k, v in validity.items()]
    open(os.path.join(RES, "collective_results.md"), "w").write("\n".join(out) + "\n")
    json.dump({"base_config": asdict(CrowdConfig()), "seeds": list(SEEDS),
               "diversity": {str(k): v for k, v in div.items()}, "social_accuracy": {str(k): v for k, v in soc.items()},
               "base_meta_sensitivity": {str(k): v for k, v in bms.items()}, "risk_coverage": rc,
               "label_free_validity": validity}, open(os.path.join(RES, "collective_results.json"), "w"), indent=1)
    print("\n".join(out))


if __name__ == "__main__":
    main()
