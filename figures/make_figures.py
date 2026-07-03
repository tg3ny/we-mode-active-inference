"""Build publication-quality composite figures (300 dpi PNG + vector PDF) for the
three active-inference simulations, from results/*.json."""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results"); FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300,
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
    "legend.frameon": False, "legend.fontsize": 8,
    "font.family": "DejaVu Sans",
})
INK = "#1b2430"; MUTED = "#6b7785"
C_FULL = "#2a6f97"; C_ALT = "#c9603a"; C_THIRD = "#6a8d3a"; C_GREY = "#9aa3ad"
ACCENT = "#b3242b"


def load(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)


def panel_label(ax, s):
    ax.text(-0.16, 1.06, s, transform=ax.transAxes, fontsize=12, fontweight="bold", va="top", ha="left", color=INK)


def save(fig, stem):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, f"{stem}.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print("wrote", stem + ".png/.pdf")


# ----------------------------------------------------------------------
def figure1():
    d = load("sim1_social_orienting.json")
    ex = d["example_full"]; dose = d["dose_response"]; agg = d["summary"]
    q = np.array(ex["q_social"]); occ = np.array(ex["occ"]); T = len(q)
    epi_adv = np.array(ex["epi_soc"]) - np.array(ex["epi_self"])

    fig = plt.figure(figsize=(11, 3.3), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 0.95, 1.1])

    # A: example time series
    ax = fig.add_subplot(gs[0, 0])
    inocc = False
    for t in range(T):
        if occ[t] and not inocc:
            t0 = t; inocc = True
        if (not occ[t] or t == T - 1) and inocc:
            ax.axvspan(t0, t, color="#d9b310", alpha=0.16, lw=0); inocc = False
    ax.plot(q, color=C_FULL, lw=1.6, label="reliance on partner  q(social)")
    ax.axhline(0.5, color=MUTED, lw=0.8, ls=":")
    ax.set_ylim(-0.02, 1.02); ax.set_xlabel("time step"); ax.set_ylabel("policy posterior")
    ax.set_title("Orienting tracks occlusion (shaded)")
    ax.legend(loc="upper left", fontsize=7.5, framealpha=0.9)
    panel_label(ax, "a")

    # B: error by condition
    ax = fig.add_subplot(gs[0, 1])
    conds = ["full", "social_only", "pragmatic", "self_only"]
    labels = ["full\n(epistemic)", "always\nsocial", "pragmatic\nablation", "self\nonly"]
    errs = [float(np.mean(agg[c]["err"])) for c in conds]
    cols = [C_FULL, C_THIRD, C_ALT, C_GREY]
    ax.bar(range(len(conds)), errs, color=cols, width=0.7)
    ax.set_xticks(range(len(conds))); ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel("tracking error"); ax.set_title("Selective orienting wins")
    for i, e in enumerate(errs):
        ax.text(i, e + 0.02, f"{e:.2f}", ha="center", va="bottom", fontsize=7.5, color=INK)
    panel_label(ax, "b")

    # C: dose-response
    ax = fig.add_subplot(gs[0, 2])
    sig = np.array(dose["sigma_self"]); fq = np.array(dose["full_qsoc"]); pq = np.array(dose["prag_qsoc"])
    ax.plot(sig, fq, "-o", color=C_FULL, ms=3.5, lw=1.5, label="full agent")
    ax.plot(sig, pq, "-s", color=C_ALT, ms=3.5, lw=1.5, label="pragmatic ablation")
    ax.set_xscale("log"); ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("own-sensor noise  σ_self (log)"); ax.set_ylabel("reliance on partner")
    ax.set_title("Reliance scales with uncertainty")
    ax2 = ax.twinx(); ax2.plot(sig, np.array(dose["epi_advantage"]), ":", color=C_THIRD, lw=1.4)
    ax2.set_ylabel("epistemic advantage (nats)", color=C_THIRD); ax2.tick_params(axis="y", colors=C_THIRD)
    ax2.grid(False)
    ax.legend(loc="center right")
    panel_label(ax, "c")

    fig.suptitle("Simulation 1   Social orienting emerges as epistemic action (information gain)",
                 x=0.012, ha="left", fontsize=11, fontweight="bold", color=INK)
    save(fig, "fig1_social_orienting")


# ----------------------------------------------------------------------
def figure2():
    d = load("sim2_coupled_inference.json")
    pi = np.array(d["pi_grid"]); sw = d["sweep"]
    vfe = np.array(sw["vfe"]["mean"]); vs = np.array(sw["verid_surprise"]["mean"])
    pif = d["pi_freeenergy"]; piv = d["pi_veridical"]
    sel = d["selection"]; redun = d["redundancy_analysis"]

    fig = plt.figure(figsize=(11, 3.3), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.2, 1.0, 1.1])

    # A: sweep with two optima
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(pi, vfe, "-o", color=C_FULL, ms=3.5, lw=1.5, label="subjective objective (free energy)")
    ax.axvline(pif, color=C_FULL, ls="--", lw=1)
    ax.set_xlabel("social precision  κ (coupling)"); ax.set_ylabel("subjective objective (free energy)", color=C_FULL)
    ax.tick_params(axis="y", colors=C_FULL); ax.set_title("Coupling has an interior optimum")
    ax2 = ax.twinx()
    ax2.plot(pi, vs, "-s", color=ACCENT, ms=3.5, lw=1.5, label="target-based evaluation")
    ax2.axvline(piv, color=ACCENT, ls=":", lw=1.2)
    ax2.set_ylabel("target-based surprise", color=ACCENT); ax2.tick_params(axis="y", colors=ACCENT); ax2.grid(False)
    ax.annotate("over-coupling\ngap", xy=((pif + piv) / 2, vfe.min()), xytext=(pif + 0.25, vfe.min() + 0.7),
                fontsize=7.5, color=INK, ha="left")
    ax.annotate("", xy=(piv, vfe.min() + 0.15), xytext=(pif, vfe.min() + 0.15),
                arrowprops=dict(arrowstyle="<->", color=INK, lw=1))
    panel_label(ax, "a")

    # B: selection posterior
    ax = fig.add_subplot(gs[0, 1])
    post = np.array(sel["soft_posterior"]); menu = np.array(sel["pi_menu"])
    ax.bar(range(len(menu)), post, color=C_FULL, width=0.72)
    ax.axvline(np.interp(sel["expected_pi"], menu, range(len(menu))), color=ACCENT, lw=1.4, ls="--",
               label=f"selected π = {sel['expected_pi']:.2f}")
    ax.set_xticks(range(len(menu))); ax.set_xticklabels([f"{m:g}" for m in menu], fontsize=7)
    ax.set_xlabel("social precision κ"); ax.set_ylabel("selection posterior")
    ax.set_title("Agents select intermediate coupling"); ax.legend(loc="upper right")
    panel_label(ax, "b")

    # C: echo-chamber cost vs redundancy
    ax = fig.add_subplot(gs[0, 2])
    rr = [r["redundancy"] for r in redun]; cost = [r["excess_verid_surprise"] for r in redun]
    ax.plot(rr, cost, "-o", color=ACCENT, ms=4, lw=1.7)
    ax.fill_between(rr, cost, color=ACCENT, alpha=0.12)
    ax.set_xlabel("information redundancy"); ax.set_ylabel("excess target-based surprise (nats)")
    ax.set_title("Echo-chamber cost of over-coupling")
    panel_label(ax, "c")

    fig.suptitle("Simulation 2   Coupling is a selected social precision, with a minimal echo-chamber mechanism",
                 x=0.012, ha="left", fontsize=11, fontweight="bold", color=INK)
    save(fig, "fig2_coupled_inference")


# ----------------------------------------------------------------------
def figure3():
    d = load("sim3_shared_conventions.json")
    N = np.array(d["N_grid"]); fe = d["free_energy"]
    dy = np.array(fe["dyadic"]["free_energy"]); sh = np.array(fe["shared"]["free_energy"])
    dy_c = np.array(fe["dyadic"]["complexity"]); sh_c = np.array(fe["shared"]["complexity"])
    cross = d["crossover_N"]; phase = d["phase"]; over = d["overshoot"]
    bmr_over = d["bmr_overshoot_vs_N"]; bmr_cal = d["bmr_calibrated"]

    fig = plt.figure(figsize=(11, 3.3), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1.05, 1.1])

    # A: free energy crossover
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(N, dy, "-o", color=C_FULL, ms=3.5, lw=1.5, label="dyadic (per-partner)")
    ax.plot(N, sh, "-s", color=C_ALT, ms=3.5, lw=1.5, label="shared convention")
    if cross is not None:
        ax.axvline(cross, color=MUTED, ls="--", lw=1)
        ax.text(cross + 0.2, ax.get_ylim()[1] * 0.6, f"crossover\nN = {cross}", fontsize=7.5, color=INK)
    ax.set_xlabel("group size  N"); ax.set_ylabel("variational free energy")
    ax.set_title("Conventions win beyond a crossover"); ax.legend(loc="upper left")
    axin = ax.inset_axes([0.58, 0.12, 0.38, 0.42])
    axin.plot(N, dy_c, color=C_FULL, lw=1.2); axin.plot(N, sh_c, color=C_ALT, lw=1.2)
    axin.set_title("complexity", fontsize=7); axin.tick_params(labelsize=6); axin.grid(alpha=0.2)
    panel_label(ax, "a")

    # B: phase diagram
    ax = fig.add_subplot(gs[0, 1])
    Ng = np.array(phase["N_grid"]); sg = np.array(phase["spread_grid"])
    wins = np.array(phase["shared_wins"])  # rows=spread, cols=N
    ax.imshow(wins, aspect="auto", origin="lower", cmap="RdYlBu", vmin=0, vmax=1,
              extent=[Ng.min(), Ng.max(), sg.min(), sg.max()])
    cr = phase["crossovers"]
    xs = [c for c in cr if c is not None]; ys = [sg[i] for i, c in enumerate(cr) if c is not None]
    ax.plot(xs, ys, "-o", color=INK, ms=4, lw=1.4)
    ax.set_xlabel("group size  N"); ax.set_ylabel("heterogeneity (spread)")
    ax.set_title("Phase diagram (equal-free-energy line)")
    ax.legend(handles=[Patch(color=plt.cm.RdYlBu(0.92), label="shared model lower F"),
                       Patch(color=plt.cm.RdYlBu(0.08), label="dyadic model lower F")],
              loc="upper left", fontsize=7)
    panel_label(ax, "b")

    # C: overshoot - stereotyping error and false-pruning of distinctive partners
    ax = fig.add_subplot(gs[0, 2])
    agg = [o["aggressiveness"] for o in over]; serr = [o["stereotype_error"] for o in over]
    fpr = [o.get("false_prune_distinct", float("nan")) for o in over]
    ax.axvspan(1.0, max(agg), color=ACCENT, alpha=0.06)
    ax.axvline(1.0, color=MUTED, ls="--", lw=1.2)
    ax.plot(agg, serr, "-o", color=ACCENT, ms=3.5, lw=1.6, label="stereotype error (N=10)")
    ax.set_xlabel("reduction aggressiveness"); ax.set_ylabel("stereotyping error", color=ACCENT)
    ax.tick_params(axis="y", labelcolor=ACCENT)
    ax.text(1.04, max(serr) * 0.18, "calibrated\n(\u03b1 = 1)", fontsize=7, color=INK, va="bottom")
    ax2 = ax.twinx()
    ax2.plot(agg, fpr, "-s", color=C_FULL, ms=3.2, lw=1.4, label="false-pruning of distinctive")
    ax2.set_ylabel("false-pruning rate", color=C_FULL); ax2.tick_params(axis="y", labelcolor=C_FULL)
    ax2.set_ylim(0, 1); ax2.grid(False)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.5)
    ax.set_title("Overshoot is liberal pruning, not a tighter prior")
    panel_label(ax, "c")

    fig.suptitle("Simulation 3   Shared conventions selected by model evidence, stereotyping as reduction overshoot",
                 x=0.012, ha="left", fontsize=11, fontweight="bold", color=INK)
    save(fig, "fig3_shared_conventions")


if __name__ == "__main__":
    figure1(); figure2(); figure3()
    print("figures written to", FIG)
