"""Build the three robustness figures (300 dpi PNG + vector PDF) from
results/robustness.json. Larger type and clearly labeled colorbars for
legibility."""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import Normalize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results"); FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300,
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
    "xtick.labelsize": 10, "ytick.labelsize": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.22, "grid.linewidth": 0.5,
    "legend.frameon": False, "legend.fontsize": 10,
    "font.family": "DejaVu Sans",
})
INK = "#1b2430"; MUTED = "#6b7785"
C_FULL = "#2a6f97"; C_ALT = "#c9603a"; C_THIRD = "#6a8d3a"; C_GREY = "#9aa3ad"
ACCENT = "#b3242b"


def load():
    with open(os.path.join(RES, "robustness.json")) as f:
        return json.load(f)


def panel_label(ax, s, dx=-0.14, dy=1.08):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=13, fontweight="bold",
            va="top", ha="left", color=INK)


def save(fig, stem):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, f"{stem}.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print("wrote", stem + ".png/.pdf")


def heatmap(ax, M, xticklabels, yticklabels, cmap, vmin, vmax, annot_fmt="{:.0f}",
            nan_label="none", cbar_label=None):
    M = np.array(M, dtype=float)
    masked = np.ma.masked_invalid(M)
    cmap_obj = plt.get_cmap(cmap).copy()
    cmap_obj.set_bad("#e6e8eb")
    im = ax.imshow(masked, cmap=cmap_obj, vmin=vmin, vmax=vmax,
                   aspect="auto", origin="lower")
    ax.set_xticks(range(len(xticklabels))); ax.set_xticklabels(xticklabels)
    ax.set_yticks(range(len(yticklabels))); ax.set_yticklabels(yticklabels)
    ax.grid(False)
    norm = Normalize(vmin=vmin, vmax=vmax)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if np.isnan(v):
                ax.text(j, i, nan_label, ha="center", va="center",
                        fontsize=8.5, color=MUTED, style="italic")
            else:
                rgba = cmap_obj(norm(v))
                lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                ax.text(j, i, annot_fmt.format(v), ha="center", va="center",
                        fontsize=9.5, color=("white" if lum < 0.5 else INK))
    cb = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    if cbar_label:
        cb.set_label(cbar_label, fontsize=10)
    return im


# ======================================================================
def figureR1(d):
    sw = d["sim1"]["sweeps"]; labels = d["sim1"]["labels"]
    order = ["sigma_social", "sigma_drift", "gamma", "L"]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.4), constrained_layout=True)
    fig.suptitle("Robustness of Simulation 1: selective orienting beats fixed policies across parameter variation",
                 fontsize=13.5, fontweight="bold")
    for k, ax in zip(order, axes.ravel()):
        s = sw[k]; g = s["grid"]
        ax.plot(g, s["full_err"], "-o", color=C_FULL, lw=2.2, ms=6, label="full (epistemic)")
        ax.plot(g, s["social_only_err"], "--s", color=C_THIRD, lw=1.8, ms=5, label="always social")
        ax.plot(g, s["self_only_err"], ":^", color=C_GREY, lw=1.8, ms=5, label="self only")
        ax.set_xlabel(labels[k]); ax.set_ylabel("tracking error")
        ax.set_title(labels[k].split("  ")[0] if "  " in labels[k] else k, fontsize=11.5)
        # flag any point where full is not strictly best
        for x, f, so, se in zip(g, s["full_err"], s["social_only_err"], s["self_only_err"]):
            if f > min(so, se) + 1e-9:
                ax.annotate("partner dominates", xy=(x, f), xytext=(0, 22),
                            textcoords="offset points", fontsize=8.5, color=ACCENT,
                            ha="left", arrowprops=dict(arrowstyle="->", color=ACCENT, lw=1))
        if k == "gamma":
            ax.set_xticks(g); ax.set_xticklabels([f"{int(v)}" for v in g])
    axes.ravel()[0].legend(loc="upper left", fontsize=9.5)
    for i, ax in enumerate(axes.ravel()):
        panel_label(ax, "abcd"[i])
    save(fig, "figR1_sim1_robustness")


# ======================================================================
def figureR2(d):
    tw = d["sim2"]["twod"]; sw = d["sim2"]["sweeps"]
    excess = np.array(tw["excess"], dtype=float)
    bad = tw["bad_grid"]; red = tw["red_grid"]

    fig = plt.figure(figsize=(12.4, 6.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 4, width_ratios=[1.5, 1.5, 1.0, 1.0])
    fig.suptitle("Robustness of Simulation 2: agents over-couple across the entire sensor-reliability \u00d7 redundancy space",
                 fontsize=13.5, fontweight="bold")

    # big heatmap, spanning both rows of the left block
    axh = fig.add_subplot(gs[:, 0:2])
    vmin, vmax = float(np.nanmin(excess)), float(np.nanmax(excess))
    heatmap(axh, excess,
            xticklabels=[f"{int(v)}" for v in bad],
            yticklabels=[f"{r:.1f}" for r in red],
            cmap="YlOrRd", vmin=0, vmax=vmax, annot_fmt="{:.2f}",
            cbar_label="excess target-based surprise (nats)")
    axh.set_xlabel("poor-sensor variance  (sensing asymmetry \u2192)")
    axh.set_ylabel("information redundancy")
    axh.set_title("Echo-chamber cost of over-coupling\n(positive everywhere: the agent always over-couples)", fontsize=11.5)
    panel_label(axh, "a", dx=-0.10)

    # four 1-D sweeps on the right (2x2)
    order = ["obs_var_good", "process_var", "shared_persist", "burn_in"]
    slots = [gs[0, 2], gs[0, 3], gs[1, 2], gs[1, 3]]
    labels = sw["labels"]
    for idx, (k, slot) in enumerate(zip(order, slots)):
        ax = fig.add_subplot(slot)
        rec = sw["data"][k]; g = rec["grid"]
        ax.axhline(0, color=MUTED, lw=1, ls=":")
        ax.plot(g, rec["excess"], "-o", color=ACCENT, lw=2, ms=5)
        ax.set_xlabel(labels[k], fontsize=9.5)
        ax.set_ylabel("excess (nats)", fontsize=9.5)
        ax.set_ylim(bottom=min(0, ax.get_ylim()[0]))
        ax.tick_params(labelsize=9)
        if idx == 0:
            panel_label(ax, "b", dx=-0.34)
            ax.set_title("1-D sweeps  (redundancy = 0.6):\nexcess surprise stays positive", fontsize=10, loc="left")
    save(fig, "figR2_sim2_robustness")


# ======================================================================
def figureR3(d):
    tw = d["sim3"]["twod"]; sw = d["sim3"]["sweeps"]; ov = d["sim3"]["overshoot"]
    cross = np.array(tw["crossover"], dtype=float)
    K = tw["K_grid"]; spread = tw["spread_grid"]

    fig = plt.figure(figsize=(12.6, 7.8), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0])
    fig.suptitle("Robustness of Simulation 3: the shared-convention crossover and the stereotyping overshoot",
                 fontsize=13.5, fontweight="bold")

    # a: crossover-N heatmap over K x spread
    axh = fig.add_subplot(gs[0, 0:2])
    vmax = np.nanmax(cross)
    heatmap(axh, cross,
            xticklabels=[f"{s:.1f}" for s in spread],
            yticklabels=[f"{k}" for k in K],
            cmap="viridis_r", vmin=np.nanmin(cross), vmax=vmax, annot_fmt="{:.0f}",
            nan_label="no\ncrossover", cbar_label="crossover group size  N*")
    axh.set_xlabel("heterogeneity  (deviation spread \u2192)")
    axh.set_ylabel("attention budget  K")
    axh.set_title("Crossover group size rises with attention and heterogeneity;\nbeyond a boundary the shared model never wins", fontsize=11.5)
    panel_label(axh, "a", dx=-0.09)

    # b: overshoot curves for several N
    axo = fig.add_subplot(gs[0, 2])
    agg = ov["aggressiveness"]
    cmap = plt.get_cmap("plasma")
    Ns = ov["N_values"]
    for i, N in enumerate(Ns):
        y = ov["stereo_error"][str(N)]
        axo.plot(agg, y, "-o", color=cmap(0.12 + 0.7 * i / max(1, len(Ns) - 1)),
                 lw=2, ms=4.5, label=f"N = {N}")
    axo.axvline(1.0, color=MUTED, ls="--", lw=1)
    axo.axvspan(1.0, max(agg), color=ACCENT, alpha=0.06)
    axo.set_xlabel("reduction aggressiveness")
    axo.set_ylabel("stereotyping error")
    axo.set_title("Overshoot error rises monotonically\nat every group size", fontsize=11.5)
    axo.legend(fontsize=9, loc="upper left")
    ylo, yhi = axo.get_ylim()
    axo.text(max(agg) - 0.05, ylo + 0.06 * (yhi - ylo), "overshoot region",
             color=ACCENT, fontsize=9, va="bottom", ha="right")
    panel_label(axo, "b", dx=-0.22)

    # c-e: 1-D sweeps of crossover N vs parameters
    order = ["obs_var", "conv_persistence", "pv_dev"]
    labels = sw["labels"]
    for j, k in enumerate(order):
        ax = fig.add_subplot(gs[1, j])
        rec = sw["data"][k]; g = rec["grid"]
        y = [np.nan if v is None else v for v in rec["crossover_N"]]
        ax.plot(g, y, "-o", color=C_FULL, lw=2.2, ms=6)
        # mark any 'no crossover' points on the top axis
        for x, v in zip(g, rec["crossover_N"]):
            if v is None:
                ax.annotate("none", xy=(x, ax.get_ylim()[1]), xytext=(0, -2),
                            textcoords="offset points", fontsize=8, color=MUTED,
                            ha="center", va="top", style="italic")
        ax.set_xlabel(labels[k], fontsize=10)
        ax.set_ylabel("crossover  N*", fontsize=10)
        if j == 1:
            ax.set_title("A finite crossover persists as model parameters vary", fontsize=10, loc="center")
        panel_label(ax, "cde"[j], dx=-0.22)
    save(fig, "figR3_sim3_robustness")


def main():
    d = load()
    figureR1(d)
    figureR2(d)
    figureR3(d)
    print("robustness figures written to", FIG)


if __name__ == "__main__":
    main()
