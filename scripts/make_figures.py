"""Build every figure and summary number used in the presentation, from the committed CSV/JSON only.

Usage: python scripts/make_figures.py
Writes results/figures/*.png and results/slide_numbers.json
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures")
os.makedirs(FIG, exist_ok=True)

# Palette shared with the slides
INK, MUTED, GRID, BG = "#172A40", "#5B6878", "#DCE1E7", "#FFFFFF"
ORANGE, BLUE, TEAL = "#D9480F", "#2F6DB5", "#2A9D8F"
OUTCOME_COLORS = {"on_pad": "#2A9D8F", "off_pad": "#8FC9C1", "crash": "#D9480F",
                  "out_of_bounds": "#F2A65A", "timeout": "#7A8797"}
OUTCOME_LABELS = {"on_pad": "Landed on pad", "off_pad": "Landed off pad", "crash": "Crash",
                  "out_of_bounds": "Out of bounds", "timeout": "Timeout (hover)"}

for f in glob.glob("/usr/share/fonts/opentype/inter/Inter-*.otf"):
    font_manager.fontManager.addfont(f)
plt.rcParams.update({
    "font.family": "Inter", "font.size": 15, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "figure.facecolor": BG,
    "axes.facecolor": BG, "savefig.facecolor": BG, "axes.titleweight": "semibold",
})


SEED_COLORS = ["#2F6DB5", "#6A4C93", "#1F7A70"]


def load_train(prefix=""):
    runs = {}
    for f in sorted(glob.glob(os.path.join(RES, "logs", f"{prefix}train_seed*.csv"))):
        s = int(os.path.basename(f)[len(prefix) + len("train_seed"):-4])
        runs[s] = pd.read_csv(f)
    return runs


def learning_curve(runs, numbers, fname="learning_curve.png", key="baseline"):
    """Per-seed 100-episode rolling mean return against environment steps (same budget for every seed)."""
    fig, ax = plt.subplots(figsize=(11.5, 5.6), dpi=160)
    for d in runs.values():
        ax.scatter(d["global_step"] / 1000, d["return"], s=2, color="#B9C3CF", alpha=0.35, linewidths=0, zorder=1)
    stats = {}
    for i, (s, d) in enumerate(runs.items()):
        r = d["return"].rolling(100, min_periods=20).mean()
        ax.plot(d["global_step"] / 1000, r, color=SEED_COLORS[i], linewidth=2.6, zorder=3, label=f"Seed {s}")
        h = np.where(r.values >= 200)[0]
        stats[s] = {"episodes": int(len(d)),
                    "first_step_rolling_ge_200": int(d["global_step"].iloc[h[0]]) if len(h) else None,
                    "max_rolling_return": round(float(np.nanmax(r.values)), 1),
                    "final_rolling_return": round(float(r.values[-1]), 1)}
    ax.axhline(200, color=TEAL, linestyle="--", linewidth=1.6, zorder=2)
    ax.text(4, 207, "200 = environment benchmark", ha="left", va="bottom", color=TEAL, fontsize=14)
    ax.set_xlim(0, 500)
    ax.set_ylim(-400, 360)
    ax.set_xlabel("Environment steps (thousands)")
    ax.set_ylabel("Episode return (100-episode mean)")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.02), ncol=3, fontsize=14)
    ax2 = ax.twinx()
    d0 = list(runs.values())[0]
    ax2.plot(d0["global_step"] / 1000, d0["epsilon"], color=ORANGE, linewidth=1.6, alpha=0.9)
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("Exploration ε", color=ORANGE)
    ax2.tick_params(axis="y", colors=ORANGE)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(ORANGE)
    ax2.grid(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, fname))
    plt.close(fig)
    numbers[f"training_{key}"] = stats


def outcome_mix(runs, numbers, fname="outcome_mix.png", key="baseline"):
    """Share of episode outcomes per 25k-step window, all seeds pooled."""
    edges = np.arange(0, 500001, 25000)
    shares = {k: [] for k in OUTCOME_COLORS}
    allr = pd.concat(runs.values())
    for a, b in zip(edges[:-1], edges[1:]):
        chunk = allr[(allr.global_step > a) & (allr.global_step <= b)]
        for k in shares:
            shares[k].append(100.0 * (chunk["outcome"] == k).mean() if len(chunk) else np.nan)
    x = (edges[:-1] + edges[1:]) / 2000
    fig, ax = plt.subplots(figsize=(11.5, 4.6), dpi=160)
    ax.stackplot(x, *[shares[k] for k in OUTCOME_COLORS], colors=list(OUTCOME_COLORS.values()),
                 labels=[OUTCOME_LABELS[k] for k in OUTCOME_COLORS], linewidth=0)
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(0, 100)
    ax.set_xlabel("Environment steps (thousands), all seeds pooled")
    ax.set_ylabel("Share of episodes (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=5, frameon=False, fontsize=13)
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, fname))
    plt.close(fig)
    peak_i = int(np.nanargmax(shares["timeout"]))
    numbers[f"outcomes_{key}"] = {
        "timeout_peak_pct": round(shares["timeout"][peak_i], 1),
        "timeout_peak_window_steps": [int(edges[peak_i]), int(edges[peak_i + 1])],
        "first_window": {k: round(v[0], 1) for k, v in shares.items()},
        "last_window": {k: round(v[-1], 1) for k, v in shares.items()},
        "windows": {k: [round(z, 1) for z in v] for k, v in shares.items()},
    }


def trajectories(numbers):
    t = json.load(open(os.path.join(RES, "trajectories.json")))
    panels = [("random", "Random policy"), ("seed0_step50000", "DQN after 50k steps"),
              ("dqn_seed0", "Trained DQN (selected checkpoint)")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.0), dpi=160, sharey=True)
    for ax, (key, title) in zip(axes, panels):
        for path, out in zip(t[key], t[key + "_outcomes"]):
            p = np.array(path)
            ax.plot(p[:, 0], p[:, 1], color=OUTCOME_COLORS[out], linewidth=1.6, alpha=0.85)
        ax.plot([-0.2, 0.2], [0, 0], color=INK, linewidth=5, solid_capstyle="butt")
        ax.set_xlim(-1.05, 1.05)
        ax.set_ylim(-0.1, 1.6)
        ax.set_title(title, color=INK, fontsize=17, pad=10)
        ax.set_xlabel("x position (pad at 0)")
        counts = {k: t[key + "_outcomes"].count(k) for k in OUTCOME_COLORS}
        numbers[f"traj_counts_{key}"] = counts
    axes[0].set_ylabel("Altitude y")
    handles = [plt.Line2D([0], [0], color=c, linewidth=3) for c in OUTCOME_COLORS.values()]
    fig.legend(handles, [OUTCOME_LABELS[k] for k in OUTCOME_COLORS], loc="lower center", ncol=5,
               frameon=False, fontsize=14)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(FIG, "trajectories.png"))
    plt.close(fig)


def evaluation(numbers):
    s = pd.read_csv(os.path.join(RES, "eval_summary.csv"))
    rnd = s[(s.policy == "random") & (s.condition == "default")].iloc[0]
    dqn = s[(s.policy == "dqn_best") & (s.condition == "default")]
    fin = s[(s.policy == "dqn_final") & (s.condition == "default")]
    cols = ["mean_return", "on_pad_pct", "off_pad_pct", "crash_pct", "out_of_bounds_pct", "timeout_pct",
            "mean_length", "mean_main_frames", "mean_side_frames", "min_return"]
    numbers["eval_random"] = {c: round(float(rnd[c]), 1) for c in cols}
    numbers["eval_dqn_mean"] = {c: round(float(dqn[c].mean()), 1) for c in cols}
    numbers["eval_dqn_sd_across_seeds"] = {c: round(float(dqn[c].std(ddof=1)), 1) for c in cols}
    numbers["eval_dqn_per_seed"] = {int(r.train_seed): {c: round(float(r[c]), 1) for c in cols}
                                    for _, r in dqn.iterrows()}
    numbers["eval_dqn_final_ckpt_mean"] = {c: round(float(fin[c].mean()), 1) for c in cols}
    numbers["eval_dqn_final_ckpt_per_seed"] = {int(r.train_seed): {c: round(float(r[c]), 1) for c in cols}
                                               for _, r in fin.iterrows()}
    # wind robustness
    rob = {}
    for cond in ["default", "wind_5", "wind_10", "wind_15"]:
        d = s[(s.policy == "dqn_best") & (s.condition == cond)]
        r = s[(s.policy == "random") & (s.condition == cond)].iloc[0]
        rob[cond] = {"dqn_on_pad_mean": round(float(d.on_pad_pct.mean()), 1),
                     "dqn_on_pad_sd": round(float(d.on_pad_pct.std(ddof=1)), 1),
                     "dqn_crash_mean": round(float(d.crash_pct.mean()), 1),
                     "dqn_return_mean": round(float(d.mean_return.mean()), 1),
                     "random_on_pad": round(float(r.on_pad_pct), 1)}
    numbers["robustness"] = rob
    # per-seed robustness chart: no averaging, so the hovering seed is visible
    keys = ["default", "wind_5", "wind_10", "wind_15"]
    wp = [0, 5, 10, 15]
    per = {}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=160, sharey=True)
    for i, seed in enumerate(sorted(s[s.policy == "dqn_best"].train_seed.unique())):
        d = s[(s.policy == "dqn_best") & (s.train_seed == seed)].set_index("condition")
        on = [float(d.loc[k, "on_pad_pct"]) for k in keys]
        cr = [float(d.loc[k, "crash_pct"]) for k in keys]
        per[int(seed)] = {"on_pad": on, "crash": cr}
        axes[0].plot(wp, on, marker="o", color=SEED_COLORS[i], linewidth=2.4, label=f"Seed {seed}")
        axes[1].plot(wp, cr, marker="o", color=SEED_COLORS[i], linewidth=2.4, label=f"Seed {seed}")
    axes[0].set_title("Landed on pad (%)", color=INK)
    axes[1].set_title("Crashed (%)", color=INK)
    for ax in axes:
        ax.set_xticks(wp, ["none", "5", "10", "15"])
        ax.set_xlabel("Wind power (never seen in training)")
        ax.set_ylim(0, 100)
    axes[0].legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "robustness_wind.png"))
    plt.close(fig)
    numbers["robustness_per_seed"] = per

    tcp = os.path.join(RES, "timecost_eval_summary.csv")
    if os.path.exists(tcp):
        t = pd.read_csv(tcp)
        for pol, key in (("timecost_dqn_best", "timecost_best"), ("timecost_dqn_final", "timecost_final")):
            d = t[(t.policy == pol) & (t.condition == "default")]
            numbers[f"eval_{key}_per_seed"] = {int(r.train_seed): {c: round(float(r[c]), 1) for c in cols}
                                               for _, r in d.iterrows()}
            numbers[f"eval_{key}_mean"] = {c: round(float(d[c].mean()), 1) for c in cols}
            numbers[f"eval_{key}_sd"] = {c: round(float(d[c].std(ddof=1)), 1) for c in cols}
    numbers["eval_dqn_final_ckpt_sd"] = {c: round(float(fin[c].std(ddof=1)), 1) for c in cols}


def main():
    numbers = {}
    runs = load_train()
    learning_curve(runs, numbers)
    outcome_mix(runs, numbers)
    tc = load_train("timecost_")
    if tc:
        learning_curve(tc, numbers, "learning_curve_timecost.png", "timecost")
        outcome_mix(tc, numbers, "outcome_mix_timecost.png", "timecost")
    if os.path.exists(os.path.join(RES, "eval_summary.csv")):
        evaluation(numbers)
        trajectories(numbers)
    for f in glob.glob(os.path.join(RES, "checkpoints", "seed*_best.txt")):
        numbers[os.path.basename(f)[:-4]] = open(f).read().strip()
    json.dump(numbers, open(os.path.join(RES, "slide_numbers.json"), "w"), indent=2)
    print(json.dumps(numbers, indent=2))


if __name__ == "__main__":
    main()
