"""media/training_curve.png from runs/randomized_ppo/*/progress.csv (RLlib's per-iteration log).

Curves are rates over the training episodes finished in each iteration (sampled actions, randomized conditions),
smoothed with a 10-iteration rolling mean.

    python randomized_ppo_pilot/plot_training.py
"""
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SERIES = [("custom_metrics/success_rate_mean", "Success", "#2a78d6"),
          ("custom_metrics/crash_rate_mean", "Crash", "#eb6834"),
          ("custom_metrics/out_of_road_rate_mean", "Off-road", "#1baf7a"),
          ("custom_metrics/max_step_rate_mean", "Timeout", "#eda100")]


def main():
    path = sorted(glob.glob(os.path.join(HERE, "runs", "randomized_ppo", "*", "progress.csv")))[-1]
    df = pd.read_csv(path)
    x = df["timesteps_total"] / 1e6
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4), dpi=150, gridspec_kw=dict(wspace=0.22))
    fig.patch.set_facecolor(SURFACE)
    for ax in (ax1, ax2):
        ax.set_facecolor(SURFACE)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(AXIS)
        ax.tick_params(colors=MUTED, length=0)
        ax.set_xlabel("Environment steps (millions)", color=INK2)
    ends = []
    for col, label, color in SERIES:
        y = df[col].rolling(10, min_periods=1).mean()
        ax1.plot(x, y, color=color, lw=2, label=label)
        ends.append([y.iloc[-1], y.iloc[-1], f"{label} {y.iloc[-1]:.0%}"])
    ends.sort()
    for i in range(1, len(ends)):  # keep end labels at least 6 points apart
        ends[i][1] = max(ends[i][1], ends[i - 1][1] + 0.06)
    for _, ypos, text in ends:
        ax1.text(x.iloc[-1] + 0.03 * x.max(), ypos, text, color=INK2, va="center", fontsize=8)
    ax1.set_ylim(0, 1)
    ax1.set_xlim(0, x.max() * 1.32)
    ax1.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax1.set_title("Training episode outcomes (sampled actions, 10-iteration mean)", loc="left", color=INK,
                  fontsize=10)
    ax2.plot(x, df["episode_reward_mean"].rolling(10, min_periods=1).mean(), color="#2a78d6", lw=2)
    ax2.set_title("Mean episode reward (unchanged MetaDrive reward)", loc="left", color=INK, fontsize=10)
    fig.suptitle("Randomized PPO pilot, one training seed", x=0.01, ha="left", color=INK, fontsize=12, y=1.02)
    out = os.path.join(HERE, "media", "training_curve.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, bbox_inches="tight", facecolor=SURFACE)
    print("saved", out, "from", path)


if __name__ == "__main__":
    main()
