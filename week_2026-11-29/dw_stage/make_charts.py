"""Slide charts (PNG, 16:9-friendly) for the stage study.

  curves  training success rate (sampled actions, smoothed) vs steps, one line per run
  test    test outcomes (deterministic actions) per run: stacked bar of success / crash / off-road / other

    $PY week_2026-11-29/dw_stage/make_charts.py --runs A,B,C --labels "A=...;B=..." --tag wave1
"""
import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SERIES = ["#2a6fdb", "#e8743b", "#19a979", "#945ecf", "#13a4b4", "#d64e8f", "#6c8893", "#c9a400"]
OUTCOME_COLORS = {"success": "#19a979", "crash_vehicle": "#d64545", "off_road": "#e8a33b", "other": "#b9c0c7"}
INK, MUTED, GRID = "#1f2328", "#5b636b", "#e6e8eb"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=10)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def curves(runs, labels, out):
    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=150)
    for i, run in enumerate(runs):
        f = glob.glob(os.path.join(HERE, "runs", run, "PPO*", "progress.csv"))[0]
        d = pd.read_csv(f)
        y = 100 * d["custom_metrics/success_rate_mean"].rolling(5, min_periods=1).mean()
        x = d["timesteps_total"] / 1e6
        ax.plot(x, y, color=SERIES[i % len(SERIES)], lw=2, label=labels.get(run, run))
        ax.annotate(labels.get(run, run).split(":")[0], (x.iloc[-1], y.iloc[-1]), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=9, color=INK)
    style(ax)
    ax.set_ylim(0, 100)
    ax.set_xlabel("training steps (millions)", color=MUTED)
    ax.set_ylabel("success rate during training (%)", color=MUTED)
    ax.set_title("Training success rate (sampled actions, 5-iteration average)", loc="left", color=INK, fontsize=13)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def test_bars(runs, labels, sel, out, title):
    fig, ax = plt.subplots(figsize=(10, 0.7 * len(runs) + 1.8), dpi=150)
    names = [labels.get(r, r) for r in runs]
    for i, run in enumerate(runs):
        k = sel[run]["best_k"]
        s = json.load(open(os.path.join(HERE, "results", "test", run, f"{k}k_det.json")))["summary"]
        parts = dict(success=s["success"], crash_vehicle=s["crash_vehicle"], off_road=s["off_road"])
        parts["other"] = s["episodes"] - sum(parts.values())
        left = 0
        for key, v in parts.items():
            if v:
                ax.barh(i, v, left=left, color=OUTCOME_COLORS[key], edgecolor="white", lw=2, height=0.6)
                if v >= 6:
                    ax.text(left + v / 2, i, str(v), ha="center", va="center", fontsize=10,
                            color="white" if key != "other" else INK)
            left += v
    ax.set_yticks(range(len(runs)), names, fontsize=10, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    style(ax)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("test episodes (of 100), deterministic actions", color=MUTED)
    ax.set_title(title, loc="left", color=INK, fontsize=13)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in OUTCOME_COLORS.values()]
    ax.legend(handles, ["success", "crash (vehicle)", "off road", "other (timeout, target gone, route end)"],
              frameon=False, fontsize=9, ncol=4, loc="upper center", bbox_to_anchor=(0.45, -0.18 - 0.1 / len(runs)))
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--labels", default="")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--selection", default=None)
    ap.add_argument("--title", default="Test outcomes per run")
    a = ap.parse_args()
    runs = a.runs.split(",")
    labels = dict(kv.split("=", 1) for kv in a.labels.split(";") if kv)
    os.makedirs(os.path.join(HERE, "media"), exist_ok=True)
    curves(runs, labels, os.path.join(HERE, "media", f"curves_{a.tag}.png"))
    if a.selection:
        sel = json.load(open(os.path.join(HERE, a.selection)))["runs"]
        test_bars(runs, labels, sel, os.path.join(HERE, "media", f"test_{a.tag}.png"), a.title)
    print("charts written")
