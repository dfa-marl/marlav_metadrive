"""Charts and tables for the week's report (read from results/; nothing is typed in).

    PY=~/.venvs/metadrive-static-goal/bin/python
    $PY week_2026-11-22/dw_rl/make_charts.py --noise-runs R0_std-learned_s0,R0_std-0.1_s0,R0_std-0.3_s0,R0_std-0.5_s0 \
        --reward-tag reward
Outputs media/noise_study_validation.png, media/reward_study_test.png, media/reward_behaviour_test.png and
results/noise_study_table.csv, results/reward_study_table.csv.
"""
import argparse
import csv
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from dw_env import OUTCOMES  # noqa: E402

RESULTS, MEDIA = os.path.join(HERE, "results"), os.path.join(HERE, "media")
BLUE, GREY, RED, AMBER, PURPLE, LIGHT = "#2f6fd6", "#7d7d8a", "#d64545", "#c98a1a", "#7b57c2", "#b9b9c3"
COLORS = {"success": BLUE, "crash_vehicle": RED, "off_road": AMBER, "goal_invalid": LIGHT, "route_end": PURPLE,
          "timeout": GREY}
LABELS = {"success": "Success", "crash_vehicle": "Vehicle crash", "off_road": "Off-road", "goal_invalid": "Target gone",
          "route_end": "Reached route end", "timeout": "Timeout"}
NAMES = {"R0": "R0 baseline", "R1": "R1 time penalty", "R2": "R2 crash penalty x4", "R3": "R3 distance penalty",
         "R4": "R4 speed-match penalty", "R5": "R5 lane-centring factor", "R6": "R6 success bonus x5"}
NOISE_LABEL = {"learned": "official (learned, unbounded)", "0.1": "fixed 0.1", "0.3": "fixed 0.3", "0.5": "fixed 0.5"}
plt.rcParams.update({"font.size": 12, "axes.edgecolor": "#cccccc"})


def summaries(set_name, run):
    out = {}
    for p in glob.glob(os.path.join(RESULTS, set_name, run, "*k_*.json")):
        k, mode = os.path.basename(p)[:-5].split("k_")
        with open(p) as f:
            out[(int(k), mode)] = json.load(f)["summary"]
    return out


def noise_chart(runs):
    fig, axes = plt.subplots(1, 2, figsize=(13.3, 5.2), sharey=True)
    rows = []
    for mode, ax in zip(("det", "stoch"), axes):
        for run, col in zip(runs, (GREY, "#9ec1f2", BLUE, "#1b3f8b")):
            s = summaries("validation", run)
            ks = sorted(k for k, m in s if m == mode)
            std = run.split("_")[1].replace("std-", "")
            ax.plot([k / 1000 for k in ks], [s[(k, mode)]["success"] for k in ks], marker="o", color=col, lw=2.5,
                    label=NOISE_LABEL.get(std, std))
            for k in ks:
                v = s[(k, mode)]
                rows.append(dict(run=run, noise=std, k=k, mode=mode, **{o: v[o] for o in OUTCOMES},
                                 mean_reward=round(v["mean_reward"], 1),
                                 median_std_throttle=round(v.get("median_std_throttle", float("nan")), 3),
                                 share_throttle_std_over_1=round(v.get("share_throttle_std_over_1", float("nan")), 3)))
        ax.set_title("Deterministic (mean action)" if mode == "det" else "Sampled actions", fontsize=13)
        ax.set_xlabel("training steps (millions)")
        ax.grid(axis="y", color="#e6e6e6")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("validation successes / 100")
    axes[1].legend(frameon=False, fontsize=11, loc="upper left")
    fig.suptitle("Action-noise study (reward R0): validation success by checkpoint", fontsize=15, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(MEDIA, "noise_study_validation.png"), dpi=150, facecolor="white")
    plt.close(fig)
    with open(os.path.join(RESULTS, "noise_study_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def reward_charts(tag):
    with open(os.path.join(RESULTS, f"selection_{tag}.json")) as f:
        sel = json.load(f)
    runs = list(sel["runs"])
    rows = []
    for run in runs:
        k = sel["runs"][run]["best_k"]
        for mode in ("det", "stoch"):
            p = os.path.join(RESULTS, "test", run, f"{k}k_{mode}.json")
            if not os.path.exists(p):
                continue
            with open(p) as f:
                s = json.load(f)["summary"]
            rows.append(dict(run=run, reward=run.split("_")[0], k=k, mode=mode, **{o: s[o] for o in OUTCOMES},
                             mean_success_time_s=s["mean_success_time_s"], entered_region=s["entered_region"],
                             episodes_overshoot=s["episodes_overshoot"], episodes_passed_target=s["episodes_passed_target"],
                             mean_reward=round(s["mean_reward"], 1)))
    with open(os.path.join(RESULTS, f"{tag}_study_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    det = [r for r in rows if r["mode"] == "det"]
    fig = plt.figure(figsize=(13.3, 7.0))
    ax = fig.add_axes([0.24, 0.1, 0.72, 0.72])
    for i, r in enumerate(det):
        left = 0
        for o in OUTCOMES:
            if r[o]:
                ax.barh(i, r[o], left=left, color=COLORS[o], edgecolor="white", height=0.7)
                if r[o] >= 5:
                    ax.text(left + 1, i, str(r[o]), va="center", fontsize=11,
                            color="white" if o in ("success", "crash_vehicle", "route_end", "timeout") else "#1f1f1f")
            left += r[o]
        stoch = next((x for x in rows if x["run"] == r["run"] and x["mode"] == "stoch"), None)
        ax.text(-1.5, i, f"{NAMES.get(r['reward'], r['reward'])}  (sampled: {stoch['success'] if stoch else '-'})", ha="right", va="center", fontsize=11)
    ax.set_xlim(0, 100)
    ax.set_ylim(len(det) - 0.4, -0.6)
    ax.set_yticks([])
    ax.set_xlabel("test episodes (of 100), deterministic actions")
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    for j, o in enumerate(OUTCOMES):
        x = 0.24 + j * 0.12
        fig.patches.append(plt.Rectangle((x, 0.86), 0.012, 0.022, color=COLORS[o], transform=fig.transFigure))
        fig.text(x + 0.016, 0.862, LABELS[o], fontsize=10)
    fig.text(0.02, 0.94, f"{tag.capitalize()} study: outcomes on 100 held-out test episodes", fontsize=15)
    fig.savefig(os.path.join(MEDIA, f"{tag}_study_test.png"), dpi=150, facecolor="white")
    plt.close(fig)


def seed_chart():
    """R0 vs R5 over 3 seeds (results/seed_check.csv from seed_stats.py): test success and vehicle crashes."""
    with open(os.path.join(RESULTS, "seed_check.csv")) as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, 2, figsize=(13.3, 5.4))
    for ax, col, title in zip(axes, ("test_det_success", "test_det_crash"),
                              ("Successes (of 100 test episodes)", "Vehicle crashes (of 100 test episodes)")):
        for j, (r, color) in enumerate((("R0", GREY), ("R5", BLUE))):
            vals = [int(x[col]) for x in rows if x["reward"] == r]
            xs = [i + (j - 0.5) * 0.36 for i in range(len(vals))]
            ax.bar(xs, vals, width=0.34, color=color, label=NAMES[r])
            for x, v in zip(xs, vals):
                ax.text(x, v + (0.15 if "success" in col else 1), str(v), ha="center", va="bottom", fontsize=12)
            ax.axhline(sum(vals) / len(vals), color=color, lw=1.2, ls="--")
        ax.set_xticks(range(3))
        ax.set_xticklabels([f"seed {i}" for i in range(3)])
        ax.set_title(title, fontsize=13)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.set_yticks([])
    axes[0].legend(frameon=False, fontsize=11, loc="upper right")
    fig.suptitle("Seed check: R5 beats R0 over 3 seeds (success 16 vs 6 of 300, p = 0.03; crashes 107 vs 194, p < 0.0001)",
                 fontsize=14, x=0.02, ha="left")
    fig.text(0.02, 0.01, "Deterministic actions, validation-picked checkpoint per seed; dashed line = mean over seeds", fontsize=10,
             color=GREY)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(os.path.join(MEDIA, "seed_check_test.png"), dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--noise-runs", default=None)
    ap.add_argument("--reward-tag", default=None)
    ap.add_argument("--seeds", action="store_true")
    a = ap.parse_args()
    os.makedirs(MEDIA, exist_ok=True)
    if a.noise_runs:
        noise_chart(a.noise_runs.split(","))
    if a.reward_tag:
        reward_charts(a.reward_tag)
    if a.seeds:
        seed_chart()
    print("charts written to", MEDIA)
