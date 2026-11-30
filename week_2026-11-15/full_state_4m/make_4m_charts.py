"""Task 3 charts + tables from evaluate_4m.py outputs and the training progress files.

    PY=~/.venvs/metadrive-static-goal/bin/python
    $PY week_2026-11-15/full_state_4m/make_4m_charts.py
Writes media/*.png and results/checkpoint_mode_table.csv, results/action_distribution_summary.json,
results/training_curve.csv.
"""
import csv
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from evaluate_4m import NEW_K, OLD_K, SEEDS  # noqa: E402
from paths import MEDIA, RESULTS, RUNS, old_trial  # noqa: E402

SEED_COLOR = {0: "#2a78d6", 1: "#eb6834", 2: "#1baf7a"}  # categorical slots 1-3 (validated reference palette)
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
KS = OLD_K + NEW_K
plt.rcParams.update({"axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "figure.facecolor": "#fcfcfb",
                     "axes.facecolor": "#fcfcfb"})


def load(set_name, g):
    p = os.path.join(RESULTS, set_name, f"{g}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def steps(set_name, g):
    return np.load(os.path.join(RESULTS, set_name, "steps", f"{g}.npz"))["steps"]


def table():
    rows = []
    for set_name in ("validation", "test"):
        for s in SEEDS:
            for k in KS:
                for m in ("stoch", "det"):
                    g = f"s{s}_{k}k_{m}"
                    d = load(set_name, g)
                    if d is None:
                        continue
                    st = steps(set_name, g)
                    sm = d["summary"]
                    rows.append(dict(set=set_name, group=g, seed=s, k=k, steps=d["checkpoint_timesteps"],
                                     mode="sampled" if m == "stoch" else "deterministic", episodes=sm["episodes"],
                                     success=sm["goal_reached"], collision=sm["crash_vehicle"], off_road=sm["out_of_road"],
                                     timeout=sm["timeout"], other=sm["crash_other"], mean_return=round(sm["mean_reward"], 1),
                                     mean_action_std=round(float(st[:, 2:4].mean()), 3),
                                     median_std_steer=round(float(np.median(st[:, 2])), 3),
                                     median_std_throttle=round(float(np.median(st[:, 3])), 3),
                                     share_throttle_std_over_1=round(float(np.mean(st[:, 3] > 1)), 3),
                                     share_steer_std_over_0_5=round(float(np.mean(st[:, 2] > 0.5)), 3),
                                     mean_gauss_throttle=round(float(np.mean(st[:, 1])), 3),
                                     share_gauss_throttle_over_1=round(float(np.mean(st[:, 1] > 1)), 3),
                                     share_gauss_throttle_below_0=round(float(np.mean(st[:, 1] < 0)), 3),
                                     share_applied_brake=round(float(np.mean(st[:, 5] < 0)), 3),
                                     share_applied_full_throttle_or_brake=round(float(np.mean(np.abs(st[:, 5]) >= 0.999)), 3)))
    with open(os.path.join(RESULTS, "checkpoint_mode_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def training_curves():
    out = []
    for s in SEEDS:
        files = [os.path.join(old_trial(s), "progress.csv")] + glob.glob(os.path.join(RUNS, f"full_state_ppo_4m_s{s}", "PPO_*", "progress.csv"))
        for part, f in zip(("0-1M (original run)", "1M-4M (resumed)"), files):
            for r in csv.DictReader(open(f)):
                out.append(dict(seed=s, part=part, iteration=int(r["training_iteration"]), timesteps=int(r["timesteps_total"]),
                                episode_reward_mean=float(r["episode_reward_mean"]),
                                success=float(r["success"]) if r["success"] not in ("", "nan") else np.nan,
                                crash=float(r["crash"]) if r["crash"] not in ("", "nan") else np.nan,
                                out=float(r["out"]) if r["out"] not in ("", "nan") else np.nan,
                                entropy=float(r["info/learner/default_policy/learner_stats/entropy"])))
    with open(os.path.join(RESULTS, "training_curve.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    return out


def smooth(y, n=10):
    y = np.asarray(y, float)
    return np.array([np.nanmean(y[max(0, i - n + 1):i + 1]) for i in range(len(y))])


def plot_training(curve):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), dpi=110)
    for ax, key, label in zip(axes, ("episode_reward_mean", "success", "entropy"),
                              ("Mean episode return (training rollouts)", "Training success rate (sampled actions)",
                               "Policy entropy (PPO learner)")):
        for s in SEEDS:
            r = sorted([c for c in curve if c["seed"] == s], key=lambda c: c["timesteps"])
            x = np.array([c["timesteps"] for c in r]) / 1e6
            ax.plot(x, smooth([c[key] for c in r]), color=SEED_COLOR[s], lw=1.6, label=f"seed {s}")
        ax.axvline(1.0, color=MUTED, lw=0.8, ls=":")
        ax.set_title(label, fontsize=9.5, loc="left")
        ax.set_xlabel("env steps (millions)")
    axes[0].text(1.03, axes[0].get_ylim()[0] + 2, "resumed from 1M", color=MUTED, fontsize=8)
    axes[2].legend(frameon=False, fontsize=8)
    fig.suptitle("Full-state PPO training, 3 seeds (10-iteration moving average)", fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(MEDIA, "training_curves_4m.png"))
    plt.close(fig)


def plot_validation(rows):
    val = [r for r in rows if r["set"] == "validation"]
    x_of = {k: i for i, k in enumerate(KS)}
    labels = ["250k", "500k", "750k", "1M", "2M", "3M", "4M"]
    # 1. success vs training steps (both modes)
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=110)
    for s in SEEDS:
        for mode, ls, mk in (("sampled", "-", "o"), ("deterministic", "--", "s")):
            r = sorted([v for v in val if v["seed"] == s and v["mode"] == mode], key=lambda v: v["k"])
            ax.plot([x_of[v["k"]] for v in r], [v["success"] for v in r], ls=ls, marker=mk, ms=6, lw=1.8,
                    color=SEED_COLOR[s], markeredgecolor="#fcfcfb", markeredgewidth=1.5, label=f"seed {s}, {mode}")
    ax.set_xticks(range(len(KS)), labels)
    ax.set_ylim(0, 100)
    ax.set_ylabel("successes / 100 validation episodes")
    ax.set_xlabel("training steps (checkpoint)")
    ax.axvline(3, color=MUTED, lw=0.8, ls=":")
    ax.set_title("Validation success vs training steps (solid = sampled, dashed = deterministic)", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    fig.tight_layout()
    fig.savefig(os.path.join(MEDIA, "success_vs_steps.png"))
    plt.close(fig)

    # 2. deterministic vs sampled success
    fig, ax = plt.subplots(figsize=(5, 4.6), dpi=110)
    ax.plot([0, 100], [0, 100], color=MUTED, lw=0.8, ls=":")
    ax.text(62, 66, "deterministic = sampled", color=MUTED, fontsize=8, rotation=42)
    for s in SEEDS:
        for k in KS:
            a = next((v for v in val if v["seed"] == s and v["k"] == k and v["mode"] == "sampled"), None)
            b = next((v for v in val if v["seed"] == s and v["k"] == k and v["mode"] == "deterministic"), None)
            if a and b:
                ax.scatter(a["success"], b["success"], s=30 + 12 * x_of[k], color=SEED_COLOR[s], edgecolor="#fcfcfb",
                           linewidth=1.5, zorder=3, label=f"seed {s}" if k == KS[0] else None)
                if k in (1000, 4000):
                    ax.annotate(labels[x_of[k]], (a["success"], b["success"]), textcoords="offset points", xytext=(5, 4),
                                fontsize=7.5, color=MUTED)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel("sampled-action successes / 100")
    ax.set_ylabel("deterministic (mean) successes / 100")
    ax.set_title("Same checkpoint, same episodes\n(marker size grows with training steps)", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(MEDIA, "deterministic_vs_sampled.png"))
    plt.close(fig)

    # 3. action std vs training steps (median over visited states, log scale) + share of steps with throttle std > 1
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), dpi=110)
    for s in SEEDS:
        r = sorted([v for v in val if v["seed"] == s and v["mode"] == "sampled"], key=lambda v: v["k"])
        xs = [x_of[v["k"]] for v in r]
        axes[0].plot(xs, [v["median_std_steer"] for v in r], marker="o", color=SEED_COLOR[s], lw=1.8, label=f"seed {s}")
        axes[1].plot(xs, [v["median_std_throttle"] for v in r], marker="o", color=SEED_COLOR[s], lw=1.8)
        axes[2].plot(xs, [100 * v["share_throttle_std_over_1"] for v in r], marker="o", color=SEED_COLOR[s], lw=1.8)
    for ax, t in zip(axes, ("Median steering std (log scale)", "Median throttle std (log scale)",
                            "% of steps with throttle std > 1")):
        ax.set_xticks(range(len(KS)), labels)
        ax.set_title(t, fontsize=9.5, loc="left")
        ax.axvline(3, color=MUTED, lw=0.8, ls=":")
        ax.set_xlabel("checkpoint")
    axes[0].set_yscale("log")
    axes[1].set_yscale("log")
    axes[1].axhline(1.0, color=MUTED, lw=0.8, ls="--")
    axes[1].text(0, 1.1, "std = 1 (full action range)", color=MUTED, fontsize=7.5)
    axes[2].set_ylim(0, 100)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Policy action std at the states visited on the 100 validation episodes (sampled actions)", fontsize=10.5,
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(MEDIA, "action_std_vs_steps.png"))
    plt.close(fig)


def plot_distributions():
    """Gaussian mean / std and applied action, 1M vs 4M, pooled over seeds, validation sampled episodes."""
    out = {}
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.4), dpi=110)
    bins = [np.linspace(-1.5, 1.5, 61), np.linspace(-2, 6, 81), np.linspace(-4, 4, 81), np.linspace(-1, 1, 41)]
    titles = ["Gaussian mean, steering", "Gaussian mean, throttle/brake", "log10 std, throttle/brake",
              "Applied throttle/brake (after clip)"]
    for k, color in ((1000, "#2a78d6"), (4000, "#eb6834")):
        parts = [steps("validation", f"s{s}_{k}k_stoch") for s in SEEDS
                 if os.path.exists(os.path.join(RESULTS, "validation", "steps", f"s{s}_{k}k_stoch.npz"))]
        if not parts:
            continue
        st = np.concatenate(parts)
        vals = [st[:, 0], st[:, 1], np.log10(st[:, 3]), st[:, 5]]
        for ax, v, b, t in zip(axes, vals, bins, titles):
            ax.hist(np.clip(v, b[0], b[-1]), bins=b, density=True, histtype="step", lw=1.8, color=color,
                    label="1M" if k == 1000 else "4M")
            ax.set_title(t, fontsize=9.5, loc="left")
        out[f"{k}k"] = dict(steps=int(len(st)), median_gauss_steer=float(np.median(st[:, 0])),
                            median_gauss_throttle=float(np.median(st[:, 1])),
                            share_gauss_throttle_over_1=float(np.mean(st[:, 1] > 1)),
                            median_std_steer=float(np.median(st[:, 2])), median_std_throttle=float(np.median(st[:, 3])),
                            share_throttle_std_over_1=float(np.mean(st[:, 3] > 1)),
                            share_applied_throttle_at_plus1=float(np.mean(st[:, 5] >= 0.999)),
                            share_applied_throttle_at_minus1=float(np.mean(st[:, 5] <= -0.999)),
                            share_applied_steer_at_bound=float(np.mean(np.abs(st[:, 4]) >= 0.999)))
    axes[0].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.set_yticks([])
    fig.suptitle("Action distributions on validation episodes, 3 seeds pooled (sampled mode): 1M vs 4M", fontsize=10.5,
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(MEDIA, "action_distributions_1M_vs_4M.png"))
    plt.close(fig)
    with open(os.path.join(RESULTS, "action_distribution_summary.json"), "w") as f:
        json.dump(out, f, indent=1)
    return out


if __name__ == "__main__":
    os.makedirs(MEDIA, exist_ok=True)
    rows = table()
    curve = training_curves()
    plot_training(curve)
    plot_validation(rows)
    print(json.dumps(plot_distributions(), indent=1))
    for r in rows:
        print(f"{r['set']:10s} {r['group']:16s} succ {r['success']:3d} coll {r['collision']:3d} off {r['off_road']:3d} "
              f"tout {r['timeout']:3d} R {r['mean_return']:6.1f} medstd s/t {r['median_std_steer']:.3f}/{r['median_std_throttle']:.3f} "
              f"thr>1 {r['share_throttle_std_over_1']:.2f} mu_thr {r['mean_gauss_throttle']:.2f}")
