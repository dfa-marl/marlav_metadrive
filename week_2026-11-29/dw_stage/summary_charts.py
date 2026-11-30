"""Summary charts for the slides (PNG, 150 dpi).

  media/test_summary.png   test success (deterministic, 100 episodes) per experiment, one bar each
  media/val_curves_S3.png  validation success vs training steps on S3: new reward (3 seeds) vs baseline reward
  media/ot_fix.png         OT test success by ego start lane, before / after oversampling lane-0 starts

    $PY week_2026-11-29/dw_stage/summary_charts.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
INK, MUTED, GRID = "#1f2328", "#5b636b", "#e6e8eb"
NEW, BASE, REF = "#2a6fdb", "#9aa3ad", "#e8743b"
SEEDS = ["#2a6fdb", "#19a979", "#945ecf"]


def style(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=10)
    ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def summary(set_name, run, k, mode="det", suffix=""):
    return json.load(open(os.path.join(R, set_name, run, f"{k}k_{mode}{suffix}.json")))


def test_summary(rows, out, legend=("new reward H (+ noise cap)", "last week's reward R0"),
                 xlabel="test successes out of 100 (deterministic actions, checkpoint picked on validation)",
                 title="Test success per experiment", ref=True):
    """rows: [(label, run, k, is_new_method)]"""
    fig, ax = plt.subplots(figsize=(10, 0.46 * len(rows) + 2.0), dpi=150)
    for i, (label, run, k, new, *suf) in enumerate(rows):
        v = summary("test", run, k, suffix=suf[0] if suf else "")["summary"]["success"]
        ax.barh(i, v, color=NEW if new else BASE, height=0.62)
        ax.text(v + 1, i, f"{v}", va="center", fontsize=10, color=INK)
    if ref:
        ax.axvline(9, color=REF, lw=1.5, ls="--")
    if ref:
        ax.text(9.8, -0.75, "last week's best: 9/100 (random maps + traffic)", fontsize=8.5, color=REF, va="center")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=10, color=INK)
    ax.set_ylim(len(rows) - 0.5, -1.2)
    ax.set_xlim(0, 108)
    style(ax, "x")
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_title(title, loc="left", color=INK, fontsize=13)
    h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (NEW, BASE)]
    if legend:
        ax.legend(h, list(legend), frameon=False, fontsize=9,
              loc="upper center", bbox_to_anchor=(0.4, -0.075), ncol=2)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def curve(chain):
    pts = {}
    for run in chain:
        d = os.path.join(R, "validation", run)
        for f in os.listdir(d):
            if f.endswith("k_det.json"):
                pts[int(f.split("k_")[0])] = summary("validation", run, f.split("k_")[0])["summary"]["success"]
    ks = sorted(pts)
    return [k / 1000 for k in ks], [pts[k] for k in ks]


def val_curves(chains, base_chain, out, title="S3: validation success during training",
               ylabel="validation successes / 100 (deterministic)"):
    fig, ax = plt.subplots(figsize=(10, 5), dpi=150)
    for i, (label, chain) in enumerate(chains):
        x, y = curve(chain)
        ax.plot(x, y, color=SEEDS[i], lw=2, marker="o", ms=4, label=label)
    if base_chain:
        x, y = curve(base_chain[1])
        ax.plot(x, y, color=BASE, lw=2, marker="o", ms=4, ls="--", label=base_chain[0])
    style(ax)
    ax.set_ylim(0, 102)
    ax.set_xlabel("training steps (millions)", color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.set_title(title, loc="left", color=INK, fontsize=13)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def ot_fix(before, after, out, names=("before: uniform start lanes", "after: lane-0 starts oversampled in training"),
           lanes=("lane 0 (next to centre line)", "lane 1", "lane 2"), title="Overtake: success by the lane the ego starts in"):
    specs = {s["episode"]: s for s in json.load(open(os.path.join(R, "OT_test_episodes_spec.json")))}

    def by_lane(run, k):
        n, c = [0, 0, 0], [0, 0, 0]
        for r in summary("test", run, k)["episodes"]:
            lane = specs[r["episode"]]["spawn_lane_index"][2]
            n[lane] += 1
            c[lane] += r["outcome"] == "success"
        return [100 * a / b for a, b in zip(c, n)], n

    fig, ax = plt.subplots(figsize=(10, 4.6), dpi=150)
    (b, n), (a, _) = by_lane(*before), by_lane(*after)
    xs = range(3)
    w = 0.36
    for off, vals, col, lab in ((-w / 2, b, BASE, names[0]), (w / 2, a, NEW, names[1])):
        ax.bar([x + off for x in xs], vals, width=w - 0.04, color=col, label=lab)
        for x, v in zip(xs, vals):
            ax.text(x + off, v + 1.5, f"{v:.0f}%", ha="center", fontsize=10, color=INK)
    ax.set_xticks(list(xs), [f"{lanes[i]}\n{n[i]} episodes" for i in range(3)], color=INK)
    ax.set_ylim(0, 110)
    style(ax)
    ax.set_ylabel("test success (%)", color=MUTED)
    ax.set_title(title, loc="left", color=INK, fontsize=13)
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def s6_chart(rows, out, title="Traffic (S6): start easy, then add traffic",
             xlabel="S6 test successes out of 100 (random maps + traffic, deterministic actions)", ref=True):
    """rows: [(label, run, k, suffix)] -> success and traffic crashes on the S6 test set."""
    fig, ax = plt.subplots(figsize=(10, 0.62 * len(rows) + 1.7), dpi=150)
    for i, (label, run, k, suf) in enumerate(rows):
        s = summary("test", run, k, suffix=suf)["summary"]
        ax.barh(i, s["success"], color=NEW, height=0.6)
        ax.text(s["success"] + 1, i, f"{s['success']} success, {s['crash_vehicle']} crashes", va="center", fontsize=10,
                color=INK)
    if ref:
        ax.axvline(9, color=REF, lw=1.5, ls="--")
    if ref:
        ax.text(9.8, -0.75, "last week's best: 9/100", fontsize=8.5, color=REF, va="center")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=10, color=INK)
    ax.set_ylim(len(rows) - 0.5, -1.2)
    ax.set_xlim(0, 108)
    style(ax, "x")
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_title(title, loc="left", color=INK, fontsize=13)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


if __name__ == "__main__":
    cfg = json.load(open(os.path.join(HERE, "results", "summary_config.json")))
    os.makedirs(os.path.join(HERE, "media"), exist_ok=True)
    test_summary([tuple(r) for r in cfg["test_rows"]], os.path.join(HERE, "media", "test_summary.png"))
    val_curves([tuple(c) for c in cfg["s3_chains"]], tuple(cfg["s3_base"]), os.path.join(HERE, "media", "val_curves_S3.png"))
    ot_fix(tuple(cfg["ot_before"]), tuple(cfg["ot_after"]), os.path.join(HERE, "media", "ot_fix.png"))
    if cfg.get("s6_rows"):
        s6_chart([tuple(r) for r in cfg["s6_rows"]], os.path.join(HERE, "media", "s6_curriculum.png"))
    print("written")
