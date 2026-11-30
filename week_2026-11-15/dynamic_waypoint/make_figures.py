"""Figures for DYNAMIC_WAYPOINT_RESULTS.md: pipeline diagram and the success episode's goal/target/ego over time.

    PY=~/.venvs/metadrive-static-goal/bin/python
    $PY week_2026-11-15/dynamic_waypoint/make_figures.py
"""
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
MEDIA, RESULTS = os.path.join(HERE, "media"), os.path.join(HERE, "results")
INK, MUTED, ACCENT, BAD, GOOD = "#222222", "#666666", "#2a6fdb", "#c0392b", "#1e8449"


def diagram():
    fig, ax = plt.subplots(figsize=(10, 3.6), dpi=110)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.6)
    ax.axis("off")
    boxes = [
        (0.1, "Target vehicle\nstate", "stable id (MetaDrive object id)\nlane = navigation.current_lane\ns = position along that lane"),
        (2.6, "waypoint_behind()\nlane, s, 10 m", "walk 10 m back along the lane\ncentre line; same lane index on\nthe predecessor road if needed"),
        (5.1, "Updated goal\n(every 10 ticks)", "point on the lane centre line\ngoal region: +-2.5 m along,\n+-half lane width across"),
        (7.6, "REACH\nsuccess", "ego inside the current goal\nregion at any tick -> success\n(no need to stay)"),
    ]
    for x, title, body in boxes:
        ax.add_patch(FancyBboxPatch((x, 1.55), 2.25, 1.75, boxstyle="round,pad=0.03,rounding_size=0.08",
                                    fc="#f4f7fc", ec=ACCENT, lw=1.4))
        ax.text(x + 1.125, 2.95, title, ha="center", va="center", fontsize=9, color=INK, weight="bold")
        ax.text(x + 1.125, 2.1, body, ha="center", va="center", fontsize=7.3, color=MUTED)
    for x in (2.35, 4.85, 7.35):
        ax.add_patch(FancyArrowPatch((x, 2.42), (x + 0.25, 2.42), arrowstyle="-|>", mutation_scale=14, color=INK))
    ax.add_patch(FancyBboxPatch((1.4, 0.12), 7.2, 0.95, boxstyle="round,pad=0.03,rounding_size=0.08",
                                fc="#fdf2f1", ec=BAD, lw=1.2))
    ax.text(5.0, 0.6, "Fallback: target missing / off lane / no same-lane point 10 m behind\n"
            "-> goal marked INVALID (reason logged) -> episode ends, not counted as success",
            ha="center", va="center", fontsize=8.2, color=BAD)
    ax.add_patch(FancyArrowPatch((3.725, 1.52), (3.725, 1.1), arrowstyle="-|>", mutation_scale=12, color=BAD))
    ax.add_patch(FancyArrowPatch((1.225, 1.52), (2.9, 1.1), arrowstyle="-|>", mutation_scale=12, color=BAD,
                                 connectionstyle="arc3,rad=0.25"))
    fig.savefig(os.path.join(MEDIA, "pipeline_diagram.png"), bbox_inches="tight")
    plt.close(fig)


def timeline():
    rows = list(csv.DictReader(open(os.path.join(RESULTS, "log_success_lane_change.csv"))))
    t = np.array([int(r["tick"]) for r in rows])

    def f(k):
        return np.array([float(r[k]) if r[k] not in ("", "None") else np.nan for r in rows])

    # ego distance to the waypoint, and lateral position of target / waypoint / ego (shows the lane change)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 5.2), dpi=110, sharex=True)
    a1.plot(t, f("ego_distance"), color=ACCENT, lw=1.8, label="ego distance to current waypoint")
    upd = t[[r["updated"] == "True" for r in rows]]
    for u in upd:
        a1.axvline(u, color="#dddddd", lw=0.8, zorder=0)
    a1.axhline(2.5, color=GOOD, ls="--", lw=1, label="goal half-length (2.5 m)")
    succ = int(next(r["tick"] for r in rows if r["success"] == "True"))
    a1.axvline(succ, color=GOOD, lw=1.5)
    a1.text(succ - 2, 12, f"REACH at tick {succ}", ha="right", color=GOOD, fontsize=9)
    a1.set_ylabel("metres")
    a1.legend(frameon=False, fontsize=8, loc="upper center")
    a1.set_title("Success episode: grey lines = waypoint updates (every 10 ticks)", fontsize=10)
    lane_num = {}
    for r in rows:
        for key in ("target_lane", "waypoint_lane"):
            if r[key]:
                lane_num.setdefault(key, []).append(int(r[key].split("|")[2]))
            else:
                lane_num.setdefault(key, []).append(np.nan)
    a2.step(t, lane_num["target_lane"], where="post", color="#e67e22", lw=2, label="target lane index")
    a2.step(t, np.array(lane_num["waypoint_lane"], dtype=float) + 0.05, where="post", color=BAD, lw=1.6, ls="--",
            label="waypoint lane index (updates every 10 ticks)")
    a2.set_yticks([1, 2])
    a2.set_ylim(0.6, 2.4)
    a2.set_xlabel("tick (0.1 s)")
    a2.set_ylabel("lane index")
    a2.legend(frameon=False, fontsize=8, loc="center right")
    for a in (a1, a2):
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(MEDIA, "success_timeline.png"))
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(MEDIA, exist_ok=True)
    diagram()
    timeline()
    print("saved", os.path.join(MEDIA, "pipeline_diagram.png"), os.path.join(MEDIA, "success_timeline.png"))
