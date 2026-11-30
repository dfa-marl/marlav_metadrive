"""results/comparison.png: success rate (95% CI) per condition for both expert modes, and the outcome breakdown of
the official (sampled) expert. Called by evaluate_expert.py --aggregate; reads only summary data."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Reference categorical palette (light), slots 1-5 in their documented order (adjacent pairs CVD-validated).
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
OUTCOME_COLORS = [("success", "Success", "#2a78d6"), ("crash_vehicle", "Vehicle collision", "#eb6834"),
                  ("crash_object_building", "Object/building collision", "#1baf7a"),
                  ("out_of_road", "Off-road", "#eda100"), ("timeout", "Timeout", "#e87ba4")]
MODE_STYLE = {"sampled": ("Official ExpertPolicy (sampled)", "#2a78d6"),
              "deterministic": ("Deterministic (mean action)", "#eb6834")}
LABELS = {"ref": "Reference: fixed SCXS, density 0.2", "map_SCXS_geom": "SCXS, geometry per seed",
          "map_CCC": "CCC (curves)", "map_XTXTS": "XTXTS (intersections)", "map_rORS": "rORS (ramps, roundabout)",
          "map_random3": "3 random blocks per seed", "dest_random": "Random reachable destination",
          "ref_respawn": "Reference, Respawn traffic", "spawn_dest_random": "Random spawn + destination",
          "density_0.0": "Density 0.0", "map_SCXS_geom_d0": "SCXS, geometry per seed",
          "map_CCC_d0": "CCC (curves)", "map_XTXTS_d0": "XTXTS (intersections)",
          "map_rORS_d0": "rORS (ramps, roundabout)", "map_random3_d0": "3 random blocks per seed", "density_0.1": "Density 0.1", "density_0.3": "Density 0.3"}
GROUP_TITLES = {"reference": "Reference", "maps": "Maps (density 0.2)", "spawn_dest": "Spawn / destination",
                "maps_no_traffic": "Maps without traffic",
                "density": "Traffic density"}


def plot(conditions, out_path, order, density_ladder=None):
    conds = [c for c in order if c in conditions]
    # rows top -> bottom, with a gap row between groups
    rows, y, group_pos, last = [], 0.0, [], None
    for c in conds:
        g = conditions[c]["group"]
        if last is not None and g != last:
            y += 0.6
        if g != last:
            group_pos.append((y, GROUP_TITLES[g]))
        rows.append((c, y))
        y += 1.0
        last = g

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 0.42 * y + 2.0), dpi=150, sharey=True,
                                   gridspec_kw=dict(width_ratios=[1.1, 1.15], wspace=0.06))
    fig.patch.set_facecolor(SURFACE)
    for ax in (ax1, ax2):
        ax.set_facecolor(SURFACE)
        ax.set_xlim(0, 1)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
        ax.tick_params(colors=MUTED, length=0)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])

    # left: success rate with Wilson 95% CI, both modes
    offs = {"sampled": -0.17, "deterministic": 0.17}
    for mode, (label, color) in MODE_STYLE.items():
        for c, yy in rows:
            s = conditions[c].get(mode)
            if not s:
                continue
            r, (lo, hi) = s["success"]["rate"], s["success"]["ci95"]
            ax1.plot([lo, hi], [yy + offs[mode]] * 2, color=color, lw=2, solid_capstyle="round", alpha=0.55)
            ax1.scatter([r], [yy + offs[mode]], s=42, color=color, edgecolor=SURFACE, linewidth=1.5, zorder=3,
                        label=label if c == rows[0][0] else None)
        # value label for the official expert only (selective labelling)
    for c, yy in rows:
        s = conditions[c].get("sampled")
        if s:
            ax1.text(1.13, yy, f"{s['success']['rate']:.0%}", ha="right", va="center", color=INK, fontsize=8.5)
    ax1.set_xlim(0, 1.14)
    ax1.set_title("Destination success, 95% CI (100 episodes each)", loc="left", color=INK, fontsize=10.5)
    ax1.legend(loc="lower left", bbox_to_anchor=(0, 1.04), ncol=2, frameon=False, fontsize=8.5,
               labelcolor=INK2, handletextpad=0.3, columnspacing=1.2)

    # right: outcome breakdown, official expert, 2px surface gap between segments
    for c, yy in rows:
        s = conditions[c].get("sampled")
        if not s:
            continue
        n = s["episodes"]
        left = 0.0
        for key, label, color in OUTCOME_COLORS:
            frac = s["outcome_counts"].get(key, 0) / n
            if frac <= 0:
                continue
            ax2.barh(yy, frac, left=left, height=0.56, color=color, edgecolor=SURFACE, linewidth=1.0)
            if frac >= 0.09:
                ink = INK if color == "#eda100" else "#ffffff"
                ax2.text(left + frac / 2, yy, f"{frac:.0%}", ha="center", va="center", color=ink, fontsize=7.5)
            left += frac
    handles = [plt.Rectangle((0, 0), 1, 1, color=col) for _, _, col in OUTCOME_COLORS]
    ax2.legend(handles, [lab for _, lab, _ in OUTCOME_COLORS], loc="lower left", bbox_to_anchor=(0, 1.04), ncol=5,
               frameon=False, fontsize=8, labelcolor=INK2, handlelength=1.0, handletextpad=0.4, columnspacing=1.0)
    ax2.set_title("Episode outcome, official ExpertPolicy (sampled)", loc="left", color=INK, fontsize=10.5)

    ax1.set_yticks([yy for _, yy in rows])
    ax1.set_yticklabels([LABELS.get(c, c) for c, _ in rows], color=INK)
    ax1.set_ylim(y - 0.4, -1.1)
    for gy, title in group_pos:
        ax1.text(-0.02, gy - 0.62, title.upper(), transform=ax1.get_yaxis_transform(), ha="right", va="center",
                 color=MUTED, fontsize=7.5, fontweight="bold")
    fig.suptitle("MetaDrive built-in PPO expert on REACH (arrive_dest), seeds 10000-10099", x=0.01, ha="left",
                 color=INK, fontsize=12, y=0.995)
    fig.savefig(out_path, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print("saved", out_path)
