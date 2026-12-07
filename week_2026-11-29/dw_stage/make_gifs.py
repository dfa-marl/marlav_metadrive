"""GIFs of selected checkpoints on TEST episodes (deterministic actions): per run one success and one failure
(first test episode of each, in episode order), plus per-run outcome meta. Renderer = week_2026-11-22 evaluate_dw.

    $PY week_2026-11-29/dw_stage/make_gifs.py --selection results/selection_wave1.json --out media/wave1
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evaluate_stage as ev  # noqa: E402
import evaluate_dw as old  # noqa: E402  (renderer only: snapshot, render_frames, save_gif)

LEGEND = "blue = ego (policy)   orange = target   grey = other car (OT: slow blocker)   red box = goal (10 m behind target)"


def legend(spec, env_config):
    """LEGEND with the goal box named after this episode's goal (the historical text for the historical task)."""
    if env_config.get("dw_geometry", "legacy") == "legacy":
        return LEGEND
    where = dict(FRONT="20 m ahead of", BACK="15 m behind", LEFT="in the lane left of", RIGHT="in the lane right of")
    goal = spec["goal_type"]
    return LEGEND.replace("10 m behind target", f"{goal}: {where[goal]} target")


def lane_polys(env):
    polys = []
    g = env.current_map.road_network.graph
    for s in g:
        for e in g[s]:
            for lane in g[s][e]:
                ss = np.linspace(0, lane.length, max(4, int(lane.length / 3)))
                left = [lane.position(x, -lane.width / 2) for x in ss]
                right = [lane.position(x, lane.width / 2) for x in ss[::-1]]
                polys.append(np.array(left + right))
    return polys


def record(run, k, spec, explore=False):
    policy = ev.load_policy(ev.checkpoints(run)[k])
    frames, polys = [], []

    def snap(env, info):
        if not polys:
            polys.extend(lane_polys(env))
        return old.snapshot(env, info)

    row = ev.run_episode(ev.policy_actor(policy, explore), spec, "test", ev.env_config_of(run), frames=frames,
                         snapshot=snap)
    return row, frames, polys


def add_legend(imgs, text):
    from PIL import Image, ImageDraw
    out = []
    for im in imgs:
        h, w, _ = im.shape
        canvas = Image.new("RGB", (w, h + 22), "white")
        canvas.paste(Image.fromarray(im), (0, 0))
        ImageDraw.Draw(canvas).text((6, h + 5), text, fill=(60, 60, 60))
        out.append(np.asarray(canvas))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", default="")
    ap.add_argument("--labels", default="", help="run=Label;run=Label")
    a = ap.parse_args()
    sel = json.load(open(os.path.join(HERE, a.selection)))["runs"]
    labels = dict(kv.split("=", 1) for kv in a.labels.split(";") if kv)
    out_dir = os.path.join(HERE, a.out)
    os.makedirs(out_dir, exist_ok=True)
    meta = {}
    for chain in (a.runs.split(",") if a.runs else sel):
        run, k = sel[chain].get("best_run", chain), sel[chain]["best_k"]
        res = ev.load("test", run, k, "det")
        stage = res["env_config"]["stage"]
        specs = {s["episode"]: s for s in ev.load_specs(stage, "test", res["env_config"])}
        picks = {}
        for r in res["episodes"]:
            key = "success" if r["outcome"] == "success" else "failure"
            if key not in picks:
                picks[key] = r
        meta[chain] = {}
        for key, r in picks.items():
            row, frames, polys = record(run, k, specs[r["episode"]])
            assert row["outcome"] == r["outcome"], (row["outcome"], r["outcome"])
            lane_txt = "same lane" if row["same_lane"] else "other lane"
            title = (f"{labels.get(chain, labels.get(run, run))} | test ep {row['episode']} ({lane_txt}, target {row['target_kmh']:.0f} km/h)"
                     f" -> {row['outcome'].upper().replace('_', ' ')}")
            imgs = add_legend(old.render_frames(frames, polys, title), legend(specs[r["episode"]], res["env_config"]))
            path = os.path.join(out_dir, f"{run}_{key}.gif")
            sub = list(imgs[::2]) + ([imgs[-1]] if (len(imgs) - 1) % 2 else [])  # 2x speed, keep the final frame
            old.save_gif(path, sub, fps=10)
            meta[chain][key] = dict(episode=row["episode"], outcome=row["outcome"], same_lane=row["same_lane"],
                                  path=os.path.relpath(path, HERE))
            print(run, key, row["episode"], row["outcome"], os.path.getsize(path) // 1024, "KB", flush=True)
    with open(os.path.join(out_dir, "gifs_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
