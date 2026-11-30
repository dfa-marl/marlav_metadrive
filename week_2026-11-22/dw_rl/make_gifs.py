"""GIFs for the reward study (deterministic actions, held-out TEST episodes).

Per run (its validation-selected checkpoint, from results/selection_<tag>.json):
  <run>_success.gif   first test episode it succeeds on
  <run>_failure.gif   first test episode with its most common failure type
Shared episode: all runs on ONE test episode (the one whose outcomes differ most across runs), as a grid:
  shared_episode_<tag>.gif
Every replayed outcome is asserted against the test-result file.

    PY=~/.venvs/metadrive-static-goal/bin/python
    $PY week_2026-11-22/dw_rl/make_gifs.py --tag reward
"""
import argparse
import collections
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from evaluate_dw import LEGEND, RESULTS, lane_polys, load, load_specs, record, render_frames, save_gif  # noqa: E402

MEDIA = os.path.join(HERE, "media")
NAMES = {"R0": "R0 baseline", "R1": "R1 time penalty", "R2": "R2 crash penalty -20", "R3": "R3 distance shaping",
         "R4": "R4 speed matching", "R5": "R5 lane-centring factor", "R6": "R6 success bonus +50"}


def label(run):
    r, std, seed = run.split("_")
    return f"{NAMES.get(r, r)} ({std.replace('std-', 'noise ')}, {seed})"


def font(size, bold=False):
    path = "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf"
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


def add_legend(imgs):
    out = []
    for im in imgs:
        h, w = im.shape[:2]
        canvas = Image.new("RGB", (w, h + 36), "white")
        canvas.paste(Image.fromarray(im), (0, 0))
        a, b = LEGEND.split("   red box")
        ImageDraw.Draw(canvas).text((8, h + 3), a, fill=(70, 70, 70), font=font(11))
        ImageDraw.Draw(canvas).text((8, h + 19), "red box" + b, fill=(70, 70, 70), font=font(11))
        out.append(np.asarray(canvas))
    return out


def one(run, k, spec, expect, polys, title):
    row, frames = record(run, k, "det", spec)
    assert row["outcome"] == expect, (run, spec["episode"], row["outcome"], expect)
    return render_frames(frames, polys, title)


def grid(clips, labels, cols=4, scale=0.62, every=2):
    """All runs side by side; every 2nd frame (plays at 2x speed) to keep the file small; one legend at the bottom."""
    clips = [list(c[::every]) + ([c[-1]] if (len(c) - 1) % every else []) for c in clips]  # keep the final frame
    n = max(len(c) for c in clips)
    clips = [list(c) + [c[-1]] * (n - len(c)) for c in clips]
    h, w = clips[0][0].shape[:2]
    rows = (len(clips) + cols - 1) // cols
    out = []
    for i in range(n):
        im = Image.new("RGB", (cols * w + (cols - 1) * 8, rows * h + (rows - 1) * 8 + 60), "white")
        ImageDraw.Draw(im).text((10, 6), labels, fill=(20, 20, 20), font=font(18, True))
        ImageDraw.Draw(im).text((10, im.height - 26), LEGEND, fill=(70, 70, 70), font=font(17))
        for j, c in enumerate(clips):
            im.paste(Image.fromarray(c[i]), ((j % cols) * (w + 8), 30 + (j // cols) * (h + 8)))
        out.append(np.asarray(im.resize((int(im.width * scale), int(im.height * scale)), Image.LANCZOS)))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="reward")
    ap.add_argument("--runs", default=None, help="default: every run in the selection file")
    ap.add_argument("--no-shared", action="store_true")
    a = ap.parse_args()
    with open(os.path.join(RESULTS, f"selection_{a.tag}.json")) as f:
        sel = json.load(f)
    runs = a.runs.split(",") if a.runs else list(sel["runs"])
    specs = {s["episode"]: s for s in load_specs("test")}
    os.makedirs(MEDIA, exist_ok=True)
    meta, polys_cache = {}, {}

    def polys(spec):
        if spec["map_seed"] not in polys_cache:
            polys_cache[spec["map_seed"]] = lane_polys(spec)
        return polys_cache[spec["map_seed"]]

    outcomes = {}
    for run in runs:
        k = sel["runs"][run]["best_k"]
        rows = sorted(load("test", run, k, "det")["episodes"], key=lambda r: r["episode"])
        outcomes[run] = {r["episode"]: r["outcome"] for r in rows}
        succ = next((r for r in rows if r["outcome"] == "success"), None)
        fails = collections.Counter(r["outcome"] for r in rows if r["outcome"] != "success")
        fail = next((r for r in rows if fails and r["outcome"] == fails.most_common(1)[0][0]), None)
        meta[run] = dict(checkpoint_k=k)
        for kind, r in (("success", succ), ("failure", fail)):
            if r is None:
                continue
            spec = specs[r["episode"]]
            title = f"{label(run)} | test ep {r['episode']} ({spec['blocks']}, traffic {spec['traffic_density']}) | {r['outcome']}"
            imgs = add_legend(one(run, k, spec, r["outcome"], polys(spec), title))
            save_gif(os.path.join(MEDIA, f"{run}_{kind}.gif"), imgs)
            meta[run][kind] = dict(episode=r["episode"], outcome=r["outcome"], steps=r["steps"])
            print(run, kind, meta[run][kind], flush=True)
    if not a.no_shared and len(runs) > 1:
        eps = sorted(specs)
        def spread(e):
            c = collections.Counter(outcomes[r].get(e) for r in runs)
            return (len(c), c.get("success", 0) > 0, -abs(c.get("success", 0) - len(runs) / 2))
        e = max(eps, key=spread)
        spec = specs[e]
        clips = [one(run, sel["runs"][run]["best_k"], spec, outcomes[run][e], polys(spec),
                     f"{label(run)} | {outcomes[run][e]}") for run in runs]
        save_gif(os.path.join(MEDIA, f"shared_episode_{a.tag}.gif"),
                 grid(clips, f"Same test episode {e} ({spec['blocks']}, traffic {spec['traffic_density']}), every run (2x speed)"))
        meta["shared_episode"] = dict(episode=e, outcomes={r: outcomes[r][e] for r in runs})
        print("shared", meta["shared_episode"], flush=True)
    with open(os.path.join(MEDIA, f"gifs_meta_{a.tag}.json"), "w") as f:
        json.dump(meta, f, indent=1)
