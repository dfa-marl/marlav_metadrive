"""One test episode of one checkpoint, rendered twice: deterministic and sampled actions (shows noise reliance).

    $PY week_2026-11-29/dw_stage/gif_det_vs_stoch.py --run S1_H_cap0.5_s0 --k 1000 --episode 0 --label "S1 H, 1M"
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evaluate_stage as ev  # noqa: E402

sys.path.insert(0, HERE)  # stage_env put week_2026-11-22/dw_rl first; it has its own make_gifs.py
import make_gifs as mg  # noqa: E402
assert os.path.dirname(os.path.abspath(mg.__file__)) == HERE, mg.__file__

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    stage = ev.parse_run(a.run)[0]
    spec = ev.load_specs(stage, "test", ev.env_config_of(a.run))[a.episode]
    for mode in ("det", "stoch"):
        row, frames, polys = mg.record(a.run, a.k, spec, explore=(mode == "stoch"))
        what = "deterministic (mean action)" if mode == "det" else "sampled actions"
        title = f"{a.label or a.run} | test ep {a.episode}, {what} -> {row['outcome'].upper().replace('_', ' ')}"
        imgs = mg.add_legend(mg.old.render_frames(frames, polys, title), mg.legend(spec, ev.env_config_of(a.run)))
        sub = list(imgs[::2]) + ([imgs[-1]] if (len(imgs) - 1) % 2 else [])
        path = os.path.join(HERE, "media", "gifs", f"{a.run}_{a.k}k_ep{a.episode}_{mode}.gif")
        mg.old.save_gif(path, sub, fps=10)
        print(mode, row["outcome"], os.path.getsize(path) // 1024, "KB", flush=True)
