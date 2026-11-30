"""GIFs of ONE held-out test episode (seed 0, episode 7) driven by four policies, for the slides.

Picked for contrast (the selected full-state policy succeeds, its mean action and MetaDrive's expert collide, the 4M
policy times out), so the clips are illustrative, not typical. Each replay uses exactly the evaluation's episode
(evaluate_4m.episode_env: same spawn and traffic) and noise seed, and its outcome is asserted against the test results.
Rendering reuses last week's top-down panel (static_goal_traffic_full_state/record_full_state.py); nothing is written
outside week_2026-11-15/.

    PY=~/.venvs/metadrive-static-goal/bin/python
    PYTHONDONTWRITEBYTECODE=1 $PY week_2026-11-15/full_state_4m/record_same_episode.py
"""
import json
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from paths import RESULTS  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
for d in ("static_goal_traffic_full_state", "static_goal_traffic", "static_goal", "meeting", "expert_policy_baseline"):
    sys.path.insert(0, os.path.join(ROOT, d))
from record_full_state import panel  # noqa: E402
from record_comparison import map_frame, to_screen  # noqa: E402
from record_traffic import save_gif, side_by_side, status_label  # noqa: E402
from evaluate_traffic import episode_outcome  # noqa: E402
from shapely.geometry import Point, Polygon  # noqa: E402

SEED, EP = 0, 7
OUT = os.path.join(os.path.dirname(HERE), "slides", "gifs")
CLIPS = [  # (key, test group, title)
    ("fs_1m_sampled", "s2_1000k_stoch", "Full-state PPO, 1M, sampled (selected)"),
    ("fs_1m_mean", "s2_1000k_det", "Full-state PPO, 1M, mean action"),
    ("expert", "expert_stoch", "MetaDrive PPO expert, sampled"),
    ("fs_4m_sampled", "s2_4000k_stoch", "Full-state PPO, 4M, sampled"),
]


def expected_status(group):
    with open(os.path.join(RESULTS, "test", f"{group}.json")) as f:
        rows = json.load(f)["episodes"]
    r = next(r for r in rows if r["seed"] == SEED and r["episode"] == EP)
    return status_label(r)


def record(group, title):
    import torch
    from evaluate_4m import episode_env, find_checkpoint, parse_group
    expert = group.startswith("expert")
    env = episode_env(SEED, EP)
    if expert:
        from metadrive.policy.expert_policy import ExpertPolicy
        env.config.update(dict(agent_policy=ExpertPolicy))
    else:
        from ray.rllib.policy.policy import Policy
        g = parse_group(group)
        ckpt, _ = find_checkpoint(g["seed"], g["k"])
        policy = Policy.from_checkpoint(os.path.join(ckpt, "policies", "default_policy"))
    frames = []
    try:
        obs, info = env.reset()
        if expert:
            np.random.seed(SEED * 1000 + EP)
        else:
            torch.manual_seed(SEED * 1000 + EP)
        region = Polygon(env.goal_region())
        region_px = None
        dt = env.config["physics_world_step_size"] * env.config["decision_repeat"]
        sub = f"test seed {SEED}, episode {EP}"

        def snap(t, status, closest):
            nonlocal region_px
            img = map_frame(env)
            if region_px is None:
                region_px = [to_screen(env, x, y) for x, y in env.goal_region()]
            v = env.agent
            rec = dict(t=dt * t, speed=float(v.speed), closest=None if np.isinf(closest) else closest, status=status,
                       dist=float(region.distance(Point(float(v.position[0]), float(v.position[1])))))
            frames.append(panel(img, region_px, rec, title, sub))

        snap(0, "DRIVING", info["min_dist_to_traffic"])
        t = 0
        while True:
            if expert:
                action = np.zeros(2)
            else:
                a, _, _ = policy.compute_single_action(obs, explore=not group.endswith("_det"))
                action = np.clip(a, -1.0, 1.0)
            obs, reward, terminated, truncated, info = env.step(action)
            t += 1
            done = terminated or truncated
            status = status_label(episode_outcome(info)) if done else "DRIVING"
            snap(t, status, info["min_dist_to_traffic"])
            if done:
                break
    finally:
        env.close()
    want = expected_status(group)
    assert status == want, (group, status, want)
    return frames, dict(group=group, status=status, seconds=round(dt * t, 1))


def grid(clips, banner, scale=0.5):
    n = max(len(c) for c in clips)
    clips = [list(c) + [c[-1]] * (n - len(c)) for c in clips]
    h, w = clips[0][0].shape[:2]
    out = []
    for i in range(n):
        im = Image.new("RGB", (2 * w + 12, 2 * h + 12 + 50), "white")
        from PIL import ImageDraw
        from record_traffic import font
        ImageDraw.Draw(im).text((16, 12), banner, fill=(20, 20, 20), font=font(24, True))
        for j, c in enumerate(clips):
            im.paste(Image.fromarray(c[i]), ((j % 2) * (w + 12), 50 + (j // 2) * (h + 12)))
        out.append(np.asarray(im.resize((int(im.width * scale), int(im.height * scale)), Image.LANCZOS)))
    return out


def shrink(frames, scale=0.6):
    return [np.asarray(Image.fromarray(f).resize((int(f.shape[1] * scale), int(f.shape[0] * scale)), Image.LANCZOS))
            for f in frames]


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    frames, meta = {}, {}
    for key, group, title in CLIPS:
        frames[key], meta[key] = record(group, title)
        print(key, meta[key], flush=True)
    note = f"Same test episode (seed {SEED}, episode {EP}), picked for contrast: illustrative, not typical"
    save_gif(os.path.join(OUT, "same_episode_4_policies.gif"),
             grid([frames[k] for k, *_ in CLIPS], note))
    pairs = {"expert_vs_full_state.gif": ("expert", "fs_1m_sampled", "MetaDrive expert (left) vs our full-state PPO (right)"),
             "sampled_vs_mean_action.gif": ("fs_1m_sampled", "fs_1m_mean", "Same checkpoint: sampled actions (left) vs mean action (right)"),
             "full_state_1m_vs_4m.gif": ("fs_1m_sampled", "fs_4m_sampled", "Full-state PPO at 1M (left) vs 4M steps (right)")}
    for fname, (a, b, text) in pairs.items():
        save_gif(os.path.join(OUT, fname),
                 shrink(side_by_side(frames[a], frames[b], f"{text}. {note}")))
    with open(os.path.join(OUT, "gifs_meta.json"), "w") as f:
        json.dump(dict(seed=SEED, episode=EP, note=note, clips=meta, files=sorted(os.listdir(OUT))), f, indent=1)
    print("saved", sorted(os.listdir(OUT)))
