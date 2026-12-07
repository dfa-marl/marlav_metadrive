"""Model, run configuration, restore compatibility and episode manifests. No Ray cluster is started."""
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import gym
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import evaluate_stage as ev  # noqa: E402
import run_config  # noqa: E402
import shared_model  # noqa: E402
import shared_observation as so  # noqa: E402
import train_stage as tr  # noqa: E402


def model(max_std=0.5):
    from ray.rllib.models import MODEL_DEFAULTS
    low, high = so.space_bounds()
    return shared_model.SharedEmbedFC(gym.spaces.Box(low, high, dtype=np.float32), gym.spaces.Box(-1, 1, (2,)), 4,
                                      dict(MODEL_DEFAULTS, vf_share_layers=False), "m", max_std=max_std)


def batch(token):
    x = torch.zeros(8, so.RAW_DIM)
    x[:, so.TOKEN_INDEX] = token
    return {"obs": x, "obs_flat": x}


class Model(unittest.TestCase):
    def test_actor_and_critic_read_the_88_features(self):
        torch.manual_seed(0)
        m = model()
        self.assertEqual(tuple(m.embedding.weight.shape), (8, 8))
        for head in ("policy", "value"):
            m.zero_grad()
            out, _ = m(batch(3), [], None)
            self.assertEqual(tuple(out.shape), (8, 4))
            (out[:, :2].sum() if head == "policy" else m.value_function().sum()).backward()
            grad = m.embedding.weight.grad
            self.assertGreater(float(grad[3].abs().sum()), 0.0, head)
            self.assertEqual(float(grad[[0, 1, 2, 4, 5, 6, 7]].abs().sum()), 0.0, head)
        for layers in (m.base._hidden_layers, m.base._value_branch_separate):
            first = next(p for p in layers.parameters() if p.dim() == 2)
            self.assertEqual(first.shape[1], so.FEATURE_DIM)

    def test_tokens_change_the_output(self):
        torch.manual_seed(0)
        m = model()
        out = [(m(batch(t), [], None)[0].detach(), m.value_function().detach()) for t in (1, 2)]
        self.assertFalse(torch.allclose(out[0][0], out[1][0]))
        self.assertFalse(torch.allclose(out[0][1], out[1][1]))

    def test_std_cap(self):
        for max_std, capped in ((0.5, True), (None, False)):
            m = model(max_std)
            with torch.no_grad():
                m.base._logits._model[0].bias[2:] = 5.0
            std = m(batch(1), [], None)[0][:, 2:].exp()
            self.assertEqual(bool((std <= 0.5 + 1e-6).all()), capped)


def args(*extra):
    return tr.build_parser().parse_args(list(extra))


class TrainingConfiguration(unittest.TestCase):
    def test_historical_defaults_are_unchanged(self):
        name, config = tr.config_from_args(args("--stage", "S2", "--method", "H", "--tag", "x"))
        self.assertEqual(name, "S2_H_cap0.5_x_s0")
        self.assertEqual(config["env_config"], dict(stage="S2", method="H"))
        self.assertEqual(config["model"], {"custom_model": "capped_std_fc", "custom_model_config": {"max_std": 0.5}})
        self.assertEqual(tr.run_name("S1", "H", "cap0.5", 0), "S1_H_cap0.5_s0")

    def test_new_modes_are_named_and_choose_the_model(self):
        name, config = tr.config_from_args(args("--goal", "random", "--geometry", "shared", "--obs", "shared",
                                                "--success", "shared", "--stage", "S2"))
        self.assertEqual(name, "S2_H_cap0.5_random-gshared-oshared-sshared_s0")
        self.assertEqual(ev.parse_run(name)[:3], ("S2", "H", "cap0.5"))
        self.assertEqual(config["model"]["custom_model"], "shared_embed_fc")
        _, config = tr.config_from_args(args("--goal", "LEFT", "--geometry", "shared", "--obs", "native_task"))
        self.assertEqual(config["model"]["custom_model"], "capped_std_fc")
        _, config = tr.config_from_args(args("--obs", "shared_masked", "--noise", "learned"))
        self.assertEqual(config["model"]["custom_model_config"], {"max_std": None})

    def test_invalid_combinations(self):
        for bad in (("--goal", "FRONT"), ("--goal", "random", "--geometry", "legacy"),
                    ("--stage", "OT", "--target-lane", "middle"), ("--env-extra", "dw_goal=1")):
            with self.assertRaises(ValueError, msg=str(bad)):
                tr.config_from_args(args(*bad))
        for bad in (("--goal", "UP"), ("--obs", "pixels"), ("--stage", "S9")):
            with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
                args(*bad)


class SidecarAndRestore(unittest.TestCase):
    def sidecar(self, *extra):
        name, config = tr.config_from_args(args(*extra))
        return name, tr.sidecar_of(name, config, seed=0)

    def test_contents(self):
        _, s = self.sidecar("--goal", "FRONT", "--geometry", "shared", "--obs", "shared", "--success", "shared")
        self.assertEqual((s["obs_schema"], s["task"]["hold_required_ticks"], s["task"]["grace_ticks"],
                          s["task"]["success_checks"], s["task"]["deadline_s"]), ("shared81-v1", 5, 3, 3, 30.0))
        self.assertEqual(s["env_config"]["dw_goal"], "FRONT")
        _, s = self.sidecar()
        self.assertEqual((s["obs_schema"], s["task"]["hold_required_ticks"], s["task"]["success_checks"]),
                         ("native157", 20, 4))

    def test_no_overwrite_and_restore_compatibility(self):
        new = ("--goal", "LEFT", "--geometry", "shared", "--obs", "shared")
        name, s = self.sidecar(*new)
        with tempfile.TemporaryDirectory() as runs:
            run_dir = tr.prepare_run(runs, name, s)
            checkpoint = os.path.join(run_dir, "PPO_x", "checkpoint_000001")
            os.makedirs(checkpoint)
            with self.assertRaisesRegex(ValueError, "already exists"):
                tr.prepare_run(runs, name, s)
            with open(os.path.join(run_dir, run_config.SIDECAR)) as f:
                saved = f.read()
            with self.assertRaisesRegex(ValueError, "already exists"):  # never a second trial in one run
                tr.prepare_run(runs, name, s, restore=checkpoint)
            cont_name, cont = self.sidecar(*new, "--tag", "cont")
            tr.prepare_run(runs, cont_name, cont, restore=checkpoint)
            for change in (("--goal", "RIGHT", "--geometry", "shared", "--obs", "shared"),
                           ("--goal", "LEFT", "--geometry", "shared", "--obs", "native_task"),
                           new + ("--success", "shared"), new + ("--noise", "learned")):
                other_name, other = self.sidecar(*change)
                with self.assertRaisesRegex(ValueError, "incompatible restore", msg=str(change)):
                    tr.prepare_run(runs, other_name, other, restore=checkpoint)
            with open(os.path.join(run_dir, run_config.SIDECAR)) as f:
                self.assertEqual(f.read(), saved)

    def test_checkpoints_from_before_sidecars(self):
        with tempfile.TemporaryDirectory() as runs:
            checkpoint = os.path.join(runs, "S2_H_cap0.5_s0", "PPO_x", "checkpoint_000001")
            os.makedirs(checkpoint)
            run_config.check_restore(checkpoint, self.sidecar("--stage", "S2")[1])
            for change in (("--obs", "shared"), ("--obs", "native_task"), ("--success", "shared")):
                with self.assertRaises(ValueError, msg=str(change)):
                    run_config.check_restore(checkpoint, self.sidecar(*change)[1])
        with mock.patch.object(ev, "RUNS", "/nonexistent"):
            self.assertEqual(ev.env_config_of("OT_H_cap0.5_s0"), dict(stage="OT", method="H"))


class Manifests(unittest.TestCase):
    def test_names(self):
        base = os.path.basename
        self.assertEqual(base(ev.manifest_path("S2", "test")), "S2_test_episodes_spec.json")
        shared = dict(dw_goal="random", dw_geometry="shared")
        name = base(ev.manifest_path("S2", "test", shared))
        self.assertEqual(name, "S2_test_random-gshared_episodes_spec.json")
        for ablation in (dict(dw_obs="shared"), dict(dw_obs="shared_masked"), dict(dw_success="shared")):
            self.assertEqual(base(ev.manifest_path("S2", "test", dict(shared, **ablation))), name)

    def test_build_balances_goals_replays_exactly_and_never_overwrites(self):
        modes = dict(dw_goal="random", dw_geometry="shared")
        with tempfile.TemporaryDirectory() as results, mock.patch.object(ev, "RESULTS", results), \
                mock.patch.object(ev, "SET_SIZE", 8):
            ev.build("S2", "test", modes)
            specs = ev.load_specs("S2", "test", modes)
            self.assertEqual([s["goal_type"] for s in specs], list(ev.GOALS) * 2)
            with open(ev.manifest_path("S2", "test", modes).replace("_spec.json", "_meta.json")) as f:
                meta = json.load(f)
            self.assertEqual({g: v["accepted"] for g, v in meta["goals"].items()}, {g: 2 for g in ev.GOALS})
            with self.assertRaises(FileExistsError):
                ev.build("S2", "test", modes)
            ev.check_specs(specs, modes)
            with self.assertRaises(ValueError):
                ev.check_specs(specs, dict(dw_goal="FRONT"))
            with self.assertRaises(ValueError):
                ev.check_specs([dict(episode=0)], dict(dw_goal="LEFT"))
            for obs, success in (("native", "legacy"), ("shared", "shared")):
                env = ev.make_env("test", stage="S2", dw_obs=obs, dw_success=success, **modes)
                try:
                    for spec in specs[:4]:
                        env.reset_to_spec(spec)
                        self.assertEqual(ev._initial_conditions(env), spec["initial"])
                finally:
                    env.close()
            rows = [ev.run_episode(lambda obs: (np.array([0.0, 0.3]), None), s, "test",
                                   dict(stage="S2", method="H", dw_obs="shared", **modes)) for s in specs[:4]]

            def broken(obs):
                raise FloatingPointError("boom")

            rows.append(ev.run_episode(broken, specs[4], "test", dict(stage="S2", method="H", **modes)))
            summary = ev.summarize(rows)
            self.assertEqual(summary["runtime_error"], 1)
            self.assertEqual(sum(v["episodes"] for v in summary["per_goal"].values()), 5)
            self.assertEqual(summary["per_goal"]["FRONT"]["episodes"], 2)
            self.assertEqual(summary["per_goal"]["FRONT"]["runtime_error"], 1)


if __name__ == "__main__":
    unittest.main()
