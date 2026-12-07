"""Run sidecar (runs/<experiment>/run_config.json), run naming and restore compatibility. No simulator imports."""
import json
import os

SIDECAR = "run_config.json"
SIDECAR_VERSION = 1
# keys that change what a policy sees, does or is trained on; a restore across a difference is refused
COMPAT_KEYS = ("obs_schema", "model", "dw_goal", "dw_geometry", "dw_obs", "dw_success", "dw_target_lane")
LEGACY_MODES = dict(dw_goal="BACK", dw_geometry="legacy", dw_obs="native", dw_success="legacy",
                    dw_target_lane="stage")
_OBS_SHORT = dict(native="native", native_task="task", shared="shared", shared_masked="masked")


def is_legacy_modes(modes):
    return all(modes.get(k, v) == v for k, v in LEGACY_MODES.items())


def mode_tag(modes):
    """'' for the historical task (so historical run names are unchanged); otherwise one underscore-free token."""
    m = dict(LEGACY_MODES, **{k: v for k, v in modes.items() if k in LEGACY_MODES})
    if is_legacy_modes(m):
        return ""
    tag = f"{m['dw_goal']}-g{m['dw_geometry']}-o{_OBS_SHORT[m['dw_obs']]}-s{m['dw_success']}"
    return tag + ("-tmiddle" if m["dw_target_lane"] == "middle" else "")


def read_sidecar(run_dir):
    path = os.path.join(run_dir, SIDECAR)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def sidecar_for_checkpoint(checkpoint):
    """The sidecar of the run a checkpoint directory (runs/<exp>/PPO_*/checkpoint_*) belongs to, or None."""
    d = os.path.abspath(checkpoint)
    for _ in range(3):
        d = os.path.dirname(d)
        s = read_sidecar(d)
        if s is not None:
            return s
    return None


def compat_view(sidecar):
    """The compared values. sidecar=None: a run from before sidecars existed = the historical task with the native
    observation (its model is whatever --noise said then, so it is not compared)."""
    if sidecar is None:
        return dict(LEGACY_MODES, obs_schema="native157")
    env = dict(LEGACY_MODES, **sidecar.get("env_config", {}))
    out = {k: env[k] for k in LEGACY_MODES}
    out.update(obs_schema=sidecar["obs_schema"], model=sidecar["model"])
    return out


def check_restore(checkpoint, new_sidecar):
    """Raise ValueError if `checkpoint` was trained with an incompatible schema, model or task."""
    old = compat_view(sidecar_for_checkpoint(checkpoint))
    new = compat_view(new_sidecar)
    if "model" not in old:  # pre-sidecar run: only the default network or capped_std_fc existed
        custom = (new["model"] or {}).get("custom_model")
        if custom not in (None, "capped_std_fc"):
            raise ValueError(f"cannot restore a historical checkpoint into model {custom}")
    diff = {k: (old[k], new[k]) for k in COMPAT_KEYS if k in old and old[k] != new[k]}
    if diff:
        raise ValueError(f"incompatible restore (checkpoint vs requested): {diff}")
