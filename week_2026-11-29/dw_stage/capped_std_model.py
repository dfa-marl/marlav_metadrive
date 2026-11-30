"""RLlib (2.2, torch) policy network with a CAPPED learned action noise.

RLlib's default network for this PPO setup (FullyConnectedNetwork, 256x256 tanh, separate value branch, state-
dependent log-std output) with the log-std passed through a soft cap: log_std = log(max) - softplus(log(max) - raw).
So std stays below `max_std` (default 0.5) and is ~raw well below the cap; the mean is untouched.
Reason (week_2026-11-22): the uncapped learned std grew to 1.0-1.6 with actions clipped to +-1, so the deterministic
policy drove much harder than the sampled one it was trained as (59 vs 9 vehicle crashes per 100).

Use: config["model"] = {"custom_model": "capped_std_fc", "custom_model_config": {"max_std": 0.5}}
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from ray.rllib.models import ModelCatalog
from ray.rllib.models.torch.fcnet import FullyConnectedNetwork
from ray.rllib.models.torch.torch_modelv2 import TorchModelV2


class CappedStdFC(TorchModelV2, nn.Module):
    def __init__(self, obs_space, action_space, num_outputs, model_config, name, max_std=0.5):
        TorchModelV2.__init__(self, obs_space, action_space, num_outputs, model_config, name)
        nn.Module.__init__(self)
        self.act_dim = num_outputs // 2
        self.base = FullyConnectedNetwork(obs_space, action_space, num_outputs, model_config, name + "_base")
        self.log_max = float(np.log(max_std))

    def forward(self, input_dict, state, seq_lens):
        out, _ = self.base(input_dict, state, seq_lens)
        mean, raw = out[..., :self.act_dim], out[..., self.act_dim:]
        log_std = self.log_max - F.softplus(self.log_max - raw)
        return torch.cat([mean, log_std], dim=-1), state

    def value_function(self):
        return self.base.value_function()


ModelCatalog.register_custom_model("capped_std_fc", CappedStdFC)
