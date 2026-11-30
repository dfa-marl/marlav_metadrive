"""RLlib (2.2, torch) policy network whose action noise is FIXED.

Same network as RLlib's default for this PPO setup (FullyConnectedNetwork, 256x256 tanh, separate value branch),
except that it outputs only the 2 action means; the Gaussian log-std is a constant buffer log(fixed_std), not a
learned output, so training cannot grow (or shrink) the noise. RLlib's DiagGaussian reads [mean, log_std] as before.

Use: config["model"] = {"custom_model": "fixed_std_fc", "custom_model_config": {"fixed_std": 0.3}}
"""
import numpy as np
import torch
import torch.nn as nn
from ray.rllib.models import ModelCatalog
from ray.rllib.models.torch.fcnet import FullyConnectedNetwork
from ray.rllib.models.torch.torch_modelv2 import TorchModelV2


class FixedStdFC(TorchModelV2, nn.Module):
    def __init__(self, obs_space, action_space, num_outputs, model_config, name, fixed_std=0.3):
        TorchModelV2.__init__(self, obs_space, action_space, num_outputs, model_config, name)
        nn.Module.__init__(self)
        self.act_dim = num_outputs // 2
        cfg = dict(model_config, free_log_std=False)
        self.base = FullyConnectedNetwork(obs_space, action_space, self.act_dim, cfg, name + "_base")
        self.register_buffer("log_std", torch.full((self.act_dim,), float(np.log(fixed_std))))

    def forward(self, input_dict, state, seq_lens):
        mean, _ = self.base(input_dict, state, seq_lens)
        return torch.cat([mean, self.log_std.expand_as(mean)], dim=-1), state

    def value_function(self):
        return self.base.value_function()


ModelCatalog.register_custom_model("fixed_std_fc", FixedStdFC)
