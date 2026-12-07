"""RLlib (2.2, torch) model for the shared observation: task-token embedding + the same actor/critic as the stage runs.

raw 81 values (shared_observation.LAYOUT) -> the integer task token at index 2 is replaced by nn.Embedding(8, 8)
-> 88 features -> RLlib FullyConnectedNetwork (256x256 tanh, separate value branch), continuous Gaussian head.
Both the policy and the value branch read the 88 features. max_std: soft cap on the std as in
capped_std_model.CappedStdFC; None = RLlib's uncapped learned std.

Use: config["model"] = {"custom_model": "shared_embed_fc", "custom_model_config": {"max_std": 0.5}}
"""
import gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from ray.rllib.models import ModelCatalog
from ray.rllib.models.torch.fcnet import FullyConnectedNetwork
from ray.rllib.models.torch.torch_modelv2 import TorchModelV2

from shared_observation import EMBED_DIM, FEATURE_DIM, RAW_DIM, TOKEN_INDEX, TOKENS


class SharedEmbedFC(TorchModelV2, nn.Module):
    def __init__(self, obs_space, action_space, num_outputs, model_config, name, max_std=None):
        TorchModelV2.__init__(self, obs_space, action_space, num_outputs, model_config, name)
        nn.Module.__init__(self)
        if int(np.prod(obs_space.shape)) != RAW_DIM:
            raise ValueError(f"shared_embed_fc needs the {RAW_DIM}-value shared observation, got {obs_space.shape}")
        self.act_dim = num_outputs // 2
        self.embedding = nn.Embedding(len(TOKENS), EMBED_DIM)
        feature_space = gym.spaces.Box(-np.inf, np.inf, shape=(FEATURE_DIM,), dtype=np.float32)
        self.base = FullyConnectedNetwork(feature_space, action_space, num_outputs, model_config, name + "_base")
        self.log_max = None if max_std is None else float(np.log(max_std))

    def features(self, raw):
        token = raw[:, TOKEN_INDEX].round().long().clamp(0, len(TOKENS) - 1)
        return torch.cat([raw[:, :TOKEN_INDEX], self.embedding(token), raw[:, TOKEN_INDEX + 1:]], dim=1)

    def forward(self, input_dict, state, seq_lens):
        x = self.features(input_dict["obs_flat"].float())
        out, _ = self.base({"obs": x, "obs_flat": x}, state, seq_lens)
        if self.log_max is None:
            return out, state
        mean, raw = out[..., :self.act_dim], out[..., self.act_dim:]
        return torch.cat([mean, self.log_max - F.softplus(self.log_max - raw)], dim=-1), state

    def value_function(self):
        return self.base.value_function()


ModelCatalog.register_custom_model("shared_embed_fc", SharedEmbedFC)
