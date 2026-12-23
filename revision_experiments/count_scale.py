"""
Input scaling of the learned policies (T-26-0724 revision).

The environment divides the job counts in the observation by max_queue = 50,
as in the published version. In a stable system most counts are between 0 and
5, so a network receives inputs of 0.00 to 0.10, small against its initial
weights and against the busy flags (0 or 1). This feature extractor is the
first layer of the network, without parameters: it divides the counts by
`divisor` instead of 50 and passes the busy flags on unchanged. It is saved
with the model, so the environment, the rules and every test stay as they are.
"""
import torch
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class CountScale(BaseFeaturesExtractor):
    def __init__(self, observation_space, machines, divisor, max_queue=50.0):
        size = observation_space.shape[0]
        super().__init__(observation_space, features_dim=size)
        factor = torch.full((size,), float(max_queue) / float(divisor))
        factor[machines:2 * machines] = 1.0
        self.register_buffer("factor", factor)

    def forward(self, obs):
        return obs * self.factor
