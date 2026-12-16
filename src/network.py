"""Q-network: maps the 8-value LunarLander state to one Q-value per action."""
import torch
import torch.nn as nn


class QNetwork(nn.Module):
    def __init__(self, obs_dim: int = 8, n_actions: int = 4, hidden=(64, 64)):
        super().__init__()
        layers, last = [], obs_dim
        for h in hidden:
            layers += [nn.Linear(last, h), nn.ReLU()]
            last = h
        layers.append(nn.Linear(last, n_actions))  # linear output: Q(s, a) for each a
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
