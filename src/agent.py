"""DQN agent: epsilon-greedy acting, TD-target learning, hard target-network sync."""
import numpy as np
import torch
import torch.nn.functional as F

from network import QNetwork


class DQNAgent:
    def __init__(self, cfg: dict, obs_dim: int = 8, n_actions: int = 4, device: str = "cpu"):
        self.cfg, self.n_actions, self.device = cfg, n_actions, device
        self.q = QNetwork(obs_dim, n_actions, cfg["hidden_sizes"]).to(device)
        self.q_target = QNetwork(obs_dim, n_actions, cfg["hidden_sizes"]).to(device)
        self.q_target.load_state_dict(self.q.state_dict())
        self.q_target.eval()
        self.opt = torch.optim.Adam(self.q.parameters(), lr=cfg["learning_rate"])

    def epsilon(self, step: int) -> float:
        c = self.cfg
        frac = min(1.0, step / c["eps_decay_steps"])
        return c["eps_start"] + frac * (c["eps_end"] - c["eps_start"])

    @torch.no_grad()
    def greedy(self, obs) -> int:
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        return int(self.q(x).argmax(dim=1).item())

    def act(self, obs, eps: float, rng: np.random.Generator) -> int:
        if rng.random() < eps:
            return int(rng.integers(self.n_actions))
        return self.greedy(obs)

    def update(self, batch) -> float:
        obs, act, rew, next_obs, term = (torch.as_tensor(a, device=self.device) for a in batch)
        q_sa = self.q(obs).gather(1, act.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            # TD target: y = r + gamma * (1 - terminated) * max_a' Q_target(s', a')
            next_max = self.q_target(next_obs).max(dim=1).values
            y = rew + self.cfg["gamma"] * (1.0 - term) * next_max
        if self.cfg["loss"] == "huber":
            loss = F.smooth_l1_loss(q_sa, y)
        else:
            loss = F.mse_loss(q_sa, y)
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q.parameters(), self.cfg["grad_clip_norm"])
        self.opt.step()
        return float(loss.item())

    def sync_target(self):
        self.q_target.load_state_dict(self.q.state_dict())

    def save(self, path):
        torch.save(self.q.state_dict(), path)

    def load(self, path):
        self.q.load_state_dict(torch.load(path, map_location=self.device))
        self.sync_target()
