"""Fixed-size circular experience replay buffer stored in NumPy arrays."""
import numpy as np


class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, rng: np.random.Generator):
        self.capacity, self.rng = capacity, rng
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        # Only true termination stops bootstrapping; time-limit truncation does not.
        self.terminated = np.zeros(capacity, dtype=np.float32)
        self.idx, self.size = 0, 0

    def add(self, obs, action, reward, next_obs, terminated):
        i = self.idx
        self.obs[i], self.actions[i], self.rewards[i] = obs, action, reward
        self.next_obs[i], self.terminated[i] = next_obs, float(terminated)
        self.idx = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        j = self.rng.integers(0, self.size, size=batch_size)
        return (self.obs[j], self.actions[j], self.rewards[j],
                self.next_obs[j], self.terminated[j])

    def __len__(self):
        return self.size
