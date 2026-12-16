"""Record rollout GIFs and key frames (early vs. trained) for one test seed.

Usage: python scripts/record_gifs.py
Writes results/videos/{early_step50k,trained_seed0}.gif and matching PNG frames.
"""
import os
import sys

import imageio.v2 as imageio
import numpy as np
import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from agent import DQNAgent  # noqa: E402
from outcomes import classify  # noqa: E402
from rollout import make_env  # noqa: E402


def record(ckpt, name, seed, cfg):
    agent = DQNAgent(cfg)
    agent.load(os.path.join(ROOT, "results", "checkpoints", ckpt))
    env = make_env(cfg["env_id"], render_mode="rgb_array")
    obs, _ = env.reset(seed=seed)
    frames = [env.render()]
    while True:
        obs, r, term, trunc, _ = env.step(agent.greedy(obs))
        frames.append(env.render())
        if term or trunc:
            outcome = classify(env, obs, term, trunc)
            break
    out = os.path.join(ROOT, "results", "videos")
    os.makedirs(out, exist_ok=True)
    imageio.mimsave(os.path.join(out, f"{name}.gif"), frames[::3], duration=0.06, loop=0)
    # three stills: start, middle, end
    for tag, i in (("start", 0), ("mid", len(frames) // 2), ("end", len(frames) - 1)):
        imageio.imwrite(os.path.join(out, f"{name}_{tag}.png"), frames[i])
    print(name, "seed", seed, "steps", len(frames) - 1, "outcome", outcome)


def main():
    torch.set_num_threads(1)
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "dqn.yaml")))
    seed = cfg["test_seeds_start"]
    record("seed0_step50000.pt", "early_step50k", seed, cfg)
    record("seed0_best.pt", "trained_seed0", seed, cfg)


if __name__ == "__main__":
    main()
