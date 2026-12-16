"""Action statistics of the selected seed-0 policy on its on-pad landings (test seeds 10000-10019).

Usage: python scripts/behaviour_stats.py   -> prints the numbers quoted on the behaviour slide
"""
import os
import sys

import numpy as np
import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from agent import DQNAgent  # noqa: E402
from outcomes import classify  # noqa: E402
from rollout import make_env  # noqa: E402

torch.set_num_threads(1)
cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "dqn.yaml")))
agent = DQNAgent(cfg)
agent.load(os.path.join(ROOT, "results", "checkpoints", "seed0_best.pt"))
env = make_env(cfg["env_id"])
first, last, after, side = [], [], [], []
for s in range(10000, 10020):
    o, _ = env.reset(seed=s)
    acts, contact = [], []
    while True:
        a = agent.greedy(o)
        acts.append(a)
        o, r, te, tr, _ = env.step(a)
        contact.append(o[6] > 0.5 and o[7] > 0.5)
        if te or tr:
            out = classify(env, o, te, tr)
            break
    if out != "on_pad":
        continue
    acts, contact, n = np.array(acts), np.array(contact), len(acts)
    first.append(np.mean(acts[: n // 3] == 2))
    last.append(np.mean(acts[2 * n // 3:] == 2))
    i = int(np.argmax(contact)) if contact.any() else n
    if i < n:
        after.append(np.mean(acts[i:] == 0))
    side.append(np.mean(np.isin(acts, [1, 3])))
print(f"on-pad landings analysed: {len(first)} of 20")
print(f"main-engine share of steps: first third {np.mean(first):.2f}, last third {np.mean(last):.2f}")
print(f"no-thrust share after both legs touch: {np.mean(after):.2f}")
print(f"side-engine share of all steps: {np.mean(side):.2f}")
