"""Evaluate greedy DQN checkpoints and the random baseline on unseen test seeds.

Usage:
  python src/evaluate.py                 # baseline run: test evaluation, random baseline, wind robustness
  python src/evaluate.py --run timecost --no-random   # mitigation run
Outputs (results/):
  eval_episodes.csv   one row per (policy, train_seed, condition, test_seed)
  eval_summary.csv    one row per (policy, train_seed, condition)
  trajectories.json   x-y paths of the first 20 test episodes for selected checkpoints
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(__file__))
from agent import DQNAgent  # noqa: E402
from rollout import make_env, run_episode, summarise  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CK = os.path.join(ROOT, "results", "checkpoints")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="", help="'' for the baseline run, 'timecost' for the mitigation run")
    ap.add_argument("--no-random", action="store_true", help="skip the random baseline")
    args = ap.parse_args()
    pre = f"{args.run}_" if args.run else ""
    torch.set_num_threads(1)
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "dqn.yaml")))
    test_seeds = list(range(cfg["test_seeds_start"], cfg["test_seeds_start"] + cfg["test_episodes"]))
    conditions = {"default": {}}
    for wp in (5.0, 10.0, 15.0):  # robustness: wind the agent never saw in training
        conditions[f"wind_{int(wp)}"] = {"enable_wind": True, "wind_power": wp, "turbulence_power": 1.5}

    ep_rows, sum_rows, trajs = [], [], {}

    def record(policy_name, train_seed, cond, rows):
        for r in rows:
            ep_rows.append({"policy": policy_name, "train_seed": train_seed, "condition": cond,
                            **{k: v for k, v in r.items() if k != "traj"}})
        s = summarise(rows)
        sum_rows.append({"policy": policy_name, "train_seed": train_seed, "condition": cond, **s})
        print(policy_name, train_seed, cond, {k: round(v, 1) for k, v in s.items()}, flush=True)

    # Random baseline (same seeds, same metrics)
    for cond, kw in (conditions.items() if not args.no_random else []):
        env = make_env(cfg["env_id"], **kw)
        env.action_space.seed(123)
        rows = [run_episode(env, lambda o: int(env.action_space.sample()), s, record_traj=(cond == "default"))
                for s in test_seeds]
        if cond == "default":
            trajs["random"] = [r["traj"] for r in rows[:20]]
            trajs["random_outcomes"] = [r["outcome"] for r in rows[:20]]
        record("random", "-", cond, rows)

    # Trained DQN: checkpoint chosen on validation seeds
    for seed in cfg["train_seeds"]:
        agent = DQNAgent(cfg)
        agent.load(os.path.join(CK, f"{pre}seed{seed}_best.pt"))
        for cond, kw in conditions.items():
            env = make_env(cfg["env_id"], **kw)
            rows = [run_episode(env, agent.greedy, s, record_traj=(cond == "default")) for s in test_seeds]
            if cond == "default":
                trajs[f"{pre}dqn_seed{seed}"] = [r["traj"] for r in rows[:20]]
                trajs[f"{pre}dqn_seed{seed}_outcomes"] = [r["outcome"] for r in rows[:20]]
            record(f"{pre}dqn_best", seed, cond, rows)
        # Final checkpoint as well, default condition only (shows whether selection mattered)
        agent.load(os.path.join(CK, f"{pre}seed{seed}_final.pt"))
        env = make_env(cfg["env_id"])
        record(f"{pre}dqn_final", seed, "default", [run_episode(env, agent.greedy, s) for s in test_seeds])

    # Early-training snapshots for the behaviour slide (seed 0)
    for step in (50000, 150000):
        path = os.path.join(CK, f"{pre}seed0_step{step}.pt")
        if os.path.exists(path):
            agent = DQNAgent(cfg)
            agent.load(path)
            env = make_env(cfg["env_id"])
            rows = [run_episode(env, agent.greedy, s, record_traj=True) for s in test_seeds[:20]]
            trajs[f"{pre}seed0_step{step}"] = [r["traj"] for r in rows]
            trajs[f"{pre}seed0_step{step}_outcomes"] = [r["outcome"] for r in rows]
            record(f"{pre}dqn_step{step}", 0, "default_first20", rows)

    out = os.path.join(ROOT, "results")
    with open(os.path.join(out, f"{pre}eval_episodes.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ep_rows[0].keys()))
        w.writeheader()
        w.writerows(ep_rows)
    with open(os.path.join(out, f"{pre}eval_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sum_rows[0].keys()))
        w.writeheader()
        for r in sum_rows:
            w.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    with open(os.path.join(out, f"{pre}trajectories.json"), "w") as f:
        json.dump(trajs, f)


if __name__ == "__main__":
    main()
