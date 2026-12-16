"""Train one DQN seed on LunarLander-v2.

Usage: python src/train.py --seed 0 [--config configs/dqn.yaml] [--total-steps N]
Writes results/logs/train_seed{S}.csv (one row per episode),
results/logs/val_seed{S}.csv (one row per validation round) and
results/checkpoints/seed{S}_step{N}.pt, seed{S}_best.pt, seed{S}_final.pt.
"""
import argparse
import csv
import os
import random
import sys
import time

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(__file__))
from agent import DQNAgent  # noqa: E402
from network import count_parameters  # noqa: E402
from outcomes import classify, engine_use  # noqa: E402
from replay_buffer import ReplayBuffer  # noqa: E402
from rollout import make_env, run_episode, summarise  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def set_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def validate(agent, cfg, env):
    seeds = range(cfg["val_seeds_start"], cfg["val_seeds_start"] + cfg["val_episodes"])
    rows = [run_episode(env, agent.greedy, s) for s in seeds]
    return summarise(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--config", default=os.path.join(ROOT, "configs", "dqn.yaml"))
    p.add_argument("--total-steps", type=int, default=None)
    args = p.parse_args()

    cfg = yaml.safe_load(open(args.config))
    run = cfg.get("run_name", "")
    pre = f"{run}_" if run else ""
    penalty = float(cfg.get("step_penalty", 0.0))  # training-only time cost; logged returns stay unmodified
    total = args.total_steps or cfg["total_steps"]
    torch.set_num_threads(1)
    set_seeds(args.seed)
    rng = np.random.default_rng(args.seed)

    env = make_env(cfg["env_id"])
    val_env = make_env(cfg["env_id"])
    env.action_space.seed(args.seed)
    agent = DQNAgent(cfg)
    print(f"seed {args.seed}: Q-network parameters = {count_parameters(agent.q)}", flush=True)
    buf = ReplayBuffer(cfg["buffer_size"], 8, rng)

    logs, ckpts = os.path.join(ROOT, "results", "logs"), os.path.join(ROOT, "results", "checkpoints")
    os.makedirs(logs, exist_ok=True)
    os.makedirs(ckpts, exist_ok=True)
    ep_f = open(os.path.join(logs, f"{pre}train_seed{args.seed}.csv"), "w", newline="")
    ep_w = csv.writer(ep_f)
    ep_w.writerow(["episode", "global_step", "return", "length", "terminated", "truncated",
                   "outcome", "main_frames", "side_frames", "epsilon", "mean_loss", "wall_time_s"])
    val_f = open(os.path.join(logs, f"{pre}val_seed{args.seed}.csv"), "w", newline="")
    val_w = csv.writer(val_f)
    val_cols = ["mean_return", "sd_return", "on_pad_pct", "crash_pct", "timeout_pct", "mean_length"]
    val_w.writerow(["global_step"] + val_cols)

    obs, _ = env.reset(seed=args.seed)  # seed once; later resets continue the env RNG
    ep, ep_ret, ep_len, main, side, losses = 0, 0.0, 0, 0, 0, []
    best_key, t0 = None, time.time()

    for step in range(1, total + 1):
        eps = agent.epsilon(step)
        a = agent.act(obs, eps, rng)
        m, s = engine_use(a)
        main, side = main + m, side + s
        next_obs, r, terminated, truncated, _ = env.step(a)
        buf.add(obs, a, r - penalty, next_obs, terminated)  # truncation is NOT stored as terminal
        obs = next_obs
        ep_ret += r
        ep_len += 1

        if step >= cfg["learning_starts"] and step % cfg["train_freq"] == 0:
            losses.append(agent.update(buf.sample(cfg["batch_size"])))
        if step % cfg["target_sync_steps"] == 0:
            agent.sync_target()

        if terminated or truncated:
            outcome = classify(env, obs, terminated, truncated)
            ep += 1
            ep_w.writerow([ep, step, round(ep_ret, 3), ep_len, int(terminated), int(truncated), outcome,
                           main, side, round(eps, 4),
                           round(float(np.mean(losses)), 5) if losses else "",
                           round(time.time() - t0, 1)])
            obs, _ = env.reset()
            ep_ret, ep_len, main, side, losses = 0.0, 0, 0, 0, []

        if step % cfg["eval_every_steps"] == 0:
            v = validate(agent, cfg, val_env)
            val_w.writerow([step] + [round(v[c], 3) for c in val_cols])
            val_f.flush()
            ep_f.flush()
            agent.save(os.path.join(ckpts, f"{pre}seed{args.seed}_step{step}.pt"))
            key = (v["on_pad_pct"], v["mean_return"])  # select on validation seeds only
            if best_key is None or key > best_key:
                best_key = key
                agent.save(os.path.join(ckpts, f"{pre}seed{args.seed}_best.pt"))
                with open(os.path.join(ckpts, f"{pre}seed{args.seed}_best.txt"), "w") as f:
                    f.write(f"step={step} val_on_pad_pct={v['on_pad_pct']:.1f} "
                            f"val_mean_return={v['mean_return']:.2f}\n")
            print(f"seed {args.seed} step {step:>7} eps {eps:.3f} episodes {ep:>5} "
                  f"val_return {v['mean_return']:7.1f} val_on_pad {v['on_pad_pct']:5.1f}% "
                  f"t={time.time() - t0:6.0f}s", flush=True)

    agent.save(os.path.join(ckpts, f"{pre}seed{args.seed}_final.pt"))
    ep_f.close()
    val_f.close()


if __name__ == "__main__":
    main()
