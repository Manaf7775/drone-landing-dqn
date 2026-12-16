"""Shared episode runner used by validation, test evaluation, baseline and robustness tests."""
import gymnasium as gym

from outcomes import classify, engine_use


def make_env(env_id: str = "LunarLander-v2", **kwargs):
    return gym.make(env_id, **kwargs)


def run_episode(env, policy, seed: int, record_traj: bool = False):
    """policy(obs) -> action. Returns metrics for one episode started from `seed`."""
    obs, _ = env.reset(seed=seed)
    ret, length, main, side = 0.0, 0, 0, 0
    traj = [(float(obs[0]), float(obs[1]))] if record_traj else None
    while True:
        a = policy(obs)
        m, s = engine_use(a)
        main, side = main + m, side + s
        obs, r, terminated, truncated, _ = env.step(a)
        ret += r
        length += 1
        if record_traj:
            traj.append((float(obs[0]), float(obs[1])))
        if terminated or truncated:
            outcome = classify(env, obs, terminated, truncated)
            break
    out = {"seed": seed, "return": ret, "length": length, "outcome": outcome,
           "main_frames": main, "side_frames": side}
    if record_traj:
        out["traj"] = traj
    return out


def summarise(rows):
    """Aggregate a list of episode dicts into the evaluation-table metrics."""
    import numpy as np
    n = len(rows)
    rate = lambda k: 100.0 * sum(r["outcome"] == k for r in rows) / n
    rets = np.array([r["return"] for r in rows])
    return {
        "episodes": n,
        "mean_return": float(rets.mean()),
        "sd_return": float(rets.std(ddof=1)) if n > 1 else 0.0,
        "min_return": float(rets.min()),
        "on_pad_pct": rate("on_pad"),
        "off_pad_pct": rate("off_pad"),
        "crash_pct": rate("crash"),
        "out_of_bounds_pct": rate("out_of_bounds"),
        "timeout_pct": rate("timeout"),
        "mean_length": float(np.mean([r["length"] for r in rows])),
        "mean_main_frames": float(np.mean([r["main_frames"] for r in rows])),
        "mean_side_frames": float(np.mean([r["side_frames"] for r in rows])),
    }
