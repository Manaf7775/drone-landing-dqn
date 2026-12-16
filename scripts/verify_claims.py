"""Recompute every number quoted on the slides from committed files, plus intervals and a significance test.

Usage: python scripts/verify_claims.py  -> prints a claim-by-claim check (results/claims_check.txt)
"""
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from network import QNetwork, count_parameters  # noqa: E402

R = os.path.join(ROOT, "results")
out = []
p = out.append


def wilson(k, n, z=1.96):
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    t = (a.mean() - b.mean()) / math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    # two-sided p from Student t via regularised incomplete beta (numerical integration, adequate here)
    x = df / (df + t * t)
    from math import lgamma
    def betainc(a_, b_, x_, n=20000):
        xs = np.linspace(0, x_, n + 1)[1:]
        f = xs ** (a_ - 1) * (1 - xs) ** (b_ - 1)
        integral = np.trapezoid(f, xs)
        return integral * math.exp(lgamma(a_ + b_) - lgamma(a_) - lgamma(b_))
    return t, df, betainc(df / 2, 0.5, x)


s = pd.read_csv(os.path.join(R, "eval_summary.csv"))
t = pd.read_csv(os.path.join(R, "timecost_eval_summary.csv"))
d = s[(s.policy == "dqn_best") & (s.condition == "default")].sort_values("train_seed")
td = t[(t.policy == "timecost_dqn_best") & (t.condition == "default")].sort_values("train_seed")
p("Per-seed on-pad, selected checkpoint, default reward, 95% Wilson CI (n=100):")
for _, r in d.iterrows():
    lo, hi = wilson(int(r.on_pad_pct), 100)
    p(f"  seed {r.train_seed}: {r.on_pad_pct:.0f}% [{lo:.0f}-{hi:.0f}]  crash {r.crash_pct:.0f}%  timeout {r.timeout_pct:.0f}%")
rnd = s[(s.policy == "random") & (s.condition == "default")].iloc[0]
lo, hi = wilson(int(rnd.crash_pct), 100)
p(f"Random: on-pad {rnd.on_pad_pct:.0f}%, crash {rnd.crash_pct:.0f}% [{lo:.0f}-{hi:.0f}]")
lo, hi = wilson(0, 100)
p(f"Random on-pad 0/100 upper 95% bound: {hi:.1f}%")
tt, df, pv = welch(d.on_pad_pct, td.on_pad_pct)
p(f"Default vs time-cost, on-pad per seed {d.on_pad_pct.tolist()} vs {td.on_pad_pct.tolist()}: "
  f"Welch t={tt:.2f}, df={df:.1f}, p={pv:.2f}")
f = s[(s.policy == "dqn_final") & (s.condition == "default")].sort_values("train_seed")
p(f"Final vs selected (default): final {f.on_pad_pct.tolist()} mean {f.on_pad_pct.mean():.1f}; "
  f"selected {d.on_pad_pct.tolist()} mean {d.on_pad_pct.mean():.1f}")
pooled_sel = int(d.on_pad_pct.sum())
pooled_fin = int(f.on_pad_pct.sum())
p(f"Pooled over 300 test episodes: selected {pooled_sel}/300, final {pooled_fin}/300")
# two-proportion z test pooled (illustrative; episodes within a seed are not independent across seeds)
p1, p2 = pooled_sel / 300, pooled_fin / 300
pp = (pooled_sel + pooled_fin) / 600
z = (p1 - p2) / math.sqrt(pp * (1 - pp) * (2 / 300))
p(f"  pooled two-proportion z={z:.1f}")
p(f"Main-engine frames per episode: seed0 {d.iloc[0].mean_main_frames:.0f}, seed1 {d.iloc[1].mean_main_frames:.0f}, "
  f"seed2 {d.iloc[2].mean_main_frames:.0f}; ratio seed1/seed0 {d.iloc[1].mean_main_frames/d.iloc[0].mean_main_frames:.2f}, "
  f"seed1/seed2 {d.iloc[1].mean_main_frames/d.iloc[2].mean_main_frames:.2f}")

n = json.load(open(os.path.join(R, "slide_numbers.json")))
w = n["outcomes_baseline"]["windows"]["timeout"]
p(f"Time-out share per 25k window, 75k-200k: {w[3:8]}  -> range {min(w[3:8]):.1f}-{max(w[3:8]):.1f}%")
p(f"Training (rolling-100 mean >= 200): {json.dumps(n['training_baseline'])}")

cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "dqn.yaml")))
q = QNetwork(8, 4, cfg["hidden_sizes"])
p(f"Parameters: {count_parameters(q)}")
torch.set_num_threads(1)
x = torch.zeros(1, 8)
with torch.no_grad():
    for _ in range(200):
        q(x)
    ts = []
    for _ in range(2000):
        a = time.perf_counter()
        q(x).argmax()
        ts.append(time.perf_counter() - a)
p(f"Greedy forward pass, 1 CPU thread, PyTorch: median {np.median(ts)*1e6:.0f} us, p99 {np.percentile(ts,99)*1e6:.0f} us")
w8 = sum(p_.numel() for p_ in q.parameters())
p(f"Multiply-adds per decision: {8*64+64*64+64*4}")
open(os.path.join(R, "claims_check.txt"), "w").write("\n".join(out) + "\n")
print("\n".join(out))
