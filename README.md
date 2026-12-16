# Autonomous drone landing with a Deep Q-Network

AI Use Cases, Project 2, SRH University Leipzig. Manaf Abbas.

A warehouse drone must dock on its charging pad safely and with little energy. This repository trains a small Deep Q-Network on Gymnasium **LunarLander-v2** as a simplified digital twin of that landing task, evaluates it on unseen scenarios, and documents the surrounding system design, monitoring and ethics (`docs/monitoring_ethics.md`).

## Results (100 unseen test seeds, greedy policy)

Checkpoint chosen on validation seeds 5000–5019; test seeds 10000–10099 were never used for training or selection.

| Metric | Random | DQN seed 0 | DQN seed 1 | DQN seed 2 | DQN mean ± SD |
| --- | ---: | ---: | ---: | ---: | ---: |
| Landed on pad (%) | 0 | 88 | 4 | 93 | 62 ± 50 |
| Landed off pad (%) | 0 | 4 | 13 | 1 | 6 ± 6 |
| Crash (%) | 89 | 1 | 0 | 0 | 0.3 ± 0.6 |
| Out of bounds (%) | 11 | 0 | 0 | 0 | 0 |
| Time-out / hover (%) | 0 | 7 | 83 | 6 | 32 ± 44 |
| Mean return | −189 | 246 | 17 | 242 | 168 ± 131 |
| Flight time (steps) | 90 | 372 | 963 | 400 | 578 ± 333 |
| Main / side engine frames | 23 / 45 | 149 / 76 | 537 / 288 | 189 / 121 | 292 / 162 |

Findings:

1. Two of three seeds dock on 88–93% of unseen descents with at most 1% crashes. Seeds 0 and 2 pass the 200-point benchmark (100-episode rolling mean) at 349k and 429k steps.
2. **Reward hacking was observed.** Between 75k and 200k steps, 83–100% of training episodes ended in the 1,000-step time-out: the agent hovered to avoid the −100 crash penalty. Seed 1 never left that phase.
3. **Mitigation experiment** (`configs/dqn_timecost.yaml`, −0.1 reward per step during training only): mean on-pad 58 ± 34% vs. 62 ± 50% for the default reward; Welch t-test p = 0.92 with 3 seeds per run, so no detectable difference. Each run has one hover-dominated seed.
4. **Checkpoint selection mattered most.** Final weights docked 25 ± 42% on average (seed 0's final weights hover in 99% of tests); validation-selected checkpoints docked 62 ± 50%.
5. **Robustness.** With wind the agents never saw in training (wind_power 10–15), on-pad docking of the two landing seeds falls to 31–52% and crashes rise to 37–54%.

Every number above is produced by `scripts/make_figures.py` from the committed CSV files and written to `results/slide_numbers.json`. `scripts/verify_claims.py` recomputes the slide claims and writes `results/claims_check.txt`: 95% Wilson intervals (seed 0: 80–93%, seed 2: 86–97% on pad), a Welch t-test for the mitigation run (p = 0.92, n = 3 per run) and the measured inference latency (≈26 µs median per decision, 1 CPU thread).

## Method

| Setting | Value |
| --- | --- |
| Network | 8 → 64 → 64 → 4, ReLU, linear output (4,996 parameters) |
| Optimiser | Adam, learning rate 5 × 10⁻⁴, Huber loss, gradient clip 10 |
| Discount γ | 0.99 |
| Replay buffer / batch | 100,000 / 64 |
| Updates | every 4 environment steps, after 10,000 warm-up steps |
| Target network | hard sync every 1,000 steps |
| Exploration | ε linear 1.0 → 0.05 over the first 50,000 steps (10% of budget) |
| Budget | 500,000 steps per seed, seeds 0, 1, 2 |
| TD target | y = r + γ(1 − terminated) maxₐ′ Q_target(s′, a′); time-limit truncation is **not** treated as terminal |

Episode outcomes (`src/outcomes.py`): timeout (truncated at 1,000 steps), crash (`env.game_over`), out of bounds (|x| ≥ 1), on pad (at rest, both legs in contact, body between the pad flags), off pad (at rest elsewhere). Only on-pad counts as a safe docking.

## Reproduce

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install swig && pip install -r requirements.txt
for s in 0 1 2; do python src/train.py --seed $s; done                                   # main run
for s in 0 1 2; do python src/train.py --seed $s --config configs/dqn_timecost.yaml; done # mitigation run
python src/evaluate.py                                # test seeds, random baseline, wind robustness
python src/evaluate.py --run timecost --no-random     # mitigation run on the same test seeds
python scripts/record_gifs.py                         # early vs. trained rollout GIFs
python scripts/behaviour_stats.py                     # action statistics quoted in the presentation
python scripts/make_figures.py                        # all figures + results/slide_numbers.json
python scripts/verify_claims.py                       # re-checks every number quoted on the slides, CIs, t-test, latency
```

Run time: about 8 minutes per seed with three seeds in parallel on 2 CPU cores. Small numerical differences across machines and library builds are expected.

## Repository layout

```text
configs/      dqn.yaml (main run), dqn_timecost.yaml (mitigation run)
src/          network, replay buffer, agent, outcome rules, rollout, train, evaluate
scripts/      make_figures.py, record_gifs.py, behaviour_stats.py
results/      logs/*.csv (per-episode and validation logs), checkpoints/, eval_*.csv,
              trajectories.json, slide_numbers.json, figures/, videos/
docs/         monitoring_ethics.md (system design, monitoring, ethics, sim-to-real limits)
```

## Limitations

LunarLander is a 2D, three-degree-of-freedom simulator; a quadrotor has six, plus ground effect, airflow and noisy indoor localisation. Engine frames are only a partial energy proxy, because a multirotor draws power just to stay airborne, so flight time is reported alongside. Three seeds per configuration is enough to show variance, not to establish small differences.
