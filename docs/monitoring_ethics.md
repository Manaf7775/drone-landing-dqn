# Monitoring, maintenance, ethics and risk

This document backs slides 11–13 of the presentation. It describes the proposed operational design around the trained policy; none of it has been deployed on hardware.

## System architecture

Simulation (LunarLander-v2 digital twin, random seeds, wind stress tests) → Training server (PyTorch DQN, replay, checkpoint chosen on validation seeds) → Policy registry (4,996-parameter network, versioned, signed, with its test report) → Drone controller (on-board inference producing high-level setpoints for a conventional flight controller; an independent safety supervisor can veto).

Telemetry flows back to offline review and retraining. There are no online weight updates on a deployed drone.

- **Cloud / server:** training, validation, fleet analytics. Nothing time-critical.
- **Edge:** inference on the drone. A forward pass of a 4,996-parameter MLP takes microseconds and does not depend on warehouse Wi-Fi.
- **Releases:** shadow mode (new policy runs alongside, does not act) → one canary drone → fleet. One-step rollback to the previous registry version.
- **Cadence:** KPIs reviewed weekly. A new model ships only on a retraining trigger and after passing the release gates below.

## Operational metrics, triggers and responses

| Signal | Trigger | Response |
| --- | --- | --- |
| On-pad docking rate | Rolling rate below the validated baseline | Pause rollout, investigate |
| Crash or near-miss | Any event near people | Ground the fleet; human review before restart |
| Time-out (hover) rate | Rising above baseline | Abort to safe mode; inspect policy and reward |
| Energy per docking | Engine use or flight time trending up | Drift check; retrain offline |

## Drift detection

1. **Input drift:** compare approach-speed and tilt distributions at the start of each descent against the validation reference (for example a two-sample KS test or population stability index per feature).
2. **Action drift:** compare action frequencies per flight phase against the reference.
3. **Outcome drift:** rolling on-pad success and crash rates with statistical control limits.

## Retraining

Triggered by a sustained KPI breach or a known change (new pads, layout, payload, airflow). Steps: update the simulation → retrain offline → regression-test against the current model on a fixed scenario suite (including wind conditions) → human approval → shadow → canary → fleet.

## Release gates

A candidate policy is released only if, on held-out scenarios, its on-pad success is at least the current model's, its crash rate is not higher, and its time-out rate is not higher. Time-outs count as failures: return alone is never a release criterion.

## Ethics and risk

- **Safety:** drone lanes separated from walkways; a hardware kill switch that works independently of the policy; fail-safe slow descent on any fault (localisation loss, pad occupied, low battery, communication loss).
- **Reward hacking:** observed in this project. During training the agent repeatedly learned to hover until the 1,000-step time-out, which avoids the −100 crash penalty. Mitigations: release gates on on-pad success with time-outs counted as failures; checkpoint selection on validation success; and the tested per-step time cost (see README results).
- **Transparency:** per-step logs of state, action, Q-values and model version; failed episodes replayed for post-hoc analysis.
- **Responsibility:** the model is never the accountable party. The operator stops the fleet. The operating company, as system owner, is accountable and approves any restart. The ML engineer finds the root cause. A safety officer signs off each release.
- **Privacy:** if production drones carry cameras, footage of workers is minimised, access-controlled and kept only as long as needed for incident review.

## Simulator-to-reality limitations

LunarLander is 2D with three degrees of freedom; a quadrotor has six, plus ground effect, prop wash, airflow, battery sag, latency and noisy indoor localisation. Engine firings are only a partial energy proxy because a multirotor draws power just to stay airborne, so flight time is reported alongside. Transfer would require a higher-fidelity simulator (for example PX4 SITL), domain randomisation, a hierarchical design in which the learned policy outputs setpoints to a conventional flight controller, hardware-in-the-loop tests and staged, tethered flight tests.
