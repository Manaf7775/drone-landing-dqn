"""Episode outcome rules, applied identically in training logs, evaluation and baseline.

Rules (gymnasium 0.29.1 LunarLander-v2 source):
  timeout        truncated by the 1,000-step TimeLimit without termination
  crash          lander body touched the ground (env.game_over)
  out_of_bounds  |x| >= 1 (left the screen)
  on_pad         came to rest (body asleep), both legs in contact,
                 body x between the two pad flags (helipad_x1..helipad_x2)
  off_pad        came to rest anywhere else
Only `on_pad` counts as a safe docking.
"""

OUTCOMES = ["on_pad", "off_pad", "crash", "out_of_bounds", "timeout"]


def classify(env, obs, terminated: bool, truncated: bool) -> str:
    u = env.unwrapped
    if not terminated:
        return "timeout" if truncated else "running"
    if u.game_over:
        return "crash"
    if abs(float(obs[0])) >= 1.0:
        return "out_of_bounds"
    # Remaining termination reason: the lander body is no longer awake (at rest)
    both_legs = all(leg.ground_contact for leg in u.legs)
    x = u.lander.position.x
    on_pad = u.helipad_x1 <= x <= u.helipad_x2
    return "on_pad" if (both_legs and on_pad) else "off_pad"


def engine_use(action: int):
    """(main_engine_frame, side_engine_frame) for a discrete action."""
    return int(action == 2), int(action in (1, 3))
