"""Reinforcement learning: observation encoding, Gymnasium environment, training and evaluation.

Importing this package registers the environment with Gymnasium (when Gymnasium is
installed), so after ``pip install barahai[env]``::

    import gymnasium as gym
    import barahai.rl  # noqa: F401  (registers the environment)

    env = gym.make("barahai/BarahGoti-v0", opponents={"alphabeta-d2": 1.0})

or, without the extra import, ``gym.make("barahai.rl:barahai/BarahGoti-v0")``.
"""

ENV_ID = "barahai/BarahGoti-v0"

try:
    from gymnasium.envs.registration import register, registry
except ImportError:  # the serving image has no Gymnasium; it only needs the features
    pass
else:
    if ENV_ID not in registry:
        register(id=ENV_ID, entry_point="barahai.rl.env:BeadsEnv")
