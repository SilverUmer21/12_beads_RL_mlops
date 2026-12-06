# barahai

Barah Goti (بارہ گوٹی, "twelve beads") is the village board game of Punjab, Sindh, Bihar
and Bengal: a 5×5 board, 12 beads each, capture by jumping, chain captures allowed.

This package gives you:

* a **fast rules engine** in pure Python with no dependencies (bitboards, full rules:
  chains, quiet-move and repetition draws);
* **computer opponents**: random, greedy and alpha-beta search at any depth;
* a **Gymnasium environment** for reinforcement learning, with an action mask so agents
  never pick an illegal move;
* optional: play against a **trained neural network** (ONNX) and a pygame desktop game.

Play the trained model online: https://13-237-219-175.sslip.io

## Install

```bash
pip install barahai            # rules engine and bots only (no dependencies)
pip install "barahai[env]"     # + the Gymnasium environment (numpy, gymnasium)
pip install "barahai[onnx]"    # + play a trained ONNX model
pip install "barahai[game]"    # + the desktop game (run: barahai)
```

## Rules engine and bots

```python
from barahai.engine import GameState
from barahai.agents import make_agent

s = GameState.new()
players = [make_agent("alphabeta-d3", seed=1), make_agent("greedy", seed=2)]
while not s.is_terminal:
    s = s.apply(players[s.turn].act(s))
print(s.result)          # e.g. Outcome(winner=0, reason='captured_all')
```

`s.legal_actions()` lists the legal moves (numbers 0 to 200), `s.describe(a)` says what a
move does, and `GameState` is immutable: `apply` returns a new state.

## Gymnasium environment

```python
import gymnasium as gym
import barahai.rl  # registers the environment

env = gym.make("barahai/BarahGoti-v0", opponents={"alphabeta-d2": 0.5, "greedy": 0.5})
obs, info = env.reset(seed=0)            # 106 numbers, from the agent's side
mask = env.unwrapped.action_masks()      # 201 booleans: the legal moves
obs, reward, terminated, truncated, info = env.step(mask.nonzero()[0][0])
```

* **Observation:** 106 values in [0, 1], always from the side to move, so one network
  learns both colours.
* **Actions:** `Discrete(201)`; use `action_masks()` (works with `sb3-contrib`'s MaskablePPO).
* **Reward:** +1 win, −1 loss, 0 draw by default (`draw_reward` and `capture_reward` are
  settings).
* **Opponents:** a weighted mix of `random`, `greedy`, `alphabeta-dN`, and `self` (frozen
  copies of your agent; needs PyTorch).

## The project behind it

The full project trains a policy-value network on depth-5 search labels, promotes models
with a sequential probability ratio test, and serves the champion on AWS with shadow
deployment, monitoring, drift checks and automatic rollback:
https://github.com/SilverUmer21/12_beads_RL_mlops

License: MIT.
