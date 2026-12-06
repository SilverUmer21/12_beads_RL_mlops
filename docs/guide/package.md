# Python package

The rules engine, the bots and the Gymnasium environment are published on PyPI as
`barahai`.

```bash
pip install barahai            # rules engine and bots (no dependencies)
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

`GameState` is immutable: `apply` returns a new state. `legal_actions()` lists the legal
moves (numbers 0 to 200) and `describe(a)` says what a move does.

Bots: `random`, `greedy`, `alphabeta-dN` (search N turns deep), `alphabeta-tS` (search for S
seconds), `onnx:path/to/model.onnx` and `mcts100:path/to/model.onnx` (a trained network,
alone or with 100 search simulations).

## Gymnasium environment

```python
import gymnasium as gym
import barahai.rl  # registers the environment

env = gym.make("barahai/BarahGoti-v0", opponents={"alphabeta-d2": 0.5, "greedy": 0.5})
obs, info = env.reset(seed=0)
mask = env.unwrapped.action_masks()
obs, reward, terminated, truncated, info = env.step(mask.nonzero()[0][0])
```

| | |
|---|---|
| Observation | 106 values in [0, 1], always from the side to move |
| Actions | `Discrete(201)`, with `action_masks()` for the legal ones (works with MaskablePPO) |
| Reward | +1 win, −1 loss, 0 draw by default (`draw_reward`, `capture_reward`) |
| Opponents | weighted mix of `random`, `greedy`, `alphabeta-dN`, `self` (needs PyTorch) |

The environment needs only numpy and gymnasium; PyTorch is loaded only for self-play.

## Releases

The **Publish to PyPI** workflow builds the wheel and source archive, installs the wheel in a
clean environment and plays a game, then uploads it with PyPI trusted publishing (GitHub's
OIDC token, so there is no stored PyPI token). Running it by hand publishes to TestPyPI;
pushing a tag such as `v0.4.0` publishes to PyPI and creates a GitHub release.
