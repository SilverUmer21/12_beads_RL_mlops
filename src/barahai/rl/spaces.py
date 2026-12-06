"""Gymnasium observation and action spaces (no PyTorch needed)."""

import numpy as np
from gymnasium import spaces

from ..engine import N_ACTIONS
from .features import OBS_SIZE

OBS_SPACE = spaces.Box(0.0, 1.0, shape=(OBS_SIZE,), dtype=np.float32)
ACTION_SPACE = spaces.Discrete(N_ACTIONS)
