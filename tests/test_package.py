"""What a user of the published package relies on."""

import subprocess
import sys

import pytest

gym = pytest.importorskip("gymnasium")


def test_environment_is_registered_and_plays_a_game():
    import barahai.rl

    env = gym.make(barahai.rl.ENV_ID, opponents={"greedy": 1.0})
    obs, _ = env.reset(seed=1)
    assert obs.shape == (106,) and env.action_space.n == 201
    done, steps = False, 0
    while not done:
        mask = env.unwrapped.action_masks()
        assert mask.any()
        obs, reward, terminated, truncated, _ = env.step(int(mask.nonzero()[0][0]))
        done, steps = terminated or truncated, steps + 1
    assert reward in (-1.0, 0.0, 1.0) and steps > 0


def test_environment_passes_the_gymnasium_checker():
    from gymnasium.utils.env_checker import check_env

    from barahai.rl.env import BeadsEnv

    check_env(BeadsEnv(opponents={"random": 1.0}), skip_render_check=True)


def test_environment_does_not_need_pytorch():
    code = (
        "import sys, gymnasium as gym, barahai.rl\n"
        "env = gym.make('barahai/BarahGoti-v0', opponents={'alphabeta-d1': 1.0}); env.reset(seed=0)\n"
        "assert 'torch' not in sys.modules, 'the environment imported torch'\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_version_matches_the_package_metadata():
    from importlib.metadata import PackageNotFoundError, version

    import barahai

    try:
        assert version("barahai") == barahai.__version__
    except PackageNotFoundError:
        pytest.skip("package not installed")
