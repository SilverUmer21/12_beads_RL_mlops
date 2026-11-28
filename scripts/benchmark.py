"""Rules engine speed benchmark (issue #25).

Plays random games for a few seconds and reports actions per second (the
median of several rounds, to damp noise). With ``--baseline`` it compares the
result with a saved one and exits with status 1 if it is below ``--min-ratio``
of it.

``--src`` benchmarks the engine from another checkout's ``src`` directory. CI
uses it to measure ``main`` and the branch on the same machine in the same run,
so the comparison does not depend on how fast the CI machine happens to be.

    python scripts/benchmark.py                                  # just measure
    python scripts/benchmark.py --src ../base/src --save base.json
    python scripts/benchmark.py --baseline base.json --min-ratio 0.9
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path


def engine_speed(game_state, seconds: float, seed: int) -> float:
    rng = random.Random(seed)
    actions = 0
    t0 = time.perf_counter()
    end = t0 + seconds
    while time.perf_counter() < end:
        s = game_state.new()
        while not s.is_terminal:
            s = s.apply(rng.choice(s.legal_actions()))
            actions += 1
    return actions / (time.perf_counter() - t0)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seconds", type=float, default=2.0, help="length of one round")
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--src", help="import barahai from this src directory instead of the installed one")
    p.add_argument("--save", help="write the result to this JSON file")
    p.add_argument("--baseline", help="JSON file from --save to compare against")
    p.add_argument("--min-ratio", type=float, default=0.9, help="fail below this share of the baseline")
    args = p.parse_args(argv)

    if args.src:
        sys.path.insert(0, str(Path(args.src).resolve()))
    import barahai
    from barahai.engine import GameState

    engine_speed(GameState, 0.3, seed=-1)  # warm-up
    rounds = [engine_speed(GameState, args.seconds, seed=i) for i in range(args.rounds)]
    speed = statistics.median(rounds)
    print(f"engine ({Path(barahai.__file__).parent}): {speed:,.0f} actions/s "
          f"(median of {args.rounds} x {args.seconds:g}s; rounds {', '.join(f'{r:,.0f}' for r in rounds)})")
    if args.save:
        Path(args.save).write_text(json.dumps({"actions_per_second": round(speed)}), encoding="utf-8")

    if args.baseline:
        base = json.loads(Path(args.baseline).read_text(encoding="utf-8"))["actions_per_second"]
        ratio = speed / base
        ok = ratio >= args.min_ratio
        print(f"{'OK' if ok else 'TOO SLOW'}: {ratio:.1%} of the baseline {base:,.0f} actions/s "
              f"(minimum {args.min_ratio:.0%})")
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
