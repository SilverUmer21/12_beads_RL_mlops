"""Head-to-head promotion test: a sequential probability ratio test (SPRT).

A new model (the candidate) only replaces the current champion if a match
between the two gives enough statistical evidence that it is stronger. This is
the method Stockfish's testing framework (Fishtest) uses, scaled down to a
student budget:

* Games are played in **pairs**: one opening, played twice with colours
  swapped. A pair scores 0, 1/4, 1/2, 3/4 or 1 for the candidate, so the
  results are pentanomial counts ``[LL, LD, DD+WL, WD, WW]``. Pairing cancels
  most of the luck of the opening.
* After every ``check_every`` finished pairs the log-likelihood ratio (LLR) of
  H1 "the candidate is at least ``elo1`` normalized Elo stronger" against H0
  "it is ``elo0``" is computed with Van den Bergh's closed form (Fishtest's
  ``LLR_normalized_alt``). Normalized Elo makes the test length independent of
  the draw rate.
* The test stops as soon as the LLR crosses ``ln((1-beta)/alpha)`` (accept: the
  candidate is stronger) or ``ln(beta/(1-alpha))`` (reject). After
  ``max_pairs`` without a decision the result is "inconclusive" and the
  champion stays.
* Pairs are counted strictly in order of their index, never in the order the
  parallel workers happen to finish them, so long drawn games cannot be
  under-counted when the test stops.

The report also gives the Elo difference with a 95% confidence interval and the
likelihood of superiority (LOS). The interval is the naive one: after an early
stop it is slightly biased, as Fishtest's documentation notes.

    python -m barahai.rl.sprt --candidate models:/barahai-policy/2 --baseline models:/barahai-policy/1
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path
from statistics import NormalDist

from ..engine import GameState
from ..inference import OnnxAgent
from ..mlops import load_params, setup_mlflow, write_json
from ..search import SearchAgent

NELO_SCALE = 800 / math.log(10)  # 347.44: normalized Elo per unit t-value
OUT = Path("reports/sprt.json")


# --- statistics ----------------------------------------------------------------


def pair_stats(counts: list[float]) -> tuple[float, float, float]:
    """(number of pairs, mean score per game, variance of the pair mean) from pentanomial counts."""
    c = [x if x > 0 else 1e-3 for x in counts]  # Fishtest's regularisation of empty bins
    n = sum(c)
    mu = sum(k * i / 4 for i, k in enumerate(c)) / n
    var = sum(k * (i / 4 - mu) ** 2 for i, k in enumerate(c)) / n
    return n, mu, var


def llr(counts: list[float], elo0: float, elo1: float) -> float:
    """Log-likelihood ratio of H1 (nElo = elo1) vs H0 (nElo = elo0), Van den Bergh's closed form."""
    n, mu, var = pair_stats(counts)
    nt = (mu - 0.5) / math.sqrt(2 * var)
    t0, t1 = elo0 / NELO_SCALE, elo1 / NELO_SCALE
    return n * math.log((1 + (nt - t0) ** 2) / (1 + (nt - t1) ** 2))


def bounds(alpha: float, beta: float) -> tuple[float, float]:
    """(lower, upper) LLR stopping bounds."""
    return math.log(beta / (1 - alpha)), math.log((1 - beta) / alpha)


def logistic_elo(score: float) -> float:
    s = min(max(score, 1e-3), 1 - 1e-3)
    return -400 * math.log10(1 / s - 1)


def summary(counts: list[float]) -> dict:
    """Elo difference with 95% interval, normalized Elo and LOS for the candidate."""
    real = sum(counts)
    n, mu, var = pair_stats(counts)
    se = math.sqrt(var / n)
    return {
        "pairs": int(real),
        "games": int(2 * real),
        "score": round(mu, 4),
        "elo": round(logistic_elo(mu), 1),
        "elo_low": round(logistic_elo(mu - 1.96 * se), 1),
        "elo_high": round(logistic_elo(mu + 1.96 * se), 1),
        "nelo": round((mu - 0.5) / math.sqrt(2 * var) * NELO_SCALE, 1),
        "los": round(NormalDist().cdf((mu - 0.5) / se), 4) if se > 0 else 0.5,
        "pentanomial": [int(x) for x in counts],
    }


def sequential_test(results, elo0, elo1, alpha, beta, max_pairs, check_every) -> dict:
    """Run the SPRT over pair results ``(index, candidate points 0..4 in quarters)``.

    ``results`` may arrive in any order; only the unbroken run of pairs
    0, 1, 2, ... is counted, so the stopping time does not depend on which
    games finish first.
    """
    lower, upper = bounds(alpha, beta)
    counts = [0, 0, 0, 0, 0]
    done: dict[int, int] = {}
    nxt = 0
    value = 0.0
    decision = "inconclusive"
    for index, quarters in results:
        done[index] = quarters
        while nxt in done:
            counts[done.pop(nxt)] += 1
            nxt += 1
            if nxt % check_every == 0 or nxt == max_pairs:
                value = llr(counts, elo0, elo1)
                if value >= upper:
                    decision = "accept"
                elif value <= lower:
                    decision = "reject"
            if decision != "inconclusive" or nxt == max_pairs:
                break
        if decision != "inconclusive" or nxt == max_pairs:
            break
    out = {"result": decision, "llr": round(value, 3), "bounds": [round(lower, 3), round(upper, 3)],
           "elo0": elo0, "elo1": elo1, "alpha": alpha, "beta": beta, "max_pairs": max_pairs}
    out |= summary(counts)
    return out


# --- the match -----------------------------------------------------------------

_players: dict = {}


def _init(candidate: str, baseline: str, simulations: int) -> None:
    _players["candidate"] = SearchAgent(OnnxAgent(candidate), simulations=simulations)
    _players["baseline"] = SearchAgent(OnnxAgent(baseline), simulations=simulations)


def _game(prefix: list[int], candidate_colour: int) -> float:
    s = GameState.new()
    for a in prefix:
        s = s.apply(a)
    while not s.is_terminal:
        who = "candidate" if s.turn == candidate_colour else "baseline"
        s = s.apply(_players[who].act(s))
    w = s.result.winner
    return 0.5 if w is None else (1.0 if w == candidate_colour else 0.0)


def play_pair(job: tuple[int, list[int]]) -> tuple[int, int]:
    """Both colours of one opening; returns (index, candidate points in quarters 0..4)."""
    index, prefix = job
    points = _game(prefix, 0) + _game(prefix, 1)  # 0, 0.5, ..., 2
    return index, round(points * 2)


def run_sprt(candidate: str, baseline: str, p: dict, seed: int, simulations: int) -> dict:
    from .evaluate import opening_book

    t0 = time.perf_counter()
    book = opening_book(p["max_pairs"], tuple(p["opening_plies"]), seed + 1000)
    jobs = list(enumerate(book))
    with Pool(p["workers"], initializer=_init, initargs=(candidate, baseline, simulations)) as pool:
        results = pool.imap_unordered(play_pair, jobs, chunksize=1)
        out = sequential_test(results, p["elo0"], p["elo1"], p["alpha"], p["beta"],
                              p["max_pairs"], p["check_every"])
        pool.terminate()
    out["seconds"] = round(time.perf_counter() - t0, 1)
    out["simulations"] = simulations
    return out


def mlflow_metrics(result: dict) -> dict[str, float]:
    keys = ("llr", "score", "elo", "elo_low", "elo_high", "nelo", "los", "games")
    out = {f"sprt_{k}": float(result[k]) for k in keys}
    out["sprt_accepted"] = 1.0 if result["result"] == "accept" else 0.0
    return out


def version_tags(result: dict, against: str) -> dict[str, str]:
    return {
        "sprt_vs": against,
        "sprt_result": result["result"],
        "sprt_llr": str(result["llr"]),
        "sprt_games": str(result["games"]),
        "sprt_elo": f"{result['elo']} [{result['elo_low']}, {result['elo_high']}]",
        "sprt_los": str(result["los"]),
        "sprt_bounds_nelo": f"[{result['elo0']}, {result['elo1']}]",
    }


# --- command line: test two registered versions ---------------------------------


def local_model(mlflow, uri: str, workdir: Path) -> str:
    """A self-contained ONNX file for a path or a models:/ registry URI."""
    import onnx

    if not uri.startswith("models:/"):
        return uri
    src = Path(mlflow.artifacts.download_artifacts(uri, dst_path=str(workdir / uri.replace("/", "_").replace(":", ""))))
    path = next(src.rglob("*.onnx")) if src.is_dir() else src
    out = workdir / f"{path.parent.name}.onnx"
    onnx.save(onnx.load(str(path)), str(out), save_as_external_data=False)
    return str(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--candidate", required=True, help="ONNX path or models:/name/version")
    ap.add_argument("--baseline", required=True, help="ONNX path or models:/name/version")
    ap.add_argument("--tag-version", help="registry version to tag with the result")
    args = ap.parse_args()
    params = load_params()
    p = params["register"]["sprt"]
    mlflow = setup_mlflow()
    with tempfile.TemporaryDirectory(dir="models") as tmp:
        cand = local_model(mlflow, args.candidate, Path(tmp))
        base = local_model(mlflow, args.baseline, Path(tmp))
        result = run_sprt(cand, base, p, params["seed"], params["evaluate"]["search_simulations"])
    result["candidate"], result["baseline"] = args.candidate, args.baseline
    write_json(OUT, result)
    if args.tag_version:
        client = mlflow.MlflowClient()
        name = params["register"]["model_name"]
        for k, v in version_tags(result, args.baseline).items():
            client.set_model_version_tag(name, args.tag_version, k, v)
        run_id = client.get_model_version(name, args.tag_version).run_id
        with mlflow.start_run(run_id=run_id):
            mlflow.log_metrics(mlflow_metrics(result))
            mlflow.log_artifact(str(OUT))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
