"""Model card: a one-page summary of a registered model version.

Written by the register stage to ``docs/model-cards/v<version>.md`` and logged
to the version's MLflow run. It records what the model is, what data and
settings made it, how it was evaluated, why it was promoted (or not), and its
known limitations.

    python -m barahai.rl.model_card          (card for the version in reports/registry.json)
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

from ..mlops import git_commit, load_params, read_json

OUT_DIR = Path("docs/model-cards")

LIMITATIONS = [
    "Strength comes mostly from imitating a depth-5 alpha-beta search; the network alone is about as strong as "
    "alpha-beta depth 3-4, and network-guided search adds the rest.",
    "PPO fine-tuning (version 2) made the network weaker than pretraining alone in a fair 400-game match, so "
    "PPO is switched off (`train.total_timesteps: 0`) until that is fixed.",
    "Evaluation opponents are fixed alpha-beta bots and earlier versions; there is little data on human play yet.",
    "The value output is trained on a blend of the search score and the game result, so it predicts an expected "
    "score (draw = 0.5), not a probability of winning.",
    "Games against people may differ from training games (openings, long quiet phases); see the drift report.",
]


def _table(rows: list[tuple]) -> str:
    head = "| " + " | ".join(rows[0]) + " |\n|" + "---|" * len(rows[0]) + "\n"
    return head + "".join("| " + " | ".join(str(c) for c in r) + " |\n" for r in rows[1:])


def data_fingerprint(path: str, lock: str | Path = "dvc.lock") -> str:
    """The md5 DVC recorded for an output in dvc.lock (works without the data being pulled)."""
    import yaml

    try:
        stages = yaml.safe_load(Path(lock).read_text(encoding="utf-8"))["stages"]
    except (OSError, KeyError, TypeError):
        return "n/a"
    for stage in stages.values():
        for out in stage.get("outs", []):
            if out.get("path") == path:
                return out["md5"]
    return "n/a"


def build(params: dict, registry: dict, ev: dict, train: dict, pretrain: dict, extra: str = "") -> str:
    v = registry["version"]
    sprt = registry.get("sprt")
    lines = [
        f"# Model card: {registry['model_name']} v{v}",
        "",
        f"*Generated {date.today().isoformat()} by the register stage.*",
        "",
        "## Summary",
        "",
        _table([
            ("Field", "Value"),
            ("Registry alias", f"`{registry['alias']}`"),
            ("Task", "Choose moves in Barah Goti (12 Beads) and estimate who is winning"),
            ("Inputs", "106 numbers describing the board from the mover's side"),
            ("Outputs", "201 move scores (illegal moves masked) and a value in [-1, 1]"),
            ("Network", f"MLP {params['model']['net_arch']}, policy and value heads; served as ONNX"),
            ("Training", "Supervised on depth-5 search labels with 8-fold symmetry"
             + ("" if train.get("timesteps") else "; PPO skipped")
             + (f"; then {train['timesteps']:,} PPO steps" if train.get("timesteps") else "")),
            ("Git commit", f"`{git_commit()[:12]}`"),
            ("Training data (DVC md5)", f"`{data_fingerprint('data/labelled')[:12]}`"),
            ("MLflow run", f"`{registry.get('run_id', '')}`"),
        ]),
        "",
        "## Evaluation",
        "",
        f"Held-out accuracy (picks a move the depth-5 teacher scores best): **{pretrain.get('val_accuracy', 'n/a')}**.",
        f"Puzzle accuracy ({ev.get('puzzles', '?')} depth-6 puzzles): network **{ev['puzzle_accuracy']}**, "
        f"with search **{ev['search_puzzle_accuracy']}**.",
        "",
        "Against fixed opponents (opening book, both colours, 95% interval):",
        "",
    ]
    rows = [("Player", "Opponent", "Score", "Elo (95% interval)")]
    for key, m in ev["matches"].items():
        who, opp = key.split("_", 1)
        rows.append((who, opp.replace("_", "-"), m["score"], f"{m['elo']:+} ({m['elo_low']:+}, {m['elo_high']:+})"))
    lines += [_table(rows), "", "## Promotion", ""]
    if sprt:
        lines += [
            f"SPRT against champion v{registry['previous_champion']}: **{sprt['result']}** after {sprt['games']} "
            f"games, LLR {sprt['llr']} (bounds {sprt['bounds']}), score {sprt['score']}, "
            f"Elo {sprt['elo']:+} ({sprt['elo_low']:+}, {sprt['elo_high']:+}), LOS {sprt['los']}.",
            f"Hypotheses: H0 = {sprt['elo0']} nElo, H1 = {sprt['elo1']} nElo, alpha {sprt['alpha']}, "
            f"beta {sprt['beta']}.",
        ]
    else:
        lines.append("First registered version: no champion to compare with.")
    if extra:
        lines += ["", extra]
    lines += ["", "## Limitations", ""] + [f"- {x}" for x in LIMITATIONS]
    lines += ["", "## Intended use", "",
              "Playing and analysing Barah Goti for fun and for teaching MLOps. Not a solved or perfect player."]
    return "\n".join(lines) + "\n"


def write(params: dict, registry: dict, extra: str = "") -> Path:
    card = build(params, registry, read_json("reports/eval.json"), read_json("reports/train.json"),
                 read_json("reports/pretrain.json"), extra)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"v{registry['version']}.md"
    path.write_text(card, encoding="utf-8")
    return path


if __name__ == "__main__":
    print(write(load_params(), read_json("reports/registry.json")))
