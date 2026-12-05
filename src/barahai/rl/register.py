"""Stage: register the model in the MLflow Model Registry, promoting it only on evidence.

* Logs ``models/policy.onnx`` to the training run and registers it as a new
  version of ``register.model_name``, tagged with where it came from (git
  commit, data hashes, settings) and its evaluation scores.
* **Promotion rule: a sequential probability ratio test (SPRT).** The new
  version plays the current champion head to head on colour-swapped opening
  pairs until the evidence decides (see ``sprt``). It becomes ``champion``
  only if the SPRT accepts "at least ``elo1`` normalized Elo stronger";
  otherwise it becomes ``challenger``. The result (LLR, games, Elo with 95%
  interval, LOS) is logged to MLflow and tagged on the version.
* If the trained model is identical to the current champion (the pipeline was
  re-run without changes), nothing new is registered.
* Writes the **serving bundle** ``models/serve/``: ``champion.onnx`` (answers
  every request), ``shadow.onnx`` (scored silently on every request: the
  challenger, or the previous champion right after a promotion) and
  ``manifest.json``. Every model is saved as one self-contained file. DVC
  tracks the bundle, and the deploy pipeline bakes it into the server image.

Load the champion anywhere with ``mlflow.onnx.load_model("models:/barahai-policy@champion")``.

    python -m barahai.rl.register
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import onnx

from ..mlops import file_md5, git_commit, load_params, read_json, setup_mlflow, write_json
from . import model_card
from .evaluate import gate_metrics
from .sprt import mlflow_metrics, run_sprt, version_tags

MODEL = Path("models/policy.onnx")
OUT = Path("reports/registry.json")
SERVE = Path("models/serve")


def model_hash(path: str | Path) -> str:
    """Hash of the model's content, independent of how its weights are stored on disk."""
    return hashlib.md5(onnx.load(str(path)).graph.SerializeToString()).hexdigest()


def write_bundle(champion: tuple[str, Path], shadow: tuple[str, Path] | None, name: str) -> None:
    """Write the serving models into models/serve with a manifest."""
    if SERVE.exists():
        shutil.rmtree(SERVE)
    SERVE.mkdir(parents=True)
    manifest: dict = {"model_name": name}
    for role, entry in (("champion", champion), ("shadow", shadow)):
        if entry is None:
            manifest[role] = None
            continue
        version, path = entry
        # Re-save as one self-contained file: MLflow may keep the weights in a separate
        # ".data" file next to the model, which a plain file copy would leave behind.
        onnx.save(onnx.load(str(path)), str(SERVE / f"{role}.onnx"), save_as_external_data=False)
        manifest[role] = {"version": str(version), "file": f"{role}.onnx"}
    (SERVE / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def champion_model(client, mlflow, name: str):
    """(version, local onnx path) of the current champion, or (None, None)."""
    try:
        v = client.get_model_version_by_alias(name, "champion")
    except Exception:
        return None, None
    local = mlflow.artifacts.download_artifacts(f"models:/{name}@champion", dst_path="models/champion")
    path = next(Path(local).rglob("*.onnx"))
    return v.version, str(path)


def main() -> None:
    params = load_params()
    r, ev_params = params["register"], params["evaluate"]
    ev = read_json("reports/eval.json")
    train = read_json("reports/train.json")

    mlflow = setup_mlflow()
    client = mlflow.MlflowClient()
    champ_version, champ_path = champion_model(client, mlflow, r["model_name"])

    if champ_path and model_hash(MODEL) == model_hash(champ_path):
        print(f"models/policy.onnx is identical to champion v{champ_version}: nothing new to register")
        if OUT.exists() and SERVE.exists():
            return
        write_bundle((champ_version, Path(champ_path)), None, r["model_name"])
        write_json(OUT, {"model_name": r["model_name"], "version": champ_version, "alias": "champion",
                         "skipped": "identical to the current champion",
                         "candidate_gate": gate_metrics(str(MODEL), ev_params, params["seed"], r["gate_opponent"]),
                         "serving": json.loads((SERVE / "manifest.json").read_text(encoding="utf-8"))})
        return

    candidate = gate_metrics(str(MODEL), ev_params, params["seed"], r["gate_opponent"])
    sprt = None
    if champ_path:
        print(f"SPRT: candidate vs champion v{champ_version} ...", flush=True)
        sprt = run_sprt(str(MODEL), champ_path, r["sprt"], params["seed"], ev_params["search_simulations"])
        print(json.dumps(sprt, indent=2), flush=True)

    with mlflow.start_run(run_id=train["mlflow_run_id"]):
        info = mlflow.onnx.log_model(onnx.load(str(MODEL)), name="model", registered_model_name=r["model_name"],
                                     save_as_external_data=False)
        mlflow.log_metrics({f"gate_candidate_{k}": v for k, v in candidate.items()})
        if sprt:
            mlflow.log_metrics(mlflow_metrics(sprt))
            mlflow.log_dict(sprt, "sprt.json")
    version = str(info.registered_model_version)

    promoted = sprt is None or sprt["result"] == "accept"
    alias = "champion" if promoted else "challenger"
    client.set_registered_model_alias(r["model_name"], alias, version)
    if promoted and champ_version:
        client.set_registered_model_alias(r["model_name"], "previous", champ_version)
    if promoted:
        write_bundle((version, MODEL), (champ_version, Path(champ_path)) if champ_path else None, r["model_name"])
    else:
        write_bundle((champ_version, Path(champ_path)), (version, MODEL), r["model_name"])

    tags = {
        "git_commit": git_commit(),
        "data_md5": file_md5("data/labelled"),
        "puzzles_md5": file_md5("data/puzzles.jsonl"),
        "net_arch": str(params["model"]["net_arch"]),
        "train_init": params["train"]["init"],
        "train_timesteps": str(train["timesteps"]),
        "puzzle_accuracy": str(ev["puzzle_accuracy"]),
        "search_puzzle_accuracy": str(ev["search_puzzle_accuracy"]),
        "promotion": "first version" if sprt is None else f"SPRT {sprt['result']} vs v{champ_version}",
        "outputs": "logits,value",
    }
    if sprt:
        tags |= version_tags(sprt, f"v{champ_version}")
    for key, m in ev["matches"].items():
        tags[f"elo_{key}"] = str(m["elo"])
    for k, v in tags.items():
        client.set_model_version_tag(r["model_name"], version, k, v)
    verdict = "first version" if sprt is None else (
        f"SPRT vs v{champ_version}: {sprt['result']} after {sprt['games']} games, "
        f"Elo {sprt['elo']} [{sprt['elo_low']}, {sprt['elo_high']}]")
    client.update_model_version(
        r["model_name"],
        version,
        description=f"Policy+value network ({params['model']['net_arch']}), pretrained on depth-5 search labels, "
        f"then KL-anchored Maskable PPO. {verdict}.",
    )

    result = {
        "model_name": r["model_name"],
        "version": version,
        "alias": alias,
        "candidate_gate": candidate,
        "previous_champion": champ_version,
        "sprt": sprt,
        "run_id": train["mlflow_run_id"],
        "serving": json.loads((SERVE / "manifest.json").read_text(encoding="utf-8")),
    }
    write_json(OUT, result)
    card = model_card.write(params, result)
    with mlflow.start_run(run_id=train["mlflow_run_id"]):
        mlflow.log_artifact(str(card))
    print(json.dumps(result, indent=2))
    print(f"model card: {card}")


if __name__ == "__main__":
    main()
