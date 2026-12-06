# BarahAI

Barah Goti (بارہ گوٹی, "twelve beads") is the village board game of Punjab, Sindh, Bihar
and Bengal. BarahAI rebuilds it in Python, trains a neural network to play it, and serves
that network on a public website with a full MLOps stack.

[Play against the model](https://13-237-219-175.sslip.io){ .md-button .md-button--primary }
[Source code](https://github.com/SilverUmer21/12_beads_RL_mlops){ .md-button }

<p align="center">
  <img src="screenshot.png" width="74%" alt="The web game on a laptop: Sun to move, nine beads against ten">
  <img src="screenshot-mobile.png" width="21.5%" alt="The same game on a phone">
</p>

## What is in the project

| Part | What it is | Read more |
|---|---|---|
| Rules engine | Fast, tested, pure Python; bots from random to alpha-beta search | [Rules](guide/rules.md), [Engine](guide/engine.md) |
| Python package | `pip install barahai`: engine, bots and a Gymnasium environment | [Package](guide/package.md) |
| The model | A policy-value network trained on depth-5 search labels, played with network-guided search | [Training](guide/training.md) |
| Promotion | Fair evaluation and a sequential probability ratio test (SPRT) | [Promotion](guide/promotion.md) |
| Serving | FastAPI + ONNX Runtime, champion and shadow model, calibration on real games | [Serving](guide/serving.md) |
| Delivery | GitHub Actions CI/CD, Docker, AWS defined in CloudFormation | [CI/CD and AWS](guide/cicd.md) |
| Operations | Prometheus and Grafana, drift checks, backups, automatic rollback | [Monitoring](guide/monitoring.md), [Recovery](disaster-recovery.md) |

## Current model

**Version 3** is the champion: the pretrained network, without the PPO fine-tuning step,
which a fair test showed made the model weaker. It beat version 2 in the promotion test by
**+44 Elo** (95% interval +17 to +70) after 128 games, and solves **88%** of the puzzle suite
alone and **92%** with search. Version 2 runs beside it as the shadow model.
See the [model card](model-cards/v3.md).
