# Data and training

Barah Goti has no dataset, so the pipeline makes one, labels it with a deep search and
trains a network to copy that search. Every step is a stage of the DVC pipeline
(`dvc.yaml`), with all settings in `params.yaml`.

```
generate → preprocess → relabel → puzzles → pretrain → train → evaluate → register
```

## The data

| Stage | What it does | Result | Time |
|---|---|---|---|
| generate | 10,000 games between two alpha-beta bots searching 3 turns deep; the first 2–8 moves are random for variety | 583,601 moves, 56 turns per game on average, 58% draws | 6 min |
| preprocess | Encode each position as 106 numbers; split 90/10 **by game**, so near-identical positions never sit on both sides | train / validation sets | seconds |
| relabel | A depth-5 search scores every legal move of 194,199 training and 38,828 validation positions; a softmax over the scores gives **soft targets**, and a value target says who is winning | `data/labelled` | 5.2 h on 8 cores |
| puzzles | 197 positions where a depth-6 search finds one move at least 1.5 beads better than every other | the puzzle exam | minutes |

## The network

A multi-layer perceptron, 106 → 512 → 512 → 256, with two heads:

* **policy:** a score for each of the 201 actions; illegal ones are masked out;
* **value:** who is winning, from −1 to 1.

## Pretraining

Supervised learning from the depth-5 labels: the policy is pulled towards the soft
targets (70%) and the single best move (30%), and the value towards the value target. 40
epochs, batch 2,048, learning rate 0.002. Each batch is shown in a random one of the board's
**8 symmetries** (rotations and reflections), eight times the data for free. The best epoch
picks a teacher-best move in **86%** of validation positions. It takes about 5 minutes.

## Reinforcement learning (PPO), and why it is switched off

The `train` stage fine-tunes the network with **Maskable PPO** (Proximal Policy Optimization
that never samples a masked move) against a mix of opponents: greedy, alpha-beta at depth 2
and 3, and frozen copies of itself. Two additions keep it close to the pretrained network: a
**KL anchor** (a penalty for drifting from the pretrained move probabilities, 0.2 decaying to
0.02) and a **critic warm-up** (the value head trains alone for the first 10 updates).

Version 2 was trained this way for 1.5 million steps (39 minutes). A fair 400-game test then
compared it with the pretrained network alone:

| | Pretrained only (v3) | Pretrained + PPO (v2) |
|---|---|---|
| Head to head, both with search | **+30 Elo** (+15 to +44) | |
| Puzzles, network alone | **88%** | 77% |
| Network alone vs alpha-beta depth 3 | 0.43 | **0.51** |

PPO improved play against the bots it practised on, but lost general move quality and
played worse with search, which is how the model is served. The likely reasons: the
reward is sparse (one number at the end of a long, usually drawn game), the opponents were
fixed so it learned tricks against them, the pretrained teacher was already strong, and the
anchor weakened over training. So `train.total_timesteps` is now 0: the stage passes the
pretrained network on, and it went through evaluation and promotion like any other model.

## Search at play time

The served model plays with a network-guided search (AlphaZero-style, 100 simulations): the
policy proposes moves, the value judges positions, and the most-explored move is played.
Against alpha-beta depth 3, v3 scores 0.43 alone and **0.61** with search.

## Reproducing a model

`dvc.lock` records the MD5 fingerprint of every input and output and is committed with the
code. `git checkout <commit>` plus `dvc pull` gives the exact data and models of that commit;
`dvc repro` reruns only stages whose inputs changed. Every run is logged to MLflow.
