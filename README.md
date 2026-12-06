# BarahAI

Barah Goti (بارہ گوٹی, "twelve beads") is a capture game played on a 5 × 5 grid of lines,
often drawn in the dust or chalked on a floor in villages across Punjab, Sindh, Bihar and
Bengal. You may know it as Bara Tehni, 12 Guti or Baro Guti. Each side has twelve
beads, you take by jumping like in draughts, and you keep jumping if you can.

This repository has a rules engine for the game, a neural network that plays it, and the
machinery around that network: versioned data, a training pipeline, a model registry, a
statistical test that decides when a new model may replace the old one, and a server on AWS
that plays real people and keeps an eye on how the model does.

<p align="center">
  <img src="docs/screenshot.png" width="74%" alt="The web game on a laptop: Sun to move, nine beads against ten">
  <img src="docs/screenshot-mobile.png" width="21.5%" alt="The same game on a phone">
</p>

You can play it at **https://13-237-219-175.sslip.io**. The server is switched off between
demos to save money, so the link may not answer. The longer write-up lives at
https://silverumer21.github.io/12_beads_RL_mlops/, and the API is self-documented at
[/docs](https://13-237-219-175.sslip.io/docs) with live dashboards at
[/grafana](https://13-237-219-175.sslip.io/grafana).

The project started as a rewrite of an old C++/SFML version
([`SilverUmer21/twelve_beads`](https://github.com/SilverUmer21/twelve_beads)) that had too
many bugs to fix; the list is [at the end](#autopsy-of-the-legacy-c-version).

```
src/barahai/
  engine/        the rules, as bitboards; pure Python, no dependencies
  agents/        random, greedy and alpha-beta bots
  data/          dataset stages: generate games, encode, relabel, build puzzles
  rl/            features, Gymnasium environment, network, pretraining, PPO, evaluation, SPRT
  serve/         FastAPI server and the Embercourt web page
  game/          a pygame desktop client
params.yaml      every setting the pipeline reads
dvc.yaml         the pipeline (8 stages, `dvc repro`)
Dockerfile, compose.yaml, deploy/    the image and the services around it
infra/aws.yaml   the AWS setup, as one CloudFormation template
.github/workflows/   CI, Deploy, Ops, Drift check, Publish to PyPI, Docs, Diagram
tests/           93 tests, including a naive second engine to check the real one against
```

## Getting started

Clone the repository, then:

```bash
python -m venv .venv
```
```bash
.venv\Scripts\python -m pip install -e .[game,dev]
```
```bash
.venv\Scripts\python -m barahai.game
```

That opens the desktop client. `.venv\Scripts\python -m pytest` runs the tests, and
`.venv\Scripts\python scripts\arena.py random greedy alphabeta-d2 alphabeta-d4` runs a
tournament between the bots.

If you only want the engine and the Gymnasium environment, they are on PyPI:

```bash
pip install "barahai[env]"
```

```python
import gymnasium as gym
import barahai.rl  # registers barahai/BarahGoti-v0

env = gym.make("barahai/BarahGoti-v0", opponents={"alphabeta-d2": 1.0})
```

The environment needs numpy and gymnasium and nothing else. PyTorch is only imported if
you ask for a self-play opponent. The PyPI page is [`docs/pypi.md`](docs/pypi.md).

## Training the model (Phase 1)

Reinforcement learning has no dataset to download, because the agent is supposed to learn
by playing. Starting from random play is slow, though, so the project makes its own expert
data first. Two alpha-beta searchers play 10,000 games against each other and every move
they choose is recorded. The network learns to copy those moves, and that gives it a
reasonable game before any self-play starts. AlphaGo began the same way.

| Course requirement | Where it is |
|---|---|
| Raw dataset | `data/raw/games.jsonl`: 10,000 expert games, 583,601 moves |
| Processed dataset | `data/processed/{train,val}.npz`: 392,148 positions, split by game (9,000 / 1,000) so no game appears on both sides |
| Test set | `data/puzzles.jsonl`: positions from validation games where a deep search finds one clearly best move |
| Versioning | DVC tracks the datasets and the models; the remote is an S3 bucket |
| Preprocessing | A board becomes 106 numbers seen from the side to move. Each of the 201 possible single moves has a fixed id, which works like a vocabulary |
| Training | Supervised pretraining on the expert moves, then (optionally) Maskable PPO |
| Validation | Accuracy on held-out games, results against four bots, the puzzle suite |
| Repeatable runs | `dvc repro` reruns only the stages whose code, data or settings changed |
| Experiment tracking | MLflow logs parameters, metrics and artifacts for every stage |
| Model registry | MLflow registers each ONNX model as `barahai-policy` with its git commit and data hash; the `champion` alias marks the one being served |

```
generate ──► preprocess ──► relabel ──► pretrain ──► train ──► evaluate ──► register
   │                                                              ▲
   └──────► puzzles ──────────────────────────────────────────────┘
```

| Stage | What it does |
|---|---|
| `generate` | 10,000 alpha-beta games on 8 processes, with 2-8 random opening moves and 3% random moves for variety (random moves are never used as labels) |
| `preprocess` | Encodes every decision that had at least two legal moves |
| `relabel` | Re-scores 233,000 positions with a depth-5 search, so the network learns the value of every move and not only the one that was played |
| `puzzles` | Keeps the positions where one move is clearly best |
| `pretrain` | Cross-entropy on the masked policy plus MSE on the value head, with all 8 rotations and reflections of each position |
| `train` | Maskable PPO from the pretrained weights. Currently set to 0 steps, for the reason below |
| `evaluate` | A fixed opening book against each bot, colours swapped, with Elo and 95% intervals |
| `register` | Logs the model to MLflow and runs the promotion test against the champion |

### What worked and what didn't

The first version was trained on depth-3 labels and then 3M steps of PPO, and solved 62% of
the puzzles with the network alone. Two changes made most of the difference after that: labels from a deeper (depth-5) search, and showing every position in all 8 of
its symmetric forms.

PPO was the surprise. Version 2 added a KL penalty to keep PPO close to the pretrained
policy, a value-head warm-up, a zero-sum reward and harder opponents. It still came out
worse than the network it started from. Over 400 games with both sides searching,
pretraining alone beat pretraining plus PPO by 30 Elo (95% interval +15 to +44) and solved
88% of the puzzles against 77%. PPO had learned to beat the specific bots in its training
mix and lost general move quality on the way. So `train.total_timesteps` is now 0, and
version 3 is the pretrained network on its own, registered and promoted through the same
pipeline.

| | v1 | v2 (with PPO) | v3 (champion) |
|---|--:|--:|--:|
| Puzzles solved, network only (197 depth-6 puzzles) | 61.9% | 77.2% | 87.8% |
| Puzzles solved, with search | 73.6% | 84.3% | 91.9% |
| Score against alpha-beta depth 3, with search | 0.528 | 0.568 | 0.608 |

When it plays, the network guides a 100-simulation tree search. Against the bots
(200 games each, colours swapped):

| Opponent | Score | Elo difference (95% interval) |
|---|--:|--:|
| Greedy | 0.858 | +312 (+276, +354) |
| Alpha-beta depth 2 | 0.625 | +89 (+67, +111) |
| Alpha-beta depth 3 | 0.608 | +76 (+56, +96) |
| Alpha-beta depth 4 | 0.533 | +23 (+1, +45) |

Without the search, the network alone scores 0.43-0.47 against the same alpha-beta bots.
It knows which moves look good; the search is what checks them. Each version has a model
card in [`docs/model-cards`](docs/model-cards).

To rerun the pipeline:

```bash
.venv\Scripts\python -m pip install -e .[game,dev,rl]
```
```bash
.venv\Scripts\dvc pull
```
```bash
.venv\Scripts\dvc repro
```
```bash
.venv\Scripts\mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000
```

`dvc pull` needs read access to the S3 bucket. Without it, `dvc repro` builds everything
from scratch; the slow part is the depth-5 relabelling. Change a value in `params.yaml` and
only the stages that depend on it run again. `dvc metrics diff` and the MLflow UI at
http://127.0.0.1:5000 compare runs.

### When a new model may replace the champion

A few hundred games are not enough to tell a 1% improvement from luck, so comparing two
scores against a threshold lets noise make the call. The register stage runs a sequential
probability ratio test instead ([`src/barahai/rl/sprt.py`](src/barahai/rl/sprt.py)), the
same test Stockfish uses to accept changes:

* The two models play pairs of games: each opening twice, with colours swapped. Scoring per
  pair (0, ¼, ½, ¾ or 1) cancels most of the luck of the opening.
* After every 4 pairs the log-likelihood ratio is updated, for "at least 40 normalized Elo
  stronger" against "not stronger".
* The match stops at +2.89 (promote) or -2.25 (keep the champion). That is a 5% chance of
  promoting a model that isn't better and a 10% chance of missing one that is. After 300
  pairs with no decision, the champion stays.
* Games run on 8 workers, but pairs are counted in the order they were started. Counting
  them as they finish would favour short games, and long games are mostly draws.

The tests check the formulas, simulate the error rates, and make sure
a model playing itself is never promoted.

| Promotion | Games | LLR | Score | Elo (95% interval) | Valid? |
|---|--:|--:|--:|--:|---|
| v3 over v2 | 128 | 3.22 | 0.563 | +44 (+17, +70) | Yes |
| v2 over v1 | 184 | 3.09 | 0.541 | +28 (+9, +48) | No: v1 had been exported without its value head, so its search was playing blind |

When v1 got its value head back, it beat v2 by 20 Elo over 400 games, and v3 is about level
with it (+7, interval -8 to +21). The registry carries a note on version 2 saying so.
Version 3 is the champion, and version 2 runs beside it as the shadow model.

## Serving it (Phase 2)

![How the pieces fit together on AWS](docs/architecture.png)

The diagram is generated from [`docs/architecture.py`](docs/architecture.py), and a
workflow redraws it whenever that file changes.

The server is FastAPI with ONNX Runtime ([`src/barahai/serve/app.py`](src/barahai/serve/app.py));
PyTorch is not in the image. It keeps no game state. Every request carries the moves played
so far and the server replays them with the rules engine, so a restart loses nothing.

| Endpoint | What it does |
|---|---|
| `GET /` | The game |
| `POST /api/move` | The model's move, from the network alone (`policy`) or with search (`search`) |
| `POST /api/analyse` | Who is winning, for the evaluation bar, and the model's top moves |
| `POST /api/state` | Board, side to move, legal moves, result |
| `POST /api/games` | Records a finished game after replaying it to check it is legal |
| `GET /api/games/{id}` | A recorded game, for the replay viewer |
| `GET /api/leaderboard`, `GET /api/stats` | Results by player and by model version |
| `GET /api/shadow` | How often the shadow model agrees with the champion |
| `GET /api/quality` | How well each model's win estimate matched the real results (Brier score, calibration error) |
| `GET /api/health`, `GET /api/model` | Health check and the loaded model versions |
| `GET /metrics`, `GET /docs` | Prometheus metrics and the interactive API docs |

The image carries two models. The champion answers every request. The shadow model looks at
the same position after the response has gone out, so it never slows the game down, and the
server records whether the two agreed and how long each took. A new model gets compared
with the old one on real games before anyone relies on it. Results so far:
[docs/shadow-report.md](docs/shadow-report.md).

When a game is recorded, both models also rate every position in it, and those ratings are
checked against who actually won. Offline evaluation says how a model does against bots;
this says how well it reads games that real people play.

Every ONNX export is compared with the PyTorch model on 64 random inputs, and the export
fails if they disagree. A [k6 load test](docs/load-test.md) measured the server under 10 concurrent
players, and CI fails any change that makes the rules engine more than 10% slower than `main`.

### Containers and delivery

The [`Dockerfile`](Dockerfile) has two stages: dependencies are installed into a virtual
environment, and only that environment and the model are copied into a clean
`python:3.12-slim` image that runs as a non-root user. [`compose.yaml`](compose.yaml) runs
the API behind Caddy, which gets the HTTPS certificate, with Prometheus and Grafana in a
`monitoring` profile. The Grafana dashboards are provisioned from
[`deploy/grafana`](deploy/grafana).

Every push runs CI: lint, the tests, a gate that the served model still solves the puzzle
suite, the engine benchmark, and a build of the whole Compose stack that is then
smoke-tested through the proxy. `main` is protected, so changes arrive through pull
requests that pass CI.

After CI passes on `main`, the Deploy workflow waits for a person to approve it. It signs
in to AWS with GitHub's OIDC token (no stored keys), pulls the serving models from S3 with
DVC, builds the image, pushes it to ECR and tells the EC2 instance to roll it out through
SSM, so there is no SSH port open. If the new containers fail to start, or the site stops
answering after the rollout, the previous image goes back automatically.

To run the same stack locally:

```bash
.venv\Scripts\dvc pull models/serve
```
```bash
docker compose --profile monitoring up -d --build
```

Then open http://localhost, http://localhost/docs and http://localhost/grafana.

To deploy your own copy, create a stack from [`infra/aws.yaml`](infra/aws.yaml) in
CloudFormation (EC2 instance, Elastic IP with a free `sslip.io` hostname, ECR repository,
backup bucket, GitHub OIDC roles), copy its outputs into the repository variables the
workflows read (`AWS_REGION`, `AWS_DEPLOY_ROLE_ARN`, `AWS_CI_ROLE_ARN`,
`ECR_REPOSITORY_URI`, `EC2_INSTANCE_ID`, `SITE_ADDRESS`, `BACKUP_BUCKET`), and merge to
`main`.

### Keeping it running

Grafana shows move latency per model, moves per minute, the shadow agreement rate, game
results and HTTP traffic.

The games database is backed up to S3 every night and the server's disk is snapshotted
every day. Once a week the Drift check workflow takes the latest backup and compares the
positions people actually reach with the positions the model was trained on (PSI per
feature). If they have drifted apart, it opens an issue so someone can decide whether to
retrain. Retraining is left to a person on purpose: a new model still has to pass the
SPRT, CI and the deploy approval.

The Ops workflow turns the runbook into buttons: back up now, roll back to the previous
image, and two drills. In the restore drill the site was down for 18 seconds and all 16
recorded games came back. In the rollback drill a deploy of an image that does not exist
was rolled back without the site going down. Details and the recovery table are in
[docs/disaster-recovery.md](docs/disaster-recovery.md).

## The rules
<!-- --8<-- [start:rules] -->

### Board

A square of 5 × 5 points: 16 small boxes, the two long diagonals, and a diamond
joining the midpoints of the sides (the Alquerque board). Diagonal lines only pass
through the **strong points**, where `row + col` is even. These have up to 8
neighbours. The other points (**weak points**) connect only orthogonally.

```
  5  o───·───o───·───o        o strong point (diagonals)
     │ ╲ │ ╱ │ ╲ │ ╱ │        · weak point (orthogonal only)
  4  ·───o───·───o───·
     │ ╱ │ ╲ │ ╱ │ ╲ │        24 beads, centre empty:
  3  o───·───o───·───o          Turquoise: ranks 4-5 + a3, b3
     │ ╲ │ ╱ │ ╲ │ ╱ │          Carnelian: ranks 1-2 + d3, e3
  2  ·───o───·───o───·
     │ ╱ │ ╲ │ ╱ │ ╲ │
  1  o───·───o───·───o
     a   b   c   d   e
```

The web game calls the two sides Sun (carnelian) and Moon (turquoise).

### Play (the BarahAI standard ruleset)

1. **Setup.** Each player has 12 beads filling the two rows nearest them plus the
   two middle-row points on their right. Only the centre is empty.
2. **Turns.** Carnelian moves first, then turns alternate. On your turn you either
   *step* or *capture*.
3. **Step.** Move one bead along a line to an adjacent empty point, in any
   direction. There is no "forward only" rule and no promotion.
4. **Capture.** Jump over an adjacent enemy bead, along a straight line, onto the
   empty point directly beyond it. The jumped bead is removed.
5. **Chain capture.** If the jumping bead can capture again from where it lands, it
   keeps jumping in the same turn. It may change direction between jumps.
6. **Captures are mandatory.** If any capture is available you must capture, and a
   chain must be continued while it can be. When several captures are available
   you may choose any of them (the longest is not required).
7. **Winning.** You win by capturing every enemy bead, or when your opponent has no
   legal move on their turn (blocked).
8. **Draws.** The game is drawn after **40 consecutive turns without a capture**,
   when the **same position with the same side to move occurs 3 times**, or at a
   300-turn safety cap.

### Why these choices

The historical records agree on the board, the setup, single-step moves, jump
captures and the win by capturing everything. They are silent on the rest, and
modern sources disagree:

| Question | What the sources say | BarahAI default |
|---|---|---|
| Multi-jump in one turn? | Not mentioned in the 1919/1923 Punjab record; allowed by AlignIt, twelvebead.com and 12beadsgame.com | **Yes**, direction may change |
| Capture compulsory? | Mandatory in the Bead 12 app and 12beadsgame.com; optional in many house rules (AlignIt) | **Mandatory** |
| Blocked player? | AlignIt and 12beadsgame.com: a win for the opponent | **Loses** |
| Draws? | 12beadsgame.com: 1 bead each + 8 quiet moves; others: by agreement | **40 quiet turns / threefold repetition** |

Every choice is a flag in `barahai.engine.Rules`, so other variants need no code
changes:

```python
Rules(forced_capture=True, chain_capture=True, quiet_limit=40,
      repetition_limit=3, max_turns=300, first_player=0)
```

With `forced_capture=False`, captures and chain continuations become optional, and
a `STOP` action ends a chain early.

### Notation

Files `a`-`e` run left to right and ranks `1`-`5` bottom to top, from Carnelian's
side. A step is `c2-c3` and a capture chain is `a1xc3xc1xa1`.

<!-- --8<-- [end:rules] -->

## The engine
<!-- --8<-- [start:engine] -->

- **Bitboards.** A position is two 25-bit Python ints. Move generation shifts whole
  bitboards per direction against precomputed masks: about 116k actions/s in pure
  Python, single-threaded.
- **Atomic actions.** A turn is one or more actions. Each action is one step or one
  jump, encoded as `direction × 25 + from_square` (0-199), plus `STOP` = 200. Step
  and jump never share an id, because the neighbour in that direction is either
  empty or an enemy. Mid-chain, the same player simply acts again with only the
  jumping bead allowed to move. The action space is fixed at 201 ids.
- **Immutable states.** `GameState.apply(action)` returns a new state. Undo is
  popping a list, search needs no unmake logic, and states can be sent to the
  search process as they are.
- **Rules are enforced in the state.** `legal_actions()`, `action_mask()`,
  `is_legal()` and `describe()` (src, dst, captured) are the only ways to move.
  Illegal input raises `IllegalMoveError` and is never silently ignored.
- **Game records.** `GameRecord` stores the rules plus the action list as JSON and
  replays it exactly (it also validates every move on load).

### How it is verified

- **Differential testing.** [`tests/reference.py`](https://github.com/SilverUmer21/12_beads_RL_mlops/blob/main/tests/reference.py) is a
  deliberately naive 2D-grid move generator that shares no code with the engine.
  The two must agree on every legal move in over 5,000 positions from random games,
  under each of the 4 capture-rule variants.
- **Symmetry.** The rules ignore orientation, and the strong-point pattern survives
  all 8 rotations and reflections of the square. A test checks that transforming a
  position transforms its legal moves the same way.
- **Perft.** Leaf counts from the start position at depths 1-6 are pinned:
  `4, 5, 6, 12, 19, 64`. The opening is narrow because the first move must enter
  the centre, and the reply is then a forced capture.
- **Rule scenarios.** Corner-turning chains, optional `STOP`, weak points having no
  diagonals, blocked-loses, threefold repetition, quiet-turn draws, bead
  conservation, and save/load round trips.
- **Strength ladder.** 20 games per pairing, colours alternated
  (`scripts/arena.py`):

| Pairing | Score | Draws | Avg turns |
|---|:-:|--:|--:|
| random vs greedy | 0 – 20 | 0 | 35 |
| random vs alphabeta-d2 | 0 – 20 | 0 | 28 |
| random vs alphabeta-d4 | 0 – 20 | 0 | 27 |
| greedy vs alphabeta-d2 | 1 – 9 | 10 | 64 |
| greedy vs alphabeta-d4 | 0 – 11 | 9 | 60 |
| alphabeta-d2 vs alphabeta-d4 | 0 – 14 | 6 | 54 |

The ladder is ordered: each stronger bot clearly beats the one below it. Draws
show up mostly between closer opponents, where neither side can force captures.

<!-- --8<-- [end:engine] -->

## The desktop client

Before the web game there was a pygame client, and it is still here
(`python -m barahai.game`). It draws everything in code, with no image or sound files.

| Input | Action |
|---|---|
| Click a bead, then a glowing point | Move (or drag the bead there) |
| Red ring on a point / around a bead | Capture landing spot / the bead you would take |
| Pulsing brass ring | A capture is available, so one of these beads must jump |
| `N` / `U` or `Ctrl+Z` / `H` | New game / take back your last turn / hint |
| `M` / `S` / `L` / `Esc` | Sound on-off / save / load (`~/.barahai/saved_game.json`) / deselect |

You can play the computer with either colour, play a friend on the same screen, or watch
two bots. The computer has three levels: Naya plays greedily with 30% random moves, Khiladi
searches 3 turns ahead, and Ustad deepens its search for one second per move.

The look comes from Chiniot sheesham-wood furniture with brass inlay. The wood grain is
fractal noise. Carnelian (*aqeeq*) and turquoise (*feroza*) beads are shaded per pixel as
domes, and the carnelian ones let light through and throw an orange glow on the board. A
jump lifts the bead in an arc and stretches its shadow, and the win, loss and draw sounds
are plucked-string phrases in Raag Yaman, synthesised with numpy (Karplus-Strong).

Everything is drawn once per window size and cached, so a frame takes about 3.3 ms. The
search runs in a separate process. On a thread it froze the window for up to a second,
because every pygame blit releases the GIL and then has to wait for the busy search
thread to give it back.

## Autopsy of the legacy C++ version

Line numbers refer to [`twelve_beads.cpp`](https://github.com/SilverUmer21/twelve_beads/blob/main/twelve_beads.cpp).

| # | Bug | Where | Effect |
|---|---|---|---|
| 1 | The turn switches whether or not a move happened | 595, 825 | Clicking a wrong point forfeits your turn and the bot moves |
| 2 | Clicking another of your own beads counts as a move attempt | 558 | You cannot change your selection without losing the turn |
| 3 | Out-of-bounds reads and writes: `board[r-2]`, `board[r][c+2]` with no bounds checks | 107-245 | Undefined behaviour. `board[r][5]` is really `board[r+1][0]`, so beads can wrap around the edge to the next row |
| 4 | The clicked destination is ignored | 561-593 | Clicking two points away steps one; clicking next to an enemy jumps |
| 5 | No chain captures, no forced capture, no blocked or draw rules | — | A blocked position hangs the game forever |
| 6 | The bot only scans interior points (`1..3`) and misses all edge moves | 249-251 | It passes silently when only edge moves exist |
| 7 | The bot's bounds guards check the wrong index (`i>=2` where `j-2` is used) | 296 | Illegal captures across rows |
| 8 | A failed parity check inside the bot's `else if` chain skips all later options | 259-432 | Valid moves are never tried |
| 9 | The win screen calls `Sleep(30000)` on the UI thread, and its "float" animation is computed once | 465-478 | The window freezes with "Not responding" for 30 s |
| 10 | Buttons poll `isButtonPressed` every frame | 649, 869, 999 | One click saves dozens of times; clicks fall through to the next screen |
| 11 | Hover plays the click sound every frame | 665, 958 | Sound spam |
| 12 | The background texture is reloaded from disk every frame | 1173 | Constant disk IO in the menu |
| 13 | Game flags are never reset after a game | 1190-1201 | Closing a game relaunches it forever; there is no way back to the menu |
| 14 | The board is a global that is never reset | 25 | A new game starts from the finished position |
| 15 | A 500 × 500 window holding a 25 px offset plus five 100 px cells | 489, 620 | The last column draws off-screen |
| 16 | Two copy-pasted 200-line game loops; Windows-only `Sleep`, `windows.h` | 484-927 | Fixes have to be made twice; it does not build elsewhere |
| 17 | `std::thread` started only to call `music.play()` (SFML already streams on its own thread) | 1192 | Pointless thread |

## Sources

- H. C. Das-Gupta (1923), "Notes on a Type of Sedentary Game Prevalent in Many Parts of India", *J. Proc. Asiatic Society of Bengal* 19: 71-74. Punjab and Simla, 1919, via [Ludii: Bára Guti](https://ludii.games/data.php?gameId=612)
- C. Das Gupta (1935), "A Few Types of Sedentary Games from Bihar", *J. Asiatic Society of Bengal* 1: 409-418. The circular Bihar variant, via [Ludii: Bara Guti (Bihar)](https://www.ludii.games/data.php?gameId=778)
- [gamerules.com: 12 Beads](https://gamerules.com/rules/12-beads/)
- [AlignIt Games: Bara Tehni rules](https://alignitgames.com/games/bara-tehni.html)
- [12beadsgame.com](https://12beadsgame.com/)

The [project plan](docs/PROJECT_PLAN.md) has the research and decisions behind all of this.
