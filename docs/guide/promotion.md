# Evaluation and promotion

## Fair evaluation

The `evaluate` stage plays the candidate against random, greedy and alpha-beta at depth 2, 3
and 4, both with the network alone and with search.

* An **opening book** of 100 fixed openings, each played twice with colours swapped, so luck
  and the first-move advantage cancel out.
* Results as **Elo with a 95% interval** (+100 Elo means scoring about 64%).
* The **puzzle suite**: 197 positions with one clearly best move, never used in training.

Version 3 with search: alpha-beta depth 3 **+76 Elo** (+56 to +96), depth 4 **+23 Elo**
(+1 to +45); puzzles 88% alone, 92% with search.

## The registry

MLflow keeps every registered version with its metrics and tags. Aliases point at versions:
`champion` is served, `previous` is the one before. Promotion moves the `champion` alias.

## Promotion by SPRT

The `register` stage decides promotion with a sequential probability ratio test:

1. The candidate plays the champion in **pairs** of games: same opening, colours swapped.
2. H0: it is not stronger (0 normalized Elo). H1: it is at least 40 normalized Elo stronger
   (about +25 Elo at our draw rate).
3. After every 4 pairs the log-likelihood ratio (LLR) is compared with the bounds set by the
   error rates (α = 5% false promotion, β = 10% missed improvement): above **+2.89** accept,
   below **−2.25** reject.
4. No decision after 300 pairs: the champion stays.

The test stops as soon as the evidence is clear, so a much stronger model is promoted in
about a hundred games, and the error rates hold (the test suite checks them by simulation).

**v3 against v2:** accepted after 64 pairs (128 games), LLR 3.22, score 56%, **+44 Elo**
(+17 to +70), likelihood of superiority 99.95%.

## Every gate before players see a model

| # | Gate | Where | Rule |
|---|---|---|---|
| 1 | ONNX parity | pipeline | ONNX and PyTorch outputs equal within 1e-4 on 64 positions |
| 2 | Not a duplicate | register | file hash differs from the champion |
| 3 | SPRT | register | proven stronger than the champion |
| 4 | Model gate | CI | every bundle model loads; the champion is the registered version; puzzles ≥ 70% and within 1 point of the recorded score |
| 5 | Container smoke test | CI | the image builds, starts and answers through the proxy |
| 6 | Approval | Deploy | a person approves the `production` environment |
| 7 | Live health check | Deploy | the site answers, otherwise it is rolled back |
| 8 | Shadow, calibration, drift | production | the model keeps being checked on real games |

## A promotion that was wrong

Version 2 was first promoted over version 1, but v1 had been exported without its value
head, so its search was handicapped. In a fair rematch v1 was stronger. The README and v2's
registry tags mark that promotion as invalid. Version 3 against v1, fairly: +7 Elo (−8 to +21).
