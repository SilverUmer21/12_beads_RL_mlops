# Shadow deployment report

How the champion (v3) and the shadow model (v2) compare on real games played on the live site.

## What shadow deployment is

The server loads two models. The **champion** answers every `POST /api/move`; its move is the
one played. The **shadow** model (here the previous champion, v2) scores the same position on
every request, silently and after the response has been sent, so it never adds latency for
the player: its move is never shown to the player. The server records whether the
shadow picked the same move (`barahai_shadow_agreement_total`) and how long each model took
(`barahai_inference_seconds`, by role). So a new model can be compared with the old one on real
traffic, with no risk to the player, before deciding which to keep.

## How the numbers were collected

1. Play at least 20 games on the live site: both colours, both model modes
   ("With search" and "Network only"). Finished games are recorded through `POST /api/games`.
2. Collect the numbers. The Prometheus counters restart with the server, but `/api/shadow`
   keeps the agreement totals in the database, so they survive restarts and redeploys:

   ```bash
   .venv\Scripts\python scripts\shadow_report.py https://<site>
   ```

   and paste its output into the Results section below.
3. Take a screenshot of the Grafana dashboard (`/grafana`) and save it as
   `docs/shadow-grafana.png`.

## Results

To fill in from `scripts/shadow_report.py` after the games are played.

<!-- Add the Grafana screenshot as docs/shadow-grafana.png, then replace this line with:
![Grafana dashboard during the games](shadow-grafana.png) -->

## Conclusion

To write once the numbers are in: keep v3 as champion or not, and why. Points to cover:

* **Agreement rate.** High agreement means v3 mostly plays like v2; where they disagree,
  the game results tell which choice was better.
* **Game results.** Human wins, model wins and draws per version.
* **Latency.** Whether both models are fast enough per move (they share the same network size).
