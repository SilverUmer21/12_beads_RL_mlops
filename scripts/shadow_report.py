"""Collect the numbers for the shadow deployment report (issue #24).

Reads ``/metrics`` and ``/api/stats`` from a running server and prints a
Markdown summary: moves per model, shadow agreement, move latency per model and
game results per champion version. Counters are totals since the server last
started, so run it after the games are played and before the next deploy.

    python scripts/shadow_report.py https://<site>
"""

from __future__ import annotations

import argparse
import json
import math
import urllib.request

from prometheus_client.parser import text_string_to_metric_families


def fetch(url: str) -> str:
    with urllib.request.urlopen(url, timeout=15) as r:
        return r.read().decode("utf-8")


def samples(metrics_text: str, name: str) -> list:
    return [s for f in text_string_to_metric_families(metrics_text) for s in f.samples if s.name == name]


def quantile(buckets: list[tuple[float, float]], q: float) -> float | None:
    """Quantile from cumulative histogram buckets [(upper bound, count)], interpolated like Prometheus."""
    buckets = sorted(buckets)
    total = buckets[-1][1] if buckets else 0
    if total == 0:
        return None
    rank = q * total
    lo_bound, lo_count = 0.0, 0.0
    for bound, count in buckets:
        if count >= rank:
            if math.isinf(bound):
                return lo_bound  # beyond the last finite bucket: report its bound
            return lo_bound + (bound - lo_bound) * (rank - lo_count) / max(count - lo_count, 1e-12)
        lo_bound, lo_count = bound, count
    return lo_bound


def build_report(metrics_text: str, stats: dict) -> str:
    out = ["## Moves", "", "| Role | Version | Mode | Moves |", "|---|---|---|--:|"]
    for s in sorted(samples(metrics_text, "barahai_moves_total"), key=lambda s: (s.labels["role"], s.labels["mode"])):
        out.append(f"| {s.labels['role']} | v{s.labels['version']} | {s.labels['mode']} | {s.value:.0f} |")

    agree = {s.labels["agree"]: s.value for s in samples(metrics_text, "barahai_shadow_agreement_total")}
    n = sum(agree.values())
    out += ["", "## Shadow agreement", ""]
    if n:
        out.append(f"The shadow model chose the champion's move in {agree.get('true', 0):.0f} of {n:.0f} "
                   f"moves: **{agree.get('true', 0) / n:.1%}** agreement.")
    else:
        out.append("No moves with a shadow model yet.")

    out += ["", "## Move latency", "", "| Role | Mode | Moves | p50 | p95 | p99 | Mean |", "|---|---|--:|--:|--:|--:|--:|"]
    hist: dict[tuple[str, str], dict] = {}
    for s in samples(metrics_text, "barahai_inference_seconds_bucket"):
        hist.setdefault((s.labels["role"], s.labels["mode"]), {"b": []})["b"].append((float(s.labels["le"]), s.value))
    for suffix in ("sum", "count"):
        for s in samples(metrics_text, f"barahai_inference_seconds_{suffix}"):
            hist.setdefault((s.labels["role"], s.labels["mode"]), {"b": []})[suffix] = s.value

    def ms(x: float | None) -> str:
        return "-" if x is None else f"{x * 1000:.1f} ms"

    for (role, mode), h in sorted(hist.items()):
        count = h.get("count", 0)
        if not count:
            continue
        mean = h.get("sum", 0) / count
        out.append(f"| {role} | {mode} | {count:.0f} | {ms(quantile(h['b'], 0.5))} | {ms(quantile(h['b'], 0.95))} "
                   f"| {ms(quantile(h['b'], 0.99))} | {ms(mean)} |")

    out += ["", "## Games (by champion version)", "", "| Version | Games | Human wins | Model wins | Draws |",
            "|---|--:|--:|--:|--:|"]
    for version, d in sorted(stats.items()):
        out.append(f"| v{version} | {d['games']} | {d['human_wins']} | {d['model_wins']} | {d['draws']} |")
    if not stats:
        out.append("| - | 0 | 0 | 0 | 0 |")
    out += ["", "Latency percentiles are estimated from the histogram buckets, as Grafana does."]
    return "\n".join(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("base_url", help="e.g. https://1-2-3-4.sslip.io or http://localhost:8000")
    args = p.parse_args()
    base = args.base_url.rstrip("/")
    print(build_report(fetch(f"{base}/metrics"), json.loads(fetch(f"{base}/api/stats"))))


if __name__ == "__main__":
    main()
