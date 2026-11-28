// k6 load test for the BarahAI API (issue #23).
//
// Each virtual user plays whole games the way the web page does: it starts with
// POST /api/state, then keeps asking POST /api/move for the next move (the model
// plays both sides), appending each action, until /api/state reports a result.
//
//   k6 run -e BASE_URL=https://<site> -e VUS=5 scripts/loadtest.js
//
// Settings (all optional, passed with -e NAME=value):
//   BASE_URL     default http://localhost:8000
//   VUS          virtual users, default 1
//   DURATION     default 2m
//   MODE         search | policy, default search (what the page uses)
//   SIMULATIONS  search simulations per move, default 150 (what the page uses)
//
// Thresholds: error rate below 1%, p95 latency of /api/move below 500 ms.
// k6 exits non-zero when a threshold fails.

import http from "k6/http";
import { check, fail } from "k6";

const BASE = (__ENV.BASE_URL || "http://localhost:8000").replace(/\/$/, "");
const MODE = __ENV.MODE || "search";
const SIMULATIONS = Number(__ENV.SIMULATIONS || 150);
const MAX_ACTIONS = 1500; // the server's limit per request

export const options = {
  scenarios: {
    play: {
      executor: "constant-vus",
      vus: Number(__ENV.VUS || 1),
      duration: __ENV.DURATION || "2m",
      gracefulStop: "30s",
    },
  },
  thresholds: {
    http_req_failed: ["rate<0.01"],
    "http_req_duration{name:move}": ["p(95)<500"],
  },
  summaryTrendStats: ["avg", "med", "p(90)", "p(95)", "p(99)", "max"],
};

const params = (name) => ({ headers: { "Content-Type": "application/json" }, tags: { name } });

function getState(actions) {
  const res = http.post(`${BASE}/api/state`, JSON.stringify({ actions }), params("state"));
  if (!check(res, { "state 200": (r) => r.status === 200 })) fail(`state ${res.status}`);
  return res.json();
}

export function setup() {
  const res = http.get(`${BASE}/api/health`);
  if (res.status !== 200 || res.json("status") !== "ok") fail(`${BASE} is not healthy: ${res.status} ${res.body}`);
  return { models: res.json("models") };
}

export default function () {
  const actions = [];
  let state = getState(actions);
  while (!state.result && actions.length < MAX_ACTIONS) {
    const res = http.post(
      `${BASE}/api/move`,
      JSON.stringify({ actions, mode: MODE, simulations: SIMULATIONS }),
      params("move"),
    );
    if (!check(res, { "move 200": (r) => r.status === 200 })) return; // counted as an error; start a new game
    actions.push(res.json("action"));
    state = getState(actions);
  }
}
