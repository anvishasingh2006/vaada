# Vaada (वादा) — promise-date engine for home bakers

Status: **backend core built and verified locally. Not yet built: API/Lambda layer, DynamoDB store,
SAM template, React frontend, Step Functions/EventBridge, AWS deployment.** Nothing here has been
run against AWS or GitHub. See "Status" below before relying on anything.

## Run (Python 3.10+, standard library only)
    cd backend
    python -m unittest discover -s tests     # 76 tests
    python demo.py                           # end-to-end local demo (extraction step uses an offline stand-in model)

## What exists (backend/vaada)
| Module | Purpose |
|---|---|
| `models.py`, `timeutil.py` | strict validation; integer-minute times; kitchen shifts at a fixed UTC offset |
| `resources.py`, `planner.py` | interval timelines; EDD scheduler with oven batching + look-ahead; `validate_plan` invariant checker run on every plan |
| `montecarlo.py` | lognormal duration replay, Wilson intervals, downtime + overtime handling |
| `promise.py` | ACCEPT / COUNTER_OFFER / DECLINE (lower confidence bound must reach target; impact check on existing promises) |
| `replan.py` | oven/resource outage recovery: minimal-change vs full-EDD, best of two by (late orders, moved tasks, lateness) |
| `sheets.py` | Gantt-ready timeline + morning prep sheet |
| `extraction.py` | chat -> orders via an LLM client; schema validation, literal-evidence checks, injection fencing, human `confirm()`; `BedrockClient` (Converse API + Guardrails) |
| `store.py`, `service.py` | optimistic-concurrency commit (version check, idempotent request ids); in-memory store |
| `benchmark.py` | FIFO vs Greedy vs Vaada on synthetic rush days — **SIMULATION**, labelled in its output |

## Verification actually performed (in the build sandbox)
* 76 unit/property/concurrency tests pass.
* 18 deliberately injected defects (double booking, ignored freshness, missing version check, ignored downtime, …) were each caught by the suite (18/18). Three initial survivors exposed test gaps, which were fixed by adding tests, not by changing code.
* Concurrency: 14 threads racing for one kitchen produce a valid plan, one version bump per commit.

## Model assumptions (all stated, none validated against real bakers)
* Uniform ovens (same tray count); durations independent lognormal, sigmas in `models.DEFAULT_SIGMA` are **guesses**.
* Tasks start no earlier than planned; shifts are soft in Monte Carlo (overrun counted as overtime); downtime restarts a task.
* Interrupted tasks restart from scratch. Fixed UTC offset, no DST.
* Benchmark: synthetic orders; counter-offers within 6h are accepted by customers with probability 0.7 (assumption; Greedy/FIFO never counter, which favours Vaada on revenue).

## Known gaps / limitations
* **Not implemented:** order cancellation, OR-Tools CP-SAT optimality oracle (no network to install it), calibration/reliability plot on real data, P1/P2 features, all AWS pieces and the UI.
* The impact check on existing promises almost never changes a decision at the default tolerance (0 of ~900 random scenarios); it is tested with a strict tolerance.
* Look-ahead cuts oven runs ~7% on pressured days but produced 2 more nominally late orders in 120 plans (3 vs 1): a trade-off, not a free win.
* `BedrockClient` request shape is tested against a fake client only; real Bedrock behaviour (model ids, regions, guardrail wiring) is unverified.

## Results (SIMULATION; `docs/benchmark_results.json`; 10 rush days x 41 orders x 40 sampled worlds)
Pressured (due windows x0.45): FIFO accepts all 41 but only 65% on time; Greedy 35.1 accepted, 98.5% on time, revenue 57.1k;
Vaada 37.2 accepted, 99.7% on time, revenue 61.8k. Paired over the same days, Vaada-Greedy revenue is +4.6k (se 1.0k, higher on 9/10 days).

## Hackathon rules reminder
Create the GitHub repo **after the event clock opened** and commit from your own machine so history matches the dates; list AI coding tools in the writeup; label simulations everywhere; show AWS in the demo video.
