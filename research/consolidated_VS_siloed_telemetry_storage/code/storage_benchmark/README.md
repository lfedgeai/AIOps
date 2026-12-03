# Storage benchmark: ClickHouse against Thanos + Loki + Tempo

Part 2 of the study in [#45](https://github.com/lfedgeai/AIOps/issues/45): retrieval and correlation, without an agent.

One OTel Collector sends the same OTLP data to both designs. `generate.py` makes the data from a seed, injects a payment fault, and computes the expected answer of each task. `bench.py` compares every answer with that expected answer, and it stops if a store lost data. A latency counts only for a correct answer.

```bash
./run.sh 20000 10 4 45     # traces, runs per round, rounds, seed
```

Needs Docker, Python 3 with `requests`, and about 5 GB of free memory. Go runs in a container.

## Profiles

`PROFILE=<name> ./run.sh ...` changes the siloed stack only (`config/tuned/`, `docker-compose.tuned.yml`). Images, memory, cores and ClickHouse stay the same. Results go to `out/results_<traces>_s<seed>_<profile>.json`. Every setting that a profile does not change keeps Loki's or Tempo's stock value.

| Profile | Change |
|---|---|
| `default` | The setup of the results below. |
| `label` | The collector copies the log severity to a resource attribute, and Loki indexes it as a stream label. Error queries select `severity="ERROR"` streams and do not filter each line. |
| `loki1m`, `loki5m` | Loki `split_queries_by_interval` 1m or 5m (stock 1h), `querier.max_concurrent` 16 (stock 4), query parallelism doubled. |
| `tempo` | Tempo `querier.frontend_worker.parallelism` 8 (stock 2), `target_bytes_per_job` 10 MiB (stock 100 MiB), `ingester_shards` 8 (stock 3). |
| `all1m`, `all5m` | `label` + `loki1m` or `loki5m` + `tempo`. |
| `tuned` | The same as `label`: the only change that helped (see the ablation below). |

Not changed in any profile: Thanos (about 2 ms of each task), result caches (ClickHouse's query cache is off too), Loki bloom filters (see Limits), and `trace_id` as a Loki label (too many values). Tempo dedicated attribute columns would not help: the queries use `service.name` and `status`, and these are already native columns.

`./ablate.sh [traces] [runs] [rounds] [seed]` runs one session for each profile, and `python3 ablate_report.py` makes the tables.

## Tasks

| Task | Question | Siloed calls |
|---|---|---|
| `trace_context` | All spans and logs of one trace | Tempo, Loki |
| `service_window` | Spans, error spans, error logs and error ratio per service and minute | Tempo, Loki, Thanos |
| `error_drilldown` | Worst service by metric, then its error traces, then their error logs | Thanos, then Tempo, then Loki (each step needs the previous one) |
| `bulk_join` | All error spans in five minutes joined with the error logs of the same trace | Tempo, Loki |

Siloed time is recorded as backend time (HTTP) and correlation time (JSON decode and join). Python and Go use the same algorithm on the same response bodies.

## Arms

- `clickhouse`: one SQL query. `clickhouse_no_skip_index`: the same query with skip indexes (bloom filter, minmax) not used.
- `broad_seq`: Loki selects all services, calls run one after another.
- `broad_par`: the same calls; calls that do not depend on each other run concurrently (measured).
- `scoped`: Tempo first, then Loki only for the services (and, for one trace, the time range) that Tempo returned. `service_window` covers all services, so it has no scoped arm. `error_drilldown` is a chain, so it has no parallel arm. In this corpus error logs exist only for services with error spans, so a scoped Loki query loses nothing; real data can be different.

## Results (2026-11-23)

Four sessions on one laptop: two scales, two seeds, a new stack for each session. Each session has 4 rounds of 10 timed runs for each arm, after 3 warm-up runs, and the design order alternates. The design that is not measured is paused. Each design has 4 GiB in total and the same four cores. No data loss and no wrong answers in any arm.

Total time including correlation in Python, p50 in ms, seed 45 / seed 46:

| Task | Traces | ClickHouse | ClickHouse, no skip index | Siloed broad, sequential | Siloed broad, parallel | Siloed scoped |
|---|---:|---:|---:|---:|---:|---:|
| trace_context | 20k | 5.7 / 5.7 | 7.5 / 6.5 | 60.8 / 54.0 | 58.6 / 51.1 | 37.0 / 32.7 |
| service_window | 20k | 8.1 / 8.0 | 7.8 / 8.0 | 92.4 / 69.5 | 57.1 / 48.4 | – |
| error_drilldown | 20k | 15.1 / 14.8 | 15.6 / 15.5 | 79.5 / 76.5 | – | 57.9 / 53.6 |
| bulk_join | 20k | 8.5 / 7.9 | 8.9 / 7.8 | 135.1 / 125.4 | 92.2 / 79.1 | 101.4 / 95.0 |
| trace_context | 100k | 8.4 / 9.4 | 10.1 / 12.1 | 182.6 / 199.4 | 179.8 / 191.8 | 70.3 / 59.7 |
| service_window | 100k | 14.2 / 12.8 | 12.4 / 13.1 | 173.3 / 173.1 | 159.4 / 166.2 | – |
| error_drilldown | 100k | 20.6 / 23.7 | 21.1 / 23.5 | 544.0 / 549.7 | – | 332.2 / 341.5 |
| bulk_join | 100k | 15.3 / 16.6 | 15.6 / 16.8 | 555.9 / 694.0 | 360.3 / 488.3 | 478.4 / 555.4 |

20k traces = about 108,000 spans and 181,000 logs. 100k traces = about 537,000 spans and 902,000 logs. Full data, p95, and the p50 of each round are in `results/`.

What the data shows:

- ClickHouse was faster on every task. Against the best siloed arm of each task, the siloed design took 3.6 to 10.8 times as long at 20k traces and 6.3 to 29 times as long at 100k.
- The best siloed arm is not always the same: scoped for `trace_context` and `error_drilldown`, parallel for `bulk_join` and `service_window`.
- The skip indexes do not explain the difference. Without them ClickHouse was at most about 1.3 times slower (`trace_context`).
- The correlation code is a small part of the siloed time: below 3% on three tasks, and 4% to 14% on `bulk_join`. On `bulk_join` at 100k traces, Go takes 21 to 26 ms and Python 52 to 66 ms.
- The siloed responses are much larger: about 5 MB against 639 bytes for `bulk_join` at 100k traces. An agent cannot read that into its context. This is the main point to test in part 3.

These are latencies of 6 to 700 ms. They do not show an effect on MTTD or MTTR; an LLM call takes seconds. Part 3 measures that.

## Tuned siloed stack (2026-11-30)

### Ablation

20k traces, seed 45, 4 rounds of 5 runs, one session for each profile (`results/ablation/`). Best siloed arm, p50 in ms:

| Task | default | label | loki1m | loki5m | tempo | all1m | all5m |
|---|---:|---:|---:|---:|---:|---:|---:|
| trace_context | 33.5 | 33.5 | 34.5 | 32.1 | 34.4 | 36.6 | 36.0 |
| service_window | 48.2 | 37.8 | 73.2 | 45.7 | 50.9 | 39.5 | 38.3 |
| error_drilldown | 54.4 | 31.0 | 55.7 | 56.2 | 56.0 | 31.1 | 32.5 |
| bulk_join | 81.6 | 66.3 | 103.6 | 81.8 | 85.6 | 79.3 | 77.7 |

- The severity label is the only change that helped. Loki time on the error queries fell from 45–63 ms to 5–20 ms.
- A 1-minute split made Loki slower on every task (for example `trace_context` broad 52 to 80 ms): with four cores, the extra sub-queries cost more than they gain. A 5-minute split made no clear difference.
- The Tempo settings made no task faster. On `bulk_join`, Tempo time went from about 50 to 60 ms.
- With the label, Tempo takes most of the remaining siloed time on `service_window` (20k) and `bulk_join`.

### Default against tuned

Four pairs of sessions on the same day: two scales, two seeds, one `default` and one `tuned` session each, same settings as the results above (4 rounds of 10 runs). Data in `results/2026-11-30/`. No data loss and no wrong answers. Total time including correlation in Python, p50 in ms, seed 45 / seed 46:

| Task | Traces | ClickHouse | Best siloed, default | Best siloed, tuned | Default / ClickHouse | Tuned / ClickHouse |
|---|---:|---:|---:|---:|---:|---:|
| trace_context | 20k | 4.4 / 5.0 | 39.8 / 34.0 | 28.9 / 30.4 | 9.0 / 6.8 | 5.5 / 4.4 |
| trace_context | 100k | 7.5 / 7.3 | 56.2 / 66.4 | 52.2 / 53.8 | 7.5 / 9.1 | 7.5 / 7.0 |
| service_window | 20k | 8.8 / 8.2 | 58.0 / 49.1 | 37.9 / 38.4 | 6.6 / 6.0 | 4.7 / 4.7 |
| service_window | 100k | 11.7 / 11.6 | 148.8 / 162.2 | 9.9 / 11.3 | 12.8 / 14.0 | 1.0 / 1.1 |
| error_drilldown | 20k | 14.4 / 14.7 | 58.1 / 57.4 | 30.8 / 34.5 | 4.0 / 3.9 | 2.2 / 2.3 |
| error_drilldown | 100k | 19.0 / 17.9 | 313.7 / 350.9 | 142.5 / 171.0 | 16.5 / 19.6 | 7.7 / 7.8 |
| bulk_join | 20k | 8.6 / 8.2 | 85.5 / 83.6 | 66.6 / 70.8 | 10.0 / 10.2 | 7.5 / 7.1 |
| bulk_join | 100k | 13.3 / 14.2 | 379.1 / 499.3 | 316.2 / 371.6 | 28.5 / 35.2 | 23.6 / 27.5 |

The ratio uses the ClickHouse time of the same session. The ClickHouse queries are the same in both sessions; their time differed by up to 38% between the two sessions of a pair (`trace_context` at 20k, seed 46), and by 15% or less in 12 of 16 cases.

What the data shows:

- Tuning made the siloed design faster, but ClickHouse was still faster on every task except one. On the other tasks, the tuned siloed design took 2.2 to 7.5 times as long as ClickHouse at 20k traces and 7.0 to 27.5 times as long at 100k (default, all tasks: 3.9 to 10.2 and 7.5 to 35.2).
- The exception is `service_window` at 100k: about the same time as ClickHouse. The tuned Loki answers the error count per service from the error streams only (about 9 ms against 160 ms). Round 1 was still slow (163 and 186 ms), and rounds 2 to 4 took about 10 ms; the p50 shows the fast state. Tempo's metrics query took 4 ms at 100k and 36 ms at 20k, in both profiles; the cause was not found.
- `error_drilldown` gains the most where the label applies to all its Loki calls: the gap to ClickHouse halves at both scales.
- `trace_context` is faster in the 20k pair of this day, but not in the ablation, and the label does not apply to its query (all severities of one trace). Read it as noise.
- `bulk_join` stays the hardest task for the siloed design, and its response is still about 5 MB at 100k traces (about 2% larger with the label, which every stream now carries) against 639 bytes from ClickHouse. Tuning changes how fast the stores answer, not how much data an agent must read and join.

## Limits

- Synthetic data, one fault type, one node, local storage, warm caches, hot data (about 30 minutes). Thanos runs Receive and Query only: no object storage, Store Gateway, or Compactor. Metrics are few (17,280 points), so this is not a test of Thanos.
- Loki bloom filters are not measured. They are experimental, need separate containers, and in a test here the queries were answered by the ingester (`usedBloomFilters: false`, no chunks from storage), where blooms do not apply. A store-only query returned no rows, for a reason that was not found.
- The time ranges are backfilled. Tempo's `ingestion_time_range_slack` is raised to 3h, because the 2m default hides backfilled spans from time-filtered queries.
- `service_window` with sequential calls became faster during each session: from about 340 to about 170 ms after round 1 at 100k, and from about 90 to about 55 ms after 2 or 3 rounds at 20k. The parallel arm, which always runs after it, does not show this. The cause was not found. The p50 in the table mixes both states.
- The results above use mostly default settings. The tuned profile changes only the settings in Profiles, and an expert might find more. Image versions: Tempo 2.9.5 (not 3.x), Loki 3.6.22, Thanos 0.42.5, ClickHouse 26.3 (a newer 26.8 exists).
- The collector writes metric timestamps to ClickHouse with one-second precision (`DateTime`).
- At 100k traces with seed 45, Tempo reached 1,534 MiB of its 1,536 MiB limit. Two sessions on 2026-11-30 (one default, one tuned) stopped because Tempo did not answer, most likely because it was killed at the limit. The repeated sessions completed. `bench.py` now prints the container state and the OOM flag when data is not complete. The memory limits are not changed, so that the results stay comparable.
- Background load on the host: load average 3 to 7 on 16 threads.
- Ingest rate, CPU, memory and disk (part 1), and MLflow logging, are not done.

## Why not `telemetry_storage_backend`

- Its static data does not correlate. In the sampled files with full logs, 2 to 9 of more than 9,300 log trace IDs match a span, and the metrics are one snapshot for each file. Its loader also gives a whole log file one trace ID.
- The runner for the federated Victoria design is not in the repository (only its query files).
- [#40](https://github.com/lfedgeai/AIOps/pull/40) rewrites `bench_compare.py`.
