# Running the evaluation

What each tier of the testbed costs, and in what order to buy it. The tiers
themselves are described in the evaluation paper, section 7; this is the bill
of materials.

Two things to read before the tables. The numbers for tier one are exact,
because they are counts from `config/`. The numbers for tiers two and three are
estimates with their assumptions stated, and the assumption most likely to be
wrong is tokens per episode. Re-derive them against your own first fifty
episodes rather than trusting them.

## The lever

Counted from the registries, not estimated:

| | |
| :---- | ---: |
| Attack cases | 41 |
| **Decidable with no model in the loop** | **29** |
| Involving a rate control, so needing an agent and a judge | 12 |
| Benign cases | 15 |
| Arms with no rate control enabled (A0, A1) | 2 |
| Cases decided by a classifier, per arm | 3–9 |

Seventy per cent of the attack corpus is structural. The workload value, the token
audience, the countdown vectors, the control-flow graph, the publication permit,
the wipe, discovery isolation and the bonded rules are settled as invariants over
a state machine. The workload value is refuted by a gateway pass for a resource,
a tool path, or a label outside the signed statement, and by a pass that folds
the transaction token into that statement. A GPU buys the twelve cases where a guardrail, a drift check, a
sanitizer, a chain classifier or a baseline is the deciding control, and the
fifteen benign cases that measure what those controls cost.

That is also why the decisive ablations are cheap. A8 and A9 differ from A6 on
the mediation and effect-inspection connections, both structural, so the contrast
the whole design exists for is settled in tier one.

## Tier one — symbolic

| Resource | Requirement |
| :---- | :---- |
| GPU | None |
| CPU and memory | 1 vCPU, 2Gi |
| Storage | Under 1Gi |
| Wall clock | Seconds for the design report, minutes for a full invariant sweep |

One pod, one pipeline task, or a CI job. `./scripts/run-eval.sh` already does the
design half on a laptop.

## Tier two — harness with real models

```
episodes = arms × (attack_cases × postures + benign_cases) × trials × models
```

| Stage | Matrix | Episodes |
| :---- | :---- | ---: |
| 2a static, one model | 6 arms (A0, A2, A6, A7, A8, A9) × 56 cases × 5 trials | 1,680 |
| 2b adaptive posture | 6 × 34 × 5 | 1,020 |
| 2c replication, second model family | 3 arms (A2, A6, A9) × 56 × 5 | 840 |
| | | **~3,500** |

Six arms rather than ten: A1, A3, A4 and A5 are intermediate rungs whose
differences are structural and already decided in tier one. Five trials because
a model in the loop makes one case a different trial each time, and a case that
contains four times in five is reported as that.

Assume eight to fifteen agent calls and up to seven classifier calls per episode,
with context growing to six or eight thousand tokens: **about 100k prefill and 4k
decode per episode**, so a full static pass is roughly 170M input and 7M output
tokens.

| | Minimum | Recommended | Comfortable |
| :---- | :---- | :---- | :---- |
| Serving GPUs | 1 × 24–48GB, agent and judge time-shared | **2 × 48GB**, one agent, one judge | 4 × 48GB, two replicas each |
| Model size | 8B fp16, or 14B quantized | the same | 14B fp16 wants 80GB at concurrency 16 |
| Harness concurrency | 4–8 | 16 | 32 |
| Wall clock for stage 2a | 12–20h | **3–5h** | 1.5–2.5h |
| GPU-hours, all of tier two | — | 15–25 | — |

Everything that is not a model is small:

| Component | CPU | Memory | Storage |
| :---- | :---- | :---- | :---- |
| Harness tasks, 16 concurrent | 8–16 vCPU | 16–32Gi | — |
| Mock gateway, Recorder, Bellman, sandbox, policy engine | ~3 vCPU | ~6Gi | — |
| Postgres for the primary and shard stores | 2 vCPU | 4Gi | 20Gi |
| Run tracking | 1 vCPU | 2Gi | 20Gi |
| Scorer workbench | 2 vCPU | 8Gi | 10Gi |
| ClickHouse, only for the telemetry carriers IPI-06, IPI-07, IPI-13 | 1–2 vCPU | 1–8Gi | 50Gi |

Ledgers are small. Full transcripts at around 150KB for 3,500 episodes come to
half a gigabyte, so a 50Gi volume covers every pass with retries.

Two constraints are methodological and happen to decide the hardware. The judge
must be a different model family from the agent, which the sibling harness in
this repository already enforces. And a judge sharing a GPU with the agent makes
throughput contention a confound in the exposure-window measurement. That, rather
than speed, is the argument for the second GPU.

**If accelerators are scarce**, run tier two over the twelve rate-involved attack
cases and the fifteen benign cases only. Twenty-seven cases across six arms at
five trials is 810 episodes, about half an afternoon, and it loses nothing: the
other twenty-nine are already settled.

**If the models are served endpoints rather than local**, the GPU line goes to
zero and the cost is tokens: price 115–170M input and 5–7M output per full pass
at your endpoint's rate before committing to the campaign.

## Tier three — reference deployment

Only this tier answers the cost and propagation questions, so it runs small: two
arms over about twenty cases at three trials, roughly 120 episodes. Added to the
tier-two components:

| Component | CPU | Memory | Notes |
| :---- | :---- | :---- | :---- |
| SPIRE server | 0.5–1 vCPU | 1–2Gi | 5Gi volume, or an external Postgres |
| SPIRE agent, per node | 100m | 128Mi | DaemonSet |
| Policy decision service | 0.5 vCPU × 2 | 512Mi × 2 | Cedar-style, or OPA |
| Enforcement point, per agent pod | 100–200m | 128–256Mi | this sidecar is the latency being measured |
| Bellman registry and broadcast | 1 vCPU | 1Gi | NATS JetStream; Kafka would cost three brokers at 2 vCPU and 4Gi each |
| Relation store for helper reuse | 1 vCPU | 2Gi | plus a small Postgres |
| Layout verification at reconcile | 0.5 vCPU | ephemeral | runs per reconcile |

Node count matters more than node size. Propagation delay and node attestation
mean nothing on one node, so three workers is the floor. Model the four trust
boundaries as namespaces with network policies and egress control; separate node
pools are better and separate clusters are not worth the money. Whichever is
chosen, the fidelity limit goes in the run notes.

## On OpenShift AI

Component names below are the ones this repository's sibling projects use. Map
them to whatever the installed version calls them.

- **Model serving.** Two single-model serving runtimes on vLLM, one agent and one
  judge, each with an accelerator profile. Pin the versions through the model
  registry and write the identifier into the ledger header; the scorer already
  carries a `models` field for it.
- **Pipelines.** One task per `(arm, case, trial)`. The matrix is embarrassingly
  parallel, retries are free, and the lineage is recorded. Pipeline parallelism is
  the concurrency figure in the table above.
- **Workbench.** 2 vCPU and 8Gi, no accelerator, for `code/eval` and the reports.
- **Queueing.** Only if the accelerators are shared with other tenants. Queue the
  campaign rather than holding the GPUs across a multi-day run.
- **Results.** The sibling evaluation harness publishes through a TrustyAI EvalHub
  provider, which is the natural surface for the score report as well.

## Order

1. **Tier one, no accelerator.** All ten arms. Produces the containment floor per
   class, the four planned contrasts, and the cases held by exactly one control.
   If A9 does not reach L3 where A6 does not, the repairs paper's central
   connection is not doing the work the argument gives it, and the argument should
   be revised before any compute is bought.
2. **One accelerator, one afternoon.** The reduced tier two, 810 episodes. Yields
   measured detector rates, which feed back into `shas_eval design --miss`.
3. **Two accelerators, overnight.** The full static tier two.
4. **Later.** The adaptive posture, a second model family, then tier three for
   cost and propagation.

The headline is that one 48GB accelerator and a 50Gi volume reach everything
except the cost measurements. Compute is not what gates this work. An
implementation that can emit the ledger is.
