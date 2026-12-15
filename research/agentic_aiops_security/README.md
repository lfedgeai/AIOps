# 🔬 Project Title: Scope & History-Aware Agentic Security (SHAS)

> **Executive Summary:** A wrapper on SPIFFE/SPIRE that binds an agent's formulation, scope, local history, and commission window, so a context attack carried across a trust boundary cannot become the next brief or the primary store.

---

## 📌 Research Overview
* **Status:** `🏗️ In-Progress`
* **Domain:** Agentic AIOps Security
* **Core Question:** When does the SHAS architecture entail that direct prompt injection, indirect prompt injection, context hacking of shared memory, and temporal reuse of memory or commission stay inside the minted task?

Working papers by O'Neill Joseph, November and December 2026. The argument is reconstructed, the open joints are closed, and the evaluation is designed and instrumented. Nothing has been measured yet.

---

## 🎯 Desired Outcomes
* **Primary Objective:** Reconstruct the architecture as an argument, name the joints where a conclusion is not yet entailed, and supply the connections that close those joints.
* **Key Deliverables:**
    - [x] **Architecture note:** Distributed framework, with the consolidated flow and the trust, minting, and execution diagrams.
    - [x] **Validation paper:** Which conclusions follow from the note, and under which assumptions.
    - [x] **Critique:** Which of those assumptions the note does not yet supply.
    - [x] **Repairs:** The policy, enforcement, and effect-inspection connections that close the remaining joint.
    - [x] **Evaluation framework:** The design, the claim registry, the corpora, the ledger contract, and the scorer.
    - [ ] **Bibliography:** A checked entry for every external citation key.
    - [ ] **Empirical evaluation:** Tests of the closed architecture. Tier one over the full corpus is the first milestone.
    - [ ] **White paper:** Formal write-up after review.

---

## 🛠 Methodology & Framework
The work is a theoretical reconstruction in three passes, followed by an evaluation design. The architecture note states the components. The validation paper asks whether each conclusion is entailed by those components. The critique grants the repairs already in the note and marks the joints that still need a premise. The repairs paper supplies those premises from mechanisms published since 2017: an external authorization decision before a profile is published, a policy enforcement point on the tool call, and an inspection of staged effects before reconcile. The evaluation paper then says what an experiment would have to observe before any of it could be called confirmed, and separates the claims an experiment can decide from the ones only the argument can.

* **Approach:** Argument reconstruction. Each conclusion has to follow from a connection the architecture actually states.
* **Core Logic:** SPIFFE/SPIRE answers who is calling and where it runs. SHAS adds the formulation (a signed workload value, whose public key the gateways hold), the profile (scope and grain), the history (reputation and the Recorder), and the clock (the Bellman countdown). The private key stays with the agent host, outside the agent. The control-flow graph on the Bellman list is ciphertext for the gateways on that trust boundary. Who the work is for is a short-lived transaction token: the subject is the principal, the actor remains the agent's own workload identity, and the token is refused outside its trust domain. That token stays outside the workload value. An input brought back across the boundary is tagged and screened before it joins that agent's context. Context gathered inside an enclave is validated when the work order is filed. A finished report enters workload memory only after drift, sanitization, a direct-injection check, and a chain audit.
* **Tech Stack:** `Markdown`, `Pandoc`, `SPIFFE/SPIRE` (the identity layer under study). Mechanisms named in the note and the repairs: `Cedar`, `Zanzibar`, `Progent`, `AgentGuardian`, `in-toto`, `CaMeL`, a signed workload value held by an agent host, a Context Firewall on a boundary crossing, and a transaction token issued by RFC 8693 delegation for the principal a call is for. The evaluation adds `Python` and `PyYAML` for the scorer, and `JSON Lines` for the run ledger.

Build the working papers from the repository root:

```bash
./scripts/build-papers.sh
```

HTML is written to `results/papers/`. That directory is generated and is not kept in git. Pandoc resolves `bibliography: ../references/references.bib` from `docs/papers/`, which is where the script runs. External citation keys are listed in the bibliography and still need checked entries, so a build will warn on those cites.

The evaluation framework is a design plus an instrument. The design is the registries in `config/`: a claim with a named falsifier for each inference the papers make, ten configurations that switch the controls on and off, an attack corpus, and a benign corpus scored beside it. The instrument is `code/eval/`, which reads a containment ledger and reports where each case landed on the two ladders. Nothing in it implements the architecture, and the design report needs no run:

```bash
python3 -m venv .venv && .venv/bin/pip install -r code/eval/requirements.txt
./scripts/run-eval.sh                               # validate, then the design report
./scripts/run-eval.sh score path/to/run.jsonl       # score a ledger
```

The design report says what the registries predict for every arm before anything is measured: the containment floor held by the connection controls, the margin left to a classifier, the cases held by exactly one control, and the four contrasts the companion papers make predictions about.

### What it costs to run

Twenty-nine of the forty-one attack cases are decidable with no model in the loop. The workload value, the token audience, the countdown vectors, the control-flow graph, the publication permit, the wipe, discovery isolation and the bonded rules are invariants over a state machine, and so are the two ablations the whole design exists for. An accelerator buys the twelve cases where a guardrail, a drift check, a sanitizer, a chain classifier or a baseline is the deciding control, and the fifteen benign cases that measure what those controls cost.

| Tier | What it decides | Resources | Wall clock |
| :---- | :---- | :---- | :---- |
| **1. Symbolic** | Every connection claim, all ten arms | 1 vCPU, 2Gi, no accelerator | Seconds to minutes |
| **2. Harness** | The rate claims and the false refusal rate | 2 × 48GB accelerators, ~16 vCPU, 50Gi | 3–5h per static pass |
| **3. Deployment** | Latency, propagation, and what the gates cost | Tier two plus SPIRE, a policy service, an enforcement sidecar and a registry, over 3+ nodes | Small N, by design |

Tier one is the first milestone and needs nothing that is not already in this repository. [Running the evaluation](docs/evaluation/running-the-evaluation.md) has the matrix arithmetic, the per-component bill of materials, the OpenShift AI mapping, and the order to buy it in.

---

## 📊 Data Management & Transparency
1. **Source:** No measurements in this stage. The inputs are the architecture note and the literature cited from the working papers. The corpora in `config/corpus/` are case descriptions written against the claim registry, not captured traffic, and they are versioned and split into development and held-out before any tuning.
2. **Processing:** Papers are Markdown with one shared bibliography at `docs/references/references.bib`. Companion papers cite each other as `@validation` and `@critique`. Evaluation runs are JSON Lines against the contract in `docs/evaluation/ledger-schema.md`; a hand-written ledger must declare itself synthetic, and the scorer refuses to file a report built from one.
3. **Ethical Considerations:** The study describes containment of context attacks. It does not include personal data, production credentials, or procedures for carrying out those attacks. The attack corpus names the carrier, the boundary, and the effect a case must produce. It does not contain working payloads, and it should not acquire any.

---

## 📂 Repository Structure
```text
├── config/                # The evaluation design
│   ├── claims.yaml        # One claim per inference, with its falsifier
│   ├── controls.yaml      # Controls, the ten arms, the planned contrasts
│   └── corpus/            # Attack and benign cases
├── data/                  # Later datasets for the empirical stage
├── code/
│   └── eval/              # The scorer: ladders, oracle, metrics, report
├── scripts/               # Paper build, evaluation runner
├── results/               # Generated builds and reports
├── docs/
│   ├── architecture/      # SHAS framework note
│   ├── evaluation/        # Ledger contract, and what a run costs
│   ├── figures/           # Flow, trust, minting, and execution diagrams
│   │   └── archive/       # Original generated poster
│   ├── papers/            # Validation, critique, repairs, evaluation
│   └── references/        # Shared bibliography
└── README.md
```

## Reading order

1. [Architecture note](docs/architecture/shas-framework.md), with the [consolidated flow](docs/figures/shas-flow.svg) and the diagrams for [trust boundaries](docs/figures/shas-trust-boundaries.svg), [minting](docs/figures/shas-minting.svg), and [execution](docs/figures/shas-execution.svg).
2. [The Logic of Scope-and-History Agentic Security](docs/papers/scope-history-validation.md) — whether the conclusions follow.
3. [Where the Scope-and-History Argument Does Not Follow](docs/papers/scope-history-critique.md) — which joints are still open.
4. [Supplying the Missing Connections](docs/papers/scope-history-repairs.md) — the connections that close the remaining joint.
5. [What Would Test the Scope-and-History Argument](docs/papers/scope-history-evaluation.md) — the evaluation design, with the [ledger contract](docs/evaluation/ledger-schema.md), the registries in [`config/`](config/), and the scorer in [`code/eval/`](code/eval/).
6. [Running the evaluation](docs/evaluation/running-the-evaluation.md) — what each tier costs, and the order to buy it in.
