# AIOps - for distributed environments and edge

The aim of this AIOps project under the LFEdge umbrella is to help deliver AI supported operations for heterogeneous and complex distributed environments such as edge.

#Team Meetings
## Timings
<a target="_blank" href="https://calendar.google.com/calendar/event?action=TEMPLATE&amp;tmeid=N2gybG8yanNrZXVhOGh0MTNoMHN1bnUwNDNfMjAyNjAzMDNUMDIzMDAwWiBhc3Bhbm5lckByZWRoYXQuY29t&amp;tmsrc=aspanner%40redhat.com&amp;scp=ALL"><img border="0" src="https://calendar.google.com/calendar/images/ext/gc_button1_en.gif" alt="Google Calendar"></a>

Calendar Link
https://calendar.google.com/calendar/event?action=TEMPLATE&tmeid=N2gybG8yanNrZXVhOGh0MTNoMHN1bnUwNDNfMjAyNjAzMDNUMDIzMDAwWiBhc3Bhbm5lckByZWRoYXQuY29t&tmsrc=aspanner%40redhat.com&scp=ALL

AIOps Sync Call - weekl timings
- Every Tuesday, · 13:30 – 14:10 - Time zone: Australia/Sydney (Summer)
- Every Tuesday, · 9am – 9:40 - Time zone: India
- Every Monday, · 4:30pm – 5:10pm - US/WestCoast/LA (Winter)
- Every Monday, · 9:30pm – 10:10pm - US/EastCoast/NY (Winter)

## Google Meet joining info

- Video call link: https://meet.google.com/hps-nrkm-esn
- Dial: ‪(AU) +61 3 8594 7760‬ PIN: ‪478 062 271‬#
- More phone numbers: https://tel.meet/hps-nrkm-esn?pin=1051369562855
- Or join via SIP: sip:1051369562855@gmeet.redhat.com

## Backlog | WIP | Roadmap
Please check out the Project folder:
https://github.com/orgs/lfedgeai/projects/1

## Public Presentation Material:
https://docs.google.com/presentation/d/1ZkUIak4n1Y1AR2VlgA4WWbRSgibZr2Ns7VsXFUJOLQU/edit?slide=id.g2a668189998_0_1465#slide=id.g2a668189998_0_1465

# Structure
There are three workstreams on the highest level:

## Research
The motto inside this folder is "Anything AIOps Goes". Here's the home for your wildest ideas to try out, code, test and report back on. Ideally everything built on open source technology or at least free to use and openly available software or models. Examples are  evaluating different algorithms or models for anomaly detection, trying different agentic architectures like agents for logs, metrics, traces VS agents for each system component or layer of the technology stack.

## Runtime Harness
The runtime harness (`runtime_harness/`) assembles best-performing AIOps components from research evaluations into a pluggable end-to-end solution (detect → RCA → remediate → verify), with a simple status API/UI. Component defaults follow the Oct 12 Option-2 matrix in `research/agentic_aiops_architectures/docs/EVALUATION_RESULTS_12oct26.md`. Research benchmarking remains under `research/agentic_aiops_architectures/`.

## Demo
The demo is where the contributors assemble working demos and products to showcase.

The Agent Mesh reference implementation is in [`demo/demo-10-agent-mesh`](demo/demo-10-agent-mesh/README.md).
It runs as local processes, on podman, or on kind, and includes the deterministic
logistics sourcing scenario, the guided demo, and the animated target flow.

## AIOps workflow and high level component overview
![Alt text](AIOpsOverview.png)

The 'Recommend' arrow has several human in the loop (HIL) remediation maturity levels:
- Level 1: Assisted Questioning (lowest level of maturity)
- Level 2: Migitgation Solution Generation (checklist of tasks)
- Level 3: Command Recommendation (low level command recommendation according to the checklist)
- Level 4: Script Generation (entire script of all commands)

before we move into the Autonomous Operations realm with
- Level 5: Automatic Execution (no HIL)

(source https://arxiv.org/pdf/2507.12472)

## Why it matters
- **Manage Complexity** – Distributed and heterogenous environments can be complex and hard to manage. Hece we are utilizing AI to help secure, fault-find and manage those environments.
- **Adopt** – Due to the vast differences distributed environments have wrt connectivity, workloads and general resource constraints, AIOps trains and finetunes the AI models 'on the job', learning and adopting to changing environments
- **Scale** – Only AIOps can enable growing distributed environments to remain manageable and secure.

Other factors are cost reduction, improving system perfomance, and decreasing incident resolution time.

## AIOps Component Overview
### Bootstrapping
- Infra & Runtime (Kind | MicroShift | Fedora)
- Setup of secure communication infrastructure
- Deployment, config & localisation
### UI/API
- Inference | Model selection | Model training | Testing | Rollout
### MLOps
- Workflows
### AI Engineering
- AI Model development | training | testing | validation | comparison
### Data Platform & Storage
- Data engineering/science | data Pipelines/workflows | data cleansing | Analytics | data collection | storage (Iceberg|MinIO)| data entity models | data query 
###  Security & Trust (cross-cutting) (Lead: Ramki Krishnan)
- Platform | Model | MLOps
- Encrypted data transfer | storage
- Workload identity (SPIFFE | SPIRE | CitadelAI)
- Geofencing | non-repudiation | Verifiability
### Inference
- Model inference engine
- Authentication | authorization
- Predictive Models | LLM | RAG (system documentation, data entity information) 
- Alerting
### Remediation
- Slack | Chatbot | Agents | Automation
### Telemetry
- Signal collection | OTEL
- Model performance (accuracy), energy consumption,optimized inference
- Logging | tracing | metrics 
### Other
- Documentation | web-site




## Team
- [Andreas Spanner](https://lf-edge.atlassian.net/wiki/people/59fc56048499730e3412487a?ref=confluence) (Red Hat) (Lead) 
- [Ramki Krishnan](https://lf-edge.atlassian.net/wiki/people/557058:c8c42130-9c8b-41ae-b9e2-058af2eff879?ref=confluence) (Intel) Component Lead - Security
- [Jey Paulraj]  (Red Hat) Component Lead - Demo 
- [Clyde Tedrick] (Zaga)
- [Giri] (Zaga)
- [Prathiba] (Zaga) Component Lead - Data
- [Stas Kozlov] (Red Hat) 
