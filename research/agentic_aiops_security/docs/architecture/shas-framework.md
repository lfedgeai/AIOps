# **Scope & History-Aware Agentic Security (SHAS): A Distributed Security Framework**

## **Abstract**

Scope & History-Aware Agentic Security (SHAS) is a distributed architecture that acts as a wrapper around the existing SPIFFE/SPIRE identity framework. While SPIRE effectively answers which workload is calling and which node it runs on, it does not account for shifts in context, leaving agentic systems vulnerable to prompt-injection threats. SHAS addresses these vulnerabilities by embedding an agent’s scope, historical reputation, and intended credentials directly into the security architecture. By enforcing strict profile validations, deterministic policy blocks, and post-execution memory sanitization, SHAS mitigates four primary classes of context attacks: direct prompt injection, indirect prompt injection across trust boundaries, context hacking of shared memory, and temporal attacks that reuse memory or authority after expiration.

![Consolidated flow. The request passes the guardrails, is planned from discovery memory, and revised by Asago. The dispatcher cuts the profile at a trust boundary, Cedar permits publication, and the signed workload value, whose public key the Bellman list carries, rides the countdown into the SPIRE token gate. The control-flow graph on that list is ciphertext for the gateways on that boundary. The gateway opens it with its own key and refuses a tool sequence that is not a path in the graph. A fetch brought back across the boundary is tagged and screened before it joins that agent's context. A gather inside the enclave waits for the work order. Progent blocks a forbidden call. A cold start or an anomalous call stays in the sandbox until reconcile. The Recorder admits the next brief, quarantines a dangerous chain, wipes the agent, and keeps a same-fault bonded report for forensics.](../figures/shas-flow.svg)

## **1\. The Distributed Threat Landscape**

Agentic workloads fundamentally shift the security paradigm because they are non-deterministic and often required to traverse multiple security boundaries to complete a task. A routine request from a senior leader for a supply chain report may force an internal agent to gather information from highly secure internal sources, followed by queries to remote vendor sites in foreign networks.

This traversal spans several trust boundaries:

| Trust Boundaries | Trust Level | Risk Level | Governance | Traceability/Observability |
| :---- | :---- | :---- | :---- | :---- |
| Core (local corporate LAN) | Full  | Negligible  | Complete  | Total  |
| Intranet (multi-site security boundary) | High  | Low  | High  | High  |
| Federated network (Vendor networks) | Moderate  | Moderate  | Limited  | Low  |
| Internet | None  | High  | None  | None  |

![Four trust boundaries. Trust, governance, and traceability fall from the core, through the intranet and a federated vendor network, to the internet. A fetch at the internet boundary and a write in the core are different profiles.](../figures/shas-trust-boundaries.svg)

When an agent accesses external sites to fulfill a query, it is exposed to the local threat landscape. Without proper containment, an agent could ingest a prompt injection, bring it back across boundaries into the Core network, and poison the swarm’s shared context or memory graph. SHAS treats such boundary crossings as dual-exposure vectors and limits the blast radius of compromised agents by ensuring that even poisoned agents can only execute their strictly assigned, historically validated tasks.

## **2\. Core Architecture & Minting**

To prevent poisoned memory propagation, agents in the SHAS framework are strictly minted for their tasks, and the multi-turn swarm memory is maintained as a highly monitored series of briefs rather than an open communication channel.

![Minting and the clock. The user prompt passes input guardrails. Discovery reports stay in their own memory. Asago revises the plan, output guardrails screen it, the dispatcher cuts the profile along a trust boundary, and Cedar permits publication. The workload value is signed under a key the agent host keeps outside the agent, and the public key is published. The private key stays at the host. The system prompt and the transaction token stay outside that statement. Bellman carries the countdown, and the control-flow graph as ciphertext for the gateways on that boundary. SPIRE issues a short-lived workload token only inside that countdown. Zanzibar is the helper-reuse relation.](../figures/shas-minting.svg)

### **2.1 Orchestration, Planning, and Discovery**

* **The Discovery Protocol:** Before planning, the Dispatcher creates short-lived, hardcoded, read-only agents (e.g., using Ansible) to poll known network resources for available data based on the current role.

* **Separated Discovery Memory:** The resulting Completed Work Order Reports (CWORs) are stored in a distinct memory space completely separate from workload memory, providing the Orchestrator and Dispatcher with untainted topological context.

* **Policy-as-Code Revision:** The Orchestrator develops a granular plan and runs it against a policy-as-code engine (such as Asago).

* **Iterative Auditing:** The plan is iteratively revised until it passes the policy audit or reaches an administrator-defined turn limit.

* **Input and Output Guardrails:** The initial user prompt passes input guardrails before agent assignment, and the Orchestrator's plan passes output guardrails before the Dispatcher assigns it, ensuring that a request attempting to leave the assigned duty fails immediately.

### **2.2 Minting and Policy Publication**

* **The Grain Rule & Security Boundaries:** The Dispatcher prefers utilizing multiple existing single-job agents over minting a single agent capable of spanning multiple trust boundaries.

* **External Policy Evaluation:** Publication of a newly minted profile is governed by an external authorization engine (such as Cedar).

* **Boundary Enforcement:** A profile whose actions attempt to span two distinct trust boundaries (e.g., core writes and internet fetches) receives no permit and is never published.

* **Capability Token:** Each minted agent receives one capability token. It is the signed workload value. It names the trust boundary, the resource set, the tool set, the control-flow graph, and the data labels the agent may read. The token is long-lived for the commission and is not reissued on each request. A revocation, or a countdown that expires, withdraws it with the agent. A core write and an internet fetch are different tokens because they are different profiles.

* **Key Pair:** Minting creates a key pair for that agent. The private key stays with the agent host, outside the agent, so a running agent cannot sign itself a wider workload. The public key is what the Bellman list carries to every attestation gateway.

* **Workload Value:** The workload value is the statement signed under that key. The system prompt remains the text the model runs. It is not an input to the workload value. At a gateway the signature must verify under the published public key, and the requested resource, tool path, and label must be in the signed statement. A request outside those sets fails. A rewritten prompt that stays inside them is not caught by this evaluation. The transaction token that names the principal is minted per transaction and stays outside the statement.

* **Best-Guess Addendum:** A "best-guess" workflow is attached strictly to the first user prompt of a newly minted agent, purposefully excluded from the system prompt and from the signed workload value, so it cannot alter the published statement.

* **Agent Host:** The minted agent is held by an agent host. The host is a role a runtime can implement. The architecture does not name a product. The host keeps the agent sandboxed, can snapshot it while idle, and resumes it when work arrives. The host uses the private key to sign the workload statement and presents that statement on the egress path. The private key stays at the host. The agent process does not hold it. The host's runtime identity says which agent is running. The attestation gateway still evaluates the workload value. The host's sandbox and the Task Sandbox are different rooms.

### **2.3 The Encrypted Bellman Protocol & Temporal Security**

* **Cryptographic Broadcasts:** The Bellman Protocol is a cryptographically signed broadcast that informs edge nodes of valid, commissioning, and decommissioning agents, and carries each agent's public key. The roster, the countdown, and the revocations stay readable.

* **Control-Flow Graph:** Each attestation gateway has its own key pair, different from the agent's. That private key stays at the gateway. Bellman publishes the control-flow graph as ciphertext encrypted to the public keys of the gateways on that agent's trust boundary, and the publisher signs the ciphertext. A gateway on that boundary checks the publisher's signature and opens the graph with its own private key. A gateway outside the boundary sees ciphertext and cannot choose an agent from its tool sequence. A core-write graph and an internet-fetch graph are different audiences. The agent's public key stays on the list in the clear. It is how a gateway checks a signature. It is not the tool map. The agent's private key does not open this ciphertext.

* **Volatile Revocations:** Because revocations are volatile, they trigger an immediate Bellman publication rather than waiting for a scheduled poll.

* **Decommissioning Countdowns:** The broadcast carries a decommission countdown for unused agents, which can be reset by subsequent lists.

* **Token Issuance Gates:** SPIRE will only issue its short-lived workload token if the remaining countdown outlasts that token's lifetime and a resetting publication occurs before the countdown expires. The gate does not reissue the capability token and does not hold the agent's private key. It does not mint the transaction token. That token is issued per transaction by the trust domain's transaction token service.

## **3\. The Execution Pipeline & Zero Trust Containment**

SHAS enforces zero trust principles by placing enforcement points directly on the request path, ensuring anomalous or unauthorized behavior never reaches the primary database.

![Execution, containment, and memory. The gateway asks five questions, evaluates the request under the published public key, and verifies a transaction token that names the principal while the agent's own identity remains the actor. The control-flow graph on the Bellman list is ciphertext for the gateways on that boundary. The gateway opens it with its own key and refuses a tool sequence that is not a path in the graph. An input brought back across the boundary is tagged and passes a light guardrail before it joins that agent's context. Context gathered inside the enclave waits for the work order. Progent blocks a forbidden tool call. Cold starts and anomalous permitted calls stay in the sandbox until a dry run and an in-toto layout allow reconcile. The Recorder admits a safe report as the next brief, quarantines a dangerous chain, wipes the agent, and keeps a same-fault bonded report for forensics.](../figures/shas-execution.svg)

### **3.1 The Attestation Gateway**

When an agent reaches a resource gateway, the host presents the signed workload statement. The gateway checks that signature under the agent's public key in the local Bellman registry. The requested resource, tool path, and label must be in the signed statement. The gateway opens the control-flow graph with its own private key and refuses a tool whose preceding sequence is not a path in that graph. The agent's private key stays at the host. The gateway asks five gating questions. SPIFFE/SPIRE answers which workload is calling and which node it runs on. The Bellman countdown answers when the work may be done. The signed workload value answers what the agent may do. A transaction token answers who the work is for.

1. Is this one of the organization’s approved agents?

2. Where did this agent come from?

3. When is the work supposed to be done?

4. What is this agent allowed to do and request from this resource based on its profile?

5. Who is this agent working on behalf of?

Question 5 is a short-lived transaction token, issued for one transaction inside one trust domain [@rfc8693; @ietf-txn-tokens]. The agent authenticates to that trust domain's transaction token service with its own SPIRE workload identity. The service decides that this agent may act for this principal and mints the token. Delegation keeps both identities: the subject is the principal, and the actor remains the agent [@rfc8693]. The transaction-token profile carries the same split, with `sub` for the principal and `req_wl` for the workload that requested the token. `aud` names the trust domain, and a gateway outside that domain refuses the token. `txn` binds the token to one transaction. `scope` is the purpose the service assigns, and it may be narrower than the grant the agent presented. The token lives for minutes. It is a separate credential from the long-lived capability token, and the workload value does not cover it. One logical transaction token service exists per trust domain. The gateway verifies the presented token. It does not choose the principal. A core write and an internet fetch are different trust-domain audiences, so a token minted for one does not authorize the other. The WIMSE architecture treats this credential as authorization context bound to the workload identity [@ietf-wimse-arch]. RFC 8693 is the published standard for the exchange. The transaction-token profile and the WIMSE architecture text are Internet-Drafts, and agent-specific delegation-chain drafts are not the baseline this gateway uses. SPIRE's Delegated Identity API is a different mechanism: it returns another workload's identity. Question 5 keeps the calling agent's own identity as the actor.

The control-flow graph is built in the sandbox from benign tool traces [@agentguardian2026]. A node is one occurrence of a tool. An edge exists only when one tool directly follows another in a benign sequence. On the Bellman list the graph is signed ciphertext for the gateways on that agent's trust boundary. A gateway on that boundary checks the publisher's signature and opens the graph with its own private key. A tool call proceeds only when the sequence of previous tools is a path in that graph. A missing edge is a refusal of what the agent may do at this resource. The call does not run, and it is not an anomaly sent to the sandbox. The gateway does not add edges from the live workload, from workload memory, or from a quarantined report. The signed workload value names that graph, and the agent's published public key is what verifies the statement.

### **3.2 Reputation, Monitoring, and the Sandbox**

* **Agent Reputation Database (ARDB):** The ARDB tracks recent behavior of agents on local nodes (retained from hours to weeks) to establish a baseline of expected work.

* **Fingerprinting Cold Starts:** Every cold-start agent must run its first task in the Task Sandbox to establish its initial fingerprint and base run for the ARDB.

* **Policy Enforcement Points (Progent):** Tool calls are deterministically evaluated against published policy before execution; calls forbidden by policy (e.g., bulk deletions outside the permitted scope) are blocked entirely.

* **Sandboxing Anomalies:** Permitted calls that are anomalous (outside the established baseline) are transferred to the Task Sandbox by the Agent Monitoring Client.

* **CRDT Shards and Dry Runs:** Inside the sandbox, writes and deletes are recorded as local CRDT shards. A dry run verifies these shards to ensure the effects are not destructive or breaking.

* **Effect Reconciliation (in-toto Layouts):** Shards are only reconciled into the primary database once the agent's profile is validated and the dry run proves the effects match the allowed layout. Untrusted data retrieved by the agent (e.g., via CaMeL control flow protections) cannot choose or force these effects.

### **3.3 Helper Reuse and Subcontracting**

* **Subset Relations (Zanzibar):** Helpers carry stricter limits than primary agents and are requested from the Dispatcher.

* **Equal or Reduced Scope:** A later task may only reuse a remembered helper if the scope of the new task is equal to or reduced compared to the helper's minted profile.

* **Behalf of the same principal:** A helper authenticates with its own workload identity. The transaction token service in that trust domain may issue a token whose subject is the same principal and whose actor is the helper. The scope is no wider than the helper's capability token. The helper presents that token, rather than the caller's.

### **3.4 The Context Firewall**

An agent that gathers context from several sources inside one enclave does not pass the Context Firewall. That material is validated when the work order is filed.

The firewall applies when the agent leaves the boundary to retrieve an input that will be added to its context. The input is tagged with the boundary it crossed and the workload it was fetched for. It then passes a light guardrail before it joins the general context of that agent. The guardrail screens that input. Drift, the chain audit, quarantine, and the decision to make a report the next brief stay with the Recorder at filing time. An input that fails the light guardrail does not enter that agent's context.

Internal resources carry their labels at the source. The agent does not apply those labels. Context gathered from those sources inside the enclave keeps those labels. An input retrieved across the boundary receives its tag from the firewall at the crossing. Discovery reads these labels and tags. An agent may use an object only when its label or tag is in the signed workload value.

## **4\. Post-Execution, Memory, and Forensics**

The architecture strictly regulates how a completed task becomes context for future tasks to prevent poisoned memory propagation.

### **4.1 The Recorder and Drift Validation**

* **Report Generation:** After execution, the agent returns a structured JSON Completed Work Order Report (CWOR) detailing retrieved information, tools called, queries made, and resources accessed.

* **Drift and Adherence:** The Recorder compares the report against organizational policy and the system prompt. The drift result checks for adherence; a factual error inside the assigned duty passes, but exfiltrating data outside the system prompt fails adherence and is withheld. Context gathered inside the enclave is validated here, when the work order is filed.

* **Sanitization:** The Recorder sanitizes restricted information and runs the CWOR through guardrails aimed at direct injections.

### **4.2 Semantic Auditing and Quarantine**

* **Session Audits (JEV Models):** CWORs in a multi-turn workflow carry session tags, allowing a classifier (like a JEV model) to semantically audit the entire chain before adding it sequentially to memory.

* **Quarantine:** A session chain read as dangerous is instantly stopped, isolated, quarantined, and flagged for human review. Quarantined reports are never used as the next brief.

* **Context Wiping:** Once a report is submitted, the specific agent's context, tool calling, tool cache, memory, and indices are completely wiped before returning to the warm pool.

### **4.3 Redos and Bonded Agents**

* **Workload Redos:** If a CWOR is rejected, the Recorder prompts the Dispatcher to reattempt the task with a different, tighter minted agent.

* **Bonded Agents:** To work around failed CWORs, the Dispatcher utilizes one-shot Bonded Agents.

* **Synchronous Publication:** The bonded agent's signed workload value, which is one-shot and read-only, is published synchronously via the Bellman Protocol exclusively to the nodes involved in the previous failure, before dispatch. The control-flow graph ciphertext for that agent goes only to the gateways on those nodes. The bonded agent's transaction token is minted for that read, for the same principal, and stays outside the workload value.

* **Read-Only Forensics:** Bonded agents are strictly read-only and disappear immediately after their sub-task is completed.

* **Avoidance Routing:** If a bonded agent's report reveals the same fault, it is retained for forensics but never added to memory. The Orchestrator is instructed to avoid the source, and if the workflow cannot proceed without it, the task fails cleanly.

## **Conclusion**

Scope & History-Aware Agentic Security ensures that no single agent possesses the ability to execute an entire cybersecurity kill chain. By building on top of SPIFFE/SPIRE—which effectively authenticates *who* the agent is and *where* it operates—SHAS systematically authenticates *what* the signed workload value permits, *which* context it is allowed to retain, *when* it is authorized to act, and *for whom* it acts. The workload value is signed under a key whose public half the gateways hold, and the private key stays with the agent host, outside the agent. A transaction token names the principal. Its subject is the principal, its actor remains the agent's own workload identity, and a gateway outside that token's trust domain refuses it. An input brought back across the boundary is tagged and screened before it joins that agent's context. Context gathered inside an enclave is validated when the work order is filed. Through the signed workload value, zero-trust sandbox containment, and aggressive memory sanitization, SHAS transforms distributed agentic workloads from systemic risks into reliable, scope-bound components.  
