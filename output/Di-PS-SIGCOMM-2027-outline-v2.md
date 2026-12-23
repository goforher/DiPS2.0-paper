# Experience: Beyond the First Run — Turning Di-PS into a Platform for Heterogeneous LLM Training

*Proposed paper structure · SIGCOMM 2027 Experience Track · 12 main-text pages*

**The question that drives the paper**  
When the next team arrives with a different model and a different mix of accelerators, how can it decide before pretraining begins whether the workers will make useful progress together?

**The argument**  
Di-PS lets workers train independently between parameter exchanges. Independence removes the need to wait at every step, yet the timing of exchanges still determines which updates reach the global model. Engineers handled that timing manually in our early deployments. A shared platform should make it possible to assemble a new job, evaluate its configuration before launch, and understand how it behaves as conditions change.

| Platform property | Question for the user | How the contributions work together |
|---|---|---|
| **Composable** | Can I combine a supported model, hardware implementation, and training backend without changing the exchange protocol? | Common interfaces separate the three choices and describe which processes send which parameters. The Planner uses that description to estimate traffic. |
| **Predictable** | Before reserving the full allocation, can I identify a configuration in which each worker contributes useful updates within the resource budget? | The Planner proposes a configuration. The Emulator tests its assumptions about timing and capacity. The synchronization policy determines which exchange intervals the team needs to assess. |
| **Observable** | Can I explain a departure from the plan and verify that the response worked? | The Dashboard brings loss, efficiency, and logs together. The Coordinator and Data Distributor handle membership changes. Their decisions and the subsequent updates let operators check recovery. |

The three properties define success. Four operational problems organize the design sections. Each section opens with a deployment observation, explains the decision it forced, and ends with a question the evaluation can answer.

## 1. Introduction · 1½ pages

Build the introduction in five paragraphs.

1. **Why heterogeneous training matters.** An organization may have enough accelerators in total while lacking a single cluster large enough for one job. Explain how Di-PS pools clusters by letting each worker train locally and exchange parameters periodically through a parameter server (PS).
2. **What the original framework made possible.** Credit the original large-scale training result. Then introduce our separate August acceptance run. Engineers divided 8,192 Huawei dies and 2,048 MetaX cards into five workers. They chose ten local steps between exchanges on each Huawei worker and five on the MetaX worker to bring update arrivals closer together.
3. **What still depended on experts.** Why ten and five? Would those values work after a model or network change? A worker that arrives too late can repeatedly lose its updates to staleness. This risk must influence configuration before pretraining starts. Show how coupled code made a new workload expensive to set up and scattered logs made departures from the plan difficult to explain.
4. **What a platform must provide.** Introduce composability, predictability, and observability through the three questions above. Connect them with one causal chain. A backend determines which ranks transfer parameters. Their traffic affects update timing. That timing determines what the operator should expect to see during the run.
5. **What we contributed and learned.** Group the seven contributions by the decisions they support. Preview the strongest findings, including one case in which the pre-launch forecast missed a change in the best layout. State the deployment scope of each result.

## 2. From one deployment to the next · 1 page

Explain one exchange from a local optimizer step to a published global version. Show where the worker can send an outdated weight, where a correct update can arrive too late, and where the PS can become the bottleneck. These events have different causes and remedies.

**Suggested Figure 1.** Draw two worker timelines sharing a PS. Show a poorly balanced configuration and a candidate with different local step counts. Label computation, upload, the PS decision, and readback. Identify schematic timings as illustrative.

Summarize the deployment history, distinguishing prior Di-PS results, our manual acceptance deployment, and trials of the new components. The [original Di-PS paper, §§4 and 6](https://www.usenix.org/system/files/nsdi26-li-shengwei.pdf) describes PS placement, a grace period for updates, cluster membership changes, and fault isolation. Explain which decisions remained with operators.

## 3. How can we compose a new training job safely? · 1¼ pages

**Problem.** A change of model once required coordinated edits to both the worker launcher and the PS. In another deployment, sender and server agreed on a weight even though the optimizer on another rank had already changed it.

**Design.** Separate model definitions, hardware-specific operations, and training backends. Define who owns an updated parameter, when it is ready for export, and how the returned model is installed. Show how the same mapping gives the Planner the number of senders and bytes per exchange.

**Evidence.** Compare a supported model switch on both stacks. Trace the Qwen3-8B weight across ranks to test the export contract. Measure first-time integration effort separately if records are available.

## 4. How can we prevent wasted computation before launch? · 2¼ pages

This is the technical centerpiece. Revisit the five-worker deployment and walk through how the platform would approach the decision that engineers made manually.

### 4.1 Why asynchrony still requires planning

For worker i, the number of local steps multiplied by measured step time gives a first estimate of when it will be ready to send. Transfer time, contention, PS processing, and readback affect the next exchange. Explain how the production staleness policy treats late updates. Compare the work included in published versions with local work completed over the same interval.

### 4.2 How the Planner chooses a configuration

Start with the workload, available devices, per-device profiles, and network and memory constraints. State which choices the Planner makes automatically, which settings are inputs, and how it ranks feasible plans. Use one candidate to show the trade-off between overall throughput and the contribution of slower workers.

### 4.3 How the Emulator challenges the plan

Replay candidate exchanges before booking the full cluster. Examine arrival times, upload and download contention, PS memory, and service time. Where the replay models the actual acceptance rule, inspect which workers risk repeated rejection. Identify any decisions that need real gradients or hardware measurements. Explain which findings lead the team to revise the plan or run a small hardware trial.

### 4.4 Where the forecast can fail

In the [eight-card layout trials](../dips-overnight/LAYOUT-H-DECISION.md), splitting one worker into two doubled traffic per exchange. One worker was faster at one step per exchange. Two were faster at 181 steps. Replay favored one in both cases. Use the reversal to explain how to assess the cost of a wrong recommendation. In the [earlier software version](../dips-overnight/PLAN-BEFORE-RUN.md), feasibility checking and ranking were separate. Attribute results to the version tested.

## 5. How should synchronization change as training progresses? · 1 page

The hardware can stay fixed while the model's sensitivity to infrequent synchronization changes. Introduce the observed loss spikes and the cost of frequent exchange. Explain the optimizer change separately from the adaptive synchronization policy.

Show how the policy moves from frequent early exchanges to longer intervals as updates shrink. Connect this to §4 by asking whether the selected layout works at both ends of the schedule. Distinguish a planned change of interval from an unexpected worker slowdown.

## 6. How do operators diagnose change and verify recovery? · 1¼ pages

Follow a disconnection through one incident. What did the Dashboard show? How did the Coordinator detect the departure and reorganize the remaining workers? What did the Data Distributor do with unfinished assignments? When did the returning worker first contribute to a published version, and did that contribution persist?

Mark which events operators could see live and which required offline analysis. A useful figure would align worker status, data assignments, and accepted updates on one time axis. The operational question is how to establish that useful capacity has returned.

## 7. Does the platform deliver at scale? · 3 pages

Lead with the largest deployment that exercised the integrated platform. Identify its actual workload, network topology, device mix, duration, and components enabled. Use controlled comparisons to isolate causes. The following are proposed tests.

| Question | Comparison | Measurements |
|---|---|---|
| Did pre-launch planning prevent wasted work? | Test workload and hardware combinations held out during development. Freeze predictions before launch. Compare a reused configuration, expert tuning, and automated planning with and without emulation on matched resources under the same acceptance policy. | Frequency of workers with zero accepted updates while peers are active, rejected work, published tokens per device-second, preparation cost, PS memory and traffic |
| Did the additional worker help? | Pair the selected layout with a smaller allocation on the same workload. | Time to publish an equal token budget, device-hours, and changes in the original workers’ contributions |
| Can a workload move across supported stacks? | Run the same model on different supported hardware and backends. | Changes required, parameter correctness at export and readback, successful subsequent training |
| Does changing the interval improve training? | Cross the original and revised optimizers with fixed and adaptive schedules. | Time and bytes to a common validation loss, loss excursions, and accepted work per worker |
| Can operators verify recovery? | Compare matched worker departures and returns under both procedures. | Detection time, time to sustained contribution, skipped or duplicated samples, lost device-hours, operator actions |

**Lead figure.** For each candidate, place the predicted and observed contribution of each worker side by side. Count the training tokens behind updates that enter published global versions in a common window while all workers are active. Show aggregate throughput alongside the distribution. A plan that raises one worker's acceptance rate by displacing more useful updates from peers can still slow the job. Report time to a common validation loss separately from throughput.

## 8. Operational lessons, related work, and conclusion · ¾ page

Return to the three questions from the introduction. What evidence qualifies a new combination of components? Which measurements should determine the launch configuration? What demonstrates that a recovered worker is helping again? Connect each lesson to prior work and state where it applies. Close by answering what the next training team can decide without the original operators.

*Editorial note.* The [SIGCOMM 2027 Experience Track](https://conferences.sigcomm.org/sigcomm/2027/cfp/) emphasizes insights supported by deployment observations. The August run motivates the planning problem. Establish the new platform's benefits with trials that actually used its components.
