# Experience: Turning Di-PS into a General-Purpose Platform for Heterogeneous LLM Training

*Proposed outline for the SIGCOMM 2027 Experience Track*

**Central question.** What would it take for a second team to run a different model on a different mix of accelerators without depending on the engineers who tuned the first job?

**Thesis.** The original deployment relied on engineers to connect training software to the parameter server, decide how often each worker should communicate, and follow up when workers failed. A general-purpose platform must make those decisions repeatable as the software, workload, and available resources change.

| The platform should be | Question a user should be able to answer | Contributions |
|---|---|---|
| **Extensible** | Can I add a model, device, or training backend without changing the exchange protocol? | Component interfaces, with the Emulator helping test the resulting exchange |
| **Adaptive** | Which configuration fits this allocation, and when should synchronization change as training progresses? | Planner, Emulator, optimizer changes, adaptive synchronization, Data Distributor |
| **Manageable** | Can I tell which workers are helping, account for their data, and restore their contribution after a failure? | Dashboard, Coordinator, Data Distributor, with the Emulator supporting diagnosis before launch |

## 1. Introduction · 1½ pages

Develop the argument in five paragraphs.

1. **Why pool heterogeneous clusters?** A lab may own enough accelerators for a training run yet lack a single cluster that can host it. Explain how Di-PS lets each group of devices train locally and periodically exchange model parameters through a shared parameter server (PS). The timing of those exchanges determines which updates can enter the global model.
2. **What did it take to make one deployment work?** In the August acceptance run, engineers grouped 8,192 Huawei dies and 2,048 MetaX cards into five workers. They assigned ten local steps to each Huawei worker and five to the MetaX worker to bring their arrivals closer together. The job reached 92.43% of its projected floating-point rate. Without a matched Huawei-only run, the team still could not tell how much time the fifth worker saved. What should the next team reserve?
3. **Why does the next job still need the original team?** A model change could require edits to both the launcher and the PS. Selecting a configuration required fresh profiling and judgment. When a worker disappeared, operators had to establish what happened to its data and when it contributed again. Logs were scattered across hosts.
4. **What must the platform provide?** Introduce the three questions in the table. Use one example to connect them. A new backend can change which processes send tensors, how much traffic crosses the network, and when updates arrive. Those changes affect both the plan and what operators must monitor.
5. **What did we build and learn?** Group the seven contributions by the decisions they support. Preview one measured lesson per property. For example, splitting eight cards into two workers doubled model traffic. Whether the split helped depended on how often they exchanged parameters. Reserve any claims about convergence or recovery speed for measured comparisons.

## 2. What the first deployments taught us · 1 page

Draw one exchange from local training through upload, PS acceptance, and installation of the returned version. Mark where an update can be delayed, rejected, or sent with a stale value. Describe deployment scope, duration, workload mix, and which platform components actually ran at each scale.

The [original Di-PS paper, §§4 and 6](https://www.usenix.org/system/files/nsdi26-li-shengwei.pdf) describes PS placement, a grace period for arrivals, cluster membership changes, fault isolation, and data partitioning. Establish the new scope precisely. Choosing each worker’s local training interval differs from deciding how long the PS waits for arrivals. Restoring useful work and accounting for unfinished data extend the earlier ability to keep healthy clusters training.

## 3. Extensible — What has to change when we add a backend? · 1½ pages

Open with the Qwen3-8B incident. The sender and PS agreed on a weight, yet the optimizer had already updated it on another rank. Explain how coupling between the model, hardware implementation, and training backend concealed the error.

Show the three interfaces and what each guarantees at export and readback. Use the model switch to illustrate the change in integration effort. Use the stale weight to demonstrate why a backend also needs a correctness test across ranks.

## 4. Adaptive — When should each worker communicate? · 2 pages

**Before launch.** Show why equal local throughput can still produce poorly timed arrivals. Explain how the Planner uses workload and resource profiles to select a configuration, including its objective and constraints. The Emulator exercises candidate exchanges to expose PS memory pressure, contention, and bottlenecks before the full allocation is available. Identify the software version in each experiment. In the earlier [eight-card planning trial](../dips-overnight/PLAN-BEFORE-RUN.md), the Planner checked feasibility and a separate script ranked the candidates.

**During training.** Explain how longer local intervals reduce traffic but can increase loss spikes. Describe the optimizer change separately from the policy that synchronizes more often during large early updates and less often later. Explain how the policy uses training progress and how changing the interval affects the original plan.

**Operational lesson.** Splitting eight cards into two workers doubled traffic per exchange from 30.46 to 60.92 GB. One worker won at one local step per exchange. Two won at 181 steps. The Emulator favored one in both cases. Explain what the forecast missed and when operators should check a recommendation on hardware.

## 5. Manageable — When has a failed worker actually recovered? · 1½ pages

A worker departure changes the plan while training is underway. Follow one worker from its last accepted update through disconnection, reassignment of unfinished data, restoration, and its first accepted update after returning. Explain what the Coordinator detects and orchestrates, how the Data Distributor adjusts assignments to the active workers, and how the Dashboard brings per-worker loss, efficiency, and logs into a single view.

Use a real incident timeline where available. Identify which events the operator can see directly and which require reconstruction from logs. Check for skipped or repeated samples and distinguish a restarted process from a worker contributing to the global model again.

## 6. Large-scale evaluation · 3 pages

Lead with the largest deployment that actually ran the new platform. Compare it with a manually tuned configuration on the same workload and resources where possible. Use smaller controlled trials to explain the large-scale observations.

| Question | Proposed comparison | Evidence to report |
|---|---|---|
| How readily can a team extend Di-PS? | Same model or backend integration on both stacks | Components touched, engineer time, export and readback correctness. Separate first ports from switching supported models. |
| Does planning improve the deployment? | Manual tuning, Planner alone, Planner with Emulator | Profiling and planning cost, forecast errors, PS memory, network traffic, accepted tokens per device-second |
| Does adaptive synchronization improve training? | Original and revised optimizers, each with fixed and adaptive intervals | Time and bytes to a common validation loss, loss spikes, and per-worker update acceptance |
| Does the platform restore useful capacity? | Matched worker departures and returns under old and new procedures | Detection time, time to first accepted update, missing or repeated samples, lost device-hours, operator actions |

Separate historical scale, measurements of individual mechanisms, and end-to-end results for the integrated platform. The August run establishes the manual tuning problem. It cannot by itself establish the effect of the new components.

## 7. Lessons for operators · ¾ page

Return to three assumptions from the first deployment. Can a successful transfer certify a backend? Can isolated training speed predict the best grouping? Can a live process certify recovery? For each, give the observation that changed the team’s practice, the resulting recommendation, and the conditions under which it applies.

## 8. Related work and conclusion · ¾ page

Position the contributions against the original Di-PS, heterogeneous training planners, and elastic training systems. Return to the second team. State which decisions it can now make independently and where it still needs expert intervention.

*Editorial basis.* The [SIGCOMM 2027 call for papers](https://conferences.sigcomm.org/sigcomm/2027/cfp/) emphasizes deployment-backed insights and accessibility to networking researchers. The suggested allocation totals 12 main-text pages. The through line is how a platform decides what to send across clusters, when to send it, and how to tell whether it helped.
