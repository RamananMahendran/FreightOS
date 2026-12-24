# FreightOS | Architecture defense

## What makes the decision reproducible?

The operator starts from a displayed simulation. The browser sends its run ID when staging a command and again at confirmation. Module 5 retrieves that run's context. Module 4 looks up the stored plan, settings and scenario, applies the proposed change and saves a separate evaluation. The audit record binds the operator, command, source ID, evaluation ID and verdict. Replay retrieves that evaluation by ID. Two optimizations over the same cargo count can yield different allocations or orderings, so cargo count alone cannot identify a plan.

## Section 7 decisions and their costs

| Decision | Why it fits this project | Cost and check |
|---|---|---|
| PostgreSQL and AGE for the railway graph | A shared store lets routing and graph queries use one network. KD-tree station links accommodate displaced OSM coordinates. | Snapping can join the wrong track. Inspect the selected path and route source. An offline snapshot limits what a demonstration proves about live routing. |
| Version 3 demand export | The optimizer and forecaster share a published cargo file. A clean-start test captures the solver input and compares it with newly generated rows. | A shared path alone cannot establish freshness. Keep forecast provenance and evaluate new demand regimes separately. |
| Hybrid genetic search with a MILP reference | Search can produce a schedule quickly. Small exact instances give a quality check. | Search order can vary and a feasible schedule has no general optimality guarantee. Retain each evaluated plan. |
| Analytical checks and SimPy/Mesa | Feasibility checks catch allocation errors. Timed departures, braking and following reveal conflicts a static timetable can miss. | Simulated separation depends on model assumptions. The 10-second experiment tests rejection behavior under those assumptions. |
| Graph retrieval, confirmation and simulation | The parser proposes an action. The operator checks its target. Module 4 computes the outcome. The deterministic parser makes this demonstration repeatable. | A correct parse can still describe an unsafe action. Block missing confirmation and reject unsafe outcomes. LLM accuracy requires separate evaluation. |
| WebSocket playback and REST lookup | A live stream supports interactive changes. A stored response supports exact replay, including all frames and hazard locations. | The 16-run process cache can evict results. A durable deployment needs versioned plan and result storage, access controls and retention policies. |

## Questions to expect

**Can a confirmed command fail?** Yes. Confirmation establishes intent. Approval also requires Tier 1 feasibility, an ACCEPT verdict and zero reported safety violations. A missing or mismatched simulator response cannot authorize an action.

**How do you know the map shows what was judged?** Compare the audit evaluation ID with the GET path and displayed ID. The browser test compares the complete parsed response with the stored result and checks the source again. A new run would change the identity even if its KPIs happened to match.

**What does the evidence leave open?** The test exercises a local simulator and deterministic parsing. It does not measure field braking performance, validate a live signalling interface, or show that the audit file is tamper-proof. An approval is a simulator decision only.
