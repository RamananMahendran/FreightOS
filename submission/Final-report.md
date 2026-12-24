# FreightOS | Final project report

**Browser acceptance passed on 18 December 2026.** A dispatcher used one non-default plan to test two changes to the same train. The simulator approved a two-hour hold and rejected a ten-second headway. The dashboard then replayed the rejected evaluation. All 303 frames matched the stored result.

## Project and acceptance question

FreightOS connects freight demand, route selection and scheduling to a digital twin. A conversational proposal can be well formed and still refer to the wrong timetable. The acceptance question was whether the plan on screen survives intent extraction, confirmation, simulation, audit and replay.

Module 1 supplies route data. Module 2 publishes demand. Module 3 assigns cargo and sequences trains. Module 4 simulates the plan and retains it by ID. Module 5 grounds a proposed change against that ID and records the decision. This exercise used the existing demand export, the Chennai OSM snapshot and deterministic Copilot parsing in Chrome 159. The real services ran locally through Vite.

| Source run | Demand | Fleet | Conditions |
|---|---|---|---|
| `e4acfea9d340` | 60 cargos | 10 trains, 5 corridors | WAG-12B, moving block on, yard off |

![Source plan in the dashboard](evidence/01-source.png)

*Figure 1. The source passed with zero safety violations. The run ID in the header identifies the plan used for both proposals.*

---

# Confirmation and approval

**Command 1** &nbsp; `Hold TRAIN_BOXNHL_004 for 2 hours`

The operator selected the Walajabad to Ennore train. The proposal showed the source ID, assigned corridor, WAG-12B and hold duration. Submitting it without confirmation returned HTTP 422. The test verified that the isolated decision log was still empty.

After explicit confirmation, Module 4 evaluated a separate scenario. The train's ready time moved from 1.80 to 3.80 simulation hours. The estimated arrival moved from 3.024 hours to approximately 5.02 hours. Tier 1 passed and the simulation reported zero safety violations.

| Source | Evaluation | Audit record | Decision |
|---|---|---|---|
| `e4acfea9d340` | `9d3a39255bb2` | `AUD-2E566495` | Approved |

![Confirmed hold with audit entry](evidence/02-approved.png)

*Figure 2. The operator opened the decision record from the Copilot card. The test compared the audit API response to the persisted JSONL entry.*

## Why the source stayed on screen

The hold is a proposed change. Keeping the initial plan displayed lets the next command start from the same baseline. Applying the hold to the second test would confound the headway comparison. No command was sent to a railway control system.

---

# Rejection and audit

**Command 2** &nbsp; `Test headway of 10 seconds for TRAIN_BOXNHL_004`

The operator confirmed this proposal too. The scenario aligned the follower's readiness with the lead train on the selected corridor and tested a ten-second release interval. Tier 1 failed. The dynamic simulation detected one departure clearance violation at Walajabad, at kilometre zero.

| Source | Evaluation | Audit record | Decision |
|---|---|---|---|
| `e4acfea9d340` | `0da2f47e83c7` | `AUD-F1EDC919` | Rejected |

![Rejection with operator and evaluation IDs](evidence/03-rejected.png)

*Figure 3. The green header still describes the source. The red card describes the proposed change. The audit record shows both IDs and the recorded operator OP_DISPATCH_01.*

## Defect found during rehearsal

An earlier browser pass showed the headway override also changing unrelated corridors. The fix scopes the Copilot stress scenario to the selected corridor. The dashboard's network-wide stress control remains available separately. The final test checked the original allocation, cargo records and train sequence, plus unchanged segment definitions and train summaries outside the selected corridor.

---

# Replay of the evaluated run

**GET** &nbsp; `/api/v1/sim/runs/0da2f47e83c7`

The browser opened the rejected card's replay, checked the displayed evaluation ID and selected the hazard in Fleet & Alerts. At simulation time 01 h 00 min 10 s, the rear of TRAIN_BCNHL_003 still occupied the departure point. The modeled gap was **-654.9 m**. The simulator classified this as a departure clearance failure.

![Replay positioned at the recorded clearance failure](evidence/04-replay.png)

*Figure 4. The replay header identifies the evaluated run and its source. The timeline is positioned at the recorded event.*

## Verification and limits

The complete decoded browser response equaled an independent copy of Module 4's stored payload. The test detected no extra simulation request during replay. It also checked that the original run was unchanged and that stale confirmation controls became disabled. The evidence pack includes both audit entries and the compressed response with its SHA-256 digest in `acceptance.json`.

The production build and all 117 tests across Modules 3 to 5 passed. The browser pass demonstrates identity and decision integrity in this scenario. It does not establish field safety, forecast accuracy, or general solver optimality. The target carried 5.8 t of cargo. This was a lightly loaded case with yard handling disabled. The process cache holds 16 runs. Archived evidence survives a restart, while the live replay URL expires.
