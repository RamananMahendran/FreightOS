# Four-minute demonstration

**Rehearsal completed in Chrome on 18 December 2026.** The script below is a presenter guide. The recorded exercise was automated. The times are speaking targets.

| Time | Operator action | What to establish |
|---|---|---|
| 0:00-0:35 | Choose 60 units, WAG-12B, moving block on, yard off. Run Digital Twin once and pause. | Read the source ID and point to ACCEPT. Confirm that the corridor has two trains. |
| 0:35-1:20 | Open Safe Copilot, turn Use LLM off and submit the two-hour hold. Click Test Unconfirmed, then Confirm & Run Gate 2. | Show HTTP 422 first. Confirm the target, duration, locomotive and run ID. Open the approved audit record. |
| 1:20-2:10 | Stay on the original run. Submit the ten-second headway check for the same train and confirm. | Show the rejection beside the unchanged source verdict. Read the audit ID and evaluated ID aloud. |
| 2:10-3:05 | Click Replay evaluated run. Open Fleet & Alerts and click DEPARTURE_CLEARANCE. | Match the header to the audit. Explain the occupied departure point and show the timeline jump. |
| 3:05-4:00 | Close with the architecture defense. | Explain why cargo count cannot identify a plan, why confirmation alone is insufficient and why a simulation approval is limited. |

## Commands from the recorded run

- `Hold TRAIN_BOXNHL_004 for 2 hours`
- `Test headway of 10 seconds for TRAIN_BOXNHL_004`

Fresh optimizations can change sequence and IDs. Use the follower on a two-train corridor in the displayed run. After switching runs, stage a new proposal. If the cache expires, use the archived evidence or run the complete test again.

## Reproduction from the repository root

Use the project Python environment, installed Chrome and frontend dependencies. Leave loopback ports 5173, 8004 and 8005 free. The runner starts and closes its own services and isolates the decision log.

```powershell
python -m pip install playwright==1.66.0
npm.cmd --prefix frontend run build
python -X utf8 -B submission/browser_acceptance.py
python -X utf8 -B submission/verify_evidence.py
```

New runs write to `submission/latest`. The verifier checks the submitted evidence by default. Pass `submission/latest` to check a fresh run. For an offline presentation, open the report and the four full-resolution screenshots in numerical order.
