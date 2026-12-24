# Walajabad–Palur: unshifted corridor audit

**Result: end-to-end audit completed; operational validation did not pass.** No passenger timetable shifts or capacity reconciliation were applied. This is a 10.235 km section of the existing Walajabad–Ennore freight corridor, not validation of the entire long-distance parent route.

## Database and track evidence

PostgreSQL 16 and its Apache AGE `freight_network` graph were accessed successfully with read-only queries on 24 December 2026. The export contains 11,836 vertices and 12,295 edges. No bundled fallback was used. `live_network.json` contains the replayable export; `track_audit.json` records its hash, exact graph edge IDs, geometry and endpoint projections.

The initial default connection failed because Module1's configuration was not loaded reliably from its own directory. `Module1/db.py` now loads its adjacent `.env` explicitly, preserving any already-set process environment values. No database credentials were printed or copied into these artifacts. No database rows were changed.

The database's shortest station-to-station route uses three siding ways near Walajabad. Public OSM metadata identifies ways 629931665, 629931667 and 629931668 as sidings. The audited through route instead follows 41 existing database edges on main-line way 24161894. It excludes virtual `STATION_LINK` edges from physical rail distance. Exact Walajabad and Palur station identities are used; their station-centre projections onto the main line are about 42 m and 11 m. These projections are not certified signal boundaries.

The selected database edges have segment IDs but no speed or length properties. Length is calculated from their coordinates and labelled accordingly. The model's 50 km/h freight cap and 2.4-minute clearance are assumptions, not verified operating rules. A [Ministry of Railways release dated 19 May 2026](https://www.pib.gov.in/PressReleasePage.aspx?PRID=2262619&lang=1&reg=1) describes the parent Arakkonam–Chengalpattu route as an existing single line with doubling approved. OSM metadata also identifies the main line; neither source establishes current signal sections, release times or station interlocking.

## Passenger inputs

Archived [WJ–PALR](https://disha.rpunia.com/route/WJ/PALR) and [PALR–WJ](https://disha.rpunia.com/route/PALR/WJ) tables supply 38 distinct stopping-service records with weekday/Sunday calendars, yielding 22 services on each test day. Every imported endpoint time agrees with the separately archived Etrain endpoint station tables. Agreement between secondary sites does not establish independent provenance or official correctness.

Six additional through expresses (16351, 16352, 16367, 16368, 22101, 22102) have published bracketing-stop schedules archived from eRail. Their exact non-stop passage times are not treated as known. The scheduler reserves the entire interval between Kanchipuram departure and Chengalpattu arrival, or the reverse, as an uncertainty envelope. It does not move either published time. These envelopes are not animated as exact train journeys. Passage-day calendars account for elapsed journey days; station-list weekday labels can refer to origin departure days.

The [intermediate-station inventory](https://railjournal.in/stations/PYV/) also lists special 06902, whose dated operation remains unresolved. Specials, diversions and cancellations are not certified. The official detailed CGL–TMLP PDF URLs returned HTTP 404; no old timetable was substituted. Source URLs, hashes and retrieval records are under `sources/`. The schedules' effective edition is unknown, so the week 21–27 December 2026 is a calendar audit, not a verified historical replay or live traffic feed.

## What failed without shifts

The unchanged weekday endpoint intervals overlap in the current exclusive single-line model even with zero additional clearance:

| Passenger pair | Overlap |
| --- | --- |
| 40701 / 40802 | 07:34–07:40 |
| 16111 / 44002 | 08:52–08:53 |
| 40704 / 40801 | 09:45–09:46 |
| 16112 / 40906 | 18:18–18:26 |

These are **model/input inconsistencies, not a claim that real trains collide**. Correct working timings, actual crossing facilities and signal boundaries are needed to determine the cause. Setting clearance to zero does not remove them. Broad non-stop uncertainty envelopes create additional possible overlaps and must not be confused with observed conflicts.

For each of seven days, GA schedules six explicit freight test trains around the supplied passenger reservations. Independent physics/resource verification finds no freight/passenger overlaps or freight timing deviations in those submitted schedules. Nevertheless, existing passenger-input errors and incomplete coverage make the overall plan fail validation. `/api/v1/sim/plan` returns REJECT for the saved plan. An injected freight intrusion is detected; save/load replay matches exactly. The old synthetic-network ST-GNN is deliberately not applied to this incompatible one-resource corridor; no forecasting benefit is claimed.

## Reproduce

From the project root:

```powershell
python -m Module3.passenger.live_network
python -m Module3.passenger.fetch_corridor_sources
python -m Module3.passenger.corridor --start-date 2026-12-21
python -m pytest Module3/tests/test_corridor.py Module3/tests/test_passenger.py -q
```

The database export fails explicitly if PostgreSQL is unavailable. The fetch command retains archived snapshots unless `--refresh` is supplied. Refreshing live sources changes the evidence and requires a new audit. On this workstation, clear the process `SSLKEYLOGFILE` if its Avast named-pipe setting prevents HTTP initialization; TLS verification stays enabled.

`validation_report.json` contains all seven day results, `simulation_report.json` contains the first day's independent checks, and `unshifted_plan.json` can be submitted as the `plan` field to `/api/v1/sim/plan` with `simulate_yard: false` to replay in the existing application. The ordinary passenger demo remains a separate mode and still uses its synthetic network; this audit does not silently replace it.

## Required to pass

1. Resolve the four opposing timetable overlaps with a same-edition Southern Railway working timetable and dated service/cancellation manifest, including 06902 and other specials.
2. Validate Walajabad, Palur and the intervening line's signal boundaries, authorised crossings, platform/loop routes, train-clearance times and freight limits. Do not infer an authorised holding loop from an OSM siding tag.
3. Re-run the unchanged-timetable audit. Only after the passenger baseline passes should this corridor's movement histories and ST-GNN be trained and compared with timetable-only GA.
