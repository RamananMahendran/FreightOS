================================================================================
FreightOS: Cognitive Digital Twin & AI-Driven Freight Rail Operating Platform
================================================================================

This document provides complete instructions for dataset sourcing, system 
prerequisites, and step-by-step execution across all modules of FreightOS.


TABLE OF CONTENTS
-----------------
1. PROJECT OVERVIEW
2. SECTION A: URL / SOURCE FOR DATASETS
   2.1 National Infrastructure & GIS Railway Topology (OSM)
   2.2 Indian Railways Macro-Level Historical Priors (Data.gov.in)
   2.3 Synthesized Multi-Corridor Daily Demand Dataset
3. SECTION B: SOFTWARE AND HARDWARE REQUIREMENTS
   3.1 Hardware Requirements
   3.2 Operating System Requirements
   3.3 Database & Graph Engine Requirements
   3.4 Python Runtime & Core Libraries
4. SECTION C: DETAILED INSTRUCTIONS ON HOW TO EXECUTE THE SOURCE CODE
   4.1 Environment Setup & Virtual Environment Activation
   4.2 Database Configuration & Initialization (PostgreSQL + Apache AGE)
   4.3 Module 1: Ingestion Gateway & Knowledge Graph Routing API
   4.4 Module 2: Cognitive Demand Forecasting & Evaluation Harness
   4.5 Module 3: Operational Optimization Engine & Virtual Coupling
   4.6 Module 4: SimPy/Mesa Digital Twin, Telemetry & FastAPI Service
   4.7 Module 5: Graph-RAG Copilot & Two-Gate Gatekeeper Service
   4.8 React + Deck.gl Web UI: Running Instructions, Pipeline & Controls Guide
   4.9 Integrated End-to-End Pipeline Execution
   4.10 Troubleshooting & Common Issues FAQ


================================================================================
1. PROJECT OVERVIEW
================================================================================
FreightOS is a Cognitive Digital Twin (CDT) designed to automate, optimize, 
and predict freight rail scheduling, wagon allocation, tracking, and dynamic 
routing. The platform is structured into decoupled, cohesive modules:

- Module 1: Data Ingestion & Knowledge Graph Layer (PostgreSQL + Apache AGE, 
            OSM rail extraction, NetworkX routing engine, and FastAPI gateway).
- Module 2: Cognitive Demand & Predictive Analytics Engine (Macroeconomic priors, 
            gravity corridor ranking, multi-horizon pooled LSTM with commodity 
            embeddings and calendar covariates, LightGBM, and equal-weight ensembles).
- Module 3: Operational Optimization Engine (Hybrid Elitist GA + OPT solver 
            achieving sub-5s scheduling and wagon allocation, exact MILP baseline, 
            and Vehicle-to-Vehicle [V2V] Virtual Coupling Platooning).
- Module 4: Cognitive Digital Twin & Simulation Sandbox (SimPy & Mesa co-simulation).
- Module 5: Safe Copilot & Hallucination Triage Gatekeeper (Two-gate safety filter).


================================================================================
2. SECTION A: URL / SOURCE FOR DATASETS
================================================================================
FreightOS utilizes a multi-tiered data strategy combining open geospatial GIS data, 
official Indian Railways macroeconomic historical statistics, and synthesized 
corridor-level operational demand logs.

--------------------------------------------------------------------------------
2.1 National Infrastructure & GIS Railway Topology (OpenStreetMap)
--------------------------------------------------------------------------------
The physical track topology, station locations, sidings, yards, and link distances 
are extracted from OpenStreetMap (OSM), which maintains comprehensive, crowdsourced 
rail infrastructure for the ~63,000 km Indian Railways network.

* Primary GIS Data Extracts:
  - Geofabrik Download Server:
    URL: https://download.geofabrik.de/
    India Extract: https://download.geofabrik.de/asia/india.html
    Formats: Pre-cut `.osm.pbf` and `.shp.zip` GIS spatial shapefiles.
  - Overpass API (Targeted Live Ingestion):
    Interactive Web IDE: https://overpass-turbo.eu/
    Production API Endpoint: https://overpass-api.de/api/interpreter
    Backup API Mirror: https://overpass.kumi.systems/api/interpreter
    Usage in Code: Used by `Module1/ingest_chennai.py` to query railway ways, 
    stations, junctions, and sidings within the Chennai Division Bounding Box:
    BBOX Coordinates: (12.70 S, 79.80 W, 13.35 N, 80.35 E).
  - OSM2Rail / OSM2GMNS Package:
    Repository: https://github.com/OSM2GMNS/osm2rail
    Package: `pip install osm2rail`
    Purpose: Automated conversion of OSM railway tags into General Modeling 
    Network Specification (GMNS) links and nodes.

--------------------------------------------------------------------------------
2.2 Indian Railways Macro-Level Historical Priors (Data.gov.in)
--------------------------------------------------------------------------------
Daily corridor-level telemetry is historically uninstrumented across legacy fleets. 
FreightOS addresses this cold-start telemetry deficit by ingesting three official 
open government statistical datasets to derive empirical growth rates (g_c), 
12-month seasonal multipliers (S_m), and national commodity revenue shares (w_c).

* Dataset 1: Annual Key Statistics of Indian Railways (1950-51 to 2013-14)
  - Local File: `Module2/Railway_Key_Statistics_1950-51_to_2013-14.CSV`
  - Portal: Open Government Data (OGD) Platform India
  - Portal URL: https://data.gov.in/
  - Publishing Ministry: Ministry of Railways, Government of India
  - Dataset Scope: 64 years of commodity-wise originating freight volume 
    (Coal, Cement, Foodgrains, Fertilizers, POL, Steel, Iron Ore, Container Services).
  - Role: Fitting log-linear Compound Annual Growth Rates (CAGR) per commodity.

* Dataset 2: Monthly Freight Traffic & Earnings Data (Upto May 2014)
  - Local File: `Module2/mothly_Railway_Traffic_Earnings_Freight_Revenue_upto_may_2014.csv`
  - Portal: Open Government Data (OGD) Platform India
  - Portal URL: https://data.gov.in/
  - Publishing Ministry: Ministry of Railways, Government of India
  - Dataset Scope: Monthly breakdown of freight earnings and loading volumes.
  - Role: Deriving 12-month empirical seasonal indices (S_m) to reflect harvest, 
    monsoon, and peak industrial freight cycles.

* Dataset 3: Modern Commodity Performance & Net Tonne Kilometers (FY 2017 to 2023)
  - Local File: `Module2/ramanan2312001_17867751255402272.csv`
  - Portal: Open Government Data (OGD) Platform India / Ministry of Railways
  - Portal URL: https://data.gov.in/
  - Dataset Scope: Recent multi-year commodity tonnages, Net Tonne Kilometres (NTKM), 
    and gross freight earnings (crores INR).
  - Role: Establishing current commodity volume distributions and national-to-regional 
    scaling factors (2% regional corridor volume share).

--------------------------------------------------------------------------------
2.3 Synthesized Multi-Corridor Daily Demand Dataset
--------------------------------------------------------------------------------
- Local File: `Module2/data/forecasted_cargos.json`
- Generation Script: `Module2/demand_pipeline_version3.py`
- Description: Multi-horizon (14-day) operational demand forecasts generated across 
  gravity-ranked station corridors. Each item contains:
  {
    "id": "OSM_NODE_261716087_OSM_NODE_5311732620_Coal_20261008",
    "origin": "OSM_NODE_261716087",
    "destination": "OSM_NODE_5311732620",
    "commodity": "Coal",
    "weight": 13.25,
    "priority": 0.8,
    "due_date": "2026-10-08"
  }
  Directly ingested by Module 3 to drive rake formation and timetabling.


================================================================================
3. SECTION B: SOFTWARE AND HARDWARE REQUIREMENTS
================================================================================

--------------------------------------------------------------------------------
3.1 Hardware Requirements
--------------------------------------------------------------------------------
* Processor (CPU):
  - Minimum: Quad-Core 64-bit x86_64 or ARM64 processor (Intel Core i5 8th Gen+, 
    AMD Ryzen 5 2000+, Apple Silicon M1 or equivalent).
  - Recommended: 8-Core / 16-Thread processor (Intel Core i7/i9 10th Gen+, 
    AMD Ryzen 7/9 3000+, Apple Silicon Pro/Max) for accelerated multi-seed 
    evaluation harnesses and neural refit sweeps.

* Memory (RAM):
  - Minimum: 8 GB RAM.
  - Recommended: 16 GB to 32 GB RAM (accommodating in-memory NetworkX railway 
    topology caching, PyTorch LSTM tensor allocations, and simultaneous 
    rolling-origin multi-corridor simulations).

* Storage (Disk Space):
  - Minimum: 10 GB available SSD space.
  - Recommended: 20 GB+ NVMe SSD space (for PostgreSQL database tables, Apache AGE 
    graph nodes/edges, virtual environments, PyTorch models, and evaluation outputs).

* Graphics Processing Unit (GPU):
  - Minimum: CPU execution is fully supported out of the box (using torch-cpu).
  - Recommended: NVIDIA GPU with CUDA support (Compute Capability 6.0+, 4GB+ VRAM, 
    e.g., GTX 1650, RTX 2060/3060/4060) or Apple Silicon MPS acceleration.

* Network:
  - Standard broadband Internet connection for Overpass API OSM data retrieval 
    and package management.

--------------------------------------------------------------------------------
3.2 Operating System Requirements
--------------------------------------------------------------------------------
* Supported Platforms:
  - Linux: Ubuntu 20.04 LTS / 22.04 LTS, Debian 11/12 (Recommended).
  - Windows: Windows 10 or Windows 11 (64-bit) with WSL2 (Ubuntu) or native 
    PowerShell execution.
  - macOS: macOS 12 Monterey or newer (Apple Silicon / Intel).

--------------------------------------------------------------------------------
3.3 Database & Graph Engine Requirements
--------------------------------------------------------------------------------
* Database Management System: PostgreSQL (v14, v15, or v16).
* Graph Extension: Apache AGE (A Graph Extension for PostgreSQL).
  - Allows executing openCypher queries directly within SQL.
  - Initialization script provided in `DB/init_db.sql`.
* Spatial Extension (Optional): PostGIS (v3.0+) for GIS geometric indexing.
* Note: A zero-dependency fallback is integrated into all modules. If PostgreSQL 
  is not installed or offline, the codebase automatically falls back to 
  pre-configured static corridors without crashing.

--------------------------------------------------------------------------------
3.4 Python Runtime & Core Libraries
--------------------------------------------------------------------------------
* Python Version: Python 3.11.x or Python 3.12.x (64-bit).

* Core Dependencies and Verified Versions:
  - Machine Learning & Deep Learning:
    * torch (>= 2.1.0, CPU or CUDA)
    * lightgbm (>= 4.0.0)
    * prophet (>= 1.1.0) & cmdstanpy (>= 1.2.0)
    * scikit-learn (>= 1.3.0)
    * scipy (>= 1.11.0)
  - Optimization & Linear Programming:
    * PuLP (>= 2.8.0)
    * COIN-OR CBC Solver (bundled with PuLP for exact MILP baseline)
  - Graph & Geospatial Analysis:
    * networkx (>= 3.1)
    * psycopg2-binary (>= 2.9.0)
  - Data Processing & Visualization:
    * pandas (>= 2.0.0)
    * numpy (>= 1.24.0)
    * matplotlib (>= 3.7.0)
    * python-dateutil (>= 2.8.0)
    * holidays (>= 0.30)
  - API & Web Services:
    * fastapi (>= 0.100.0)
    * uvicorn (>= 0.22.0)
    * pydantic (>= 2.0.0)
    * requests (>= 2.28.0)
    * python-dotenv (>= 1.0.0)


================================================================================
4. SECTION C: DETAILED INSTRUCTIONS ON HOW TO EXECUTE THE SOURCE CODE
================================================================================

--------------------------------------------------------------------------------
4.1 Environment Setup & Virtual Environment Activation
--------------------------------------------------------------------------------

Option 1: Using the Existing Pre-configured Virtual Environment (Linux / WSL)
The workspace includes a pre-configured Python 3.12 virtual environment (`venv/`):

  # For Linux / WSL Users:
  cd /mnt/c/Users/raman/Documents/FreightOS
  source venv/bin/activate

Option 2: Creating a Fresh Virtual Environment (Cross-Platform)

  # On Linux / macOS / WSL:
  python3 -m venv freightos_env
  source freightos_env/bin/activate
  pip install --upgrade pip
  pip install torch lightgbm prophet pulp networkx psycopg2-binary \
              pandas numpy scipy scikit-learn matplotlib fastapi uvicorn \
              pydantic python-dotenv requests httpx

  # On Windows PowerShell:
  python -m venv freightos_env
  .\freightos_env\Scripts\Activate.ps1
  python -m pip install --upgrade pip
  pip install torch lightgbm prophet pulp networkx psycopg2-binary `
              pandas numpy scipy scikit-learn matplotlib fastapi uvicorn `
              pydantic python-dotenv requests httpx

--------------------------------------------------------------------------------
4.2 Database Configuration & Initialization (PostgreSQL + Apache AGE)
--------------------------------------------------------------------------------
FreightOS stores the topological rail network in PostgreSQL using the Apache AGE 
openCypher graph extension.

Step 1: Start PostgreSQL Service (WSL2 / Ubuntu)
Open a WSL Ubuntu terminal and start the PostgreSQL service:
  sudo service postgresql start
  sudo service postgresql status

  Verify Apache AGE and the `freight_network` graph are available:
    psql -h localhost -p 5432 -U postgres -d postgres -c "LOAD 'age'; SET search_path = ag_catalog, \"\$user\", public; SELECT * FROM ag_catalog.ag_graph;"

  Verify Windows PowerShell can reach WSL2 PostgreSQL on port 5432:
    Test-NetConnection -ComputerName 127.0.0.1 -Port 5432 | Select-Object TcpTestSucceeded

  (If TcpTestSucceeded is False while Postgres is running inside WSL, ensure
   `listen_addresses = '*'` in `/etc/postgresql/*/main/postgresql.conf`, verify
   `pg_hba.conf` allows local host connections, and run `sudo service postgresql restart`.)

Step 2: Configure Credentials
Inspect and edit `Module1/.env` if your local database credentials differ:
  DB_HOST=localhost
  DB_PORT=5432
  DB_NAME=postgres
  DB_USER=postgres
  DB_PASS=12345678

Step 3: Initialize Database and Graph Schema (First-Time Setup)
Run the provided SQL initialization script to enable Apache AGE and create 
the `freight_network` graph:
  psql -h localhost -p 5432 -U postgres -d postgres -f DB/init_db.sql

  (Note: If PostgreSQL/AGE is offline or not configured, the system automatically 
   switches to built-in fallback corridor topology, allowing full testing of 
   Module 2 and Module 3 without any database setup required).

--------------------------------------------------------------------------------
4.3 Module 1: Ingestion Gateway & Knowledge Graph Routing API
--------------------------------------------------------------------------------
Module 1 ingests rail geometry, stations, and track segments from OpenStreetMap, 
builds the graph topology, and exposes an asynchronous REST routing API.

Step 1: Ingest OSM Railway Data for Chennai Network
  cd Module1
  python ingest_chennai.py
  (Downloads OSM way segments, computes Haversine distances, and loads them 
   into the Apache AGE graph).

Step 2: Snap Stations and Optimize Junction Topology
  python snap_stations.py
  (Runs KD-Tree spatial snapping to link station points to track centerlines).

Step 3: Launch the FastAPI Knowledge Graph Server
  uvicorn main:app --reload --host 0.0.0.0 --port 8000

Step 4: Verify and Test Module 1 Endpoints
  Open your web browser or execute curl commands:
  - Interactive Swagger UI: http://localhost:8000/docs
  - Fetch Station List:
      curl -X GET "http://localhost:8000/api/v1/stations"
  - Compute Shortest Freight Route & Operational Cost:
      curl -X POST "http://localhost:8000/api/v1/route" -H "Content-Type: application/json" -d '{ "origin_station_id": "OSM_NODE_248545108","destination_station_id": "OSM_NODE_261716087","train_config": {"locomotive_type": "WAG_9","cargo_tonnage_tons": 1500.0,"tare_weight_tons": 500.0}}'

--------------------------------------------------------------------------------
4.4 Module 2: Cognitive Demand Forecasting & Evaluation Harness
--------------------------------------------------------------------------------
Module 2 converts macroeconomic statistics into 14-day multi-horizon freight demand 
forecasts across rail corridors.

Step 1: Run the Production Demand Forecaster
Navigate to `Module2` and execute `demand_pipeline_version3.py`:

  cd Module2

  # Default Model: Equal-weight Ensemble (LightGBM + Pooled Emb/Cal LSTM)
  python demand_pipeline_version3.py --model ensemble --n-corridors 8 --epochs 30

  # Available Model Selectors:
  #   --model ensemble    : 0.5 * LightGBM + 0.5 * Pooled Embedding LSTM
  #   --model pooled_emb  : Pooled LSTM with commodity embeddings & calendar covariates
  #   --model lightgbm    : Direct multi-horizon LightGBM regressor per corridor
  #   --model lstm        : Single-layer per-corridor LSTM with Cost-Matrix loss

Output: Emits the verified operational cargo requirements to:
  `Module2/data/forecasted_cargos.json`

Step 2: Run the Comprehensive Multi-Scenario Evaluation Harness
The evaluation harness executes a rolling-origin, leakage-controlled benchmark 
under both `baseline` and `hard` non-stationary regime shift scenarios:

  # Fast Smoke Test (1 seed, 3 corridors, 3 epochs):
  python module2_eval_harness.py --smoke

  # Focused Ensemble Study with Plot Generation:
  python module2_eval_harness.py --preset ensemble --plots

  # Comprehensive Benchmark (Multi-seed, Prophet, LightGBM, and DeepAR):
  python module2_eval_harness.py --require-prophet --plots

Evaluation Artifacts Generated in `Module2/module2_eval_out/`:
  - `results_long.csv`          : Raw predictions and block-level scores.
  - `summary_by_scenario.csv`   : Mean nMAE, Bias %, Asymmetric Cost, Pinball Loss.
  - `deepar_probabilistic.csv`  : Interval coverage, width, and CRPS scores.
  - `eval_summary.png`          : Multi-panel comparative bar and line plots.

Step 3: Run Model Comparison Visualizations
  python ModelComparison.py
  python multi_corridor_comparison.py
  (Generates `comparsionChart.png` and `multi_corridor_val_mae.png`).

--------------------------------------------------------------------------------
4.5 Module 3: Operational Optimization Engine & Virtual Coupling
--------------------------------------------------------------------------------
Module 3 ingests the 14-day cargo requirements from Module 2, provisions rakes, 
solves timetabling and wagon allocations via the Hybrid Elitist GA+OPT solver, 
and groups trains into dynamic Virtual Coupling platoons.

Step 1: Execute Main Optimization on Actual Demand
  cd Module3
  python run_module3.py

  The planner requests one Module 1 route per origin/destination pair. Set
  MODULE1_BASE_URL to override http://127.0.0.1:8000. Planning sums travel time
  over route legs. The twin uses the route distance and applies leg speed limits
  at their respective chainages. If Module 1 is unreachable, bundled Chennai
  routes use snapshot distances and an assumed 80 km/h. The dashboard API
  reports the source and speed limit on each corridor.

Execution Highlights:
  - Reads `Module2/data/forecasted_cargos.json` from any working directory.
    If missing, Module 3 runs the version 3 forecaster with four corridors
    and ten epochs, then reads the newly published file. Run Module 2
    explicitly to refresh an existing export or choose a different model.
  - Provisions realistic BCNHL / BOXNHL / BTPN freight rakes.
  - Solves the scheduling and allocation problem with a five-second target.
  - Displays train departure/arrival timetables and capacity utilization.
  - Computes Virtual Coupling (V2V) convoys with reduced 3-minute dynamic headways 
    and identified dynamic uncoupling siding points.

Step 2: Matched CBC and hybrid benchmark (from the repository root)
  python -m Module3.benchmarks.generate_instances --suite chennai
  python -m Module3.benchmarks.run_benchmark --split pilot --policy hard --resume
  python -m Module3.benchmarks.run_benchmark --split pilot --policy soft --resume
  python -m Module3.benchmarks.statistics
  python -m Module3.benchmarks.plot_results

See plan.md and Module3/benchmarks/README.md for the full experiment.
The hard-policy pilot produced three higher M3 service scores and one tie
against time-limited CBC on four synthetic cases. The 3x target is unverified.
The original GAMS export is an allocation illustration only. Historical
scalability tables compare different constraints and cannot prove optimality.

4.6 Module 4: SimPy/Mesa Digital Twin, Telemetry & FastAPI Service
--------------------------------------------------------------------------------
Module 4 validates Module 3 dispatch schedules under continuous locomotive physics,
yard crane queues, moving-block V2V braking envelopes, and geospatial streaming.

Step 1: Run the In-Process Pipeline Driver
  python -m Module4.run_module4
  (Executes Module 2 -> Module 3 -> Tier 1 (<0.5 ms) -> Tier 2 SimPy/Mesa
   co-simulation and emits `Module4/latest_pipeline_run.json`).

Step 2: Run the Module 4 Verification Suite (84 Tests)
  python -m pytest Module4 -v
  (Covers calibration proofs, SimPy yard/track locks, physics, Hypothesis safety
   properties, geospatial interpolation, and FastAPI/WebSocket endpoints).

Step 3: Start the Module 4 FastAPI + WebSocket Service (Port 8004)
  python -m uvicorn Module4.api:app --host 127.0.0.1 --port 8004

Key Module 4 API Endpoints:
  - GET  /health                   : Service health & loaded freight_network source
  - GET  /api/v1/sim/network       : Chennai stations, sidings, and rail ways
  - POST /api/v1/sim/run           : Runs pipeline & returns full replay + TripsLayer data
  - POST /api/v1/sim/plan          : Simulates a custom Module 3 Plan JSON
  - POST /execute-co-sim           : Validates a proposed change against a stored run_id and returns evaluated_run_id
  - WS   /ws/sim                   : Live paced WebSocket telemetry stream + controls

--------------------------------------------------------------------------------
4.7 Module 5: Graph-RAG Copilot & Two-Gate Gatekeeper Service
--------------------------------------------------------------------------------
Module 5 adds a natural-language Graph-RAG Copilot and a Two-Gate Systemic Triage
Gatekeeper that blocks hallucinated IDs and unconfirmed or unsafe dispatches.

Step 1 (Optional): Start Local Ollama for LLM + Embeddings
  ollama serve
  ollama pull phi3:latest
  ollama pull nomic-embed-text:latest
  (If Ollama is offline, Module 5 automatically uses its zero-hallucination
   deterministic grounded fallback).

Step 2: Run the Module 5 Verification Suite (5 Tests)
  python -m pytest Module5/test_module5.py -v

Step 3: Start the Module 5 FastAPI Service (Port 8005)
  python -m uvicorn Module5.api:app --host 127.0.0.1 --port 8005

Key Module 5 API Endpoints:
  - GET  /health                   : Module 5, Ollama, and Module 4 connectivity status
  - GET  /api/v1/copilot/context   : Active trains, corridors, commodities, and Ollama status
  - GET  /api/v1/copilot/audit     : Recent Gatekeeper decisions (`Module5/audit_log.jsonl`)
  - POST /api/v1/copilot/chat      : Graph-RAG query answering or Gate 1 intent extraction
  - POST /api/v1/triage-validation : Two-Gate validation (Gate 1 HTTP 422 if unconfirmed;
                                     Gate 2 invokes Module 4 over HTTP)

--------------------------------------------------------------------------------
4.8 React + Deck.gl Web UI: Running Instructions, Pipeline & Controls Guide
--------------------------------------------------------------------------------
The Web UI connects the full FreightOS pipeline in real time:
  Module 2 (forecasted_cargos.json) -> Module 3 (GA+OPT + V2V Convoys) ->
  Module 4 (SimPy/Mesa + geo.py Chennai Polylines + WebSocket/REST :8004) ->
  React + Deck.gl Map + Module 5 Safe Copilot (:8005)

A. Starting the Full Web Stack (3 Terminals from Repo Root)
  Terminal 1 (Module 4 Simulation & WebSocket API):
    python -m uvicorn Module4.api:app --host 127.0.0.1 --port 8004

  Terminal 2 (Module 5 Graph-RAG & Gatekeeper API):
    python -m uvicorn Module5.api:app --host 127.0.0.1 --port 8005

  Terminal 3 (Frontend UI - first time run `npm.cmd install`):
    cd frontend
    npm.cmd install
    npm.cmd run dev
    (Note: On Windows PowerShell, use `npm.cmd` if `npm.ps1` is restricted).

  Open in browser: http://localhost:5173/

B. What Every Button, Toggle & Panel Does in the Web UI

1. Top Header Bar
   - Network Indicator        : Shows spatial source (`osm_chennai_snapshot`,
                                `apache_age`, or `synthetic_fallback`).
   - WS Status Badge          : In `WS Stream` mode, shows `WS connected` (green)
                                or connection state.
   - Safety Verdict Pill      : Overall simulation safety verdict:
                                `ACCEPT` (green, 0 hazards),
                                `DEGRADED` (amber, safe via moving-block braking),
                                `REJECT` (red, headway or collision violation).

2. Left Panel: Simulation Controls
   - `WS Stream` / `REST Replay` :
       * `WS Stream`: Streams live paced frames from `WS /ws/sim` and sends
         play/pause/seek/speed/rerun commands back to FastAPI over WebSocket.
       * `REST Replay`: Fetches the complete pre-computed run via
         `POST /api/v1/sim/run` for smooth client-side timeline scrubbing.
   - `Demand Window` (`30 units` / `60 units` / `112 units`):
       Selects how many forecasted cargo orders from Module 2 are dispatched
       (e.g., `30` provisions 6 rakes across 3 corridors; `60` provisions 10 rakes
       across 5 corridors).
   - `Locomotive Traction Model` dropdown:
       Switches continuous traction/braking physics between `WAG-9` (Electric),
       `WAG-12B` (Heavy Twin Electric), and `WDG-4D` (Diesel).
   - `V2V Moving-Block` checkbox:
       * Checked (default): Enables conservative moving-block braking so trailing
         trains slow safely behind a stalled or slower leader.
       * Unchecked: Disables moving-block reaction to expose raw unmitigated
         collisions and braking margin violations in red.
   - `Yard Loading & Dwell` checkbox:
       * Checked: Simulates SimPy gantry crane slot contention & crew dwell
         (`dwelling` state at origin yards).
       * Unchecked: Uses instantaneous yard release (`YardParams.instant()`).
   - `Inject Mid-Line Breakdown` checkbox:
       Injects a 75-minute mechanical stall at km 30 on the lead train of a
       multi-train corridor. Combine with unchecked `V2V Moving-Block` to
       visualize a red `REAR_END_COLLISION`.
   - `30s Headway Stress` checkbox:
       Forces a 30-second segment lock release on a follower train to trigger and
       inspect red `DEPARTURE_CLEARANCE` / `HEADWAY` violations.
   - `Run Digital Twin` button:
       Re-runs Module 4 with the selected parameters (over WebSocket `"rerun"` or
       REST `POST /api/v1/sim/run`) and updates the map, trips, and alerts.
   - `Tier 1 / Tier 2` & `Max V2V Delay`:
       Displays analytic triage time (ms), SimPy/Mesa co-sim time (ms), and peak
       follower braking delay (seconds).

3. Center Map Canvas (Deck.gl + MapLibre GL)
   - Mouse Drag / Scroll / Right-Drag: Pan, zoom, and tilt/rotate 3D camera.
   - Animated Trails (`TripsLayer`): Cyan/amber/red trails showing train motion
     along actual Chennai `freight_network` rail geometry.
   - Train Heads (`ScatterplotLayer`):
       * Green = `running`, Amber = `dwelling` (yard/stall), Gold = `waiting_siding`,
         Slate = `arrived`, Crimson Red = active safety/headway violation.
       * Hover for speed, chainage (km), cargo load (t), and violation details;
         click any train to select and focus the camera on it.
   - Stations & Sidings (`ScatterplotLayer`):
       * Blue/White circles = Stations & Yards; Purple circles = Sidings (pulse
         bright gold/amber whenever a train is holding in `waiting_siding`).
   - Pulsing Red Rings: Highlight exact geo-coordinates of active safety events.

4. Right Panel — Tab 1: `Fleet & Alerts`
   - `Headway & Safety Alerts` list: Lists every violation (`kind`, train pair,
     chainage, actual vs. required gap). Clicking any red alert card pauses
     playback, jumps the clock to the violation timestamp, and zooms to it.
   - `Live Fleet Telemetry` list: Shows every train's live state, corridor, speed
     (km/h), and chainage (km). Clicking a train centers the map on it.

5. Right Panel — Tab 2: `Safe Copilot` (Module 5)
   - Status Strip & `Use LLM` checkbox: Displays `Ollama phi3:latest` (or
     `Grounded Fallback`). Uncheck `Use LLM` to force instant deterministic mode.
   - Quick Prompt Chips:
       * `Coal Corridors`: Asks Graph-RAG about Coal corridors and lowest-cost
         locomotives.
       * `Validate Dispatch`: Checks the first displayed train on its assigned corridor.
       * `30s Headway Test`: Stages a 30s headway stress test
         (`REJECTED_BY_SIMULATOR`).
       * `Hallucination Guard`: Tests a nonexistent train (`TRAIN_FAKE_999`) to
         demonstrate the anti-hallucination filter (`REJECTED_HALLUCINATION`).
   - `Read-Only Cypher` & `Retrieved Ground Truth`: Expandable provenance showing
     the executed Cypher query and retrieved graph/fleet facts.
   - `Gate 1: Confirm Intent` Card (for dispatch commands):
       * Editable `Target Train` and `Route / Corridor` fields with a `Grounded`
         or `Hallucination Flag` badge.
       * `Confirm & Run Gate 2` button: Sets `operator_confirmed_intent=true`,
         calls Module 5 `POST /api/v1/triage-validation` -> Module 4 Gate 2, and
         logs the decision to `Module5/audit_log.jsonl`.
       * `Test Unconfirmed` button: Submits with `operator_confirmed_intent=false`
         to demonstrate Gate 1 blocking unconfirmed actuation with HTTP `422`.
       * `View audit record` retrieves the matching recent Gatekeeper decision.
       * `Replay evaluated run` button (shown after simulation):
         Fetches the stored evaluated_run_id for replay. Proposals are tied to the
         displayed run_id. After changing runs, submit the command again.
         Individual wagon IDs are unavailable in the current cargo-level plan.
   - Chat Input & Send Button: Ask any Graph-RAG question or type a custom command
     (e.g., `"Hold TRAIN_BOXNHL_002 by 1.0 hours"`).

6. Bottom Playback Bar
   - `Play / Pause` button: Starts or pauses timeline playback.
   - `Restart` button: Resets the simulation clock to the start timestamp.
   - `T+HH:MM:SS` Clock & Timeline Scrubber: Drag to scrub through the entire
     dispatch window; red vertical tick marks indicate safety violation times.
   - Speed Multiplier (`30x`, `60x`, `120x`, `300x`): Controls playback speed.
   - Color Legend: Quick reference for train states, violations, stations, and sidings.

--------------------------------------------------------------------------------
4.9 Integrated End-to-End Pipeline Execution
--------------------------------------------------------------------------------
To run the complete dataflow sequentially from demand forecasting to operational 
optimization and co-simulation verification:

  # 1. Generate multi-corridor forecasts and export cargo payloads:
  python Module2/demand_pipeline_version3.py --model ensemble --n-corridors 8 --epochs 25

  # 2. Run fleet dispatch optimization and virtual coupling platooning:
  python Module3/run_module3.py

  # 3. Run Module 4 multi-fidelity co-simulation & Gatekeeper payload generation:
  python -m Module4.run_module4

  # 4. Launch Module 4 (8004), Module 5 (8005), and Frontend (5173) per Section 4.8.

--------------------------------------------------------------------------------
4.10 Troubleshooting & Common Issues FAQ
--------------------------------------------------------------------------------
Q1: "psycopg2.OperationalError: could not connect to server: Connection refused"
A1: PostgreSQL is either not installed or not running on port 5432.
    Solution: You do not need to install PostgreSQL to test the pipelines. 
    The scripts catch connection errors and automatically fall back to static 
    pre-configured corridors. If you wish to use PostgreSQL, start the service:
    `sudo service postgresql start` (Linux) or run PostgreSQL Windows Service.

Q2: "ModuleNotFoundError: No module named 'prophet'"
A2: Prophet requires cmdstanpy. If installing on Windows or minimal Linux environments:
    `pip install prophet cmdstanpy`
    If prophet is omitted, the evaluation harness automatically falls back 
    to Fourier-OLS decomposition and labels it accordingly.

Q3: "Where are the outputs and plots saved?"
A3: - Cargo JSON payload: `Module2/data/forecasted_cargos.json`
    - Module 2 evaluation tables & plots: `Module2/module2_eval_out/`
    - Module 3 benchmark plots & GAMS files: `Module3/data/`
    - Module 4 latest pipeline run & geo snapshot: `Module4/latest_pipeline_run.json`,
      `Module4/data/chennai_freight_network.json`
    - Module 5 Gatekeeper audit log: `Module5/audit_log.jsonl`

Q4: "npm cannot be loaded because running scripts is disabled on Windows PowerShell"
A4: Run `npm.cmd install` and `npm.cmd run dev` inside `frontend/` instead of `npm`.

Q5: "Safe Copilot says Grounded Fallback instead of Ollama phi3:latest"
A5: Ensure Ollama is running (`ollama serve`) and `phi3:latest` + `nomic-embed-text:latest`
    are pulled (`ollama list`). Module 5 remains fully functional in Grounded Fallback mode.

================================================================================
                                END OF README
================================================================================


BROWSER ACCEPTANCE AND SUBMISSION
---------------------------------
Open output/pdf/FreightOS-final-report.pdf for the final report, architecture
defense and rehearsal. The recorded run used deterministic Copilot parsing.
Run python submission/verify_evidence.py to verify the archived replay locally.
See submission/Rehearsal.md for the Chrome test and fresh-run instructions.
