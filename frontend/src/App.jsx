import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Activity, Bot, Radio, ShieldCheck } from "lucide-react";
import MapCanvas from "./components/MapCanvas.jsx";
import ControlDrawer from "./components/ControlDrawer.jsx";
import TelemetryPanel from "./components/TelemetryPanel.jsx";
import CopilotDrawer from "./components/CopilotDrawer.jsx";
import PlaybackBar from "./components/PlaybackBar.jsx";
import PassengerPanel from "./components/PassengerPanel.jsx";
import BenchmarkPanel from "./components/BenchmarkPanel.jsx";

const DEFAULT_VIEW = {
  longitude: 80.21,
  latitude: 13.13,
  zoom: 10.2,
  pitch: 36,
  bearing: 0,
};

function computeCorridorView(corridors) {
  if (!corridors?.length) return DEFAULT_VIEW;
  let minLon = Infinity, maxLon = -Infinity, minLat = Infinity, maxLat = -Infinity;
  for (const c of corridors) {
    for (const [lon, lat] of c.path || []) {
      minLon = Math.min(minLon, lon);
      maxLon = Math.max(maxLon, lon);
      minLat = Math.min(minLat, lat);
      maxLat = Math.max(maxLat, lat);
    }
  }
  if (!Number.isFinite(minLon)) return DEFAULT_VIEW;
  return {
    longitude: (minLon + maxLon) / 2,
    latitude: (minLat + maxLat) / 2,
    zoom: Math.min(14, Math.max(8, Math.log2(420 / Math.max(maxLon-minLon,(maxLat-minLat)*1.4,.005)))),
    pitch: 36,
    bearing: 0,
  };
}

function findEventsAtTime(frames, t) {
  if (!frames?.length) return [];
  let lo = 0, hi = frames.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (frames[mid].t <= t) lo = mid;
    else hi = mid - 1;
  }
  return frames[lo]?.events || [];
}

export default function App() {
  const [params, setParams] = useState({
    n_cargos: 30,
    loco_type: "WAG_9",
    simulate_yard: true,
    mitigated: true,
    force_headway_s: null,
    inject_breakdown: false,
    passenger_aware: false,
    use_stgnn: true,
    benchmark_corridor: null,
    benchmark_scenario: 48,
  });
  const [mode, setMode] = useState("stream"); // "stream" (WebSocket) | "replay" (REST)
  const [simData, setSimData] = useState(null);
  const [simTime, setSimTime] = useState(0);
  const [streamEvents, setStreamEvents] = useState([]);
  const [playing, setPlaying] = useState(true);
  const [speed, setSpeed] = useState(120);
  const [loading, setLoading] = useState(true);
  const [wsStatus, setWsStatus] = useState("connecting");
  const [errorMsg, setErrorMsg] = useState(null);
  const [viewState, setViewState] = useState(DEFAULT_VIEW);
  const [selectedTrainId, setSelectedTrainId] = useState(null);
  const [rightTab, setRightTab] = useState("telemetry"); // "telemetry" | "copilot"
  const [benchmarkCorridors, setBenchmarkCorridors] = useState([]);
  const [catalogError, setCatalogError] = useState(null);
  useEffect(() => {
    const controller = new AbortController();
    fetch('/api/v1/sim/benchmark-corridors', {signal:controller.signal})
      .then(r => { if (!r.ok) throw new Error('Corridor list unavailable'); return r.json(); })
      .then(data => setBenchmarkCorridors(data.corridors))
      .catch(e => {if(e.name !== 'AbortError') setCatalogError(e.message);});
    return () => controller.abort();
  }, []);

  const wsRef = useRef(null);
  const replayRequest = useRef(0);
  const rafRef = useRef(null);
  const lastWallRef = useRef(null);

  const minTime = simData?.time_range?.min_s ?? 0;
  const maxTime = simData?.time_range?.max_s ?? 3600;

  // WebSocket Stream connection
  useEffect(() => {
    if (mode !== "stream") {
      if (wsRef.current) {
        wsRef.current.close();
        wsRef.current = null;
      }
      return;
    }

    let disposed = false;
    let ws = null;
    setLoading(true);
    setErrorMsg(null);
    setWsStatus("connecting");

    // Defer socket creation by one tick so React StrictMode's synthetic cleanup
    // cancels before opening a transient WebSocket.
    const connectTimer = setTimeout(() => {
      if (disposed) return;
      const proto = window.location.protocol === "https:" ? "wss" : "ws";
      const wsUrl = `${proto}://${window.location.host}/ws/sim`;
      ws = new WebSocket(wsUrl);
      wsRef.current = ws;

      ws.onopen = () => {
        if (disposed) return;
        setErrorMsg(null);
        setWsStatus("connected");
        ws.send(JSON.stringify({ action: "speed", speed }));
      };

      ws.onmessage = (evt) => {
        if (disposed) return;
        const msg = JSON.parse(evt.data);
        if (msg.type === "init") {
          setSimData(msg);
          if (msg.benchmark) setRightTab('comparison');
          setSimTime(msg.time_range?.min_s ?? 0);
          setStreamEvents([]);
          setPlaying(true);
          setLoading(false);
          setViewState(computeCorridorView(msg.corridors));
        } else if (msg.type === 'error') {
          setErrorMsg(typeof msg.detail === 'string' ? msg.detail : JSON.stringify(msg.detail));
          setLoading(false);
        } else if (msg.type === "frame") {
          setSimTime(msg.t);
          setStreamEvents(msg.events || []);
        } else if (msg.type === "complete") {
          setPlaying(false);
        }
      };

      ws.onerror = () => {
        if (disposed) return;
        setWsStatus("error");
        setErrorMsg("WebSocket connection error — is Module 4 FastAPI running on port 8004?");
        setLoading(false);
      };

      ws.onclose = () => {
        if (disposed) return;
        setWsStatus("closed");
      };
    }, 0);

    return () => {
      disposed = true;
      clearTimeout(connectTimer);
      if (ws) {
        ws.close();
        if (wsRef.current === ws) wsRef.current = null;
      }
    };
  }, [mode]);

  // REST Replay runner
  const fetchReplay = useCallback(async (reqParams, runId) => {
    const request = ++replayRequest.current;
    setLoading(true);
    setErrorMsg(null);
    try {
      const res = runId
        ? await fetch(`/api/v1/sim/runs/${encodeURIComponent(runId)}`)
        : await fetch("/api/v1/sim/run", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(reqParams),
          });
      if (!res.ok) { const error = await res.json().catch(() => ({})); throw new Error(error.detail || `HTTP ${res.status}`); }
      const payload = await res.json();
      if (request !== replayRequest.current) return;
      if (runId && payload.run_id !== runId) throw new Error("Replay ID mismatch");
      setSimData(payload);
      if (payload.benchmark) setRightTab('comparison');
      setSimTime(payload.time_range?.min_s ?? 0);
      setPlaying(true);
      setViewState(computeCorridorView(payload.corridors));
    } catch (err) {
      if (request === replayRequest.current) setErrorMsg(`Could not load replay (${err.message}).`);
    } finally {
      if (request === replayRequest.current) setLoading(false);
    }
  }, []);

  const changeMode = (nextMode) => {
    if (nextMode === mode) return;
    ++replayRequest.current;
    setMode(nextMode);
    if (nextMode === "replay") fetchReplay(params);
  };

  // Client-side RAF loop for REST Replay mode
  useEffect(() => {
    if (mode !== "replay" || !playing || !simData) {
      lastWallRef.current = null;
      return;
    }
    const tick = (now) => {
      if (lastWallRef.current !== null) {
        const dtWall = (now - lastWallRef.current) / 1000;
        setSimTime((prev) => {
          const next = prev + dtWall * speed;
          if (next >= maxTime) {
            setPlaying(false);
            return maxTime;
          }
          return next;
        });
      }
      lastWallRef.current = now;
      rafRef.current = requestAnimationFrame(tick);
    };
    rafRef.current = requestAnimationFrame(tick);
    return () => {
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
      lastWallRef.current = null;
    };
  }, [mode, playing, speed, simData, maxTime]);

  const liveEvents = useMemo(() => {
    if (mode === "stream") return streamEvents;
    return findEventsAtTime(simData?.frames, simTime);
  }, [mode, streamEvents, simData, simTime]);

  const handleRun = (overrideParams) => {
    const reqParams = overrideParams && !overrideParams.nativeEvent ? overrideParams : params;
    if (mode === "stream" && wsRef.current?.readyState === WebSocket.OPEN) {
      setLoading(true);
      wsRef.current.send(JSON.stringify({ action: "rerun", params: reqParams }));
    } else {
      setMode("replay");
      fetchReplay(reqParams);
    }
  };

  const handlePreviewSimulation = (evaluatedRunId) => {
    setMode("replay");
    fetchReplay(null, evaluatedRunId);
  };

  const handleTogglePlay = () => {
    const next = !playing;
    setPlaying(next);
    if (mode === "stream" && wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ action: next ? "play" : "pause" }));
    } else if (next && simTime >= maxTime) {
      setSimTime(minTime);
    }
  };

  const handleRestart = () => {
    setSimTime(minTime);
    setPlaying(true);
    if (mode === "stream" && wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ action: "restart" }));
    }
  };

  const handleSeek = (t) => {
    setSimTime(t);
    if (mode === "stream" && wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ action: "seek", t }));
    }
  };

  const handleSpeedChange = (spd) => {
    setSpeed(spd);
    if (mode === "stream" && wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ action: "speed", speed: spd }));
    }
  };

  const handleSelectTrain = (tid, ev) => {
    setSelectedTrainId(tid);
    const target = ev || liveEvents.find((e) => e.train_id === tid);
    if (target) {
      setViewState((vs) => ({
        ...vs,
        longitude: target.lon,
        latitude: target.lat,
        zoom: Math.max(vs.zoom, 11.4),
      }));
    }
  };

  const handleJumpToHazard = (ev) => {
    handleSeek(ev.t);
    setPlaying(false);
    if (mode === "stream" && wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ action: "pause" }));
    }
    setViewState((vs) => ({
      ...vs,
      longitude: ev.lon,
      latitude: ev.lat,
      zoom: 12.0,
    }));
  };

  const verdict = simData?.verdict || "PENDING";
  const verdictCls =
    verdict === "ACCEPT"
      ? "border-emerald-500/50 bg-emerald-500/15 text-emerald-300"
      : verdict === "DEGRADED"
      ? "border-amber-500/50 bg-amber-500/15 text-amber-300"
      : verdict === "REJECT"
      ? "border-red-500/50 bg-red-500/20 text-red-300"
      : "border-slate-700 bg-slate-800 text-slate-300";

  return (
    <div className="relative h-screen w-screen overflow-hidden bg-slate-950 text-slate-100">
      <MapCanvas
        simData={simData}
        simTime={simTime}
        liveEvents={liveEvents}
        viewState={viewState}
        onViewStateChange={setViewState}
        selectedTrainId={selectedTrainId}
        onSelectTrain={handleSelectTrain}
      />

      {/* Top HUD Bar */}
      <header className="pointer-events-none absolute inset-x-4 top-4 z-20 flex flex-wrap items-center justify-between gap-3">
        <div className="pointer-events-auto flex items-center gap-3 rounded-xl border border-slate-800/90 bg-slate-900/90 px-4 py-2.5 shadow-xl backdrop-blur-md">
          <Activity className="h-5 w-5 text-cyan-400" />
          <div>
            <div className="text-sm font-semibold tracking-tight text-white">
              FreightOS Module 4 — Digital Twin Telemetry
            </div>
            <div className="text-[11px] text-slate-400">
              SimPy + Mesa Co-Simulation • Network:{" "}
              <span className="font-mono text-slate-200">
                {simData?.network_source || "loading..."}
              </span>
            </div>
          </div>
        </div>

        <div className="pointer-events-auto flex items-center gap-2.5 rounded-xl border border-slate-800/90 bg-slate-900/90 px-4 py-2 shadow-xl backdrop-blur-md">
          {mode === "stream" && (
            <span className="flex items-center gap-1.5 text-[11px] text-slate-300 pr-2 border-r border-slate-800">
              <Radio
                className={`h-3.5 w-3.5 ${
                  wsStatus === "connected" ? "text-emerald-400 animate-pulse" : "text-amber-400"
                }`}
              />
              WS {wsStatus}
            </span>
          )}
          {simData?.run_id && (
            <div className="text-right text-[11px] text-slate-400">
              Run <code data-testid="displayed-run" className="text-cyan-200">{simData.run_id}</code>
              {simData.summary?.source_run_id && <div>Source <code>{simData.summary.source_run_id}</code></div>}
            </div>
          )}
          <span className="text-[11px] text-slate-400">{simData?.passenger?.coverage_status === "incomplete" ? "UNVERIFIED DEMO" : "Safety Verdict"}</span>
          <span className={`rounded-md border px-2.5 py-0.5 font-mono text-xs font-semibold ${verdictCls}`}>
            {verdict}
          </span>
        </div>
      </header>

      {errorMsg && (
        <div className="absolute left-1/2 top-20 z-30 -translate-x-1/2 rounded-lg border border-red-500/50 bg-red-950/90 px-4 py-2 text-xs text-red-200 shadow-xl">
          {errorMsg}
        </div>
      )}

      {/* Left Controls */}
      <div className="pointer-events-none absolute left-4 top-22 z-20">
        <ControlDrawer
          params={params}
          onChange={setParams}
          onRun={handleRun}
          loading={loading}
          mode={mode}
          onModeChange={changeMode}
          summary={simData?.summary}
          benchmarkCorridors={benchmarkCorridors}
          catalogError={catalogError}
        />
      </div>

      {/* Right Telemetry & Module 5 Copilot Panel */}
      <div className="pointer-events-none absolute right-4 top-22 z-20">
        <div className="pointer-events-auto flex max-h-[calc(100vh-11rem)] w-96 flex-col gap-3 rounded-xl border border-slate-800/90 bg-slate-900/90 p-3.5 shadow-2xl backdrop-blur-md">
          <div className="grid grid-cols-4 gap-1 rounded-lg bg-slate-950 p-1 text-[11px]">
            <button type="button" onClick={() => setRightTab('comparison')} className={`rounded-md py-1.5 ${rightTab === 'comparison' ? 'bg-cyan-500/20 text-cyan-200' : 'text-slate-400'}`}>Compare</button>
            <button type="button" onClick={() => setRightTab("passengers")} className={`rounded-md py-1.5 ${rightTab === "passengers" ? "bg-amber-500/20 text-amber-200" : "text-slate-400"}`}>Passengers</button>
            <button
              type="button"
              onClick={() => setRightTab("telemetry")}
              className={`flex items-center justify-center gap-1.5 rounded-md py-1.5 font-medium transition ${
                rightTab === "telemetry"
                  ? "bg-cyan-500/20 text-cyan-300 border border-cyan-500/40"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              <ShieldCheck className="h-3.5 w-3.5" />
              Fleet & Alerts
              {(simData?.safety_events?.length ?? 0) > 0 && (
                <span className="rounded-full bg-red-500/25 px-1.5 text-[10px] font-bold text-red-300">
                  {simData.safety_events.length}
                </span>
              )}
            </button>
            <button
              type="button"
              onClick={() => setRightTab("copilot")}
              className={`flex items-center justify-center gap-1.5 rounded-md py-1.5 font-medium transition ${
                rightTab === "copilot"
                  ? "bg-cyan-500/20 text-cyan-300 border border-cyan-500/40"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              <Bot className="h-3.5 w-3.5" />
              Safe Copilot
            </button>
          </div>

          {rightTab === 'comparison' ? <BenchmarkPanel benchmark={simData?.benchmark} loading={loading} onReplay={selectedMode => {
            const next={...params,benchmark_corridor:simData.benchmark.corridor_id,benchmark_scenario:simData.benchmark.scenario_id,
              use_stgnn:selectedMode==='stgnn',inject_breakdown:false,force_headway_s:null,delay_hrs:0,reroute_train_id:null};
            setParams(next);handleRun(next);
          }} /> : rightTab === "passengers" ? <PassengerPanel report={simData?.passenger} /> : rightTab === "telemetry" ? (
            <TelemetryPanel
              liveEvents={liveEvents}
              safetyEvents={simData?.safety_events || []}
              selectedTrainId={selectedTrainId}
              onSelectTrain={handleSelectTrain}
              onJumpToHazard={handleJumpToHazard}
            />
          ) : (
            <CopilotDrawer
              runId={loading ? null : simData?.run_id}
              trains={simData?.trains || []}
              onPreviewSimulation={handlePreviewSimulation}
            />
          )}
        </div>
      </div>

      {/* Bottom Playback Bar */}
      <div className="pointer-events-none absolute inset-x-4 bottom-4 z-20 mx-auto max-w-4xl">
        <PlaybackBar
          simTime={simTime}
          minTime={minTime}
          maxTime={maxTime}
          playing={playing}
          speed={speed}
          safetyEvents={simData?.safety_events || []}
          onTogglePlay={handleTogglePlay}
          onRestart={handleRestart}
          onSeek={handleSeek}
          onSpeedChange={handleSpeedChange}
        />
      </div>
    </div>
  );
}
