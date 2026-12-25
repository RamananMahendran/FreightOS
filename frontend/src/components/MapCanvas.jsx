import React, { useEffect, useMemo, useRef, useState } from "react";
import DeckGL from "@deck.gl/react";
import { PathLayer, ScatterplotLayer } from "@deck.gl/layers";
import { TripsLayer } from "@deck.gl/geo-layers";
import maplibregl from "maplibre-gl";

const CARTO_DARK_STYLE = "https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json";
const FALLBACK_DARK_STYLE = {
  version: 8,
  sources: {},
  layers: [
    {
      id: "background",
      type: "background",
      paint: { "background-color": "#070b14" },
    },
  ],
};

const STATE_RGB = {
  running: [16, 185, 129],        // Emerald
  dwelling: [245, 158, 11],       // Amber
  waiting_siding: [250, 204, 21], // Gold
  waiting_origin: [250, 204, 21],
  arrived: [148, 163, 184],       // Slate
  scheduled: [100, 116, 139],     // Muted slate
};

function getTrainColor(ev) {
  if (ev.violation) return [239, 68, 68, 255];
  if (ev.service_type === 'passenger') return [192,132,252,255];
  const base = STATE_RGB[ev.state] || [148, 163, 184];
  return [...base, ev.state === "scheduled" ? 130 : 255];
}

function getTripColor(trip) {
  if (trip.violation) return [239, 68, 68, 255];
  if (trip.service_type === 'passenger') return [192,132,252,240];
  if (trip.state === "dwelling") return [245, 158, 11, 230];
  if (trip.state === "waiting_siding") return [250, 204, 21, 210];
  return [34, 211, 238, 240];
}

function MapLibreBackdrop({ viewState }) {
  const containerRef = useRef(null);
  const mapRef = useRef(null);

  useEffect(() => {
    if (!containerRef.current || mapRef.current) return;
    const map = new maplibregl.Map({
      container: containerRef.current,
      style: CARTO_DARK_STYLE,
      center: [viewState.longitude, viewState.latitude],
      zoom: viewState.zoom,
      pitch: viewState.pitch || 0,
      bearing: viewState.bearing || 0,
      interactive: false,
      attributionControl: false,
    });

    map.on("load", () => {
      map.resize();
    });

    map.on("error", () => {
      // Fallback cleanly to offline dark canvas if Carto tiles cannot be reached
      if (map.getStyle()?.layers?.[0]?.id !== "background") {
        map.setStyle(FALLBACK_DARK_STYLE);
      }
    });

    const ro = new ResizeObserver(() => map.resize());
    ro.observe(containerRef.current);

    mapRef.current = map;
    return () => {
      ro.disconnect();
      map.remove();
      mapRef.current = null;
    };
  }, []);

  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    map.jumpTo({
      center: [viewState.longitude, viewState.latitude],
      zoom: viewState.zoom,
      pitch: viewState.pitch || 0,
      bearing: viewState.bearing || 0,
    });
  }, [viewState]);

  return (
    <div
      ref={containerRef}
      style={{ position: "absolute", inset: 0, width: "100%", height: "100%" }}
      className="pointer-events-none"
    />
  );
}

export default function MapCanvas({
  simData,
  simTime,
  liveEvents,
  viewState,
  onViewStateChange,
  selectedTrainId,
  onSelectTrain,
}) {
  const [hoverInfo, setHoverInfo] = useState(null);

  const occupiedSidings = useMemo(() => {
    const s = new Set();
    for (const ev of liveEvents) {
      if (ev.state === "waiting_siding" && ev.siding_id) {
        s.add(ev.siding_id);
      }
    }
    return s;
  }, [liveEvents]);

  const activeSafetyEvents = useMemo(() => {
    if (!simData?.safety_events) return [];
    return simData.safety_events.filter(
      (ev) => simTime >= ev.t - 30 && simTime <= ev.t + 240
    );
  }, [simData, simTime]);

  const pulseFactor = useMemo(() => {
    // Smooth periodic pulse driven by simTime
    return 0.5 + 0.5 * Math.sin((simTime / 15) * Math.PI);
  }, [simTime]);

  const layers = useMemo(() => {
    if (!simData) return [];

    return [
      // 1. Background freight_network track mesh
      new PathLayer({
        id: "freight-network-mesh",
        data: simData.track_lines || [],
        getPath: (d) => d.coords,
        getColor: (d) =>
          d.railway === "siding" || d.railway === "spur"
            ? [71, 85, 105, 80]
            : [51, 65, 85, 110],
        getWidth: (d) => (d.railway === "rail" ? 2 : 1.2),
        widthUnits: "pixels",
        widthMinPixels: 1,
        pickable: false,
      }),

      // 2. Active simulation corridors
      new PathLayer({
        id: "active-corridors",
        data: simData.corridors || [],
        getPath: (d) => d.path,
        getColor: [56, 189, 248, 125],
        getWidth: 4,
        widthUnits: "pixels",
        widthMinPixels: 3,
        capRounded: true,
        jointRounded: true,
        pickable: true,
      }),

      // 3. Animated TripsLayer along track geometry
      new TripsLayer({
        id: "train-trips",
        data: simData.trips || [],
        getPath: (d) => d.path,
        getTimestamps: (d) => d.timestamps,
        getColor: getTripColor,
        opacity: 0.95,
        widthMinPixels: 5,
        capRounded: true,
        jointRounded: true,
        trailLength: 900,
        currentTime: simTime,
      }),

      // 4. Stations & Yards (ScatterplotLayer)
      new ScatterplotLayer({
        id: "stations-layer",
        data: simData.stations || [],
        getPosition: (d) => [d.lon, d.lat],
        getRadius: (d) => (d.active ? 550 : 240),
        radiusUnits: "meters",
        radiusMinPixels: 4,
        radiusMaxPixels: 11,
        getFillColor: (d) =>
          d.active
            ? d.kind === "yard"
              ? [14, 165, 233, 220]
              : [226, 232, 240, 220]
            : [100, 116, 139, 110],
        getLineColor: (d) => (d.active ? [255, 255, 255, 220] : [148, 163, 184, 90]),
        stroked: true,
        lineWidthMinPixels: 1.5,
        pickable: true,
        onHover: (info) =>
          setHoverInfo(info.object ? { ...info, kind: "station" } : null),
      }),

      // 5. Sidings (ScatterplotLayer — lights up amber when trains are waiting_siding)
      new ScatterplotLayer({
        id: "sidings-layer",
        data: simData.sidings || [],
        getPosition: (d) => [d.lon, d.lat],
        getRadius: (d) =>
          occupiedSidings.has(d.id) ? 620 : d.active ? 340 : 180,
        radiusUnits: "meters",
        radiusMinPixels: 3,
        radiusMaxPixels: 11,
        getFillColor: (d) =>
          occupiedSidings.has(d.id)
            ? [250, 204, 21, 245]
            : d.active
            ? [168, 85, 247, 175]
            : [71, 85, 105, 90],
        getLineColor: (d) =>
          occupiedSidings.has(d.id)
            ? [254, 240, 138, 255]
            : [216, 180, 254, 140],
        stroked: true,
        lineWidthMinPixels: 1.5,
        pickable: true,
        updateTriggers: {
          getRadius: [occupiedSidings],
          getFillColor: [occupiedSidings],
          getLineColor: [occupiedSidings],
        },
        onHover: (info) =>
          setHoverInfo(info.object ? { ...info, kind: "siding" } : null),
      }),

      // 6. Pulsing red rings for active headway / safety violations
      new ScatterplotLayer({
        id: "hazard-rings-layer",
        data: activeSafetyEvents,
        getPosition: (d) => [d.lon, d.lat],
        getRadius: 1100 + 700 * pulseFactor,
        radiusUnits: "meters",
        radiusMinPixels: 14,
        radiusMaxPixels: 30,
        getFillColor: [239, 68, 68, 55],
        getLineColor: [248, 113, 113, 255],
        stroked: true,
        lineWidthMinPixels: 2.5,
        pickable: true,
        updateTriggers: {
          getRadius: [pulseFactor],
        },
        onHover: (info) =>
          setHoverInfo(info.object ? { ...info, kind: "hazard" } : null),
      }),

      // 7. Live Train Heads (colored by state & red on violation)
      new ScatterplotLayer({
        id: "train-heads-layer",
        data: liveEvents,
        getPosition: (d) => [d.lon, d.lat],
        getRadius: (d) =>
          d.train_id === selectedTrainId
            ? 780
            : d.violation
            ? 740
            : d.state === "running"
            ? 560
            : 460,
        radiusUnits: "meters",
        radiusMinPixels: 6,
        radiusMaxPixels: 14,
        getFillColor: getTrainColor,
        getLineColor: (d) =>
          d.train_id === selectedTrainId
            ? [255, 255, 255, 255]
            : d.violation
            ? [254, 202, 202, 255]
            : [15, 23, 42, 230],
        stroked: true,
        lineWidthMinPixels: 2,
        pickable: true,
        updateTriggers: {
          getFillColor: [liveEvents],
          getRadius: [selectedTrainId, liveEvents],
          getLineColor: [selectedTrainId, liveEvents],
        },
        onClick: (info) => {
          if (info.object?.train_id) onSelectTrain(info.object.train_id);
        },
        onHover: (info) =>
          setHoverInfo(info.object ? { ...info, kind: "train" } : null),
      }),
    ];
  }, [simData, simTime, liveEvents, occupiedSidings, activeSafetyEvents, pulseFactor, selectedTrainId, onSelectTrain]);

  return (
    <div className="relative w-full h-full overflow-hidden bg-slate-950">
      <MapLibreBackdrop viewState={viewState} />
      <DeckGL
        viewState={viewState}
        onViewStateChange={({ viewState: next }) => onViewStateChange(next)}
        controller={true}
        layers={layers}
        style={{ position: "absolute", inset: "0" }}
      />

      {hoverInfo?.object && (
        <div
          className="pointer-events-none absolute z-30 rounded-lg border border-slate-700/80 bg-slate-900/95 px-3 py-2 text-xs text-slate-100 shadow-2xl backdrop-blur-md"
          style={{ left: hoverInfo.x + 14, top: hoverInfo.y + 14 }}
        >
          {hoverInfo.kind === "train" && (
            <div className="space-y-1 min-w-[180px]">
              <div className="flex items-center justify-between gap-2 font-semibold">
                <span className="text-cyan-300">{hoverInfo.object.train_id}</span>
                <span
                  className={`rounded px-1.5 py-0.5 text-[10px] uppercase ${
                    hoverInfo.object.violation
                      ? "bg-red-500/20 text-red-300 border border-red-500/40"
                      : "bg-slate-800 text-slate-300"
                  }`}
                >
                  {hoverInfo.object.violation
                    ? hoverInfo.object.violation_kind
                    : hoverInfo.object.state.replace("_", " ")}
                </span>
              </div>
              <div className="text-slate-400">{hoverInfo.object.segment_id}</div>
              <div className="grid grid-cols-2 gap-x-3 gap-y-0.5 pt-1 text-[11px]">
                <span className="text-slate-400">Speed</span>
                <span className="text-right font-mono">{hoverInfo.object.speed.toFixed(1)} km/h</span>
                <span className="text-slate-400">Chainage</span>
                <span className="text-right font-mono">{hoverInfo.object.position_km.toFixed(1)} km</span>
                <span className="text-slate-400">Cargo Load</span>
                <span className="text-right font-mono">{hoverInfo.object.load_tons} t</span>
              </div>
            </div>
          )}

          {hoverInfo.kind === "station" && (
            <div className="space-y-0.5">
              <div className="font-semibold text-sky-300">{hoverInfo.object.name}</div>
              <div className="text-[11px] text-slate-400">
                {hoverInfo.object.kind?.toUpperCase()} • {hoverInfo.object.id}
              </div>
            </div>
          )}

          {hoverInfo.kind === "siding" && (
            <div className="space-y-0.5">
              <div className="font-semibold text-amber-300">{hoverInfo.object.name}</div>
              <div className="text-[11px] text-slate-400">
                {occupiedSidings.has(hoverInfo.object.id)
                  ? "OCCUPIED (Train holding at siding)"
                  : "Passing / Entry Siding"}
              </div>
            </div>
          )}

          {hoverInfo.kind === "hazard" && (
            <div className="space-y-1 max-w-[240px]">
              <div className="font-semibold text-red-400">
                {hoverInfo.object.kind} VIOLATION
              </div>
              <div className="text-[11px] text-slate-200">
                Trains: {hoverInfo.object.trains.join(" ↔ ")}
              </div>
              <div className="text-[11px] text-slate-400">
                {hoverInfo.object.location} • Gap {hoverInfo.object.gap_m}m / Req {hoverInfo.object.required_m}m
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
