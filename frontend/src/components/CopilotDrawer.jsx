import React, { useEffect, useRef, useState } from "react";
import {
  Bot,
  CheckCircle2,
  Database,
  Eye,
  Send,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  XCircle,
} from "lucide-react";

function AuditRecord({ decision }) {
  const [record, setRecord] = useState(null);
  const [error, setError] = useState(false);
  const load = async () => {
    try {
      const response = await fetch("/api/v1/copilot/audit", { cache: "no-store" });
      if (!response.ok) throw new Error();
      const entry = (await response.json()).find(row => row.audit_id === decision.audit_id);
      if (!entry || entry.run_id !== decision.run_id ||
          entry.evaluated_run_id !== decision.evaluated_run_id || entry.status !== decision.status) {
        throw new Error();
      }
      setRecord(entry);
      setError(false);
    } catch {
      setError(true);
    }
  };
  return (
    <div>
      <button type="button" className="text-cyan-200 underline" onClick={load}>View audit record</button>
      {error && <p role="alert">No matching record in the recent audit log.</p>}
      {record && (
        <div data-testid="audit-record" className="mt-1 break-words rounded bg-slate-950/70 p-2 text-slate-200">
          <div>{record.audit_id} / {record.operator_id}</div>
          <div>{record.timestamp}</div>
          <div>{record.command_intent}</div>
          <div>{record.status}</div>
          <div>Source {record.run_id}</div>
          <div>Evaluated {record.evaluated_run_id || "None"}</div>
        </div>
      )}
    </div>
  );
}

export default function CopilotDrawer({ runId, trains, onPreviewSimulation }) {
  const firstTrain = trains[0]?.train_id;
  const prompts = [
    { label: "Coal Corridors", text: "Which corridors ship Coal and what locomotive is cheapest per ton-km?" },
    { label: "Validate Dispatch", text: `Validate dispatch of ${firstTrain}` },
    { label: "30s Headway Test", text: `Check 30s headway stress on ${firstTrain}` },
    { label: "Hallucination Guard", text: "Validate dispatch of TRAIN_FAKE_999" },
  ];
  const [messages, setMessages] = useState([
    {
      id: "welcome",
      role: "assistant",
      mode: "query",
      llm_backend: "system",
      answer:
        "Module 5 Safe Copilot online. Ask Graph-RAG questions over freight_network, or issue a dispatch command to run the Two-Gate Gatekeeper (Gate 1 Intent Confirmation → Gate 2 Module 4 SimPy/Mesa verification).",
      retrieved_context: [],
    },
  ]);
  const [input, setInput] = useState("");
  const [sending, setSending] = useState(false);
  const [validatingId, setValidatingId] = useState(null);
  const [m5Status, setM5Status] = useState(null);
  const [useLlm, setUseLlm] = useState(true);
  const endRef = useRef(null);

  const refreshHealth = async () => {
    try {
      const r = await fetch("/m5-health");
      if (r.ok) setM5Status(await r.json());
    } catch {
      setM5Status({ status: "offline" });
    }
  };

  useEffect(() => {
    refreshHealth();
  }, []);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const sendPrompt = async (textOverride) => {
    const query = (textOverride ?? input).trim();
    if (!runId || !query || sending) return;
    if (!textOverride) setInput("");

    const userMsg = { id: `u-${Date.now()}`, role: "user", text: query };
    setMessages((prev) => [...prev, userMsg]);
    setSending(true);

    try {
      const res = await fetch("/api/v1/copilot/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query,
          operator_id: "OP_DISPATCH_01",
          use_llm: useLlm,
          run_id: runId,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      setMessages((prev) => [
        ...prev,
        {
          id: `a-${Date.now()}`,
          role: "assistant",
          rawQuery: query,
          ...data,
          editableTrain: data.parsed_intent?.target_train_id || "",
          editableRoute: data.parsed_intent?.proposed_route_id || "",
          gatekeeperResult: null,
          gatekeeperError: null,
        },
      ]);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          id: `e-${Date.now()}`,
          role: "assistant",
          mode: "query",
          llm_backend: "error",
          answer: `Copilot request failed. ${err.message}`,
          retrieved_context: [],
        },
      ]);
    } finally {
      setSending(false);
    }
  };

  const updateProposalField = (msgId, field, value) => {
    setMessages((prev) =>
      prev.map((m) => (m.id === msgId ? { ...m, [field]: value, gatekeeperResult: null, gatekeeperError: null } : m))
    );
  };

  const runTriageValidation = async (msg, confirmed) => {
    if (!runId || msg.parsed_intent?.run_id !== runId) return;
    setValidatingId(msg.id);
    setMessages((prev) => prev.map((m) => m.id === msg.id ? { ...m, gatekeeperResult: null, gatekeeperError: null } : m));
    try {
      const payload = {
        run_id: msg.parsed_intent.run_id,
        operator_id: "OP_DISPATCH_01",
        command_intent: msg.rawQuery || msg.parsed_intent.summary,
        target_train_id: msg.editableTrain.trim(),
        proposed_route_id: msg.editableRoute.trim(),
        allocated_wagons: msg.parsed_intent.allocated_wagons || [],
        operator_confirmed_intent: confirmed,
        action_type: msg.parsed_intent.action_type === "query" ? "dispatch" : msg.parsed_intent.action_type,
        delay_hrs: msg.parsed_intent.delay_hrs || 0,
        breakdown_at_km: msg.parsed_intent.breakdown_at_km ?? null,
        force_headway_s: msg.parsed_intent.force_headway_s ?? null,
        loco_type: msg.parsed_intent.loco_type,
      };
      const res = await fetch("/api/v1/triage-validation", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const body = await res.json();
      if (!res.ok) {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === msg.id
              ? { ...m, gatekeeperError: `HTTP ${res.status}: ${body.detail || "Gate 1 blocked"}` }
              : m
          )
        );
      } else {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === msg.id
              ? { ...m, gatekeeperResult: body, gatekeeperError: null }
              : m
          )
        );
        refreshHealth();
      }
    } catch (err) {
      setMessages((prev) =>
        prev.map((m) =>
          m.id === msg.id
            ? { ...m, gatekeeperError: `Gatekeeper error: ${err.message}` }
            : m
        )
      );
    } finally {
      setValidatingId(null);
    }
  };

  const ollamaOnline = m5Status?.ollama?.available;
  const activeModel = m5Status?.ollama?.active_model || "phi3:latest";

  return (
    <div className="flex min-h-0 flex-1 flex-col gap-2.5">
      {/* Status strip */}
      <div className="flex items-center justify-between rounded-lg border border-slate-800 bg-slate-950/70 px-2.5 py-1.5 text-[11px]">
        <div className="flex items-center gap-1.5">
          <Sparkles className={`h-3.5 w-3.5 ${ollamaOnline ? "text-cyan-400" : "text-slate-500"}`} />
          <span className="font-mono text-slate-300">
            {ollamaOnline ? `Ollama ${activeModel}` : "Grounded Fallback"}
          </span>
        </div>
        <label className="flex cursor-pointer items-center gap-1.5 text-slate-400">
          <input
            id="copilot-use-llm"
            name="use_llm"
            type="checkbox"
            checked={useLlm}
            onChange={(e) => setUseLlm(e.target.checked)}
            className="h-3.5 w-3.5 accent-cyan-400"
          />
          Use LLM
        </label>
      </div>

      {/* Quick prompt pills */}
      <div className="flex flex-wrap gap-1.5">
        {prompts.map((qp) => (
          <button
            key={qp.label}
            type="button"
            disabled={sending || !runId}
            onClick={() => sendPrompt(qp.text)}
            className="rounded-md border border-slate-800 bg-slate-950/80 px-2 py-1 text-[10px] font-medium text-slate-300 transition hover:border-cyan-500/50 hover:text-cyan-300 disabled:opacity-50"
          >
            {qp.label}
          </button>
        ))}
      </div>

      {/* Message stream */}
      <div className="flex-1 space-y-2.5 overflow-y-auto pr-1">
        {messages.map((m) =>
          m.role === "user" ? (
            <div
              key={m.id}
              className="ml-6 rounded-lg border border-cyan-500/30 bg-cyan-950/35 px-3 py-2 text-xs text-cyan-100"
            >
              {m.text}
            </div>
          ) : (
            <div
              key={m.id}
              className="space-y-2 rounded-lg border border-slate-800 bg-slate-950/75 px-3 py-2.5 text-xs text-slate-200"
            >
              <div className="flex items-center justify-between text-[10px] text-slate-400">
                <span className="flex items-center gap-1 font-semibold text-cyan-300">
                  <Bot className="h-3.5 w-3.5" /> Copilot
                </span>
                <span className="font-mono">{m.llm_backend}</span>
              </div>

              <div className="whitespace-pre-wrap leading-relaxed text-[11.5px] text-slate-200">
                {m.answer}
              </div>

              {m.cypher_executed && (
                <div className="rounded border border-slate-800 bg-slate-900/90 px-2 py-1 font-mono text-[10px] text-sky-300">
                  <div className="flex items-center gap-1 text-[9px] uppercase text-slate-400">
                    <Database className="h-3 w-3" /> Read-Only Cypher
                  </div>
                  <div className="truncate" title={m.cypher_executed}>
                    {m.cypher_executed}
                  </div>
                </div>
              )}

              {m.retrieved_context?.length > 0 && (
                <details className="text-[10px] text-slate-400">
                  <summary className="cursor-pointer hover:text-slate-200">
                    Retrieved Ground Truth ({m.retrieved_context.length} facts)
                  </summary>
                  <ul className="mt-1 space-y-1 pl-2 border-l border-slate-800">
                    {m.retrieved_context.slice(0, 4).map((f, idx) => (
                      <li key={idx}>
                        <span className="text-slate-300 font-medium">{f.title}</span>{" "}
                        <span className="text-slate-500">[{f.source}]</span>
                      </li>
                    ))}
                  </ul>
                </details>
              )}

              {/* Two-Gate Triage Verification Card */}
              {m.parsed_intent && (
                <div className="mt-2 space-y-2 rounded-lg border border-amber-500/35 bg-slate-900/95 p-2.5">
                  <div className="flex items-center justify-between">
                    <span className="text-[10px] font-semibold uppercase tracking-wider text-amber-300">
                      Gate 1: Confirm Intent
                    </span>
                    <span
                      className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                        m.parsed_intent.grounding_valid
                          ? "bg-emerald-500/15 text-emerald-300"
                          : "bg-red-500/20 text-red-300"
                      }`}
                    >
                      {m.parsed_intent.grounding_valid ? "Grounded" : "Hallucination Flag"}
                    </span>
                  </div>

                  <div className="grid grid-cols-2 gap-1.5 text-[11px]">
                    <div>
                      <label htmlFor={`train-${m.id}`} className="text-[10px] text-slate-400">
                        Target Train
                      </label>
                      <input
                        id={`train-${m.id}`}
                        type="text"
                        disabled={validatingId === m.id}
                        value={m.editableTrain}
                        onChange={(e) => updateProposalField(m.id, "editableTrain", e.target.value)}
                        className="mt-0.5 w-full rounded border border-slate-700 bg-slate-950 px-2 py-1 font-mono text-[11px] text-slate-100"
                      />
                    </div>
                    <div>
                      <label htmlFor={`route-${m.id}`} className="text-[10px] text-slate-400">
                        Route / Corridor
                      </label>
                      <input
                        id={`route-${m.id}`}
                        type="text"
                        disabled={validatingId === m.id}
                        value={m.editableRoute}
                        onChange={(e) => updateProposalField(m.id, "editableRoute", e.target.value)}
                        className="mt-0.5 w-full rounded border border-slate-700 bg-slate-950 px-2 py-1 font-mono text-[11px] text-slate-100"
                      />
                    </div>
                  </div>

                  <div className="flex flex-wrap gap-1.5 text-[10px] text-slate-400">
                    <span>Action: <strong className="text-slate-200">{m.parsed_intent.action_type}</strong></span>
                    <span>Run <code>{m.parsed_intent.run_id}</code> / {m.parsed_intent.loco_type}</span>
                    {m.parsed_intent.allocated_wagons?.length > 0 && (
                      <span>• Wagons: <strong className="text-slate-200">{m.parsed_intent.allocated_wagons.join(", ")}</strong></span>
                    )}
                    {m.parsed_intent.delay_hrs > 0 && <span>Hold {m.parsed_intent.delay_hrs} h</span>}
                    {m.parsed_intent.force_headway_s && (
                      <span>• Headway: <strong className="text-red-300">{m.parsed_intent.force_headway_s}s</strong></span>
                    )}
                  </div>

                  {m.parsed_intent.grounding_errors?.length > 0 && (
                    <div className="rounded border border-red-500/40 bg-red-950/40 px-2 py-1 text-[10px] text-red-300">
                      {m.parsed_intent.grounding_errors[0]}
                    </div>
                  )}

                  {runId && m.parsed_intent.run_id !== runId && (
                    <p className="text-xs text-amber-300">The displayed run has changed. Submit the command again.</p>
                  )}
                  <div className="flex gap-1.5">
                    <button
                      type="button"
                      disabled={!runId || m.parsed_intent.run_id !== runId || validatingId !== null}
                      onClick={() => runTriageValidation(m, true)}
                      className="flex flex-1 items-center justify-center gap-1 rounded-md bg-emerald-500 px-2.5 py-1.5 text-[11px] font-semibold text-slate-950 transition hover:bg-emerald-400 disabled:opacity-50"
                    >
                      <ShieldCheck className="h-3.5 w-3.5" />
                      {validatingId === m.id ? "Simulating..." : "Confirm & Run Gate 2"}
                    </button>
                    <button
                      type="button"
                      disabled={!runId || m.parsed_intent.run_id !== runId || validatingId !== null}
                      onClick={() => runTriageValidation(m, false)}
                      title="Verify Gate 1 rejects unconfirmed execution (HTTP 422)"
                      className="rounded-md border border-slate-700 bg-slate-950 px-2 py-1.5 text-[10px] text-slate-300 hover:text-white"
                    >
                      Test Unconfirmed
                    </button>
                  </div>

                  {m.gatekeeperError && (
                    <div className="rounded border border-amber-500/50 bg-amber-950/40 px-2 py-1.5 text-[10px] text-amber-200">
                      {m.gatekeeperError}
                    </div>
                  )}

                  {m.gatekeeperResult && (
                    <div
                      className={`space-y-1.5 rounded-lg border p-2 text-[11px] ${
                        m.gatekeeperResult.status === "APPROVED_FOR_DISPATCH"
                          ? "border-emerald-500/50 bg-emerald-950/30"
                          : "border-red-500/50 bg-red-950/35"
                      }`}
                    >
                      <div className="flex items-center justify-between font-semibold">
                        <span className="flex items-center gap-1">
                          {m.gatekeeperResult.status === "APPROVED_FOR_DISPATCH" ? (
                            <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
                          ) : m.gatekeeperResult.status === "REJECTED_HALLUCINATION" ? (
                            <ShieldAlert className="h-3.5 w-3.5 text-amber-400" />
                          ) : (
                            <XCircle className="h-3.5 w-3.5 text-red-400" />
                          )}
                          <span>{m.gatekeeperResult.status}</span>
                        </span>
                        <span className="font-mono text-[10px] text-slate-400">
                          {m.gatekeeperResult.audit_id}
                        </span>
                      </div>
                      <div className="text-[10.5px] text-slate-300">{m.gatekeeperResult.reason}</div>
                      {m.gatekeeperResult.kpis?.headway_safety_violations !== undefined && (
                        <div className="grid grid-cols-3 gap-1 pt-0.5 font-mono text-[10px] text-slate-300">
                          <div>Viol: {m.gatekeeperResult.kpis.headway_safety_violations}</div>
                          <div>ΔDelay: {m.gatekeeperResult.kpis.delay_reduction_pct ?? 0}%</div>
                          <div>ETA: {m.gatekeeperResult.kpis.new_eta ?? "-"}h</div>
                        </div>
                      )}
                      <AuditRecord key={m.gatekeeperResult.audit_id} decision={m.gatekeeperResult} />
                      {m.gatekeeperResult.evaluated_run_id && (
                        <button
                          type="button"
                          onClick={() => onPreviewSimulation(m.gatekeeperResult.evaluated_run_id)}
                          className="flex w-full items-center justify-center gap-1 rounded border border-cyan-500/50 bg-cyan-500/15 px-2 py-1 text-[10.5px] font-semibold text-cyan-300 hover:bg-cyan-500/25"
                        >
                          <Eye className="h-3.5 w-3.5" /> Replay evaluated run {m.gatekeeperResult.evaluated_run_id}
                        </button>
                      )}
                    </div>
                  )}
                </div>
              )}
            </div>
          )
        )}
        <div ref={endRef} />
      </div>

      {/* Chat input */}
      <form
        onSubmit={(e) => {
          e.preventDefault();
          sendPrompt();
        }}
        className="flex items-center gap-1.5 border-t border-slate-800 pt-2"
      >
        <input
          id="copilot-query-input"
          name="copilot_query"
          aria-label="Ask FreightOS Copilot or issue command"
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask Graph-RAG or issue command..."
          className="flex-1 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100 placeholder-slate-500 focus:border-cyan-500 focus:outline-none"
        />
        <button
          type="submit"
          disabled={sending || !runId || !input.trim()}
          aria-label="Send to Copilot"
          className="flex h-8 w-8 items-center justify-center rounded-lg bg-cyan-500 text-slate-950 transition hover:bg-cyan-400 disabled:opacity-40"
        >
          <Send className="h-3.5 w-3.5" />
        </button>
      </form>
    </div>
  );
}
