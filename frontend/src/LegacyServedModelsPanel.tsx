import { useEffect, useMemo, useState } from "react";

import { AdminSettings, LoadedModelEntry, ManagedModel, ModelOverrideKey, ModelState, SettingsResponse } from "./api";
import { fmtNum } from "./format";

// Which models this server serves (loads); only these answer requests. Saving applies at once on the server:
// added models load, removed ones unload, a model whose overrides changed reloads, the others keep serving.

type Options = SettingsResponse["options"];
type SelectKey = "execution_target" | "gpu_device" | "backend_override" | "precision" | "quantization" | "compile_mode";
type FlagKey = "cuda_graphs" | "warmup_on_load";
type NumberOverrideKey = "max_seq_length" | "encode_batch_size";

const SELECT_OVERRIDES: Array<{ key: SelectKey; label: string; options: (options: Options) => Options["models"]; hint?: string }> = [
  { key: "gpu_device", label: "GPU", options: (options) => options.gpu_devices },
  {
    key: "precision",
    label: "Precision",
    options: (options) => options.precisions,
    hint: "bfloat16 needs an RTX 30xx or newer card; on an older one (e.g. RTX 2070 SUPER) the model loads as float16.",
  },
  { key: "quantization", label: "Quantization", options: (options) => options.quantizations },
  { key: "compile_mode", label: "Compile", options: (options) => options.compile_modes },
  { key: "execution_target", label: "Target", options: (options) => options.execution_targets },
  { key: "backend_override", label: "Backend", options: (options) => options.backends },
];
const FLAG_OVERRIDES: Array<{ key: FlagKey; label: string }> = [
  { key: "cuda_graphs", label: "CUDA graphs" },
  { key: "warmup_on_load", label: "Warm up on load" },
];
const NUMBER_OVERRIDES: Array<{ key: NumberOverrideKey; label: string; max: number; hint: string }> = [
  { key: "max_seq_length", label: "Max tokens per text", max: 32768, hint: "0 = the model's own limit." },
  { key: "encode_batch_size", label: "GPU batch size", max: 2048, hint: "0 = automatic." },
];

type Draft = { entries: LoadedModelEntry[]; defaultModel: string };

const sameDraft = (a: Draft, b: Draft) => JSON.stringify(a) === JSON.stringify(b);

function draftFrom(saved: AdminSettings): Draft {
  return { entries: (saved.loaded_models ?? []).map((entry) => ({ ...entry })), defaultModel: saved.default_model };
}

function precisionText(state: ModelState) {
  // The requested precision, and the dtype it really loaded in when that differs (bfloat16 -> float16 on an RTX 20xx).
  return state.dtype && state.dtype !== state.precision ? `${state.precision} → ${state.dtype}` : state.precision;
}

function overrideSummary(entry: LoadedModelEntry) {
  const parts = (Object.keys(entry) as Array<keyof LoadedModelEntry>)
    .filter((key) => key !== "id")
    .map((key) => `${key}=${String(entry[key])}`);
  return parts.length > 0 ? parts.join(" · ") : "global settings";
}

function stateBadge(state: ModelState | undefined) {
  if (!state) return <span className="badge plain">Not applied yet</span>;
  if (state.loaded && state.state === "loading") return <span className="badge warn">Reloading</span>;
  if (state.loaded) return <span className="badge ok">Resident</span>;
  if (state.state === "loading") return <span className="badge warn">Loading</span>;
  if (state.state === "failed") return <span className="badge danger">Failed</span>;
  if (state.state === "not_downloaded") return <span className="badge danger">Not downloaded</span>;
  return <span className="badge plain">Not resident</span>;
}

export function ServedModelsPanel({
  saved,
  catalog,
  options,
  states,
  busy,
  onApply,
}: {
  saved: AdminSettings;
  catalog: ManagedModel[] | null;
  options: Options;
  states: ModelState[];
  busy: boolean;
  onApply: (entries: LoadedModelEntry[], defaultModel: string) => Promise<void>;
}) {
  const savedDraft = useMemo(() => draftFrom(saved), [saved]);
  const [draft, setDraft] = useState<Draft>(savedDraft);
  const [editing, setEditing] = useState<string | null>(null);
  // A new server answer replaces the form only while it has no unsaved changes.
  const [base, setBase] = useState<Draft>(savedDraft);
  useEffect(() => {
    if (!sameDraft(savedDraft, base)) {
      setDraft((current) => (sameDraft(current, base) ? savedDraft : current));
      setBase(savedDraft);
    }
  }, [savedDraft, base]);

  const dirty = !sameDraft(draft, savedDraft);
  const servedIds = draft.entries.map((entry) => entry.id);
  const stateById = new Map(states.map((state) => [state.id, state]));
  const rows: Array<{ id: string; label: string; status: string }> = (catalog ?? []).map((model) => ({ id: model.id, label: model.label, status: model.status }));
  for (const option of options.models) {
    if (!rows.some((row) => row.id === option.value)) rows.push({ id: option.value, label: option.label, status: "unknown" });
  }

  function toggleServed(id: string, served: boolean) {
    setDraft((current) => {
      const entries = served ? [...current.entries, { id }] : current.entries.filter((entry) => entry.id !== id);
      const defaultModel = entries.some((entry) => entry.id === current.defaultModel) ? current.defaultModel : entries[0]?.id ?? "";
      return { entries, defaultModel };
    });
  }

  function setOverride(id: string, key: ModelOverrideKey, value: string | number | boolean | undefined) {
    setDraft((current) => ({
      ...current,
      entries: current.entries.map((entry) => {
        if (entry.id !== id) return entry;
        const next: LoadedModelEntry = { ...entry };
        if (value === undefined || value === "") delete next[key];
        else next[key] = value;
        return next;
      }),
    }));
  }

  const editingEntry = draft.entries.find((entry) => entry.id === editing);

  return (
    <section className="panel" aria-labelledby="served-title">
      <div className="panel-head">
        <h2 id="served-title">Served models</h2>
        <p className="hint">
          Only the models checked here are loaded and answer requests; a request for any other model gets HTTP 404 and loads
          nothing. Only downloaded models can be served. Saving applies at once: added models load, removed ones unload, a
          model whose overrides changed reloads, the others keep serving.
        </p>
      </div>
      <div className="table-wrap">
        <table>
          <thead>
            <tr><th>Served</th><th>Default</th><th>Model</th><th>State</th><th>Device</th><th className="num">VRAM</th><th>Overrides</th></tr>
          </thead>
          <tbody>
            {rows.map((row) => {
              const entry = draft.entries.find((item) => item.id === row.id);
              const served = entry !== undefined;
              const state = stateById.get(row.id);
              const canServe = served || row.status === "ready";
              return (
                <tr key={row.id}>
                  <td>
                    <input
                      type="checkbox"
                      aria-label={`Serve ${row.label}`}
                      checked={served}
                      disabled={!canServe || busy}
                      title={canServe ? undefined : "Download the model first."}
                      onChange={(event) => toggleServed(row.id, event.target.checked)}
                    />
                  </td>
                  <td>
                    <input
                      type="radio"
                      name="served-default"
                      aria-label={`Default: ${row.label}`}
                      checked={served && draft.defaultModel === row.id}
                      disabled={!served || busy}
                      onChange={() => setDraft((current) => ({ ...current, defaultModel: row.id }))}
                    />
                  </td>
                  <td className="wrap model-cell">
                    <strong>{row.label}</strong>
                    <div className="mono dim">{row.id}</div>
                  </td>
                  <td>
                    {served || state ? stateBadge(state) : <span className="dim">—</span>}
                    {state?.error ? <div className="field-error">{state.error}</div> : null}
                  </td>
                  <td>{state?.device ? [state.device, precisionText(state), state.quantization && state.quantization !== "none" ? state.quantization : null].filter(Boolean).join(" · ") : "—"}</td>
                  <td className="num">{state?.vram_mb != null ? `${fmtNum(state.vram_mb)} MB` : "—"}</td>
                  <td className="wrap">
                    {served ? (
                      <>
                        <span className="dim">{overrideSummary(entry)}</span>{" "}
                        <button type="button" className="secondary-button" disabled={busy} onClick={() => setEditing(editing === row.id ? null : row.id)}>
                          {editing === row.id ? "Close" : "Edit"}
                        </button>
                      </>
                    ) : (
                      <span className="dim">—</span>
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      {editingEntry ? (
        <div className="form-grid" aria-label={`Overrides for ${editingEntry.id}`}>
          <p className="hint field-wide">
            Overrides for <span className="mono">{editingEntry.id}</span>. Empty = the global value from Settings.
          </p>
          {SELECT_OVERRIDES.map(({ key, label, options: pick, hint }) => (
            <label className="field" key={key}>
              <span className="field-label">{label}</span>
              <select value={String(editingEntry[key] ?? "")} disabled={busy} onChange={(event) => setOverride(editingEntry.id, key, event.target.value)}>
                <option value="">Global</option>
                {pick(options).map((option) => (
                  <option key={option.value} value={option.value}>{option.label}</option>
                ))}
              </select>
              {hint ? <span className="hint">{hint}</span> : null}
            </label>
          ))}
          {FLAG_OVERRIDES.map(({ key, label }) => (
            <label className="field" key={key}>
              <span className="field-label">{label}</span>
              <select
                value={editingEntry[key] === undefined ? "" : editingEntry[key] ? "on" : "off"}
                disabled={busy}
                onChange={(event) => setOverride(editingEntry.id, key, event.target.value === "" ? undefined : event.target.value === "on")}
              >
                <option value="">Global</option>
                <option value="on">On</option>
                <option value="off">Off</option>
              </select>
            </label>
          ))}
          {NUMBER_OVERRIDES.map(({ key, label, max, hint }) => (
            <label className="field" key={key}>
              <span className="field-label">{label}</span>
              <input
                type="number"
                inputMode="numeric"
                min={0}
                max={max}
                placeholder="Global"
                value={editingEntry[key] === undefined ? "" : String(editingEntry[key])}
                disabled={busy}
                onChange={(event) => setOverride(editingEntry.id, key, event.target.value === "" ? undefined : Math.max(0, Math.min(max, Math.trunc(Number(event.target.value)))))}
              />
              <span className="hint">{hint}</span>
            </label>
          ))}
        </div>
      ) : null}
      <div className="button-row">
        <button type="button" disabled={!dirty || busy || servedIds.length === 0} aria-busy={busy} onClick={() => void onApply(draft.entries, draft.defaultModel)}>
          {busy ? "Applying…" : "Save and apply"}
        </button>
        <button type="button" className="secondary-button" disabled={!dirty || busy} onClick={() => setDraft(savedDraft)}>
          Discard
        </button>
        {servedIds.length === 0 ? <span className="field-error">Serve at least one model.</span> : null}
      </div>
    </section>
  );
}
