// Adapter: G3 Embed admin API -> shared ServedModelsPanel types (STANDARD.md schema 2, section 4.5). Repo code.
import type { AdminOption, AdminSettings, ManagedModel, ModelState, SettingsResponse } from "./api";
import type { PerfSnapshot } from "./PerfPanel";
import type { DownloadState, ServedCatalogModel, ServedEntry, ServedField, ServedFieldOption, ServedModelState, ServedSaved } from "./ServedModelsPanel";

type Options = SettingsResponse["options"];

const DOWNLOAD_STATES: DownloadState[] = ["ready", "downloading", "partial", "missing", "error"];

/** "GPU 1 · RTX 2070 SUPER (8 GB)" -> "GPU 1 · RTX 2070 SUPER"; "Auto (GPU 0 · …)" stays. */
function stripMemory(label: string): string {
  return label.replace(/\s*\(\d+(\.\d+)? GB\)$/, "");
}

/** Device id ("cuda:1", "cpu") -> "GPU 1 · RTX 2070 SUPER". */
export function makeDeviceLabel(options: Options): (deviceId: string) => string {
  return (deviceId: string) => {
    const option = options.gpu_devices.find((item) => item.value === deviceId);
    if (option) return stripMemory(option.label);
    if (deviceId === "cpu") return "CPU";
    const match = /^cuda:(\d+)$/.exec(deviceId);
    return match ? `GPU ${match[1]}` : deviceId;
  };
}

// Cards before Ampere (compute capability < 8.0) have no bf16; the backend then loads float16. The admin API reports
// only the card names, so the check goes by name (Turing, Volta, Pascal and older).
const NO_BF16 = /\b(GTX|RTX 20\d\d|TITAN (RTX|V|Xp?)|Quadro (RTX|P|GV)\d*|Tesla (T4|V100|P\d+))\b/i;

export function catalogFromApi(models: ManagedModel[] | null, options: Options): ServedCatalogModel[] {
  const rows: ServedCatalogModel[] = (models ?? []).map((model) => {
    const download = (DOWNLOAD_STATES as string[]).includes(model.status) ? (model.status as DownloadState) : "missing";
    const measured = model.size_on_disk_gb;
    const sub = [model.tier, model.dimensions ? `${model.dimensions} dims` : null, model.recommended_backend, model.notes || null]
      .filter(Boolean)
      .join(" · ");
    return {
      id: model.id,
      label: model.label || model.id,
      sub: sub || undefined,
      sizeGb: measured ?? model.approx_size_gb ?? null,
      sizeIsEstimate: measured == null && model.approx_size_gb != null,
      download,
      downloadError: model.error,
      cachePath: model.local_path || model.cache_path || model.storage_root || null,
      canDelete: Boolean(model.cache_path),
    };
  });
  // Models the settings know but the cache listing does not (as before: options.models fallback).
  for (const option of options.models) {
    if (!rows.some((row) => row.id === option.value)) {
      rows.push({ id: option.value, label: option.label, sizeGb: null, sizeIsEstimate: false, download: "missing", canDelete: false });
    }
  }
  return rows;
}

export function savedFromSettings(settings: AdminSettings): ServedSaved {
  return { entries: (settings.loaded_models ?? []).map((entry) => ({ ...entry }) as ServedEntry), defaultModel: settings.default_model };
}

export function statesFromRuntime(states: ModelState[] | undefined, deviceLabel: (id: string) => string): ServedModelState[] {
  return (states ?? []).map((item) => {
    let state: ServedModelState["state"];
    if (item.loaded && item.state === "loading") state = "reloading";
    else if (item.loaded) state = "ready";
    else if (item.state === "loading") state = "loading";
    else if (item.state === "failed") state = "failed";
    else if (item.state === "not_downloaded") state = "not_downloaded";
    else state = "idle";
    // precision = the requested setting, dtype = what the weights really loaded in (bfloat16 -> float16 on an RTX 20xx).
    const requested = item.precision && item.precision !== "auto" ? item.precision : null;
    const effective = item.dtype || item.precision || null;
    const fellBack = Boolean(requested && item.dtype && requested !== item.dtype);
    let note: string | null = null;
    if (fellBack && item.device) {
      note = /bf(loat)?16/i.test(requested ?? "")
        ? `${deviceLabel(item.device)} has no bf16: loaded in ${item.dtype}`
        : `Requested ${requested}, loaded in ${item.dtype}`;
    } else if (item.precision === "auto" && item.dtype) {
      note = `Auto: loaded in ${item.dtype}`;
    }
    return {
      id: item.id,
      state,
      device: item.device,
      precision: effective,
      requestedPrecision: fellBack ? requested : null,
      precisionNote: note,
      vramMb: item.vram_mb,
      error: item.error,
    };
  });
}

const toOptions = (options: AdminOption[]): ServedFieldOption[] => options.map((option) => ({ value: option.value, label: option.label }));

/** Per-model override fields (backend MODEL_OVERRIDE_KEYS), device first, precision second. */
export function embedFields(options: Options, saved: AdminSettings): ServedField[] {
  const deviceName = (deviceId: string) => options.gpu_devices.find((item) => item.value === deviceId)?.label ?? "";
  return [
    { key: "gpu_device", label: "Device", kind: "select", group: "Hardware", role: "device", options: toOptions(options.gpu_devices), globalValue: saved.gpu_device,
      hint: "Numbered like nvidia-smi." },
    {
      key: "precision",
      label: "Precision",
      kind: "select",
      group: "Hardware",
      role: "precision",
      globalValue: saved.precision,
      options: (entry) => {
        const device = String(entry.gpu_device ?? saved.gpu_device ?? "");
        const noBf16 = NO_BF16.test(deviceName(device));
        return options.precisions.map((option) =>
          noBf16 && option.value === "bfloat16" ? { value: option.value, label: option.label, disabled: true, note: "no bf16 on this GPU" } : { value: option.value, label: option.label },
        );
      },
      hint: "bfloat16 needs an RTX 30xx or newer card; on an older one the model loads as float16.",
    },
    { key: "quantization", label: "Quantization", kind: "select", group: "Hardware", options: toOptions(options.quantizations), globalValue: saved.quantization },
    { key: "execution_target", label: "Target", kind: "select", group: "Hardware", options: toOptions(options.execution_targets), globalValue: saved.execution_target },
    { key: "backend_override", label: "Backend", kind: "select", group: "Hardware", options: toOptions(options.backends), globalValue: saved.backend_override },
    { key: "compile_mode", label: "Compile", kind: "select", group: "Performance", options: toOptions(options.compile_modes), globalValue: saved.compile_mode },
    { key: "cuda_graphs", label: "CUDA graphs", kind: "bool", group: "Performance", globalValue: saved.cuda_graphs, hint: "EmbeddingGemma 2 only." },
    { key: "warmup_on_load", label: "Warm up on load", kind: "bool", group: "Performance", globalValue: saved.warmup_on_load },
    { key: "encode_batch_size", label: "GPU batch size", kind: "int", group: "Performance", min: 0, max: 2048, globalValue: saved.encode_batch_size, hint: "0 = automatic." },
    { key: "max_seq_length", label: "Max tokens per text", kind: "int", group: "Limits", min: 0, max: 32768, globalValue: saved.max_seq_length, hint: "0 = the model's own limit." },
  ];
}

/** Header GPU chip (STANDARD.md 2.4): the cards this service uses, "GPU <n> · <name>"; CPU when none; — before data. */
export function gpuChipText(snapshot: PerfSnapshot | null): { text: string; title: string } {
  if (!snapshot) return { text: "—", title: "No performance sample yet" };
  const cards = snapshot.gpus.filter((gpu) => gpu.used_by_service);
  if (cards.length === 0) return { text: "CPU", title: "This service uses no GPU" };
  const names = cards.map((gpu) => {
    const name = gpu.name.replace(/^NVIDIA\s+/i, "").replace(/^GeForce\s+/i, "");
    return gpu.nvml_index !== null ? `GPU ${gpu.nvml_index} · ${name}` : name;
  });
  return { text: names.join(", "), title: names.join(", ") };
}
