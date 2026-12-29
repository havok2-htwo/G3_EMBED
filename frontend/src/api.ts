import type { PerfSnapshot } from "./PerfPanel";
import type { PortsRequest, PortsState } from "./PortsPanel";

export type AdminOption = {
  label: string;
  value: string;
};

// Settings a served model may override (backend MODEL_OVERRIDE_KEYS); a missing key uses the global value.
export type ModelOverrideKey =
  | "execution_target"
  | "gpu_device"
  | "backend_override"
  | "precision"
  | "quantization"
  | "compile_mode"
  | "cuda_graphs"
  | "warmup_on_load"
  | "max_seq_length"
  | "encode_batch_size";

export type LoadedModelEntry = { id: string } & Partial<Record<ModelOverrideKey, string | number | boolean>>;

// One served model's state (runtime.model_states): resident now or not, and why not.
export type ModelState = {
  id: string;
  default: boolean;
  loaded: boolean;
  state: "resident" | "loading" | "failed" | "not_downloaded" | "not_loaded" | string;
  error: string | null;
  device: string | null;
  backend: string | null;
  precision: string | null;
  /** dtype the weights were loaded in (e.g. float16 for bfloat16 on a pre-Ampere card); null if the backend chose. */
  dtype?: string | null;
  quantization: string | null;
  vram_mb: number | null;
};

export type AdminSettings = {
  default_model: string;
  // The models this server serves and loads (only these answer requests), with per-model overrides.
  loaded_models: LoadedModelEntry[];
  execution_target: string;
  gpu_device: string;
  backend_override: string;
  model_cache_path: string;
  batching_enabled: boolean;
  batch_wait_time_ms: number;
  batch_max_texts: number;
  batch_max_chars: number;
  encode_batch_size: number;
  encode_token_batching: boolean;
  max_seq_length: number;
  too_long_policy: string;
  precision: string;
  quantization: string;
  compile_mode: string;
  cuda_graphs: boolean;
  warmup_on_load: boolean;
  // Seconds after the last pass before cached CUDA memory is returned to the driver (0 = off).
  idle_trim_seconds: number;
  huggingface_token: string;
  // Media inputs (image / audio / video); the backend clamps every limit to its hard range.
  image_inputs_enabled: boolean;
  audio_inputs_enabled: boolean;
  video_inputs_enabled: boolean;
  max_images_per_input: number;
  max_images_per_request: number;
  max_audio_clips_per_input: number;
  max_audio_seconds_per_clip: number;
  max_audio_seconds_per_request: number;
  max_videos_per_request: number;
  max_video_frames: number;
  max_media_item_mb: number;
  max_image_megapixels: number;
  max_request_mb: number;
  media_pass_budget_mb: number;
  max_concurrent_media_requests: number;
};

export type MediaCounts = {
  images: number;
  audio_seconds: number | null;
  video_frames: number;
};

export type ManagedModel = {
  id: string;
  label: string;
  family: string;
  tier: string;
  status: string;
  local_path: string | null;
  cache_path: string | null;
  storage_root: string;
  approx_size_gb: number | null;
  size_on_disk_gb: number | null;
  dimensions: number | null;
  recommended_backend: string;
  notes: string;
  error: string | null;
  updated_at: string | null;
};

export type RuntimeInfo = {
  loaded_models: Array<Record<string, unknown>>;
  model_states?: ModelState[];
  last_runtime_error: string | null;
  idle_trim?: {
    idle_trim_seconds: number;
    pending: boolean;
    next_trim_in_seconds: number | null;
    trims: number;
    last_trim_at: number | null;
    last_freed_mb: number | null;
  };
  resolved_runtime: {
    backend: string;
    device: string;
    device_label: string;
    source: string;
    detail: string;
  };
  system: {
    platform: string;
    machine: string;
    processor: string;
    nvidia_gpus: string[];
    windows_video_devices: string[];
    windows_npu_devices: string[];
    openvino_devices: string[];
    detected_accelerator_hardware: string[];
    torch: Record<string, unknown>;
  };
};

export type SettingsResponse = {
  // huggingface_token holds only a masked hint ("hf_…abcd") or ""; the real token never reaches the browser.
  settings: AdminSettings;
  huggingface_token_set?: boolean;
  huggingface_token_hint?: string | null;
  options: {
    models: AdminOption[];
    execution_targets: AdminOption[];
    gpu_devices: AdminOption[];
    backends: AdminOption[];
    precisions: AdminOption[];
    quantizations: AdminOption[];
    too_long_policies: AdminOption[];
    compile_modes: AdminOption[];
    model_override_keys?: ModelOverrideKey[];
  };
  models: ManagedModel[];
  runtime: RuntimeInfo;
};

export type StatsResponse = {
  summary: {
    total_requests: number;
    successful_requests: number;
    avg_total_duration_ms: number | null;
    avg_encode_duration_ms: number | null;
    total_texts: number;
    requests_since_start?: number;
    errors_since_start?: number;
    errors_by_type?: Record<string, number>;
    started_at?: string | null;
  };
  history: Array<Record<string, unknown>>;
  recent_batches: Array<Record<string, unknown>>;
};

export type QueueResponse = {
  worker_running: boolean;
  queue_size?: number;
  active_batch_id?: string | null;
  active_batch_size?: number;
  active_batch_chars?: number;
  active_batch_started_at?: string | null;
  last_batch_completed_at?: string | null;
  last_batch_duration_ms?: number | null;
  last_batch_texts_per_second?: number | null;
  last_error?: string | null;
  total_batches_processed?: number;
  total_texts_processed?: number;
  recent_batches: Array<Record<string, unknown>>;
};

export type CompareResponse = {
  ok: boolean;
  model_id: string;
  dimension: number;
  backend: string;
  device: string;
  device_label: string;
  batched: boolean;
  load_duration_ms: number;
  encode_duration_ms: number;
  total_duration_ms: number;
  cosine_similarity: number | null;
  dot_product: number | null;
  euclidean_distance: number | null;
  vectors: number[][];
};

export type BenchmarkResponse = {
  ok: boolean;
  model_id: string;
  dimension: number;
  backend: string;
  device: string;
  device_label: string;
  repeat_count: number;
  texts_per_run: number;
  total_texts: number;
  total_chars: number;
  total_wall_time_ms: number;
  avg_wall_time_per_run_ms: number;
  texts_per_second: number | null;
};

// --- Auth / API keys ---
export type WhoAmI = {
  username: string;
  must_change_password: boolean;
  session_expires_at?: string | null;
};

export type SetupStatus = {
  setup_required: boolean;
  default_username: string | null;
};

export type ApiKeyUsage = {
  total_items_processed: number;
  request_count: number;
  last_used_at: string | null; // day, YYYY-MM-DD
};

export type ApiKeyInfo = {
  id: string;
  alias: string;
  hint?: string | null;
  created_at: string | null;
  usage: ApiKeyUsage;
};

export type CreatedApiKey = {
  id: string;
  alias: string;
  hint?: string | null;
  created_at: string;
  token: string;
};

/**
 * All admin requests carry the httpOnly session cookie (same-origin). 401 -> not logged
 * in; 403 password_change_required -> forced password change.
 */
// Errors such as input_too_long return an object detail with a human-readable message; FastAPI 422 returns a
// list of {loc, msg}.
function describeErrorDetail(detail: unknown): string | undefined {
  if (detail === undefined || detail === null) {
    return undefined;
  }
  if (typeof detail === "string") {
    return detail;
  }
  if (Array.isArray(detail)) {
    return detail
      .map((item) => {
        if (item && typeof item === "object" && "msg" in item) {
          const loc = Array.isArray((item as { loc?: unknown }).loc) ? (item as { loc: unknown[] }).loc.filter((part) => part !== "body").join(".") : "";
          return loc ? `${loc}: ${String((item as { msg: unknown }).msg)}` : String((item as { msg: unknown }).msg);
        }
        return JSON.stringify(item);
      })
      .join("; ");
  }
  if (typeof detail === "object" && "message" in detail) {
    return String((detail as { message: unknown }).message);
  }
  return JSON.stringify(detail);
}

async function requestJson<T>(input: string, init?: RequestInit): Promise<T> {
  const nextHeaders = new Headers(init?.headers ?? {});
  if (!(init?.body instanceof FormData) && !nextHeaders.has("Content-Type")) {
    nextHeaders.set("Content-Type", "application/json");
  }

  const response = await fetch(input, {
    credentials: "include",
    ...init,
    headers: nextHeaders,
  });

  if (response.status === 401) {
    throw new Error("unauthorized");
  }
  if (response.status === 403) {
    const payload = (await response.json().catch(() => ({}))) as { detail?: string };
    if (payload.detail === "password_change_required") {
      throw new Error("password_change_required");
    }
    throw new Error(payload.detail ?? "Forbidden");
  }
  if (!response.ok) {
    const payload = (await response.json().catch(() => ({ detail: `HTTP ${response.status}` }))) as {
      detail?: unknown;
    };
    throw new Error(describeErrorDetail(payload.detail) ?? `HTTP ${response.status}`);
  }
  if (response.status === 204) {
    return undefined as T;
  }

  return response.json() as Promise<T>;
}

export async function login(username: string, password: string) {
  return requestJson<WhoAmI>("/api/admin/auth/login", {
    method: "POST",
    body: JSON.stringify({ username, password }),
  });
}

export async function logout() {
  return requestJson<{ ok: boolean }>("/api/admin/auth/logout", { method: "POST" });
}

export async function whoami() {
  return requestJson<WhoAmI>("/api/admin/auth/whoami", { method: "GET" });
}

export async function getSetupStatus() {
  return requestJson<SetupStatus>("/api/admin/auth/setup", { method: "GET" });
}

export async function getPerf(signal?: AbortSignal) {
  return requestJson<PerfSnapshot>("/api/admin/perf", { method: "GET", signal });
}

export async function changePassword(currentPassword: string, newPassword: string) {
  return requestJson<{ ok: boolean; must_change_password: boolean }>("/api/admin/auth/change-password", {
    method: "POST",
    body: JSON.stringify({ current_password: currentPassword, new_password: newPassword }),
  });
}

export async function listApiKeys(signal?: AbortSignal) {
  return requestJson<{ keys: ApiKeyInfo[] }>("/api/admin/api-keys", { method: "GET", signal });
}

export async function createApiKey(alias: string) {
  return requestJson<CreatedApiKey>("/api/admin/api-keys", {
    method: "POST",
    body: JSON.stringify({ alias }),
  });
}

export async function deleteApiKey(id: string) {
  return requestJson<void>(`/api/admin/api-keys/${encodeURIComponent(id)}`, { method: "DELETE" });
}

export async function getSettings(signal?: AbortSignal) {
  return requestJson<SettingsResponse>("/api/admin/settings", { method: "GET", signal });
}

// Only the fields to change: an omitted field keeps its stored value. huggingface_token: a new token, or omit it
// to keep the stored one; clear_huggingface_token removes it.
export type SettingsUpdate = Partial<AdminSettings> & { clear_huggingface_token?: boolean };

export async function saveSettings(settings: SettingsUpdate) {
  return requestJson<SettingsResponse & { ok: boolean }>("/api/admin/settings", {
    method: "PUT",
    body: JSON.stringify(settings),
  });
}

// Built-in GPU tiers ("32GB VRAM", "24GB VRAM", "24+8 VRAM") plus saved presets. Loading one fills the settings
// form; Save Settings applies it through the normal PUT.
export type SettingsPreset = {
  name: string;
  built_in: boolean;
  description: string;
  target_vram_gb?: number | null;
  note?: string | null;
  created_at?: string | null;
  values: Partial<AdminSettings>;
};

export async function listPresets() {
  return requestJson<{ presets: SettingsPreset[] }>("/api/admin/settings/presets", { method: "GET" });
}

export async function savePreset(name: string, values: Partial<AdminSettings>) {
  return requestJson<{ ok: boolean; preset: SettingsPreset }>(`/api/admin/settings/presets/${encodeURIComponent(name)}`, {
    method: "PUT",
    body: JSON.stringify({ values }),
  });
}

export async function deletePreset(name: string) {
  return requestJson<{ ok: boolean }>(`/api/admin/settings/presets/${encodeURIComponent(name)}`, { method: "DELETE" });
}

export async function getSystem() {
  return requestJson<{ system: RuntimeInfo["system"]; runtime: RuntimeInfo }>("/api/admin/system", { method: "GET" });
}

// Model list, download and delete always use the SAVED cache path and Hugging Face token (the backend fills them
// in), never unsaved form values.
export async function getModels(signal?: AbortSignal) {
  return requestJson<{ models: ManagedModel[] }>("/api/admin/models", { method: "GET", signal });
}

export async function downloadModel(modelId: string) {
  return requestJson<{ job: Record<string, unknown>; models: ManagedModel[] }>("/api/admin/models/download", {
    method: "POST",
    body: JSON.stringify({ model_id: modelId }),
  });
}

export async function deleteModel(modelId: string) {
  return requestJson<{ ok: boolean; removed: boolean; removed_path: string | null; storage_root: string; models: ManagedModel[] }>(
    "/api/admin/models/delete",
    {
      method: "POST",
      body: JSON.stringify({ model_id: modelId }),
    },
  );
}

export async function getStats(signal?: AbortSignal) {
  return requestJson<StatsResponse>("/api/admin/stats", { method: "GET", signal });
}

export async function getQueue(signal?: AbortSignal) {
  return requestJson<QueueResponse>("/api/admin/queue", { method: "GET", signal });
}

/** The debug switch of backend/g3_debug.py. until: Unix seconds; null while on: until it is switched off. */
export type DebugState = { on: boolean; until: number | null; records: string };

export async function getDebug(signal?: AbortSignal) {
  return requestJson<DebugState>("/api/admin/debug", { method: "GET", signal });
}

/** hours: 1, 8, 24 or null (until it is switched off). Switching off deletes the recordings. */
export async function switchDebug(body: { on: boolean; hours?: number | null }) {
  return requestJson<DebugState>("/api/admin/debug", { method: "PUT", body: JSON.stringify(body) });
}

/** The addresses and ports of backend/g3_tls.py: PUT with a body, else GET. */
export const portsRequest: PortsRequest = (body, signal) =>
  requestJson<PortsState>("/api/admin/ports", { method: body ? "PUT" : "GET", body: body && JSON.stringify(body), signal });

export async function compareTexts(model: string, textA: string, textB: string) {
  return requestJson<CompareResponse>("/api/admin/compare", {
    method: "POST",
    body: JSON.stringify({
      model,
      text_a: textA,
      text_b: textB,
    }),
  });
}

export async function runBenchmark(model: string, inputs: string[], repeatCount: number) {
  return requestJson<BenchmarkResponse>("/api/admin/benchmark", {
    method: "POST",
    body: JSON.stringify({
      model,
      inputs,
      repeat_count: repeatCount,
    }),
  });
}
