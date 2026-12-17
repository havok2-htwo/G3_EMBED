from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .genesis_embed_server_globals import (
    BACKEND_OPTIONS,
    DEFAULT_MODEL_ID,
    COMPILE_OPTIONS,
    EXECUTION_TARGET_OPTIONS,
    LOG_FILE,
    LOGS_DIR,
    MAX_SEQ_LENGTH_LIMIT,
    MEDIA_LIMIT_SETTINGS,
    MEDIA_TOGGLE_SETTINGS,
    MODEL_OVERRIDE_KEYS,
    MODEL_SPECS,
    PRECISION_OPTIONS,
    QUANTIZATION_OPTIONS,
    SETTINGS_FILE,
    TOO_LONG_POLICY_OPTIONS,
)

DEFAULT_SETTINGS: Dict[str, Any] = {
    "default_model": DEFAULT_MODEL_ID,
    # The models this server serves (and loads), in order; entries may override MODEL_OVERRIDE_KEYS.
    "loaded_models": [{"id": DEFAULT_MODEL_ID}],
    "execution_target": "auto",
    "gpu_device": "auto",
    "backend_override": "auto",
    "model_cache_path": ".\\models",
    "batching_enabled": True,
    "batch_wait_time_ms": 25,
    "batch_max_texts": 32,
    "batch_max_chars": 64000,
    "encode_batch_size": 0,
    "encode_token_batching": True,
    "max_seq_length": 0,
    "too_long_policy": "reject",
    "precision": "auto",
    "quantization": "none",
    "compile_mode": "off",
    "cuda_graphs": True,
    "warmup_on_load": False,
    # Seconds after the last text or media pass before cached, unused CUDA memory goes back to the driver (0 = off).
    "idle_trim_seconds": 5,
    "huggingface_token": "",
    **MEDIA_TOGGLE_SETTINGS,
    **{name: default for name, (default, _, _) in MEDIA_LIMIT_SETTINGS.items()},
}


def _valid_option(options: list[dict[str, str]], value: Any, default: str) -> str:
    normalized = str(value or default).strip()
    valid_values = {option["value"] for option in options}
    return normalized if normalized in valid_values else default


def _clamp_int(value: Any, *, minimum: int, maximum: int, default: int) -> int:
    try:
        numeric = int(value)
    except (TypeError, ValueError):
        numeric = default
    return max(minimum, min(maximum, numeric))


def normalize_gpu_device(value: Any) -> str:
    """"auto" or "cuda:N" (N = nvidia-smi index). The index is not checked against the cards present here: a
    settings file may come from another machine, and the runtime falls back to GPU 0 with a log line."""
    text = str(value or "").strip().lower()
    if text.startswith("cuda:") and text[5:].isdigit():
        return f"cuda:{int(text[5:])}"
    return "auto"


def _catalog_id(value: Any) -> Optional[str]:
    """The catalog id matching value (case-insensitive), None for anything else."""
    text = str(value or "").strip().lower()
    return next((model_id for model_id in MODEL_SPECS if model_id.lower() == text), None) if text else None


def normalize_model_overrides(entry: Dict[str, Any]) -> Dict[str, Any]:
    """The per-model overrides of one loaded_models entry, normalised like the global settings.

    Only MODEL_OVERRIDE_KEYS count; a missing, null or empty value means "use the global value".
    """
    present = {key: entry[key] for key in MODEL_OVERRIDE_KEYS if entry.get(key) is not None and entry.get(key) != ""}
    if not present:
        return {}
    normalized = _normalize_values(present)
    return {key: normalized[key] for key in present}


def normalize_loaded_models(value: Any, default_model: str) -> List[Dict[str, Any]]:
    """Catalog ids only, no duplicates, order kept; a bare id string counts as an entry without overrides.

    Missing or empty (settings files from before loaded_models existed) -> [{"id": default_model}], so an updated
    server serves exactly what it served before.
    """
    entries: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for item in value if isinstance(value, list) else []:
        if isinstance(item, str):
            item = {"id": item}
        if not isinstance(item, dict):
            continue
        model_id = _catalog_id(item.get("id"))
        if model_id is None or model_id in seen:
            continue
        seen.add(model_id)
        entries.append({"id": model_id, **normalize_model_overrides(item)})
    return entries or [{"id": default_model}]


def served_model_ids(settings: Dict[str, Any]) -> List[str]:
    """Configured model ids, default model first (the order models are loaded and listed in)."""
    ids = [str(entry.get("id")) for entry in settings.get("loaded_models") or [] if isinstance(entry, dict)]
    default_model = str(settings.get("default_model") or "")
    if default_model in ids:
        ids.remove(default_model)
        ids.insert(0, default_model)
    return ids


def model_overrides(settings: Dict[str, Any], model_id: str) -> Dict[str, Any]:
    for entry in settings.get("loaded_models") or []:
        if isinstance(entry, dict) and entry.get("id") == model_id:
            return {key: entry[key] for key in MODEL_OVERRIDE_KEYS if key in entry}
    return {}


def apply_model_overrides(settings: Dict[str, Any], model_id: str) -> Dict[str, Any]:
    """settings with model_id's loaded_models overrides on top (a copy)."""
    return {**settings, **model_overrides(settings, model_id)}


def normalize_settings(settings: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    source = settings or {}
    values = _normalize_values(source)
    loaded_models = normalize_loaded_models(source.get("loaded_models"), values["default_model"])
    if values["default_model"] not in {entry["id"] for entry in loaded_models}:
        values["default_model"] = loaded_models[0]["id"]
    return {"default_model": values.pop("default_model"), "loaded_models": loaded_models, **values}


def _normalize_values(source: Dict[str, Any]) -> Dict[str, Any]:
    default_model = str(source.get("default_model", DEFAULT_SETTINGS["default_model"])).strip()
    if default_model not in MODEL_SPECS:
        default_model = DEFAULT_SETTINGS["default_model"]

    return {
        "default_model": default_model,
        "execution_target": _valid_option(EXECUTION_TARGET_OPTIONS, source.get("execution_target"), "auto"),
        "gpu_device": normalize_gpu_device(source.get("gpu_device")),
        "backend_override": _valid_option(BACKEND_OPTIONS, source.get("backend_override"), "auto"),
        "model_cache_path": str(source.get("model_cache_path", DEFAULT_SETTINGS["model_cache_path"])).strip(),
        "batching_enabled": bool(source.get("batching_enabled", DEFAULT_SETTINGS["batching_enabled"])),
        "batch_wait_time_ms": _clamp_int(
            source.get("batch_wait_time_ms", DEFAULT_SETTINGS["batch_wait_time_ms"]),
            minimum=0,
            maximum=5000,
            default=DEFAULT_SETTINGS["batch_wait_time_ms"],
        ),
        "batch_max_texts": _clamp_int(
            source.get("batch_max_texts", DEFAULT_SETTINGS["batch_max_texts"]),
            minimum=1,
            maximum=2048,
            default=DEFAULT_SETTINGS["batch_max_texts"],
        ),
        "batch_max_chars": _clamp_int(
            source.get("batch_max_chars", DEFAULT_SETTINGS["batch_max_chars"]),
            minimum=256,
            maximum=4_000_000,
            default=DEFAULT_SETTINGS["batch_max_chars"],
        ),
        "encode_batch_size": _clamp_int(
            source.get("encode_batch_size", DEFAULT_SETTINGS["encode_batch_size"]),
            minimum=0,
            maximum=2048,
            default=DEFAULT_SETTINGS["encode_batch_size"],
        ),
        "encode_token_batching": bool(source.get("encode_token_batching", DEFAULT_SETTINGS["encode_token_batching"])),
        "max_seq_length": _clamp_int(
            source.get("max_seq_length", DEFAULT_SETTINGS["max_seq_length"]),
            minimum=0,
            maximum=MAX_SEQ_LENGTH_LIMIT,
            default=DEFAULT_SETTINGS["max_seq_length"],
        ),
        "too_long_policy": _valid_option(TOO_LONG_POLICY_OPTIONS, source.get("too_long_policy"), "reject"),
        "precision": _valid_option(PRECISION_OPTIONS, source.get("precision"), "auto"),
        "quantization": _valid_option(QUANTIZATION_OPTIONS, source.get("quantization"), "none"),
        "compile_mode": _valid_option(COMPILE_OPTIONS, source.get("compile_mode"), "off"),
        "cuda_graphs": bool(source.get("cuda_graphs", DEFAULT_SETTINGS["cuda_graphs"])),
        "warmup_on_load": bool(source.get("warmup_on_load", DEFAULT_SETTINGS["warmup_on_load"])),
        "idle_trim_seconds": _clamp_int(
            source.get("idle_trim_seconds", DEFAULT_SETTINGS["idle_trim_seconds"]),
            minimum=0,
            maximum=3600,
            default=DEFAULT_SETTINGS["idle_trim_seconds"],
        ),
        "huggingface_token": str(source.get("huggingface_token", "")).strip(),
        **{name: bool(source.get(name, default)) for name, default in MEDIA_TOGGLE_SETTINGS.items()},
        **{
            name: _clamp_int(source.get(name, default), minimum=minimum, maximum=maximum, default=default)
            for name, (default, minimum, maximum) in MEDIA_LIMIT_SETTINGS.items()
        },
    }


def load_settings() -> Dict[str, Any]:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    if not SETTINGS_FILE.exists():
        return copy.deepcopy(DEFAULT_SETTINGS)

    try:
        loaded = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
        return normalize_settings(loaded if isinstance(loaded, dict) else {})
    except (json.JSONDecodeError, OSError) as exc:
        print(f"[G3_EMBED] Could not load settings: {exc}", file=sys.stderr)
        return copy.deepcopy(DEFAULT_SETTINGS)


def save_settings(settings: Dict[str, Any]) -> Dict[str, Any]:
    normalized = normalize_settings(settings)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        SETTINGS_FILE.write_text(json.dumps(normalized, indent=2, ensure_ascii=True), encoding="utf-8")
    except OSError as exc:
        print(f"[G3_EMBED] Could not save settings: {exc}", file=sys.stderr)
    return normalized


def _atomic_write_text(path: Path, text: str) -> None:
    """Write via a temp file in the same folder and os.replace, so a crash never leaves a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        temp_path.write_text(text, encoding="utf-8")
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass


def log_embedding(entry: Dict[str, Any]) -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        with LOG_FILE.open("a", encoding="utf-8") as file_obj:
            file_obj.write(json.dumps(entry, ensure_ascii=True) + "\n")
    except OSError as exc:
        print(f"[G3_EMBED] Could not write embedding log: {exc}", file=sys.stderr)
