"""loaded_models: only the server decides which models are loaded; requests never load anything else.

Settings and migration, routing and the 404 for unconfigured models, /v1/models, per-model overrides, and the admin
apply (load added, unload removed, reload only a changed entry). Fake model, no GPU.
"""
from __future__ import annotations

import gc
import json
import threading
import weakref

import pytest

from backend import genesis_embed_server_admin as admin
from backend import genesis_embed_server_presets as presets
from backend import genesis_embed_server_runtime as runtime
from backend import genesis_embed_server_storage as storage
from backend.genesis_embed_server_globals import MODEL_OVERRIDE_KEYS, current_settings
from backend.genesis_embed_server_hardware import RuntimeChoice

GEMMA = "google/embeddinggemma-2"
E5 = "intfloat/multilingual-e5-small"
E5_LARGE = "intfloat/multilingual-e5-large"
MINILM = "sentence-transformers/all-MiniLM-L6-v2"


def embed(client, model, route="/v1/embeddings"):
    key = "input" if route == "/v1/embeddings" else "inputs"
    body = {key: ["hello world"]}
    if model is not None:
        body["model"] = model
    return client.post(route, json=body)


def resident():
    return sorted({key.model_id for key in runtime._model_cache})


# --- settings and migration ---------------------------------------------------------------------------------

def test_old_settings_file_migrates_to_its_default_model(tmp_path):
    old = {key: value for key, value in storage.DEFAULT_SETTINGS.items() if key != "loaded_models"}
    (tmp_path / "genesis_embed_settings.json").write_text(json.dumps({**old, "default_model": E5}), encoding="utf-8")
    loaded = storage.load_settings()
    assert loaded["loaded_models"] == [{"id": E5}] and loaded["default_model"] == E5
    # Everything else is read as before.
    assert {key: value for key, value in loaded.items() if key != "loaded_models"} == {**old, "default_model": E5}
    assert storage.normalize_settings({})["loaded_models"] == [{"id": GEMMA}]


# The live G3_EMBED settings file of 17.12.2026 (Optimus), token and cache path left out, plus non-default values
# for every model-specific key, so a value lost or replaced on the way to the load would show.
LIVE_FILE_BEFORE_LOADED_MODELS = {
    "default_model": E5, "execution_target": "nvidia", "gpu_device": "cuda:1", "backend_override": "pytorch",
    "batching_enabled": True, "batch_wait_time_ms": 25, "batch_max_texts": 32, "batch_max_chars": 64000,
    "encode_batch_size": 3, "max_seq_length": 512, "too_long_policy": "reject", "precision": "float16",
    "quantization": "none", "compile_mode": "regional", "cuda_graphs": False, "warmup_on_load": True,
    "idle_trim_seconds": 5, "image_inputs_enabled": True, "audio_inputs_enabled": True, "video_inputs_enabled": True,
    "max_images_per_input": 4, "max_images_per_request": 16, "max_audio_clips_per_input": 2,
    "max_audio_seconds_per_clip": 30, "max_audio_seconds_per_request": 120, "max_videos_per_request": 1,
    "max_video_frames": 8, "max_media_item_mb": 8, "max_image_megapixels": 25, "max_request_mb": 32,
    "media_pass_budget_mb": 1200, "max_concurrent_media_requests": 2,
}


def test_old_live_file_keeps_serving_exactly_the_old_model(tmp_path, monkeypatch):
    old = LIVE_FILE_BEFORE_LOADED_MODELS
    (tmp_path / "genesis_embed_settings.json").write_text(json.dumps(old), encoding="utf-8")
    loaded = storage.load_settings()
    assert loaded["loaded_models"] == [{"id": E5}]
    # Every value of the old file survives the migration unchanged.
    assert {key: loaded[key] for key in old} == old
    current_settings.clear()
    current_settings.update(loaded)
    seen = []
    monkeypatch.setattr(
        runtime, "resolve_runtime_choice", lambda s: seen.append(s) or RuntimeChoice("pytorch", s["gpu_device"], "", "", "")
    )
    # A request without a model, and one naming it, run on exactly the old file's values (what main did).
    for requested in (None, E5):
        key, choice, effective = runtime.build_runtime_key(requested)
        assert key == runtime.RuntimeKey(E5, "pytorch", "cuda:1", "float16", "regional", "none", False)
        assert {name: effective[name] for name in old} == old and choice.device == "cuda:1"
    assert seen and all({name: values[name] for name in old} == old for values in seen)
    assert runtime.served_models() == [E5]


def test_loaded_models_are_normalized():
    normalized = storage.normalize_settings(
        {
            "default_model": MINILM,
            "loaded_models": [
                E5.upper(),
                {"id": "someone/not-in-catalog"},
                {"id": GEMMA, "precision": "bfloat16", "gpu_device": "CUDA:1", "max_seq_length": 999999, "label": "x"},
                {"id": E5, "precision": "float16"},
                {"id": GEMMA, "precision": "float32"},
                {"id": E5_LARGE, "precision": "nonsense", "encode_batch_size": None, "compile_mode": ""},
                42,
            ],
        }
    )
    assert normalized["loaded_models"] == [
        {"id": E5},
        {"id": GEMMA, "gpu_device": "cuda:1", "precision": "bfloat16", "max_seq_length": 32768},
        {"id": E5_LARGE, "precision": "auto"},
    ]
    # default_model must be one of them, else the first.
    assert normalized["default_model"] == E5
    assert storage.served_model_ids({**normalized, "default_model": GEMMA}) == [GEMMA, E5, E5_LARGE]
    assert storage.normalize_settings({"loaded_models": []})["loaded_models"] == [{"id": GEMMA}]
    assert storage.normalize_settings({"loaded_models": "nope", "default_model": E5})["loaded_models"] == [{"id": E5}]


def test_first_start_seed_with_a_default_model_serves_that_model(tmp_path):
    (tmp_path / "genesis_embed_settings.json").write_text(
        json.dumps({presets.FIRST_START_SEED_MARKER: True, "default_model": E5}), encoding="utf-8"
    )
    loaded, first_start = presets.load_settings_or_first_start_preset()
    assert first_start and loaded["loaded_models"] == [{"id": E5}] and loaded["default_model"] == E5


def test_presets_never_set_loaded_models():
    assert "loaded_models" not in presets.PRESET_KEYS


# --- public routing ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("route", ["/embed", "/v1/embeddings"])
@pytest.mark.parametrize("model", [E5, "someone/random-hf-model"])
def test_unconfigured_model_is_404_and_never_loaded(client, fake_model, route, model):
    response = embed(client, model, route)
    assert response.status_code == 404
    error = response.json()["error"]
    assert error == {
        "code": "model_not_loaded",
        "message": f"model '{model}' is not loaded on this server",
        "type": "invalid_request_error",
        "loaded_models": [GEMMA],
    }
    assert response.json()["detail"]["error"] == "model_not_loaded"
    assert runtime._model_cache == {} and fake_model.loads == [] and fake_model.tokenizer_loads == []


def test_runtime_refuses_unconfigured_models_below_the_routes(fake_model):
    with pytest.raises(runtime.ModelNotLoadedError):
        runtime.encode_texts(E5, ["x"])
    with pytest.raises(runtime.ModelNotLoadedError):
        runtime.count_input_tokens(E5, ["x"])
    with pytest.raises(runtime.ModelNotLoadedError):
        runtime.reject_too_long_before_load(E5, ["x"])
    assert runtime._model_cache == {} and fake_model.tokenizer_loads == []


def test_lowest_loader_refuses_an_unconfigured_model(monkeypatch):
    # The real _load_model checks loaded_models before it imports or loads anything.
    monkeypatch.setattr(runtime, "_bind_cuda_device", lambda device: None)
    key = runtime.RuntimeKey(E5, "pytorch", "cpu", "auto", "off")
    choice = RuntimeChoice("pytorch", "cpu", "CPU", "test", "test")
    with pytest.raises(runtime.ModelNotLoadedError):
        runtime._load_model(key, {}, choice)
    assert runtime._model_cache == {}


def test_missing_model_uses_the_default(client, fake_model, settings):
    settings(loaded_models=[E5, GEMMA], default_model=GEMMA)
    response = embed(client, None)
    assert response.status_code == 200 and response.json()["model"] == GEMMA
    assert embed(client, "", route="/embed").json()["model_id"] == GEMMA


def test_two_configured_models_are_routed_by_id(client, fake_model, settings):
    settings(loaded_models=[GEMMA, E5])
    assert embed(client, GEMMA).json()["model"] == GEMMA
    assert embed(client, E5.upper()).json()["model"] == E5  # ids match case-insensitively
    assert resident() == [GEMMA, E5]
    assert sorted(key.model_id for key in fake_model.loads) == [GEMMA, E5]


def test_configured_but_not_downloaded_model_is_503_and_never_downloads(client, fake_model, settings, monkeypatch):
    settings(loaded_models=[GEMMA, E5])
    monkeypatch.setattr(runtime, "model_files_ready", lambda model_id, path: model_id != E5)
    response = embed(client, E5)
    assert response.status_code == 503 and response.json()["error"]["code"] == "model_not_ready"
    assert fake_model.loads == []
    assert [state["state"] for state in runtime.model_states() if state["id"] == E5] == ["not_downloaded"]


# --- listing -------------------------------------------------------------------------------------------------

def test_v1_models_lists_exactly_the_loaded_models_default_first(client, fake_model, settings):
    settings(loaded_models=[E5, GEMMA, E5_LARGE], default_model=GEMMA)
    assert embed(client, E5).status_code == 200
    data = client.get("/v1/models").json()["data"]
    assert [entry["id"] for entry in data] == [GEMMA, E5, E5_LARGE]
    assert [entry["default"] for entry in data] == [True, False, False]
    assert [entry["loaded"] for entry in data] == [False, True, False]
    assert all(entry["owned_by"] == "g3_embed" and entry["object"] == "model" for entry in data)
    assert data[2]["max_model_len"] == 512


def test_health_reports_served_models(client, fake_model, settings):
    settings(loaded_models=[GEMMA, E5])
    health = client.get("/health").json()
    assert health["served_models"] == [GEMMA, E5] and health["default_model"] == GEMMA
    assert [state["id"] for state in health["model_states"]] == [GEMMA, E5]


# --- per-model overrides -------------------------------------------------------------------------------------

@pytest.fixture
def device_aware_choice(monkeypatch, fake_model):
    """Runtime choice from the (merged) settings: gpu_device "cuda:N" -> that card, else CPU."""

    def choose(settings):
        device = str(settings.get("gpu_device") or "auto")
        if device.startswith("cuda:"):
            return RuntimeChoice("pytorch", device, device, "test", "test")
        return RuntimeChoice("pytorch", "cpu", "CPU", "test", "test")

    monkeypatch.setattr(runtime, "resolve_runtime_choice", choose)
    monkeypatch.setattr(runtime, "_bind_cuda_device", lambda device: None)
    return fake_model


def test_per_model_overrides_reach_the_load(client, device_aware_choice, settings):
    settings(
        precision="bfloat16",
        encode_batch_size=4,
        loaded_models=[{"id": GEMMA}, {"id": E5, "precision": "float16", "gpu_device": "cuda:1", "encode_batch_size": 1}],
    )
    assert embed(client, GEMMA).status_code == 200 and embed(client, E5).status_code == 200
    keys = {key.model_id: key for key in device_aware_choice.loads}
    assert (keys[GEMMA].precision, keys[GEMMA].device) == ("bfloat16", "cpu")
    assert (keys[E5].precision, keys[E5].device) == ("float16", "cuda:1")
    # Model-specific settings of the encode path come from the entry too.
    _, _, gemma_settings = runtime.build_runtime_key(GEMMA)
    _, _, e5_settings = runtime.build_runtime_key(E5)
    assert gemma_settings["encode_batch_size"] == 4 and e5_settings["encode_batch_size"] == 1
    states = {state["id"]: state for state in runtime.model_states()}
    assert states[E5]["device"] == "cuda:1" and states[E5]["precision"] == "float16" and states[E5]["loaded"]


def test_a_request_snapshot_from_before_an_override_change_uses_the_new_overrides(settings):
    settings(loaded_models=[{"id": GEMMA}, {"id": E5, "precision": "float16", "gpu_device": "cuda:1"}])
    snapshot = dict(current_settings)  # what a request took on arrival (embed_texts_for_request)
    settings(loaded_models=[{"id": GEMMA}, {"id": E5, "precision": "float32"}])
    key, _, effective = runtime.build_runtime_key(E5, snapshot)
    assert key.precision == "float32" and effective["gpu_device"] == "auto"
    assert key == runtime.build_runtime_key(E5)[0]


def test_override_keys_are_the_documented_ones():
    assert set(MODEL_OVERRIDE_KEYS) >= {"precision", "gpu_device", "quantization", "compile_mode", "cuda_graphs"}
    assert not {"huggingface_token", "model_cache_path", "batching_enabled"} & set(MODEL_OVERRIDE_KEYS)


# --- admin apply ---------------------------------------------------------------------------------------------

def test_apply_loads_added_unloads_removed_and_reloads_only_the_changed_entry(device_aware_choice, settings):
    settings(loaded_models=[GEMMA, E5])
    result = runtime.apply_loaded_models()
    assert result["loaded"] == [GEMMA, E5] and resident() == [GEMMA, E5]
    gemma_key = next(key for key in runtime._model_cache if key.model_id == GEMMA)

    settings(loaded_models=[GEMMA, MINILM])
    device_aware_choice.loads.clear()
    result = runtime.apply_loaded_models()
    assert result == {"loaded": [MINILM], "resident": [GEMMA], "failed": {}}
    assert resident() == [GEMMA, MINILM] and [key.model_id for key in device_aware_choice.loads] == [MINILM]
    assert gemma_key in runtime._model_cache

    # Only GEMMA's overrides change: only GEMMA is reloaded (old variant evicted), MiniLM keeps serving.
    settings(loaded_models=[{"id": GEMMA, "gpu_device": "cuda:1"}, {"id": MINILM}])
    device_aware_choice.loads.clear()
    result = runtime.apply_loaded_models()
    assert result["loaded"] == [GEMMA] and result["resident"] == [MINILM]
    assert [(key.model_id, key.device) for key in device_aware_choice.loads] == [(GEMMA, "cuda:1")]
    assert gemma_key not in runtime._model_cache and resident() == [GEMMA, MINILM]


def test_apply_reports_a_failing_model_and_loads_the_others(device_aware_choice, settings, monkeypatch):
    settings(loaded_models=[E5, GEMMA], default_model=GEMMA)
    real_load = runtime._load_model

    def load(runtime_key, settings_snapshot, choice):
        if runtime_key.model_id == E5:
            raise RuntimeError("broken weights")
        return real_load(runtime_key, settings_snapshot, choice)

    monkeypatch.setattr(runtime, "_load_model", load)
    result = runtime.apply_loaded_models()
    assert result["loaded"] == [GEMMA] and "broken weights" in result["failed"][E5]
    states = {state["id"]: state for state in runtime.model_states()}
    assert states[E5]["state"] == "failed" and not states[E5]["loaded"] and states[GEMMA]["loaded"]


def test_a_failed_load_is_not_retried_by_every_request(client, device_aware_choice, settings, monkeypatch):
    settings(loaded_models=[GEMMA, {"id": E5, "gpu_device": "cuda:1"}], default_model=GEMMA)
    real_load = runtime._load_model
    attempts = []

    def load(runtime_key, settings_snapshot, choice):
        if runtime_key.model_id == E5:
            attempts.append(runtime_key)
            raise RuntimeError("CUDA out of memory")
        return real_load(runtime_key, settings_snapshot, choice)

    monkeypatch.setattr(runtime, "_load_model", load)
    assert runtime.apply_loaded_models()["failed"][E5]
    for _ in range(3):
        response = embed(client, E5)
        assert response.status_code == 503 and response.json()["error"]["code"] == "model_not_ready"
        assert "failed to load" in response.json()["error"]["message"]
    assert len(attempts) == 1 and embed(client, GEMMA).status_code == 200
    # After the pause a request tries again; an admin save retries at once.
    monkeypatch.setattr(runtime, "FAILED_LOAD_RETRY_SECONDS", 0.0)
    assert embed(client, E5).status_code == 500 and len(attempts) == 2
    monkeypatch.setattr(runtime, "FAILED_LOAD_RETRY_SECONDS", 3600.0)
    runtime.apply_loaded_models()
    assert len(attempts) == 3
    # A changed override is a different load: it is tried, not refused.
    settings(loaded_models=[GEMMA, {"id": E5}], default_model=GEMMA)
    embed(client, E5)
    assert len(attempts) == 4 and attempts[-1].device == "cpu"


@pytest.mark.parametrize("capability, expected", [((7, 5), "float16"), ((8, 6), "bfloat16")])
def test_bfloat16_falls_back_to_float16_on_a_pre_ampere_card(monkeypatch, capsys, capability, expected):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    choice = RuntimeChoice("pytorch", "cuda:1", "GPU 1", "test", "test")
    kwargs = runtime._model_kwargs_for_precision(choice, "bfloat16")
    assert kwargs["dtype"] == getattr(torch, expected)
    assert ("not supported on cuda:1" in capsys.readouterr().out) == (expected == "float16")


class _CyclicModel:
    """Stands in for a loaded model: the real preprocess patch puts it in a reference cycle, so only gc frees it."""

    def preprocess(self, *args):
        return args


def test_unload_frees_that_model_before_releasing_the_cache(settings, monkeypatch):
    settings(loaded_models=[GEMMA, E5])
    models = {}
    for model_id in (GEMMA, E5):
        model = _CyclicModel()
        runtime._serialize_preprocess(model, threading.RLock())
        models[model_id] = weakref.ref(model)
        key = runtime.RuntimeKey(model_id, "pytorch", "cuda:0", "auto", "off")
        runtime._model_cache[key] = {"model": model, "encode_lock": threading.Lock()}
    del model
    # gc.collect + empty_cache only hand back memory nobody references: at that moment the unloaded model must be
    # garbage already, the other one must still be alive.
    seen = []

    def release():
        gc.collect()
        seen.append((models[E5]() is None, models[GEMMA]() is None))

    monkeypatch.setattr(runtime, "_release_cuda_cache", release)
    gc.disable()  # no automatic collection may hide a leftover reference
    try:
        assert runtime.unload_model(E5) == 1
    finally:
        gc.enable()
    assert seen == [(True, False)]
    assert resident() == [GEMMA]
    assert runtime.unload_model(E5) == 0


def test_admin_put_saves_loaded_models_and_applies(admin_client, monkeypatch, tmp_path):
    applied = []
    monkeypatch.setattr(admin, "_start_apply_loaded_models", lambda: applied.append(True))
    response = admin_client.put(
        "/api/admin/settings",
        json={"loaded_models": [{"id": GEMMA}, {"id": E5, "precision": "float16"}], "default_model": E5},
    )
    assert response.status_code == 200, response.text
    expected = [{"id": GEMMA}, {"id": E5, "precision": "float16"}]
    saved = json.loads((tmp_path / "genesis_embed_settings.json").read_text())
    assert response.json()["settings"]["loaded_models"] == current_settings["loaded_models"] == saved["loaded_models"] == expected
    assert current_settings["default_model"] == E5 and applied == [True]
    assert response.json()["options"]["model_override_keys"] == list(MODEL_OVERRIDE_KEYS)
    # An omitted loaded_models keeps the stored list.
    assert admin_client.put("/api/admin/settings", json={"batch_max_texts": 8}).status_code == 200
    assert current_settings["loaded_models"] == expected


def test_admin_put_refuses_a_default_model_that_is_not_served(admin_client, tmp_path):
    assert admin_client.put("/api/admin/settings", json={"loaded_models": [E5, GEMMA], "default_model": GEMMA}).status_code == 200
    for body in ({"default_model": MINILM}, {"loaded_models": [E5], "default_model": GEMMA}, {"default_model": "no/such-model"}):
        response = admin_client.put("/api/admin/settings", json=body)
        assert response.status_code == 400 and "not one of the served models" in response.text, body
    # Nothing was saved: the default and the served list are unchanged (not silently the first served model).
    saved = json.loads((tmp_path / "genesis_embed_settings.json").read_text())
    assert current_settings["default_model"] == saved["default_model"] == GEMMA
    assert [entry["id"] for entry in current_settings["loaded_models"]] == [E5, GEMMA]
    # Removing the default from the list without naming a new one still picks the first served model.
    assert admin_client.put("/api/admin/settings", json={"loaded_models": [E5]}).status_code == 200
    assert current_settings["default_model"] == E5


@pytest.mark.parametrize("route", ["/api/admin/compare", "/api/admin/benchmark"])
def test_admin_tools_use_only_loaded_models(admin_client, fake_model, route):
    body = {"model": E5, "text_a": "a", "text_b": "b"} if route.endswith("compare") else {"model": E5, "inputs": ["a"]}
    response = admin_client.post(route, json=body)
    assert response.status_code == 404 and response.json()["error"]["code"] == "model_not_loaded"
    assert runtime._model_cache == {} and current_settings["loaded_models"] == [{"id": GEMMA}]
