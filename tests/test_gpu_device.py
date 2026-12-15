"""GPU selection: the gpu_device setting, its dropdown options and the CUDA device the runtime choice resolves to."""
from __future__ import annotations

import pytest

from backend import genesis_embed_server_hardware as hardware
from backend.genesis_embed_server_storage import DEFAULT_SETTINGS, normalize_settings

TWO_CARDS = {
    "torch": {
        "cuda_available": True,
        "cuda_devices": ["NVIDIA GeForce RTX 3090", "NVIDIA GeForce RTX 2070 SUPER"],
        "cuda_memory_mib": [24576, 8192],
        "xpu_available": False,
        "xpu_devices": [],
    },
    "openvino_backend_available": False,
    "openvino_devices": [],
}


@pytest.fixture
def two_cards(monkeypatch):
    monkeypatch.setattr(hardware, "get_system_snapshot", lambda: TWO_CARDS)
    # nvidia-smi numbers the cards the other way round (as on a 2070 SUPER + 3090 host).
    monkeypatch.setattr(hardware, "nvml_index_for_cuda", lambda cuda_index: {0: 1, 1: 0}.get(cuda_index))


def test_default_is_auto():
    assert DEFAULT_SETTINGS["gpu_device"] == "auto"
    assert normalize_settings({})["gpu_device"] == "auto"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(None, "auto"), ("", "auto"), ("auto", "auto"), ("cuda:1", "cuda:1"), (" CUDA:01 ", "cuda:1"), ("cuda", "auto"), ("gpu1", "auto")],
)
def test_gpu_device_normalization(raw, expected):
    assert normalize_settings({"gpu_device": raw})["gpu_device"] == expected


@pytest.mark.parametrize(("setting", "device"), [("auto", "cuda:0"), ("cuda:0", "cuda:0"), ("cuda:1", "cuda:1")])
def test_runtime_choice_uses_the_selected_card(two_cards, setting, device):
    choice = hardware.resolve_runtime_choice({"execution_target": "nvidia", "gpu_device": setting})
    assert choice.device == device
    # The label uses nvidia-smi numbering, never the torch index.
    assert choice.device_label.startswith(f"GPU {1 - int(device[-1])} · ")
    assert "NVIDIA" not in choice.device_label


def test_missing_card_falls_back_to_gpu0_with_a_note(two_cards):
    choice = hardware.resolve_runtime_choice({"execution_target": "auto", "gpu_device": "cuda:5"})
    assert choice.device == "cuda:0"
    assert "cuda:5" in choice.detail


def test_cpu_target_ignores_the_gpu(two_cards):
    assert hardware.resolve_runtime_choice({"execution_target": "cpu", "gpu_device": "cuda:1"}).device == "cpu"


def test_options_list_every_card_and_keep_a_missing_saved_one(two_cards):
    options = hardware.gpu_device_options("cuda:3")
    assert [option["value"] for option in options] == ["auto", "cuda:0", "cuda:1", "cuda:3"]
    assert options[1]["label"] == "GPU 1 · GeForce RTX 3090 (24 GB)"
    assert options[2]["label"] == "GPU 0 · GeForce RTX 2070 SUPER (8 GB)"
    assert options[0]["label"] == "Auto (GPU 1 · GeForce RTX 3090 (24 GB))"
    assert "not detected" in options[3]["label"]


def test_unknown_nvidia_smi_index_never_borrows_the_torch_index(monkeypatch):
    monkeypatch.setattr(hardware, "get_system_snapshot", lambda: TWO_CARDS)
    monkeypatch.setattr(hardware, "nvml_index_for_cuda", lambda cuda_index: None)
    assert hardware.gpu_device_options()[1]["label"] == "cuda:0 · GeForce RTX 3090 (24 GB)"


def test_system_snapshot_probes_once_and_refreshes_in_the_background(monkeypatch):
    """Requests resolve their device from the snapshot: only the first call may wait for the probes."""
    import threading
    import time

    probes: list[str] = []
    release = threading.Event()

    def probe():
        probes.append(threading.current_thread().name)
        if len(probes) > 1:
            release.wait(5)
        return {"probe": len(probes)}

    monkeypatch.setattr(hardware, "_probe_system", probe)
    monkeypatch.setattr(hardware, "_SYSTEM_SNAPSHOT_CACHE", None)
    monkeypatch.setattr(hardware, "_snapshot_refreshing", False)

    assert hardware.get_system_snapshot() == {"probe": 1}
    assert hardware.get_system_snapshot() == {"probe": 1}
    assert len(probes) == 1

    # Expired: callers still get the old snapshot at once, one background thread probes.
    cached_at, payload = hardware._SYSTEM_SNAPSHOT_CACHE
    hardware._SYSTEM_SNAPSHOT_CACHE = (cached_at - hardware._SYSTEM_SNAPSHOT_TTL_SECONDS - 1, payload)
    started = time.perf_counter()
    assert [hardware.get_system_snapshot() for _ in range(5)] == [{"probe": 1}] * 5
    assert time.perf_counter() - started < 1
    deadline = time.time() + 5
    while len(probes) < 2 and time.time() < deadline:
        time.sleep(0.01)
    assert len(probes) == 2 and probes[1] == "g3-embed-hardware-probe"
    release.set()
    while hardware._snapshot_refreshing and time.time() < deadline:
        time.sleep(0.01)
    assert hardware.get_system_snapshot() == {"probe": 2}


def test_system_snapshot_survives_a_refresh_thread_that_cannot_start(monkeypatch):
    monkeypatch.setattr(hardware, "_probe_system", lambda: {"probe": 1})
    monkeypatch.setattr(hardware, "_SYSTEM_SNAPSHOT_CACHE", None)
    monkeypatch.setattr(hardware, "_snapshot_refreshing", False)
    assert hardware.get_system_snapshot() == {"probe": 1}
    cached_at, payload = hardware._SYSTEM_SNAPSHOT_CACHE
    hardware._SYSTEM_SNAPSHOT_CACHE = (cached_at - hardware._SYSTEM_SNAPSHOT_TTL_SECONDS - 1, payload)

    def no_thread(self):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(hardware.threading.Thread, "start", no_thread)
    assert hardware.get_system_snapshot() == {"probe": 1}
    assert hardware._snapshot_refreshing is False
