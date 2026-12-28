"""The first import of transformers, from two threads at once."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_a_request_during_the_first_import_waits_instead_of_failing():
    """The preload and an early request import transformers for the first time from two threads."""
    code = """
import sys, threading
from backend import genesis_embed_server_runtime as runtime
sys.setswitchinterval(1e-5)
start, errors = threading.Barrier(2), []
def run(load):
    start.wait()
    try:
        load()
    except Exception as exc:
        errors.append(repr(exc))
def tokenizer():
    runtime._import_transformers()
    from transformers import AutoTokenizer
def model():
    runtime._import_transformers()
    from sentence_transformers import SentenceTransformer
threads = [threading.Thread(target=run, args=(load,)) for load in (tokenizer, model)]
[t.start() for t in threads]
[t.join() for t in threads]
sys.exit("; ".join(errors) or None)
"""
    root = Path(__file__).resolve().parents[1]
    done = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
