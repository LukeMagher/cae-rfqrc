"""Disk cache for the deterministic, expensive preprocessing shared by all jobs of a sweep
(KS trajectory, physical KS LEs, latent LEs, encoded latent series).

Entries are keyed by a JSON-able dict (seed, L, N, dt, duration, CAE weight md5, ...), hashed into a
directory name. Arrays are stored as plain .npy (memory-mappable), metadata as JSON.
"""
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np


def file_md5(path, block=2**20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def _key_dir(cache_dir, name, key):
    blob = json.dumps(key, sort_keys=True, default=str)
    digest = hashlib.sha1(blob.encode()).hexdigest()[:16]
    return Path(cache_dir) / f"{name}_{digest}", blob


def cached(cache_dir, name, key, compute, mmap=False, enabled=True):
    """Return compute()'s dict of arrays, loading it from cache_dir if present.

    compute() must return a dict {str: array-like}. With mmap=True arrays are returned read-only
    memory-mapped (useful for the long KS trajectory).
    """
    if not enabled or cache_dir is None:
        return compute()
    d, blob = _key_dir(cache_dir, name, key)
    done = d / "COMPLETE"
    if done.exists():
        names = json.loads(done.read_text())["arrays"]
        return {n: np.load(d / f"{n}.npy", mmap_mode="r" if mmap else None) for n in names}
    out = compute()
    tmp = d.with_name(d.name + f".tmp{os.getpid()}")
    tmp.mkdir(parents=True, exist_ok=True)
    for n, a in out.items():
        np.save(tmp / f"{n}.npy", np.asarray(a))
    (tmp / "key.json").write_text(blob)
    (tmp / "COMPLETE").write_text(json.dumps({"arrays": list(out)}))
    try:
        tmp.rename(d)                    # atomic publish; another job may have won the race
    except OSError:
        shutil.rmtree(tmp, ignore_errors=True)
    if mmap:
        return cached(cache_dir, name, key, compute, mmap=True)
    return out
