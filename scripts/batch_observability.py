"""Optional per-call timings and atomic final result publication."""

import json
import os
import stat
import time
import uuid
from contextvars import ContextVar
from functools import wraps
from pathlib import Path

import numpy as np

PREFIX = "__UMR_STAGE_PROFILE__"
_CURRENT = ContextVar("umr_stage_profile", default=None)
_LAST = None


def last_report():
    return _LAST


def timed(stage):
    def decorate(fn):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            report = _CURRENT.get()
            if report is None:
                return fn(*args, **kwargs)
            start = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                entry = report["stages"].setdefault(stage, {"seconds": 0.0, "calls": 0})
                entry["seconds"] += time.perf_counter() - start
                entry["calls"] += 1

        return wrapped

    return decorate


def call(stage, fn, *args, **kwargs):
    return timed(stage)(fn)(*args, **kwargs)


def profile_run(fn):
    @wraps(fn)
    def wrapped(*args, **kwargs):
        global _LAST
        _LAST = None
        if os.environ.get("UMR_BATCH_PROFILE") != "1":
            return fn(*args, **kwargs)
        report = {
            "status": "ok",
            "stages": {},
            "note": "Nested stages overlap; do not sum them as wall time.",
        }
        token = _CURRENT.set(report)
        start = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        except BaseException:
            report["status"] = "failed"
            raise
        finally:
            report["call_seconds"] = time.perf_counter() - start
            _CURRENT.reset(token)
            _LAST = report
            print(PREFIX + json.dumps(report), flush=True)

    return wrapped


@timed("result_write")
def write_result(path, payload, compression="compressed"):
    if compression not in {"compressed", "stored"}:
        raise ValueError("output_compression must be compressed or stored")
    q = np.asarray(payload["qpos"])
    ids = np.asarray(payload["frame_ids"])
    if q.ndim != 2 or len(q) != len(ids) or not np.isfinite(q).all():
        raise ValueError("Refusing invalid trajectory output")
    path = Path(path)
    if not str(path).endswith(".npz"):
        path = Path(str(path) + ".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    fd = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
    try:
        with os.fdopen(fd, "wb") as handle:
            (np.savez_compressed if compression == "compressed" else np.savez)(
                handle, **payload
            )
        if path.exists():
            temporary.chmod(stat.S_IMODE(path.stat().st_mode))
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
