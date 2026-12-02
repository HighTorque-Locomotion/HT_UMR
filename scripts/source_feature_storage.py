"""Atomic source feature handoff: legacy NPZ or opt-in read-only NPY mappings."""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np
from batch_observability import timed


@timed("cache_write_total")
def save_cache(path, payload):
    path = Path(path)
    arrays = {key: np.asarray(value) for key, value in payload.items()}
    if any(not isinstance(key, str) for key in arrays):
        raise ValueError("Cache keys must be strings")
    if any(value.dtype.hasobject for value in arrays.values()):
        raise ValueError("Object arrays are not supported in source feature caches")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix != ".npycache":
        fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
        temporary = Path(name)
        try:
            with os.fdopen(fd, "wb") as handle:
                np.savez(handle, **arrays)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        return
    if path.exists():
        raise FileExistsError(f"Use a fresh source cache directory: {path}")
    temporary = Path(tempfile.mkdtemp(prefix=f".{path.name}.", dir=path.parent))
    try:
        manifest = {"version": 1, "arrays": {}}
        for index, (key, value) in enumerate(arrays.items()):
            filename = f"{index:08d}.npy"
            np.save(temporary / filename, value, allow_pickle=False)
            manifest["arrays"][key] = filename
        (temporary / "manifest.json").write_text(json.dumps(manifest) + "\n")
        # Each task owns its unique destination. Publish only complete arrays.
        temporary.rename(path)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def load_cache(path):
    path = Path(path)
    if not path.is_dir():
        with np.load(path, allow_pickle=False) as payload:
            return {key: np.asarray(payload[key]) for key in payload.files}
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest.get("version") != 1 or not isinstance(manifest.get("arrays"), dict):
        raise ValueError(f"Invalid source cache manifest: {path}")
    cache = {}
    for key, filename in manifest["arrays"].items():
        if (
            not isinstance(filename, str)
            or re.fullmatch(r"\d{8}\.npy", filename) is None
        ):
            raise ValueError(f"Invalid source cache array filename: {filename!r}")
        array_path = path / filename
        if array_path.is_symlink():
            raise ValueError(f"Source cache arrays must not be symlinks: {array_path}")
        cache[key] = np.load(array_path, mmap_mode="r", allow_pickle=False)
    return cache


def remove_cache(path, *, include_temporary=False):
    path = Path(path)
    if path.suffix == ".npycache" and path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)

    if include_temporary and path.parent.exists():
        # Call only after this task's producer has exited. Pipeline paths contain a run UUID.
        prefix = f".{path.name}."
        for staged in path.parent.iterdir():
            if staged.name.startswith(prefix):
                if staged.is_dir() and not staged.is_symlink():
                    shutil.rmtree(staged)
                else:
                    staged.unlink(missing_ok=True)


def chunk_view(array, indices):
    """Preserve index order; avoid a copy for contiguous forward/reverse chunks."""
    indices = np.asarray(indices, dtype=np.intp)
    if indices.size == 0:
        return array[:0]
    if indices.ndim != 1 or np.any(indices < 0) or np.any(indices >= len(array)):
        return array[indices]
    if len(indices) == 1 or np.all(np.diff(indices) == 1):
        return array[int(indices[0]) : int(indices[-1]) + 1]
    if np.all(np.diff(indices) == -1):
        return array[int(indices[-1]) : int(indices[0]) + 1][::-1]
    return array[indices]


class ChunkStore:
    """Build NPY arrays directly in an unpublished directory, bounded by chunks."""

    def __init__(self, path, frames):
        self.path = Path(path)
        self.frames = int(frames)
        self.arrays = {}
        self.written = {}
        self.manifest = {"version": 1, "arrays": {}}
        self.temporary = None

    def __enter__(self):
        if self.path.exists():
            raise FileExistsError(self.path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.temporary = Path(
            tempfile.mkdtemp(prefix=f".{self.path.name}.", dir=self.path.parent)
        )
        return self

    @timed("cache_chunk_write")
    def write(self, key, start, end, value):
        value = np.asarray(value)
        if value.dtype.hasobject or value.ndim == 0:
            raise ValueError(
                "Chunk arrays must be numeric/non-object with a frame dimension"
            )
        if (
            start != self.written.get(key, 0)
            or end > self.frames
            or end <= start
            or len(value) != end - start
        ):
            raise ValueError("Chunks must cover each array consecutively without gaps")
        if key not in self.arrays:
            filename = f"{len(self.manifest['arrays']):08d}.npy"
            self.manifest["arrays"][key] = filename
            self.arrays[key] = np.lib.format.open_memmap(
                self.temporary / filename,
                mode="w+",
                dtype=value.dtype,
                shape=(self.frames, *value.shape[1:]),
            )
        target = self.arrays[key]
        if target.dtype != value.dtype or target.shape[1:] != value.shape[1:]:
            raise ValueError("Chunk shape/dtype changed")
        target[start:end] = value
        self.written[key] = end

    def array(self, key):
        if self.written.get(key) != self.frames:
            raise ValueError("Array is incomplete")
        return self.arrays[key]

    @timed("cache_publish")
    def finish(self, payload):
        if any(count != self.frames for count in self.written.values()):
            raise ValueError("Cannot publish incomplete source arrays")
        for key, value in payload.items():
            value = np.asarray(value)
            if value.dtype.hasobject:
                raise ValueError("Object arrays are unsupported")
            if key in self.arrays:
                if not np.shares_memory(value, self.arrays[key]):
                    raise ValueError(
                        "Published chunk array must be the original buffer"
                    )
                continue
            filename = f"{len(self.manifest['arrays']):08d}.npy"
            np.save(self.temporary / filename, value, allow_pickle=False)
            self.manifest["arrays"][key] = filename
        for value in self.arrays.values():
            value.flush()
        (self.temporary / "manifest.json").write_text(json.dumps(self.manifest) + "\n")
        self.temporary.rename(self.path)

    def __exit__(self, *exc):
        for value in self.arrays.values():
            value._mmap.close()
        if self.temporary is not None and self.temporary.exists():
            shutil.rmtree(self.temporary)


def task_cache_path(root, stem, robot, run_id, index, kind):
    if kind not in {"npz", "npy"}:
        raise ValueError("Cache kind must be npz or npy")
    suffix = "npycache" if kind == "npy" else "source_features.npz"
    return Path(root) / f"{stem}_{robot}.{run_id}.{index}.{suffix}"
