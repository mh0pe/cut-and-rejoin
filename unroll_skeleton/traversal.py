"""Multi-pass revisit traversal with crash-safe, interrupt-resumable checkpointing.

Provides deterministic multi-pass chunk-coordinate planning (`TraversalPlan`,
`plan_revisit_traversal`), an append-only CRC32-validated visit journal bound
to an immutable run descriptor (`CheckpointJournal`), resumable execution over
any `ChunkCache` (`traverse`), and an uncached `PassThroughCache` test double.

Pure stdlib + NumPy. Zero network or accelerator dependencies.
"""

from __future__ import annotations

import base64
import json
import os
import time
import uuid
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Union

import numpy as np

ChunkKey = tuple[int, int, int]
VisitKey = tuple[int, int, int, int]
PathLike = Union[str, "os.PathLike[str]"]
Region = tuple[tuple[int, int, int], tuple[int, int, int]]


class RegionOutOfBoundsError(ValueError):
    """Raised when a requested `(start_zyx, size_zyx)` region falls outside `arr.shape`."""


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


@dataclass(frozen=True)
class _ShapeShim:
    """Minimal `(shape, chunks)` carrier consumed by `covering_chunks`."""

    shape: tuple[int, int, int]
    chunks: tuple[int, int, int]


def covering_chunks(
    arr: Any,
    start_zyx: tuple[int, int, int],
    size_zyx: tuple[int, int, int],
) -> list[ChunkKey]:
    """Return C-order `(cz, cy, cx)` chunk indices covering `(start_zyx, size_zyx)`.

    Validates chunk dimensions and region bounds against `arr.shape` and
    `arr.chunks`, raising `RegionOutOfBoundsError` on invalid or out-of-bounds
    regions. An empty region (`size == 0` along any in-bounds axis) covers zero
    chunks.
    """
    shape = tuple(int(s) for s in arr.shape)
    chunks = tuple(int(c) for c in arr.chunks)
    if len(shape) != 3 or len(chunks) != 3:
        raise ValueError("shape and chunks must be 3-tuples (Z, Y, X)")
    if any(s < 0 for s in shape) or any(c <= 0 for c in chunks):
        raise ValueError(f"invalid shape={shape!r} or chunks={chunks!r}")
    start = tuple(int(s) for s in start_zyx)
    size = tuple(int(s) for s in size_zyx)
    if len(start) != 3 or len(size) != 3:
        raise ValueError("start_zyx and size_zyx must be 3-tuples")

    for axis in range(3):
        if start[axis] < 0 or size[axis] < 0:
            raise RegionOutOfBoundsError(
                f"negative start/size on axis {axis}: start={start}, size={size}"
            )
        if start[axis] + size[axis] > shape[axis]:
            raise RegionOutOfBoundsError(
                f"region start={start} size={size} exceeds shape={shape} on axis {axis}"
            )
        if size[axis] == 0 and start[axis] > shape[axis]:
            raise RegionOutOfBoundsError(
                f"empty region start={start} exceeds shape={shape} on axis {axis}"
            )

    if any(s == 0 for s in size):
        return []

    ranges = [
        range(start[i] // chunks[i], (start[i] + size[i] - 1) // chunks[i] + 1)
        for i in range(3)
    ]
    return [
        (cz, cy, cx)
        for cz in ranges[0]
        for cy in ranges[1]
        for cx in ranges[2]
    ]


def _chunk_grid(
    arr_shape: tuple[int, int, int], chunk_shape: tuple[int, int, int]
) -> tuple[int, int, int]:
    return (
        _ceil_div(arr_shape[0], chunk_shape[0]),
        _ceil_div(arr_shape[1], chunk_shape[1]),
        _ceil_div(arr_shape[2], chunk_shape[2]),
    )


@dataclass(frozen=True)
class TraversalPlan:
    """Ordered, deterministic, multi-pass chunk-coordinate sequence.

    `visits` pairs each chunk coordinate with its `pass_index`, producing
    `(pass_index, cz, cy, cx)` keys so each pass's revisit reaches the cache
    while interrupted runs resume at exact visit granularity.
    """

    arr_shape: tuple[int, int, int]
    chunk_shape: tuple[int, int, int]
    region: Region
    chunk_grid: tuple[int, int, int]
    region_chunks: tuple[ChunkKey, ...]
    coords: tuple[ChunkKey, ...]
    pass_indices: tuple[int, ...]
    n_passes: int
    seed: int

    def __post_init__(self) -> None:
        if len(self.coords) != len(self.pass_indices):
            raise ValueError(
                f"coords ({len(self.coords)}) and pass_indices "
                f"({len(self.pass_indices)}) must be the same length"
            )

    @property
    def distinct_chunks(self) -> int:
        return len(self.region_chunks)

    @property
    def total_visits(self) -> int:
        return len(self.coords)

    @property
    def revisit_ratio(self) -> float:
        """Ratio `total_visits / distinct_chunks` (`0.0` when `distinct_chunks == 0`)."""
        if self.distinct_chunks == 0:
            return 0.0
        return self.total_visits / self.distinct_chunks

    @property
    def visits(self) -> tuple[VisitKey, ...]:
        """`(pass_index, cz, cy, cx)` keys in walk order."""
        return tuple(
            (p, cz, cy, cx)
            for p, (cz, cy, cx) in zip(self.pass_indices, self.coords)
        )


def plan_descriptor(plan: TraversalPlan) -> dict[str, Any]:
    """JSON-serializable defining subset of `plan` checked across resumes."""
    start_zyx, size_zyx = plan.region
    return {
        "arr_shape": list(plan.arr_shape),
        "chunk_shape": list(plan.chunk_shape),
        "region": [list(start_zyx), list(size_zyx)],
        "n_passes": plan.n_passes,
        "seed": plan.seed,
    }


def plan_revisit_traversal(
    arr_shape: tuple[int, int, int],
    chunk_shape: tuple[int, int, int],
    region: Region,
    *,
    n_passes: int,
    seed: int,
) -> TraversalPlan:
    """Plan a deterministic `n_passes` chunk traversal over `region`."""
    if n_passes < 1:
        raise ValueError(f"n_passes must be >= 1, got {n_passes}")

    arr_shape_3 = (int(arr_shape[0]), int(arr_shape[1]), int(arr_shape[2]))
    chunk_shape_3 = (int(chunk_shape[0]), int(chunk_shape[1]), int(chunk_shape[2]))
    start_zyx, size_zyx = region
    region_3: Region = (
        (int(start_zyx[0]), int(start_zyx[1]), int(start_zyx[2])),
        (int(size_zyx[0]), int(size_zyx[1]), int(size_zyx[2])),
    )

    shim = _ShapeShim(shape=arr_shape_3, chunks=chunk_shape_3)
    region_chunks = tuple(covering_chunks(shim, region_3[0], region_3[1]))
    grid = _chunk_grid(arr_shape_3, chunk_shape_3)

    rng = np.random.default_rng(seed)
    n = len(region_chunks)
    coords: list[ChunkKey] = []
    pass_indices: list[int] = []
    for p in range(n_passes):
        order = rng.permutation(n) if n > 0 else np.empty(0, dtype=np.int64)
        for i in order:
            coords.append(region_chunks[int(i)])
            pass_indices.append(p)

    return TraversalPlan(
        arr_shape=arr_shape_3,
        chunk_shape=chunk_shape_3,
        region=region_3,
        chunk_grid=grid,
        region_chunks=region_chunks,
        coords=tuple(coords),
        pass_indices=tuple(pass_indices),
        n_passes=n_passes,
        seed=seed,
    )


class PlanDescriptorMismatch(Exception):
    """Raised when resuming a `CheckpointJournal` against a different plan."""


def _encode_visit_record(key: VisitKey) -> bytes:
    payload = ",".join(str(int(x)) for x in key)
    crc = zlib.crc32(payload.encode("ascii"))
    return f"V,{payload},{crc}\n".encode("ascii")


def _decode_visit_line(line: str) -> Optional[VisitKey]:
    parts = line.split(",")
    if len(parts) != 6 or parts[0] != "V":
        return None
    try:
        values = [int(p) for p in parts[1:]]
    except ValueError:
        return None
    *key_parts, crc = values
    payload = ",".join(str(x) for x in key_parts)
    if zlib.crc32(payload.encode("ascii")) != crc:
        return None
    return (key_parts[0], key_parts[1], key_parts[2], key_parts[3])


def _encode_tagged_json(tag: str, obj: dict[str, Any]) -> bytes:
    payload = base64.b64encode(
        json.dumps(obj, sort_keys=True).encode("utf-8")
    ).decode("ascii")
    crc = zlib.crc32(payload.encode("ascii"))
    return f"{tag},{payload},{crc}\n".encode("ascii")


def _decode_tagged_json_line(line: str, tag: str) -> Optional[dict[str, Any]]:
    parts = line.split(",")
    if len(parts) != 3 or parts[0] != tag:
        return None
    payload, crc_str = parts[1], parts[2]
    try:
        crc = int(crc_str)
    except ValueError:
        return None
    if zlib.crc32(payload.encode("ascii")) != crc:
        return None
    try:
        decoded = base64.b64decode(payload.encode("ascii"), validate=True)
        obj = json.loads(decoded.decode("utf-8"))
    except Exception:
        return None
    return obj if isinstance(obj, dict) else None


def _load_journal(
    path: Path,
) -> tuple[Optional[dict[str, Any]], set[VisitKey], Optional[dict[str, Any]]]:
    header: Optional[dict[str, Any]] = None
    completed: set[VisitKey] = set()
    last_snapshot: Optional[dict[str, Any]] = None
    if not path.exists():
        return header, completed, last_snapshot

    raw = path.read_bytes()
    text = raw.decode("ascii", errors="ignore")
    lines = text.split("\n")
    for line in lines[:-1]:
        if line == "":
            continue
        tag = line.split(",", 1)[0]
        if tag == "V":
            decoded = _decode_visit_line(line)
            if decoded is not None:
                completed.add(decoded)
        elif tag == "H":
            parsed = _decode_tagged_json_line(line, "H")
            if parsed is not None and header is None:
                header = parsed
        elif tag == "S":
            parsed = _decode_tagged_json_line(line, "S")
            if parsed is not None:
                last_snapshot = parsed
    return header, completed, last_snapshot


class CheckpointJournal:
    """Append-only, fsync-durable log of completed `(pass_index, cz, cy, cx)` visits."""

    def __init__(self, path: PathLike) -> None:
        self._path = Path(path)
        header, completed, last_snapshot = _load_journal(self._path)
        self._header: Optional[dict[str, Any]] = header
        self._completed: set[VisitKey] = completed
        self._last_snapshot: Optional[dict[str, Any]] = last_snapshot
        self._fh = open(self._path, "ab", buffering=0)

    @classmethod
    def resume_from(cls, path: PathLike) -> "CheckpointJournal":
        return cls(path)

    def completed(self) -> set[VisitKey]:
        return set(self._completed)

    def mark_done(self, key: VisitKey) -> None:
        key = (int(key[0]), int(key[1]), int(key[2]), int(key[3]))
        if key in self._completed:
            return
        self._fh.write(_encode_visit_record(key))
        self._fh.flush()
        os.fsync(self._fh.fileno())
        self._completed.add(key)

    @property
    def descriptor(self) -> Optional[dict[str, Any]]:
        return dict(self._header) if self._header is not None else None

    def ensure_descriptor(self, fields: dict[str, Any]) -> None:
        if self._header is None:
            full = {"run_id": uuid.uuid4().hex, **fields}
            self._fh.write(_encode_tagged_json("H", full))
            self._fh.flush()
            os.fsync(self._fh.fileno())
            self._header = full
            return
        stored_fields = {k: v for k, v in self._header.items() if k != "run_id"}
        if stored_fields != fields:
            raise PlanDescriptorMismatch(
                f"journal at {self._path} is bound to plan descriptor "
                f"{stored_fields!r} (run_id={self._header.get('run_id')!r}), "
                f"but this run's plan descriptor is {fields!r}"
            )

    def record_stats_snapshot(self, snapshot: dict[str, Any]) -> None:
        self._fh.write(_encode_tagged_json("S", snapshot))
        self._fh.flush()
        os.fsync(self._fh.fileno())
        self._last_snapshot = dict(snapshot)

    def last_stats_snapshot(self) -> Optional[dict[str, Any]]:
        return dict(self._last_snapshot) if self._last_snapshot is not None else None

    def close(self) -> None:
        self._fh.close()

    def __enter__(self) -> "CheckpointJournal":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()


class SimulatedInterrupt(Exception):
    """Raised by `traverse` after `stop_after` visits to simulate hard preemption."""


@dataclass
class TraversalStats:
    total_visits: int
    distinct_chunks: int
    cache_calls: int
    skipped_due_to_journal: int
    wall_s: float


def traverse(
    plan: TraversalPlan,
    cache: Any,
    arr: Any,
    journal: CheckpointJournal,
    *,
    on_chunk: Optional[Callable[[ChunkKey, Any], None]] = None,
    stop_after: Optional[int] = None,
    stats_snapshot_fn: Optional[Callable[[], dict[str, Any]]] = None,
) -> TraversalStats:
    """Walk `plan.visits` against `cache`, skipping visits already committed in `journal`."""
    journal.ensure_descriptor(plan_descriptor(plan))

    t0 = time.perf_counter()
    completed = journal.completed()
    distinct_seen: set[ChunkKey] = set()
    cache_calls = 0
    skipped = 0
    visits = 0

    for i, visit_key in enumerate(plan.visits):
        if stop_after is not None and i >= stop_after:
            if stats_snapshot_fn is not None:
                journal.record_stats_snapshot(stats_snapshot_fn())
            raise SimulatedInterrupt(
                f"simulated interrupt after {stop_after} visits"
            )
        visits += 1
        _pass_index, cz, cy, cx = visit_key
        chunk_key = (cz, cy, cx)
        distinct_seen.add(chunk_key)
        if visit_key in completed:
            skipped += 1
            continue
        result = cache.get_or_fetch(arr, cz, cy, cx)
        cache_calls += 1
        journal.mark_done(visit_key)
        completed.add(visit_key)
        if on_chunk is not None:
            on_chunk(chunk_key, result)

    wall_s = time.perf_counter() - t0
    return TraversalStats(
        total_visits=visits,
        distinct_chunks=len(distinct_seen),
        cache_calls=cache_calls,
        skipped_due_to_journal=skipped,
        wall_s=wall_s,
    )


class PassThroughCache:
    """Uncached `ChunkCache` implementation with call accounting for testing."""

    def __init__(
        self,
        fetch_fn: Optional[Callable[[Any, int, int, int], Any]] = None,
    ) -> None:
        self._fetch_fn = (
            fetch_fn
            if fetch_fn is not None
            else (lambda arr, cz, cy, cx: (cz, cy, cx))
        )
        self.call_count = 0
        self.calls: list[ChunkKey] = []

    def get_or_fetch(self, arr: Any, cz: int, cy: int, cx: int) -> Any:
        self.call_count += 1
        self.calls.append((cz, cy, cx))
        return self._fetch_fn(arr, cz, cy, cx)


__all__ = [
    "ChunkKey",
    "VisitKey",
    "Region",
    "RegionOutOfBoundsError",
    "covering_chunks",
    "TraversalPlan",
    "plan_descriptor",
    "plan_revisit_traversal",
    "CheckpointJournal",
    "PlanDescriptorMismatch",
    "SimulatedInterrupt",
    "TraversalStats",
    "traverse",
    "PassThroughCache",
]
