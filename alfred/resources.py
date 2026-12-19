"""Central GPU memory management for the models that share one card."""

from __future__ import annotations

import subprocess
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable

POLICIES = ("pinned", "evictable")


@dataclass(frozen=True)
class GpuMemory:
    total_mb: int
    free_mb: int

    @property
    def used_mb(self) -> int:
        return self.total_mb - self.free_mb


def read_gpu_memory() -> GpuMemory | None:
    """Free memory of the whole card, so the Windows desktop and other apps are counted."""
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits"],
            text=True, timeout=5, stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        total, free = (int(value) for value in output.splitlines()[0].split(","))
        return GpuMemory(total, free)
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


@dataclass
class Resident:
    name: str
    release: Callable[[], None]
    restore: Callable[[], None]
    evict_order: int
    policy: str = "evictable"
    slow_restore: bool = False
    loaded: bool = True
    users: int = field(default=0, repr=False)


class ResourceManager:
    """Coordinates resident models with memory-hungry jobs such as image generation.

    ``using`` marks a model as busy and waits while it is evicted. ``exclusive``
    evicts idle residents until the job fits and always restores them afterwards.
    """

    def __init__(self, read_memory: Callable[[], GpuMemory | None] = read_gpu_memory, settle_seconds: float = 2.0):
        self._read_memory = read_memory
        self._settle_seconds = settle_seconds
        self._residents: dict[str, Resident] = {}
        self._condition = threading.Condition()
        self._exclusive = threading.Lock()
        self._restoring: threading.Thread | None = None

    def register(self, name: str, release, restore, *, evict_order: int, policy: str = "evictable",
                 slow_restore: bool = False) -> None:
        if policy not in POLICIES:
            raise ValueError(f"Residency policy must be one of {POLICIES}, not {policy!r}")
        self._residents[name] = Resident(name, release, restore, evict_order, policy, slow_restore)

    def memory(self) -> GpuMemory | None:
        return self._read_memory()

    @contextmanager
    def using(self, name: str):
        resident = self._residents.get(name)
        if resident is None:
            yield
            return
        with self._condition:
            self._condition.wait_for(lambda: resident.loaded)
            resident.users += 1
        try:
            yield
        finally:
            with self._condition:
                resident.users -= 1
                self._condition.notify_all()

    @contextmanager
    def exclusive(self, job: str, required_mb: int):
        with self._exclusive:
            if self._restoring is not None:
                self._restoring.join()  # a model still loading cannot be evicted safely
                self._restoring = None
            evicted: list[Resident] = []
            try:
                for resident in sorted(self._residents.values(), key=lambda item: item.evict_order):
                    memory = self._read_memory()
                    if memory is None or memory.free_mb >= required_mb:
                        break
                    if resident.policy != "pinned":
                        self._evict(resident, job, evicted, memory)
                yield self._read_memory()
            finally:
                self._restore(evicted)

    def _evict(self, resident: Resident, job: str, evicted: list[Resident], before: GpuMemory) -> None:
        with self._condition:
            self._condition.wait_for(lambda: resident.users == 0)
            resident.loaded = False
        evicted.append(resident)
        print(f"[GPU] Moving {resident.name} out for {job} ({before.free_mb} MB free).")
        try:
            resident.release()
        except Exception as exc:
            print(f"[GPU] Could not release {resident.name}: {exc}")
            return
        # The driver reports freed memory with a short delay.
        deadline = time.monotonic() + self._settle_seconds
        while time.monotonic() < deadline:
            memory = self._read_memory()
            if memory is None or memory.free_mb > before.free_mb + 64:
                return
            time.sleep(0.1)

    def _restore(self, evicted: list[Resident]) -> None:
        ordered = list(reversed(evicted))
        for resident in ordered:
            if not resident.slow_restore:
                self._restore_one(resident)
        slow = [resident for resident in ordered if resident.slow_restore]
        if slow:
            # Callers wait in ``using`` only if they need this model before it is back.
            self._restoring = threading.Thread(
                target=lambda: [self._restore_one(item) for item in slow], name="gpu-restore", daemon=True)
            self._restoring.start()

    def _restore_one(self, resident: Resident) -> None:
        try:
            resident.restore()
            print(f"[GPU] {resident.name} is back.")
        except Exception as exc:
            # The model loads again on its next use, so waiting callers must not hang here.
            print(f"[GPU] Could not restore {resident.name}: {exc}")
        finally:
            with self._condition:
                resident.loaded = True
                self._condition.notify_all()
