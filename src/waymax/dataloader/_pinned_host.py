# Copyright 2026 waymaxFX Contributors.
#
# Licensed under the Waymax License Agreement for Non-commercial Use
# Use (the "License"); you may not use this file except in compliance
# with the License. You may obtain a copy of the License at
#
#     https://github.com/waymo-research/waymax/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Process-wide bounded CUDA page-locked (pinned) host slab pool.

Accelerates discrete CUDA GPU host-to-device DMA via ``cudaHostRegister`` while:
1. Never initializing CUDA before JAX has already initialized a real CUDA device.
2. Enforcing a bounded memory budget respecting available RAM and RLIMIT_MEMLOCK.
3. Automatically returning completed pinned buffers to the process-wide pool
   when all NumPy views and PJRT async H2D references are released (eliminating
   repeated ``cudaHostRegister``/``Unregister`` calls even without an explicit
   per-iterator recycle queue).
4. Guaranteeing ``cudaHostUnregister`` strictly before backing buffer
   deallocation (via ``_PinnedSlot.__del__``) and cleanly before process exit
   via ``atexit``.
5. Falling back transparently when CUDA host registration is unavailable or
   fails (e.g., CPU, TPU, ROCm, Metal, mocked devices, or tight memlock limits).
"""

from __future__ import annotations

import atexit
import collections
import contextlib
import ctypes
import ctypes.util
import glob
import os
import threading
import weakref
from typing import Any

import numpy as np

# Cap process-wide cached/live pinned slabs conservatively to stay well within
# host RAM and typical RLIMIT_MEMLOCK limits. At bs=512 (128 objects + SDC
# paths), a 3-slab triple is ~1,102 MiB (~2,204 MiB for 2 ping-pong triples);
# 2.5 GiB lets bs=512 keep full double-buffered CUDA pinned H2D on >= 32 GiB
# hosts while `_compute_budget_bytes()` still strictly caps <= 10% of available
# host/cgroup RAM (e.g. <= 1.2 GiB on 16 GiB laptops) and RLIMIT_MEMLOCK // 2.
_DEFAULT_MAX_PINNED_BYTES = int(2.5 * 1024 * 1024 * 1024)  # 2.5 GiB
_MIN_PINNED_BUDGET_BYTES = 64 * 1024 * 1024  # 64 MiB
_MAX_IDLE_SLOTS = 24  # Up to 8 cached 3-slab triples
_PAGE_ALIGN = 4096

# Above this threshold, unpinned 3-slab H2D stalls PJRT's pageable bounce copy
# (~2.0x-2.4x slower than 38 individual arrays at B=64/128); below it (e.g. B=16,
# ~25 MiB), unpinned 3-slab still beats 38-array by ~1.6x.
MAX_UNPINNED_SLAB_BYTES = 40 * 1024 * 1024  # 40 MiB

_LOCK = threading.RLock()
_CUDART_TRIED = False
_CUDART: Any = None
_PINNING_DISABLED = False
_SHUTTING_DOWN = False
_ATEXIT_REGISTERED = False

# Live pinned slots tracked by registered host pointer: ptr -> weakref(_PinnedSlot)
_LIVE_SLOTS: dict[int, weakref.ref[_PinnedSlot]] = {}
_LIVE_BYTES = 0

# Idle reusable pinned slots ordered oldest -> newest for FIFO eviction,
# indexed by exact byte size for O(1) exact-size reuse.
_IDLE_ORDER: collections.deque[_PinnedSlot] = collections.deque()
_IDLE_BY_SIZE: dict[int, list[_PinnedSlot]] = {}


def is_cuda_gpu_active(devices: Any) -> bool:
  """Returns True iff ``devices`` already holds an initialized real CUDA GPU.

  Strictly returns False on CPU, TPU, ROCm, Metal, empty device lists, or
  unittest MagicMocks so CPU-only tests and pre-init hardware probes never load
  or initialize CUDA.
  """
  if not devices:
    return False
  dev = devices[0]
  if getattr(dev, 'platform', None) != 'gpu':
    return False
  dev_mod = getattr(type(dev), '__module__', '')
  if not isinstance(dev_mod, str) or not dev_mod.startswith(('jaxlib', 'jax')):
    return False
  client = getattr(dev, 'client', None)
  if client is None:
    return False
  pv = getattr(client, 'platform_version', None)
  return isinstance(pv, str) and 'cuda' in pv.lower() and 'rocm' not in pv.lower()


def _load_cudart() -> Any:
  """Lazily locates libcudart matching the active environment."""
  global _CUDART_TRIED, _CUDART
  if _CUDART_TRIED:
    return _CUDART
  _CUDART_TRIED = True

  candidates: list[str] = []
  # Prefer venv/site-packages NVIDIA CUDA runtime (e.g. nvidia/cu13/lib) so
  # we match the exact CUDA major version loaded by jax[cuda*].
  try:
    import nvidia  # type: ignore[import-not-found]

    for root in getattr(nvidia, '__path__', ()):
      for pattern in (
          'cu13/lib/libcudart.so*',
          'cu12/lib/libcudart.so*',
          'cuda_runtime/lib/libcudart.so*',
      ):
        for path in sorted(glob.glob(os.path.join(root, pattern))):
          if not path.endswith('.a'):
            candidates.append(path)
  except ImportError:
    pass

  candidates.extend(('libcudart.so.13', 'libcudart.so.12', 'libcudart.so'))
  found = ctypes.util.find_library('cudart')
  if found:
    candidates.append(found)

  for cand in candidates:
    try:
      lib = ctypes.CDLL(cand)
      lib.cudaHostRegister.argtypes = [
          ctypes.c_void_p,
          ctypes.c_size_t,
          ctypes.c_uint,
      ]
      lib.cudaHostRegister.restype = ctypes.c_int
      lib.cudaHostUnregister.argtypes = [ctypes.c_void_p]
      lib.cudaHostUnregister.restype = ctypes.c_int
      _CUDART = lib
      return lib
    except (OSError, AttributeError):
      continue
  return None


def _available_ram_bytes() -> int | None:
  """Returns conservative host/cgroup available RAM bytes (zero CUDA init)."""
  total_bytes: int | None = None
  avail_bytes: int | None = None
  try:
    with open('/proc/meminfo', encoding='utf-8') as f:
      for line in f:
        if line.startswith('MemTotal:'):
          total_bytes = int(line.split()[1]) * 1024
        elif line.startswith('MemAvailable:'):
          avail_bytes = int(line.split()[1]) * 1024
        if total_bytes is not None and avail_bytes is not None:
          break
  except (OSError, ValueError, IndexError):
    pass

  # Respect cgroup v2/v1 memory limits without triggering any JAX/CUDA init.
  with contextlib.suppress(Exception):
    from waymax import hardware

    host_total = total_bytes if total_bytes is not None else (1 << 60)
    _, _, cg_mem_avail = hardware._detect_cgroup_limits(
        host_total_ram_bytes=host_total
    )
    if cg_mem_avail is not None:
      avail_bytes = (
          cg_mem_avail
          if avail_bytes is None
          else min(avail_bytes, cg_mem_avail)
      )

  return avail_bytes


def _compute_budget_bytes() -> int:
  """Conservative process-wide pinned memory budget respecting RAM & memlock."""
  budget = _DEFAULT_MAX_PINNED_BYTES
  # Respect Linux RLIMIT_MEMLOCK when finite.
  try:
    import resource

    soft_lim, _ = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    if soft_lim >= 0 and soft_lim != resource.RLIM_INFINITY:
      if soft_lim < _MIN_PINNED_BUDGET_BYTES:
        return 0
      budget = min(budget, soft_lim // 2)
  except (ImportError, OSError, ValueError, AttributeError):
    pass

  # Respect host/cgroup available RAM (<= 10%); disable pinning when below floor.
  avail_ram = _available_ram_bytes()
  if avail_ram is not None:
    ram_budget = max(0, avail_ram) // 10
    if ram_budget < _MIN_PINNED_BUDGET_BYTES:
      return 0
    budget = min(budget, ram_budget)

  return max(0, budget)


class _PinnedSlot:
  """Owns a 4096B-aligned page-locked host buffer and unregisters before free."""

  __slots__ = (
      '__weakref__',
      'cudart',
      'nbytes',
      'ptr',
      'raw',
      'registered',
      'u8',
  )

  def __init__(
      self,
      raw: np.ndarray,
      u8: np.ndarray,
      ptr: int,
      nbytes: int,
      cudart: Any,
  ) -> None:
    self.raw = raw
    self.u8 = u8
    self.ptr = ptr
    self.nbytes = nbytes
    self.cudart = cudart
    self.registered = True

  def detach_locked(self) -> tuple[int, Any]:
    """Marks unregistered and decrements ``_LIVE_BYTES`` atomically under ``_LOCK``."""
    global _LIVE_BYTES
    if not self.registered:
      return 0, None
    self.registered = False
    ptr = self.ptr
    _LIVE_SLOTS.pop(ptr, None)
    _LIVE_BYTES = max(0, _LIVE_BYTES - self.nbytes)
    return ptr, self.cudart

  def unregister(self) -> None:
    """Idempotently unregisters the page-locked pointer while ``raw`` is alive."""
    with _LOCK:
      ptr, cudart = self.detach_locked()
    if ptr and cudart is not None:
      with contextlib.suppress(Exception):
        cudart.cudaHostUnregister(ctypes.c_void_p(ptr))

  def __del__(self) -> None:
    if getattr(self, 'registered', False):
      self.unregister()


def _unregister_detached(
    detached: list[tuple[_PinnedSlot, int, Any]],
) -> None:
  """Calls ``cudaHostUnregister`` outside ``_LOCK`` while keeping ``raw`` alive."""
  for _slot, ptr, cudart in detached:
    if ptr and cudart is not None:
      with contextlib.suppress(Exception):
        cudart.cudaHostUnregister(ctypes.c_void_p(ptr))


def _pop_idle_for_size_locked(nbytes: int) -> _PinnedSlot | None:
  bucket = _IDLE_BY_SIZE.get(nbytes)
  if not bucket:
    return None
  slot = bucket.pop()
  if not bucket:
    _IDLE_BY_SIZE.pop(nbytes, None)
  with contextlib.suppress(ValueError):
    _IDLE_ORDER.remove(slot)
  return slot


def _pop_oldest_idle_locked() -> _PinnedSlot | None:
  if not _IDLE_ORDER:
    return None
  slot = _IDLE_ORDER.popleft()
  bucket = _IDLE_BY_SIZE.get(slot.nbytes)
  if bucket:
    with contextlib.suppress(ValueError):
      bucket.remove(slot)
    if not bucket:
      _IDLE_BY_SIZE.pop(slot.nbytes, None)
  return slot


def _return_slot(slot: _PinnedSlot) -> None:
  """Returns a completed pinned slot to the idle pool (or unregisters if full)."""
  detached: list[tuple[_PinnedSlot, int, Any]] = []
  with _LOCK:
    if not slot.registered:
      return
    if _SHUTTING_DOWN or _PINNING_DISABLED:
      ptr, cudart = slot.detach_locked()
      detached.append((slot, ptr, cudart))
    else:
      budget = _compute_budget_bytes()
      while _IDLE_ORDER and len(_IDLE_ORDER) >= _MAX_IDLE_SLOTS:
        old = _pop_oldest_idle_locked()
        if old is not None:
          ptr, cudart = old.detach_locked()
          detached.append((old, ptr, cudart))
      if _LIVE_BYTES <= budget and slot.nbytes <= budget:
        _IDLE_ORDER.append(slot)
        _IDLE_BY_SIZE.setdefault(slot.nbytes, []).append(slot)
      else:
        ptr, cudart = slot.detach_locked()
        detached.append((slot, ptr, cudart))
  _unregister_detached(detached)


def _unregister_all_at_exit() -> None:
  """Unregisters all idle and live pinned slots cleanly before process exit."""
  global _SHUTTING_DOWN
  detached: list[tuple[_PinnedSlot, int, Any]] = []
  with _LOCK:
    _SHUTTING_DOWN = True
    while _IDLE_ORDER:
      old = _pop_oldest_idle_locked()
      if old is not None:
        ptr, cudart = old.detach_locked()
        detached.append((old, ptr, cudart))
    for ref in list(_LIVE_SLOTS.values()):
      slot = ref()
      if slot is not None:
        ptr, cudart = slot.detach_locked()
        detached.append((slot, ptr, cudart))
  _unregister_detached(detached)


def _acquire_one_slot(nbytes: int) -> _PinnedSlot | None:
  """Acquires or allocates+pins one page-aligned slot of exact size ``nbytes``."""
  global _PINNING_DISABLED, _LIVE_BYTES, _ATEXIT_REGISTERED
  detached: list[tuple[_PinnedSlot, int, Any]] = []
  with _LOCK:
    if _PINNING_DISABLED or _SHUTTING_DOWN:
      return None

    slot = _pop_idle_for_size_locked(nbytes)
    if slot is not None and slot.registered:
      return slot

    cudart = _load_cudart()
    if cudart is None:
      _PINNING_DISABLED = True
      return None

    budget = _compute_budget_bytes()
    if nbytes > budget:
      return None

    # Pre-check against active (non-idle) bytes before popping any idle slots so
    # a doomed acquire never evicts cached reusable buffers.
    idle_bytes = sum(s.nbytes for s in _IDLE_ORDER)
    active_bytes = max(0, _LIVE_BYTES - idle_bytes)
    if active_bytes + nbytes > budget:
      return None

    # Evict oldest idle slots and decrement _LIVE_BYTES atomically under _LOCK.
    while _IDLE_ORDER and _LIVE_BYTES + nbytes > budget:
      old = _pop_oldest_idle_locked()
      if old is not None:
        ptr, old_cudart = old.detach_locked()
        detached.append((old, ptr, old_cudart))
    if _LIVE_BYTES + nbytes > budget:
      return None

    # Reserve budget atomically before allocating/registering outside _LOCK.
    _LIVE_BYTES += nbytes
    if not _ATEXIT_REGISTERED:
      atexit.register(_unregister_all_at_exit)
      _ATEXIT_REGISTERED = True

  # Unregister evicted slots strictly outside _LOCK.
  _unregister_detached(detached)

  # Allocate page-aligned memory and pin via cudaHostRegister outside _LOCK,
  # rolling back _LIVE_BYTES on any exception so the budget never leaks.
  try:
    raw = np.empty(nbytes + _PAGE_ALIGN, dtype=np.uint8)
    off = (-raw.ctypes.data) & (_PAGE_ALIGN - 1)
    u8 = raw[off : off + nbytes]
    ptr = int(u8.ctypes.data)
    # Use cudaHostRegisterPortable (0x01) for multi-GPU DMA compatibility,
    # falling back to cudaHostRegisterDefault (0x00) if rejected by driver.
    rc = int(
        cudart.cudaHostRegister(
            ctypes.c_void_p(ptr), ctypes.c_size_t(nbytes), ctypes.c_uint(1)
        )
    )
    if rc != 0:
      rc = int(
          cudart.cudaHostRegister(
              ctypes.c_void_p(ptr), ctypes.c_size_t(nbytes), ctypes.c_uint(0)
          )
      )
  except BaseException:
    with _LOCK:
      _LIVE_BYTES = max(0, _LIVE_BYTES - nbytes)
    raise

  if rc != 0:
    with _LOCK:
      _LIVE_BYTES = max(0, _LIVE_BYTES - nbytes)
      if rc in (2, 100):  # cudaErrorMemoryAllocation / cudaErrorNoDevice
        _PINNING_DISABLED = True
    return None

  slot = _PinnedSlot(raw=raw, u8=u8, ptr=ptr, nbytes=nbytes, cudart=cudart)
  with _LOCK:
    if not _SHUTTING_DOWN:
      _LIVE_SLOTS[ptr] = weakref.ref(slot)
      return slot
    det_ptr, det_cudart = slot.detach_locked()
  _unregister_detached([(slot, det_ptr, det_cudart)])
  return None


def _lease_slab_view(
    slot: _PinnedSlot, nelem: int, dtype: np.dtype
) -> np.ndarray:
  """Creates a plain np.ndarray view that auto-returns ``slot`` on final drop."""
  lease_buf = (ctypes.c_uint8 * slot.nbytes).from_buffer(slot.u8)
  fin = weakref.finalize(lease_buf, _return_slot, slot)
  fin.atexit = False
  return np.ndarray((nelem,), dtype=dtype, buffer=lease_buf)


def acquire_pinned_buffer(nbytes: int) -> np.ndarray | None:
  """Acquires a single page-aligned CUDA-pinned uint8 buffer of ``nbytes`` bytes.

  Caller must ensure CUDA is already initialized on an active GPU before calling.
  The returned ``np.ndarray`` automatically returns its pinned slot to the
  process-wide pool when all views referencing it are garbage-collected.
  Returns ``None`` if pinning is disabled, unavailable, or exceeds budget.
  """
  req = int(nbytes)
  if req <= 0:
    return np.empty((0,), dtype=np.uint8)
  alloc_bytes = (req + _PAGE_ALIGN - 1) & ~(_PAGE_ALIGN - 1)
  slot = _acquire_one_slot(alloc_bytes)
  if slot is None:
    return None
  return _lease_slab_view(slot, req, np.dtype(np.uint8))


def acquire_pinned_slabs(
    totals: tuple[int, int, int],
    dtypes: tuple[np.dtype, np.dtype, np.dtype],
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
  """Acquires a reusable CUDA-pinned 3-slab tuple, or None if unavailable."""
  byte_sizes = tuple(
      int(n) * int(np.dtype(dt).itemsize)
      for n, dt in zip(totals, dtypes, strict=True)
  )
  if sum(byte_sizes) <= 0:
    return None

  acquired: list[_PinnedSlot | None] = []
  try:
    for nbytes in byte_sizes:
      if nbytes <= 0:
        acquired.append(None)
        continue
      slot = _acquire_one_slot(nbytes)
      if slot is None:
        for prev in acquired:
          if prev is not None:
            _return_slot(prev)
        return None
      acquired.append(slot)
  except BaseException:
    for prev in acquired:
      if prev is not None:
        _return_slot(prev)
    raise

  slabs: list[np.ndarray] = []
  for slot, nelem, dt in zip(acquired, totals, dtypes, strict=True):
    if slot is None:
      slabs.append(np.empty((0,), dtype=dt))
    else:
      slabs.append(_lease_slab_view(slot, int(nelem), np.dtype(dt)))
  return (slabs[0], slabs[1], slabs[2])


def is_pinned_slabs(slabs: Any) -> bool:
  """Returns True if ``slabs`` is a 3-tuple backed by active pinned buffers."""
  if not isinstance(slabs, tuple) or len(slabs) != 3:
    return False
  with _LOCK:
    for s in slabs:
      if (
          isinstance(s, np.ndarray)
          and s.nbytes > 0
          and isinstance(getattr(s, 'base', None), ctypes.Array)
      ):
        ref = _LIVE_SLOTS.get(int(s.ctypes.data))
        slot = ref() if ref is not None else None
        if slot is not None and slot.registered:
          return True
  return False


def release_pinned_slabs(slabs: Any) -> None:
  """Compatibility hook for explicit teardown; slots auto-return on drop."""
  del slabs


def clear_pinned_slab_pool() -> None:
  """Unregisters and clears all idle cached pinned slabs (for tests/teardown)."""
  detached: list[tuple[_PinnedSlot, int, Any]] = []
  with _LOCK:
    while _IDLE_ORDER:
      old = _pop_oldest_idle_locked()
      if old is not None:
        ptr, cudart = old.detach_locked()
        detached.append((old, ptr, cudart))
  _unregister_detached(detached)
