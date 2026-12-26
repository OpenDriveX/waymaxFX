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

"""Hardware-adaptive conservative ceiling configuration for waymaxFX.

Detects host CPU affinity, physical cores (deduplicating HT siblings), Linux
cgroup v2/v1 CPU and memory limits, available RAM, and visible GPU/VRAM state
without initializing CUDA or allocating GPU memory. Produces conservative,
OOM-safe ceilings for batch size, dataloader worker count, prefetch depth, and
preferred backend (``'gpu'`` vs ``'cpu'``) while always letting explicit user
overrides take precedence.
"""

from __future__ import annotations

import dataclasses
import importlib.machinery
import importlib.metadata
import importlib.util
import math
import os
import subprocess
import sys
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

AUTO = 'auto'
AUTOTUNE = -1
MIB = 1024 * 1024
GIB = 1024 * 1024 * 1024

# Minimum free VRAM required on a visible GPU to prefer the GPU backend safely
# without risking immediate XLA/CUDA initialization OOM on shared machines.
MIN_COMPLIANT_GPU_FREE_VRAM_GIB = 1.5
MIN_COMPLIANT_GPU_FREE_VRAM_BYTES = int(MIN_COMPLIANT_GPU_FREE_VRAM_GIB * GIB)

# Canonical WOMD SimulatorState host footprint (~3.2 MiB for 128 objects,
# 30,000 roadgraph points, and 45x800 SDC paths).
# Empirically calibrated on an exclusive 24 GiB RTX 4090 WOMD v1.3.1 sweep:
# marginal VRAM is ~2.5 MiB/sc (JAX) / ~4.2 MiB/sc (nvidia-smi), so 16 MiB/sc
# preserves a ~3.8x safety margin over measured peak RSS while peaking at bs=512
# (10,038 sc/s GPU throughput, 2.84 GiB nvidia-smi peak).
_CANONICAL_SCENARIO_HOST_BYTES = 3.2 * MIB
_DEFAULT_GPU_BASE_OVERHEAD_BYTES = int(1.0 * GIB)
_DEFAULT_GPU_SAFETY_FRACTION = 0.70
_DEFAULT_GPU_SCENARIO_VRAM_BYTES = 16 * MIB
_DEFAULT_XLA_PREALLOCATE_FRACTION = 0.75
_MAX_AUTO_GPU_BATCH_SIZE = 512
_MAX_AUTO_CPU_BATCH_SIZE = 16
# Empirically calibrated on a 72-core WOMD v1.3.1 CPU sweep with the native
# C++17/AVX2 CPU engine: bs=64 delivers 9,129 sc/s (2.8x faster than bs=16)
# while adding only +50 MiB peak RSS (1,031 -> 1,081 MiB).
_MAX_AUTO_CPU_NATIVE_BATCH_SIZE = 64
_MAX_AUTO_GPU_WORKERS = 16
_MAX_AUTO_CPU_WORKERS = 8
_UNLIMITED_CGROUP_MEM_SENTINEL = 1 << 60

_CACHE_LOCK = threading.Lock()
_HARDWARE_CACHE: dict[tuple[Any, ...], HardwareProfile] = {}


@dataclasses.dataclass(frozen=True)
class GpuDeviceInfo:
  """Lightweight, non-initializing snapshot of a visible GPU device."""

  index: int
  name: str
  total_vram_bytes: int
  free_vram_bytes: int
  uuid: str = ''

  @property
  def total_vram_gib(self) -> float:
    return self.total_vram_bytes / GIB

  @property
  def free_vram_gib(self) -> float:
    return self.free_vram_bytes / GIB


@dataclasses.dataclass(frozen=True)
class HardwareProfile:
  """Snapshot of effective host CPU, RAM, cgroup, and GPU resources."""

  logical_cpus: int
  physical_cores: int
  cgroup_cpu_limit: float | None
  effective_cores: float
  total_ram_bytes: int
  available_ram_bytes: int
  cgroup_memory_limit_bytes: int | None
  gpus: tuple[GpuDeviceInfo, ...]
  jax_gpu_available: bool
  c_accelerator_available: bool = True
  cpu_eval_accelerator_available: bool = False
  xla_mem_fraction: float | None = None
  xla_preallocate: bool = True

  @property
  def num_gpus(self) -> int:
    return len(self.gpus)

  @property
  def total_ram_gib(self) -> float:
    return self.total_ram_bytes / GIB

  @property
  def available_ram_gib(self) -> float:
    return self.available_ram_bytes / GIB

  @property
  def compliant_gpus(self) -> tuple[GpuDeviceInfo, ...]:
    """Visible GPUs eligible for JAX execution with safe free VRAM headroom."""
    if not self.jax_gpu_available:
      return ()
    return tuple(
        g
        for g in self.gpus
        if g.free_vram_bytes >= MIN_COMPLIANT_GPU_FREE_VRAM_BYTES
    )

  @property
  def has_compliant_gpu(self) -> bool:
    """True when JAX can run on GPU and default visible device 0 is compliant."""
    if not self.jax_gpu_available or not self.gpus:
      return False
    return self.gpus[0].free_vram_bytes >= MIN_COMPLIANT_GPU_FREE_VRAM_BYTES

  @property
  def all_visible_gpus_compliant(self) -> bool:
    """True when every visible GPU meets the minimum free VRAM floor."""
    if not self.jax_gpu_available or not self.gpus:
      return False
    return all(
        g.free_vram_bytes >= MIN_COMPLIANT_GPU_FREE_VRAM_BYTES
        for g in self.gpus
    )

  @property
  def min_free_vram_gib(self) -> float:
    target = self.compliant_gpus or self.gpus
    return min((g.free_vram_gib for g in target), default=0.0)

  @property
  def preferred_backend(self) -> Literal['gpu', 'cpu']:
    return 'gpu' if self.has_compliant_gpu else 'cpu'


@dataclasses.dataclass(frozen=True)
class RuntimeRecommendation:
  """Conservative hardware-adaptive runtime configuration with override audit."""

  backend: Literal['gpu', 'cpu']
  num_devices: int
  batch_size: int
  batch_dims: tuple[int, ...]
  num_workers: int
  prefetch_size: int
  distributed: bool
  hardware: HardwareProfile
  overrides: tuple[str, ...] = ()


def is_auto(value: Any) -> bool:
  """Returns True if ``value`` represents an automatic resolution sentinel."""
  return value is None or (
      isinstance(value, str) and value.strip().lower() == AUTO
  )


def _is_auto_worker_value(value: Any) -> bool:
  if is_auto(value):
    return True
  return (
      isinstance(value, int)
      and not isinstance(value, bool)
      and value in (0, AUTOTUNE)
  )


def _validate_positive_int(name: str, value: Any) -> int:
  if isinstance(value, bool) or not isinstance(value, int) or value < 1:
    raise ValueError(
        f'{name} must be a positive integer or {AUTO!r}, got {value!r}.'
    )
  return value


def _floor_power_of_2(value: float, min_val: int = 1, max_val: int = 512) -> int:
  if value < min_val:
    return min_val
  capped = min(int(value), max_val)
  if capped < min_val:
    return min_val
  return 1 << (capped.bit_length() - 1)


def _align_batch_size(
    value: float, min_val: int = 1, max_val: int = 512
) -> int:
  """Floors a positive GPU batch size to clean multiple-of-8/16/32/64 steps.

  Eliminates up-to-49% power-of-2 cliff loss while keeping every batch size
  ``>= 8`` a clean multiple of 8 (16/32/64 at larger sizes) for warp alignment
  and predictable XLA compilation shapes.
  """
  if not math.isfinite(value) or value < min_val:
    return min_val
  capped = min(int(value), max_val)
  if capped < min_val:
    return min_val
  if capped >= 256:
    step = 64
  elif capped >= 128:
    step = 32
  elif capped >= 32:
    step = 16
  elif capped >= 8:
    step = 8
  else:
    return capped
  return max(min_val, (capped // step) * step)


def _parse_cpu_list(text: str) -> frozenset[int]:
  cpus: set[int] = set()
  for part in text.strip().split(','):
    token = part.strip()
    if not token:
      continue
    if '-' in token:
      lo_s, hi_s = token.split('-', 1)
      lo, hi = int(lo_s), int(hi_s)
      if hi >= lo:
        cpus.update(range(lo, hi + 1))
    else:
      cpus.add(int(token))
  return frozenset(cpus)


def _read_text(path: Path) -> str | None:
  try:
    return path.read_text(encoding='utf-8').strip()
  except OSError:
    return None


def _get_affinity_cpus() -> frozenset[int]:
  if hasattr(os, 'sched_getaffinity'):
    try:
      aff = os.sched_getaffinity(0)
      if aff:
        return frozenset(int(c) for c in aff)
    except OSError:
      pass
  cnt = max(1, os.cpu_count() or 1)
  return frozenset(range(cnt))


def _detect_physical_cores(
    affinity_cpus: frozenset[int],
    *,
    sysfs_cpu_root: str | Path = '/sys/devices/system/cpu',
    cpuinfo_path: str | Path = '/proc/cpuinfo',
) -> int:
  """Counts unique physical CPU cores within ``affinity_cpus`` (deduplicating HT)."""
  if not affinity_cpus:
    return 1

  root = Path(sysfs_cpu_root)
  core_keys: set[tuple[int, int]] = set()
  resolved_topo = 0
  for cid in sorted(affinity_cpus):
    topo = root / f'cpu{cid}' / 'topology'
    pkg_s = _read_text(topo / 'physical_package_id')
    core_s = _read_text(topo / 'core_id')
    if pkg_s is not None and core_s is not None:
      try:
        pkg_id = int(pkg_s)
        core_id = int(core_s)
        if core_id >= 0:
          core_keys.add((pkg_id, core_id))
          resolved_topo += 1
      except ValueError:
        pass
  if resolved_topo == len(affinity_cpus) and core_keys:
    return len(core_keys)

  sibling_groups: set[frozenset[int]] = set()
  resolved_sibs = 0
  for cid in sorted(affinity_cpus):
    sib_s = _read_text(root / f'cpu{cid}' / 'topology' / 'thread_siblings_list')
    if sib_s is not None:
      try:
        sibs = _parse_cpu_list(sib_s) & affinity_cpus
        if sibs:
          sibling_groups.add(sibs)
          resolved_sibs += 1
      except ValueError:
        pass
  if resolved_sibs == len(affinity_cpus) and sibling_groups:
    return len(sibling_groups)

  cpuinfo_txt = _read_text(Path(cpuinfo_path))
  if cpuinfo_txt:
    info_cores: set[tuple[str, str]] = set()
    cur_proc: int | None = None
    cur_phys: str | None = None
    cur_core: str | None = None

    def _flush() -> None:
      if (
          cur_proc is not None
          and cur_proc in affinity_cpus
          and cur_phys is not None
          and cur_core is not None
      ):
        info_cores.add((cur_phys, cur_core))

    for line in cpuinfo_txt.splitlines():
      if not line.strip():
        _flush()
        cur_proc = cur_phys = cur_core = None
        continue
      if ':' not in line:
        continue
      k, v = (p.strip() for p in line.split(':', 1))
      if k == 'processor':
        try:
          cur_proc = int(v)
        except ValueError:
          cur_proc = None
      elif k == 'physical id':
        cur_phys = v
      elif k == 'core id':
        cur_core = v
    _flush()
    if info_cores:
      return len(info_cores)

  return max(1, len(affinity_cpus))


def _is_dir_safe(path: Path) -> bool:
  """Returns True if ``path`` is an accessible directory, ignoring OSError."""
  try:
    return path.is_dir()
  except OSError:
    return False


def _ancestor_dirs(base: Path, relpath: str) -> list[Path]:
  """Returns existing cgroup directories from leaf up to ``base`` (inclusive)."""
  dirs: list[Path] = []
  clean = relpath.strip('/')
  cur = (base / clean) if clean else base
  seen: set[Path] = set()
  while True:
    if cur not in seen and _is_dir_safe(cur):
      seen.add(cur)
      dirs.append(cur)
    if cur == base or cur.parent == cur:
      break
    cur = cur.parent
  if base not in seen and _is_dir_safe(base):
    dirs.append(base)
  return dirs


def _parse_stat_key(stat_path: Path, keys: Sequence[str]) -> int:
  txt = _read_text(stat_path)
  if not txt:
    return 0
  for line in txt.splitlines():
    parts = line.split()
    if len(parts) == 2 and parts[0] in keys:
      try:
        return int(parts[1])
      except ValueError:
        return 0
  return 0


def _detect_cgroup_limits(
    *,
    proc_cgroup_path: str | Path = '/proc/self/cgroup',
    cgroup_root: str | Path = '/sys/fs/cgroup',
    host_total_ram_bytes: int | None = None,
) -> tuple[float | None, int | None, int | None]:
  """Detects tightest Linux cgroup v2/v1 CPU and memory limits.

  Returns:
    Tuple ``(cpu_limit_cores, memory_limit_bytes, memory_available_bytes)``.
  """
  root = Path(cgroup_root)
  cpu_limit: float | None = None
  mem_limit: int | None = None
  mem_avail: int | None = None

  v2_relpaths: list[str] = []
  v1_cpu_specs: list[tuple[str, str]] = []
  v1_mem_specs: list[tuple[str, str]] = []

  cg_txt = _read_text(Path(proc_cgroup_path))
  if cg_txt:
    for line in cg_txt.splitlines():
      parts = line.split(':', 2)
      if len(parts) != 3:
        continue
      hier_id, controllers, relpath = parts
      if hier_id == '0' and controllers == '':
        v2_relpaths.append(relpath)
      else:
        ctrl_list = [c.strip() for c in controllers.split(',') if c.strip()]
        if 'cpu' in ctrl_list:
          v1_cpu_specs.append((controllers, relpath))
        if 'memory' in ctrl_list:
          v1_mem_specs.append((controllers, relpath))

  # Always inspect root cgroup v2 files even if /proc/self/cgroup is absent.
  if not v2_relpaths and _is_dir_safe(root):
    v2_relpaths.append('/')

  def _update_cpu(val: float) -> None:
    nonlocal cpu_limit
    if val > 0.0:
      cpu_limit = val if cpu_limit is None else min(cpu_limit, val)

  def _update_mem(limit: int, avail: int) -> None:
    nonlocal mem_limit, mem_avail
    if limit <= 0 or limit >= _UNLIMITED_CGROUP_MEM_SENTINEL:
      return
    mem_limit = limit if mem_limit is None else min(mem_limit, limit)
    clamped_avail = max(0, min(avail, limit))
    mem_avail = (
        clamped_avail if mem_avail is None else min(mem_avail, clamped_avail)
    )

  # --- cgroup v2 ---
  for rel in v2_relpaths:
    for d in _ancestor_dirs(root, rel):
      cpu_max = _read_text(d / 'cpu.max')
      if cpu_max:
        tokens = cpu_max.split()
        if len(tokens) >= 2 and tokens[0] != 'max':
          try:
            quota, period = int(tokens[0]), int(tokens[1])
            if quota > 0 and period > 0:
              _update_cpu(quota / period)
          except ValueError:
            pass

      mem_max = _read_text(d / 'memory.max')
      if mem_max and mem_max != 'max':
        try:
          limit = int(mem_max)
        except ValueError:
          limit = 0
        if 0 < limit < _UNLIMITED_CGROUP_MEM_SENTINEL:
          cur_s = _read_text(d / 'memory.current')
          if cur_s is not None:
            try:
              current = int(cur_s)
            except ValueError:
              current = 0
            inactive_file = _parse_stat_key(
                d / 'memory.stat', ('inactive_file',)
            )
            working_set = max(0, current - inactive_file)
            avail = max(0, limit - working_set)
          else:
            avail = limit
          _update_mem(limit, avail)

  # --- cgroup v1 CPU ---
  for controllers, rel in v1_cpu_specs:
    candidate_bases = [root / controllers]
    if controllers != 'cpu':
      candidate_bases.append(root / 'cpu')
    for base in candidate_bases:
      for d in _ancestor_dirs(base, rel):
        q_s = _read_text(d / 'cpu.cfs_quota_us')
        p_s = _read_text(d / 'cpu.cfs_period_us')
        if q_s is not None and p_s is not None:
          try:
            quota, period = int(q_s), int(p_s)
            if quota > 0 and period > 0:
              _update_cpu(quota / period)
          except ValueError:
            pass

  # --- cgroup v1 Memory ---
  for controllers, rel in v1_mem_specs:
    candidate_bases = [root / controllers]
    if controllers != 'memory':
      candidate_bases.append(root / 'memory')
    for base in candidate_bases:
      for d in _ancestor_dirs(base, rel):
        lim_s = _read_text(d / 'memory.limit_in_bytes')
        if lim_s is None:
          continue
        try:
          limit = int(lim_s)
        except ValueError:
          continue
        if limit <= 0 or limit >= _UNLIMITED_CGROUP_MEM_SENTINEL:
          continue
        if (
            host_total_ram_bytes is not None
            and limit > host_total_ram_bytes * 2
        ):
          continue
        use_s = _read_text(d / 'memory.usage_in_bytes')
        if use_s is not None:
          try:
            usage = int(use_s)
          except ValueError:
            usage = 0
          inactive_file = _parse_stat_key(
              d / 'memory.stat', ('total_inactive_file', 'inactive_file')
          )
          working_set = max(0, usage - inactive_file)
          avail = max(0, limit - working_set)
        else:
          avail = limit
        _update_mem(limit, avail)

  return cpu_limit, mem_limit, mem_avail


def _detect_host_ram(
    *, meminfo_path: str | Path = '/proc/meminfo'
) -> tuple[int, int]:
  """Returns ``(total_ram_bytes, available_ram_bytes)`` from host OS."""
  txt = _read_text(Path(meminfo_path))
  if txt:
    values_kb: dict[str, int] = {}
    for line in txt.splitlines():
      if ':' not in line:
        continue
      key, rest = line.split(':', 1)
      if key in ('MemTotal', 'MemAvailable', 'MemFree'):
        parts = rest.split()
        if parts:
          try:
            values_kb[key] = int(parts[0])
          except ValueError:
            pass
    if 'MemTotal' in values_kb and values_kb['MemTotal'] > 0:
      total = values_kb['MemTotal'] * 1024
      avail_kb = values_kb.get('MemAvailable', values_kb.get('MemFree'))
      avail = avail_kb * 1024 if avail_kb is not None else total
      return total, max(0, min(avail, total))

  try:
    page_size = int(os.sysconf('SC_PAGE_SIZE'))
    phys_pages = int(os.sysconf('SC_PHYS_PAGES'))
    if page_size > 0 and phys_pages > 0:
      total = page_size * phys_pages
      try:
        avail_pages = int(os.sysconf('SC_AVPHYS_PAGES'))
        avail = page_size * avail_pages if avail_pages > 0 else total
      except (OSError, ValueError):
        avail = total
      return total, max(0, min(avail, total))
  except (AttributeError, OSError, ValueError):
    pass

  return 8 * GIB, 8 * GIB


def _jax_gpu_allowed_by_env(env: Mapping[str, str] | None = None) -> bool:
  """Returns False when ``JAX_PLATFORMS`` / ``JAX_PLATFORM_NAME`` disables GPU."""
  environ = os.environ if env is None else env
  jax_platforms = environ.get('JAX_PLATFORMS')
  if jax_platforms is not None and jax_platforms.strip():
    tokens = [
        t.strip().lower() for t in jax_platforms.split(',') if t.strip()
    ]
    negated = {t[1:] for t in tokens if t.startswith('-')}
    if 'cuda' in negated or 'gpu' in negated:
      return False
    positive = [t for t in tokens if not t.startswith('-')]
    return not (positive and not any(t in ('cuda', 'gpu') for t in positive))

  jax_platform_name = environ.get('JAX_PLATFORM_NAME')
  if jax_platform_name is not None and jax_platform_name.strip():
    return jax_platform_name.strip().lower() in ('cuda', 'gpu')

  return True


def _jax_gpu_plugin_installed() -> bool:
  """Checks whether a JAX CUDA/GPU plugin is installed without initializing CUDA."""
  try:
    eps = importlib.metadata.entry_points(group='jax_plugins')
    for ep in eps:
      name_l = ep.name.lower()
      val_l = ep.value.lower()
      if 'cuda' in name_l or 'cuda' in val_l or 'rocm' in name_l:
        return True
  except Exception:  # noqa: BLE001, S110 - metadata lookup must never break probing
    pass

  for mod_name in (
      'jax_cuda13_plugin',
      'jax_cuda12_plugin',
      'jax_plugins.xla_cuda13',
      'jax_plugins.xla_cuda12',
      'jaxlib.cuda',
  ):
    try:
      if importlib.util.find_spec(mod_name) is not None:
        return True
    except (ImportError, ModuleNotFoundError, ValueError):
      continue
  return False


def _parse_cuda_visible_devices(
    raw: str | None,
) -> tuple[bool, tuple[str, ...]]:
  """Parses ``CUDA_VISIBLE_DEVICES`` following NVIDIA runtime rules.

  Returns:
    ``(all_visible, selectors)`` where ``all_visible=True`` means the env var
    is unset and all physical GPUs are visible.
  """
  if raw is None:
    return True, ()
  stripped = raw.strip()
  if not stripped or stripped.lower() in ('none', 'nodevfiles', '-1'):
    return False, ()

  selectors: list[str] = []
  for part in stripped.split(','):
    tok = part.strip()
    if not tok:
      break
    try:
      idx = int(tok)
    except ValueError:
      selectors.append(tok)
      continue
    if idx < 0:
      break
    selectors.append(str(idx))
  return False, tuple(selectors)


def _parse_nvidia_smi_output(stdout: str) -> tuple[GpuDeviceInfo, ...]:
  """Parses CSV output of ``nvidia-smi --query-gpu=...``."""
  devices: list[GpuDeviceInfo] = []
  for raw_line in stdout.splitlines():
    line = raw_line.strip()
    if not line:
      continue
    parts = [p.strip() for p in line.split(',')]
    if len(parts) < 5:
      continue
    try:
      idx = int(parts[0])
      uuid = parts[1]
      name = parts[2]
      total_mib = float(parts[3])
      free_mib = float(parts[4])
    except ValueError:
      continue
    if (
        not math.isfinite(total_mib)
        or not math.isfinite(free_mib)
        or total_mib <= 0
        or free_mib < 0
    ):
      continue
    devices.append(
        GpuDeviceInfo(
            index=idx,
            name=name,
            total_vram_bytes=int(total_mib * MIB),
            free_vram_bytes=int(min(free_mib, total_mib) * MIB),
            uuid=uuid,
        )
    )
  return tuple(devices)


def _probe_nvidia_smi_gpus(timeout_s: float = 2.0) -> tuple[GpuDeviceInfo, ...]:
  """Queries NVIDIA GPUs via ``nvidia-smi`` in a child process (zero CUDA init)."""
  cmd = [
      'nvidia-smi',
      '--query-gpu=index,uuid,name,memory.total,memory.free',
      '--format=csv,noheader,nounits',
  ]
  try:
    proc = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
  except (FileNotFoundError, OSError, subprocess.SubprocessError):
    return ()
  if proc.returncode != 0 or not proc.stdout:
    return ()
  return _parse_nvidia_smi_output(proc.stdout)


def _filter_visible_gpus(
    all_gpus: Sequence[GpuDeviceInfo], cuda_visible_devices: str | None
) -> tuple[GpuDeviceInfo, ...]:
  """Filters physical GPUs according to ``CUDA_VISIBLE_DEVICES`` order."""
  all_visible, selectors = _parse_cuda_visible_devices(cuda_visible_devices)
  if all_visible:
    return tuple(all_gpus)
  if not selectors:
    return ()

  by_index = {g.index: g for g in all_gpus}
  selected: list[GpuDeviceInfo] = []
  seen_indices: set[int] = set()
  for sel in selectors:
    match: GpuDeviceInfo | None = None
    try:
      idx = int(sel)
    except ValueError:
      idx = None
    if idx is not None:
      match = by_index.get(idx)
    else:
      for g in all_gpus:
        if g.uuid and (g.uuid == sel or g.uuid.startswith(sel)):
          match = g
          break
    if match is None:
      # NVIDIA CUDA stops enumerating at the first invalid device token.
      break
    if match.index not in seen_indices:
      seen_indices.add(match.index)
      selected.append(match)
  return tuple(selected)


def _parse_xla_mem_fraction(env: Mapping[str, str] | None = None) -> float | None:
  environ = os.environ if env is None else env
  raw = environ.get('XLA_PYTHON_CLIENT_MEM_FRACTION')
  if not raw:
    return None
  try:
    frac = float(raw.strip())
  except ValueError:
    return None
  if 0.0 < frac <= 1.0:
    return frac
  return None


def _parse_xla_preallocate(env: Mapping[str, str] | None = None) -> bool:
  """Returns True unless ``XLA_PYTHON_CLIENT_PREALLOCATE`` disables prealloc."""
  environ = os.environ if env is None else env
  raw = environ.get('XLA_PYTHON_CLIENT_PREALLOCATE')
  if raw is None:
    return True
  return raw.strip().lower() not in ('false', '0', 'no', 'off')


def _has_c_accelerator() -> bool:
  """Detects ``waymax.dataloader._proto_wire_c`` without importing JAX."""
  proto_wire = sys.modules.get('waymax.dataloader.proto_wire')
  if proto_wire is not None:
    return bool(getattr(proto_wire, 'HAS_C_ACCELERATOR', False))
  if 'waymax.dataloader._proto_wire_c' in sys.modules:
    return sys.modules['waymax.dataloader._proto_wire_c'] is not None
  dataloader_dir = Path(__file__).resolve().parent / 'dataloader'
  try:
    return any(
        (dataloader_dir / f'_proto_wire_c{suffix}').is_file()
        for suffix in importlib.machinery.EXTENSION_SUFFIXES
    )
  except OSError:
    return False


def _has_cpu_eval_accelerator(env: Mapping[str, str] | None = None) -> bool:
  """Detects native ``waymax._cpu_eval_c`` without importing JAX or CUDA."""
  environ = os.environ if env is None else env
  disabled = environ.get('WAYMAX_DISABLE_CPU_KERNELS', '').strip().lower()
  if disabled in ('1', 'true', 'yes', 'on'):
    return False
  if 'waymax._cpu_eval_c' in sys.modules:
    return sys.modules['waymax._cpu_eval_c'] is not None
  pkg_dir = Path(__file__).resolve().parent
  try:
    return any(
        (pkg_dir / f'_cpu_eval_c{suffix}').is_file()
        for suffix in importlib.machinery.EXTENSION_SUFFIXES
    )
  except OSError:
    return False


def clear_hardware_cache() -> None:
  """Clears cached ``detect_hardware(use_cache=True)`` profiles."""
  with _CACHE_LOCK:
    _HARDWARE_CACHE.clear()


def detect_hardware(
    *,
    env: Mapping[str, str] | None = None,
    use_cache: bool = False,
) -> HardwareProfile:
  """Detects effective CPU, RAM, cgroup, and GPU hardware without CUDA init."""
  environ = os.environ if env is None else env
  affinity_cpus = _get_affinity_cpus()
  cache_key: tuple[Any, ...] = (
      affinity_cpus,
      environ.get('CUDA_VISIBLE_DEVICES'),
      environ.get('JAX_PLATFORMS'),
      environ.get('JAX_PLATFORM_NAME'),
      environ.get('XLA_PYTHON_CLIENT_MEM_FRACTION'),
      environ.get('XLA_PYTHON_CLIENT_PREALLOCATE'),
      environ.get('WAYMAX_DISABLE_CPU_KERNELS'),
  )
  if use_cache:
    with _CACHE_LOCK:
      cached = _HARDWARE_CACHE.get(cache_key)
      if cached is not None:
        return cached

  logical_cpus = max(1, len(affinity_cpus))
  physical_cores = max(1, _detect_physical_cores(affinity_cpus))

  host_total_ram, host_avail_ram = _detect_host_ram()
  cgroup_cpu_limit, cgroup_mem_limit, cgroup_mem_avail = _detect_cgroup_limits(
      host_total_ram_bytes=host_total_ram
  )

  effective_cores = float(physical_cores)
  if cgroup_cpu_limit is not None:
    effective_cores = min(effective_cores, cgroup_cpu_limit)

  total_ram_bytes = host_total_ram
  available_ram_bytes = host_avail_ram
  if cgroup_mem_limit is not None:
    total_ram_bytes = min(total_ram_bytes, cgroup_mem_limit)
    if cgroup_mem_avail is not None:
      available_ram_bytes = min(available_ram_bytes, cgroup_mem_avail)
    else:
      available_ram_bytes = min(available_ram_bytes, cgroup_mem_limit)

  gpu_env_allowed = _jax_gpu_allowed_by_env(environ)
  cuda_vis = environ.get('CUDA_VISIBLE_DEVICES')
  all_visible, selectors = _parse_cuda_visible_devices(cuda_vis)
  gpus_potentially_visible = gpu_env_allowed and (
      all_visible or bool(selectors)
  )

  if gpus_potentially_visible:
    all_gpus = _probe_nvidia_smi_gpus()
    visible_gpus = _filter_visible_gpus(all_gpus, cuda_vis)
    jax_gpu_available = bool(visible_gpus) and _jax_gpu_plugin_installed()
  else:
    visible_gpus = ()
    jax_gpu_available = False

  profile = HardwareProfile(
      logical_cpus=logical_cpus,
      physical_cores=physical_cores,
      cgroup_cpu_limit=cgroup_cpu_limit,
      effective_cores=effective_cores,
      total_ram_bytes=total_ram_bytes,
      available_ram_bytes=available_ram_bytes,
      cgroup_memory_limit_bytes=cgroup_mem_limit,
      gpus=visible_gpus,
      jax_gpu_available=jax_gpu_available,
      c_accelerator_available=_has_c_accelerator(),
      cpu_eval_accelerator_available=_has_cpu_eval_accelerator(environ),
      xla_mem_fraction=_parse_xla_mem_fraction(environ),
      xla_preallocate=_parse_xla_preallocate(environ),
  )

  if use_cache:
    with _CACHE_LOCK:
      _HARDWARE_CACHE[cache_key] = profile
  return profile


def estimate_scenario_host_bytes(
    *,
    max_num_objects: int | None = 128,
    max_num_rg_points: int = 30000,
    include_sdc_paths: bool = True,
    num_paths: int | None = 45,
    num_points_per_path: int | None = 800,
) -> int:
  """Estimates per-scenario host memory footprint in bytes for ``SimulatorState``."""
  n_obj = 128 if max_num_objects is None else max(1, int(max_num_objects))
  n_rg = max(1, int(max_num_rg_points))
  obj_bytes = n_obj * 91 * 48 * 2
  rg_bytes = n_rg * 36
  path_bytes = 0
  if include_sdc_paths:
    n_p = 45 if num_paths is None else max(1, int(num_paths))
    n_pts = (
        800 if num_points_per_path is None else max(1, int(num_points_per_path))
    )
    path_bytes = n_p * n_pts * 28
  tl_and_meta_bytes = 80 * 1024
  return max(256 * 1024, obj_bytes + rg_bytes + path_bytes + tl_and_meta_bytes)


def effective_gpu_free_vram_bytes(
    gpus: Sequence[GpuDeviceInfo],
    xla_mem_fraction: float | None = None,
    xla_preallocate: bool = True,
) -> int:
  """Computes conservative usable free VRAM across active GPUs (tightest device).

  Explicit ``xla_mem_fraction`` always takes priority. When unset and JAX's
  default ``XLA_PYTHON_CLIENT_PREALLOCATE`` is active, applies JAX's default
  0.75 preallocation ceiling; when preallocation is explicitly disabled
  (``false``/``0``), full ``free_vram_bytes`` is available.
  """
  if not gpus:
    return 0
  eff_fraction = (
      xla_mem_fraction
      if xla_mem_fraction is not None
      else (_DEFAULT_XLA_PREALLOCATE_FRACTION if xla_preallocate else None)
  )
  per_gpu: list[int] = []
  for g in gpus:
    avail = g.free_vram_bytes
    if eff_fraction is not None:
      avail = min(avail, int(g.total_vram_bytes * eff_fraction))
    per_gpu.append(max(0, avail))
  return min(per_gpu)


def _normalize_backend(
    backend: str | None, hardware: HardwareProfile
) -> tuple[Literal['gpu', 'cpu'], bool]:
  if is_auto(backend):
    return hardware.preferred_backend, False
  norm = str(backend).strip().lower()
  if norm in ('gpu', 'cuda'):
    return 'gpu', True
  if norm == 'cpu':
    return 'cpu', True
  raise ValueError(
      f"Unsupported backend {backend!r}. Expected 'auto', 'gpu', or 'cpu'."
  )


def _recommend_num_workers(
    hardware: HardwareProfile, backend: Literal['gpu', 'cpu']
) -> int:
  if not hardware.c_accelerator_available:
    return 1
  eff_cores = max(1, math.floor(hardware.effective_cores))
  if eff_cores <= 1:
    return 1
  if backend == 'gpu':
    # Consistent 75% physical core budget across all tiers (leaving >= 25% and
    # at least 1 core for OS, host dispatch, and async H2D prefetch), capped at
    # 16 to avoid thread/mmap contention.
    target = max(1, math.floor(eff_cores * 0.75))
    return max(1, min(_MAX_AUTO_GPU_WORKERS, eff_cores - 1, target))
  # CPU-only: share cores conservatively with XLA CPU compute threads.
  target = math.floor(eff_cores * 0.50)
  return max(1, min(_MAX_AUTO_CPU_WORKERS, eff_cores - 1, target))


def _recommend_prefetch_size(
    hardware: HardwareProfile,
    backend: Literal['gpu', 'cpu'],
    total_batch_elements: int,
    scenario_host_bytes: int,
) -> int:
  base = 4 if backend == 'gpu' else 2
  batch_bytes = max(1, total_batch_elements) * max(1, scenario_host_bytes)
  # Keep prefetch queue <= 15% of available host RAM.
  ram_budget = max(batch_bytes, int(hardware.available_ram_bytes * 0.15))
  ram_cap = max(1, ram_budget // batch_bytes)
  return max(1, min(base, ram_cap))


def recommend_runtime_config(
    *,
    hardware: HardwareProfile | None = None,
    backend: str | None = AUTO,
    num_devices: int | str | None = AUTO,
    batch_size: int | str | None = AUTO,
    batch_dims: Sequence[int | str] | str | None = None,
    num_workers: int | str | None = AUTO,
    prefetch_size: int | str | None = AUTO,
    distributed: bool | str | None = False,
    max_num_objects: int | None = 128,
    max_num_rg_points: int = 30000,
    include_sdc_paths: bool = True,
    num_paths: int | None = 45,
    num_points_per_path: int | None = 800,
    per_scenario_vram_bytes: int | None = None,
    gpu_base_overhead_bytes: int = _DEFAULT_GPU_BASE_OVERHEAD_BYTES,
    gpu_safety_fraction: float = _DEFAULT_GPU_SAFETY_FRACTION,
    max_gpu_batch_size: int = _MAX_AUTO_GPU_BATCH_SIZE,
    max_cpu_batch_size: int | None = None,
    use_cache: bool = False,
) -> RuntimeRecommendation:
  """Computes conservative hardware-adaptive defaults with strict override precedence."""
  hw = detect_hardware(use_cache=use_cache) if hardware is None else hardware
  overrides: list[str] = []

  resolved_backend, backend_overridden = _normalize_backend(backend, hw)
  if backend_overridden:
    overrides.append('backend')

  # Resolve distributed flag before num_devices/VRAM sizing.
  if is_auto(distributed):
    resolved_distributed = (
        resolved_backend == 'gpu'
        and hw.num_gpus > 1
        and hw.all_visible_gpus_compliant
    )
  elif isinstance(distributed, bool):
    resolved_distributed = distributed
    if distributed:
      overrides.append('distributed')
  else:
    raise ValueError(
        f"distributed must be a bool or 'auto', got {distributed!r}."
    )

  # Resolve num_devices.
  if is_auto(num_devices):
    if resolved_backend == 'gpu':
      if resolved_distributed:
        resolved_num_devices = max(1, hw.num_gpus)
      else:
        resolved_num_devices = 1
    else:
      resolved_num_devices = 1
  else:
    resolved_num_devices = _validate_positive_int('num_devices', num_devices)
    overrides.append('num_devices')

  scenario_host_bytes = estimate_scenario_host_bytes(
      max_num_objects=max_num_objects,
      max_num_rg_points=max_num_rg_points,
      include_sdc_paths=include_sdc_paths,
      num_paths=num_paths,
      num_points_per_path=num_points_per_path,
  )
  scale = min(4.0, max(0.5, scenario_host_bytes / _CANONICAL_SCENARIO_HOST_BYTES))
  vram_per_sc = (
      int(_DEFAULT_GPU_SCENARIO_VRAM_BYTES * scale)
      if per_scenario_vram_bytes is None
      else max(1, int(per_scenario_vram_bytes))
  )

  # Compute conservative automatic per-device batch size.
  if resolved_backend == 'gpu' and hw.gpus:
    active_gpus = (
        hw.gpus[:resolved_num_devices]
        if resolved_distributed or resolved_num_devices > 1
        else hw.gpus[:1]
    )
    eff_free_vram = effective_gpu_free_vram_bytes(
        active_gpus, hw.xla_mem_fraction, hw.xla_preallocate
    )
    usable_vram = max(
        0.0, (eff_free_vram - gpu_base_overhead_bytes) * gpu_safety_fraction
    )
    auto_bs = _align_batch_size(
        usable_vram / max(1, vram_per_sc),
        min_val=1,
        max_val=max_gpu_batch_size,
    )
    host_in_flight = 8
    bs_cap = max_gpu_batch_size
  else:
    eff_cores = max(1, math.floor(hw.effective_cores))
    eff_max_cpu_bs = (
        (
            _MAX_AUTO_CPU_NATIVE_BATCH_SIZE
            if hw.cpu_eval_accelerator_available
            else _MAX_AUTO_CPU_BATCH_SIZE
        )
        if max_cpu_batch_size is None
        else _validate_positive_int('max_cpu_batch_size', max_cpu_batch_size)
    )
    cpu_target_bs = (
        max(1, eff_cores)
        if hw.cpu_eval_accelerator_available
        else max(1, eff_cores // 2)
    )
    auto_bs = _floor_power_of_2(
        cpu_target_bs,
        min_val=1,
        max_val=eff_max_cpu_bs,
    )
    host_in_flight = 4
    bs_cap = eff_max_cpu_bs

  # Cap automatic batch size by available host RAM (respecting cgroup limits).
  host_budget = max(64 * MIB, int(hw.available_ram_bytes * 0.25))
  dev_mult = resolved_num_devices if resolved_distributed else 1
  max_total_by_ram = max(
      1, host_budget // max(1, scenario_host_bytes * host_in_flight)
  )
  max_per_dev_by_ram = max(1, max_total_by_ram // max(1, dev_mult))
  ram_quant = (
      _align_batch_size(max_per_dev_by_ram, 1, bs_cap)
      if resolved_backend == 'gpu'
      else _floor_power_of_2(max_per_dev_by_ram, 1, bs_cap)
  )
  auto_bs = min(auto_bs, ram_quant)

  # Resolve batch_size and batch_dims (explicit overrides ALWAYS win).
  if batch_dims is not None:
    if isinstance(batch_dims, str):
      if not is_auto(batch_dims):
        raise ValueError(
            f"Unsupported batch_dims string {batch_dims!r}; expected 'auto'."
        )
      if is_auto(batch_size):
        resolved_batch_size = auto_bs
      else:
        resolved_batch_size = _validate_positive_int('batch_size', batch_size)
        overrides.append('batch_size')
      resolved_batch_dims: tuple[int, ...] = (resolved_batch_size,)
    else:
      if isinstance(batch_dims, (bytes, bytearray)) or not isinstance(
          batch_dims, Sequence
      ):
        raise ValueError(  # noqa: TRY004
            f'batch_dims must be a tuple of positive ints or {AUTO!r}, '
            f'got {batch_dims!r}.'
        )
      dims_list = list(batch_dims)
      auto_positions = [
          i for i, d in enumerate(dims_list) if isinstance(d, str) and is_auto(d)
      ]
      if len(auto_positions) > 1:
        raise ValueError(
            f"batch_dims may contain at most one 'auto' entry, got {batch_dims!r}."
        )
      if not auto_positions:
        resolved_batch_dims = tuple(
            _validate_positive_int('batch_dims entry', d) for d in dims_list
        )
        resolved_batch_size = (
            math.prod(resolved_batch_dims) if resolved_batch_dims else 1
        )
        if not is_auto(batch_size):
          explicit_bs = _validate_positive_int('batch_size', batch_size)
          if explicit_bs != resolved_batch_size:
            raise ValueError(
                f'Conflicting explicit batch_dims={resolved_batch_dims!r} '
                f'and batch_size={explicit_bs!r}.'
            )
          resolved_batch_size = explicit_bs
        overrides.append('batch_dims')
      else:
        pos = auto_positions[0]
        fixed_dims = [
            _validate_positive_int('batch_dims entry', d)
            for i, d in enumerate(dims_list)
            if i != pos
        ]
        fixed_prod = math.prod(fixed_dims) if fixed_dims else 1
        if is_auto(batch_size):
          auto_slot = (
              _align_batch_size(
                  auto_bs / max(1, fixed_prod), min_val=1, max_val=bs_cap
              )
              if resolved_backend == 'gpu'
              else _floor_power_of_2(
                  auto_bs / max(1, fixed_prod), min_val=1, max_val=bs_cap
              )
          )
        else:
          auto_slot = _validate_positive_int('batch_size', batch_size)
          overrides.append('batch_size')
        dims_resolved = [
            auto_slot if i == pos else int(d) for i, d in enumerate(dims_list)
        ]
        resolved_batch_dims = tuple(dims_resolved)
        resolved_batch_size = math.prod(resolved_batch_dims)
  else:
    if is_auto(batch_size):
      resolved_batch_size = auto_bs
    else:
      resolved_batch_size = _validate_positive_int('batch_size', batch_size)
      overrides.append('batch_size')
    resolved_batch_dims = (resolved_batch_size,)

  # Resolve num_workers.
  if _is_auto_worker_value(num_workers):
    resolved_num_workers = _recommend_num_workers(hw, resolved_backend)
  else:
    resolved_num_workers = _validate_positive_int('num_workers', num_workers)
    overrides.append('num_workers')

  # Resolve prefetch_size.
  total_batch_elements = (
      (math.prod(resolved_batch_dims) if resolved_batch_dims else 1) * dev_mult
  )
  if _is_auto_worker_value(prefetch_size):
    resolved_prefetch_size = _recommend_prefetch_size(
        hw, resolved_backend, total_batch_elements, scenario_host_bytes
    )
  else:
    resolved_prefetch_size = _validate_positive_int(
        'prefetch_size', prefetch_size
    )
    overrides.append('prefetch_size')

  return RuntimeRecommendation(
      backend=resolved_backend,
      num_devices=resolved_num_devices,
      batch_size=resolved_batch_size,
      batch_dims=resolved_batch_dims,
      num_workers=resolved_num_workers,
      prefetch_size=resolved_prefetch_size,
      distributed=resolved_distributed,
      hardware=hw,
      overrides=tuple(overrides),
  )


resolve_runtime_config = recommend_runtime_config


def resolve_num_workers(
    num_workers: int | str | None = AUTO,
    *,
    hardware: HardwareProfile | None = None,
    backend: str | None = AUTO,
    use_cache: bool = True,
) -> int:
  """Resolves ``num_workers`` (explicit positive int always wins)."""
  if not _is_auto_worker_value(num_workers):
    return _validate_positive_int('num_workers', num_workers)
  hw = detect_hardware(use_cache=use_cache) if hardware is None else hardware
  resolved_backend, _ = _normalize_backend(backend, hw)
  return _recommend_num_workers(hw, resolved_backend)


def resolve_prefetch_size(
    prefetch_size: int | str | None = AUTO,
    *,
    hardware: HardwareProfile | None = None,
    backend: str | None = AUTO,
    batch_dims: Sequence[int] = (),
    scenario_host_bytes: int = int(_CANONICAL_SCENARIO_HOST_BYTES),
    use_cache: bool = True,
) -> int:
  """Resolves ``prefetch_size`` (explicit positive int always wins)."""
  if not _is_auto_worker_value(prefetch_size):
    return _validate_positive_int('prefetch_size', prefetch_size)
  hw = detect_hardware(use_cache=use_cache) if hardware is None else hardware
  resolved_backend, _ = _normalize_backend(backend, hw)
  total_elements = math.prod(batch_dims) if batch_dims else 1
  return _recommend_prefetch_size(
      hw, resolved_backend, total_elements, scenario_host_bytes
  )


def resolve_batch_dims(
    batch_dims: Sequence[int | str] | str,
    *,
    hardware: HardwareProfile | None = None,
    backend: str | None = AUTO,
    distributed: bool = False,
    max_num_objects: int | None = 128,
    max_num_rg_points: int = 30000,
    include_sdc_paths: bool = True,
    num_paths: int | None = 45,
    num_points_per_path: int | None = 800,
    use_cache: bool = True,
) -> tuple[int, ...]:
  """Resolves ``batch_dims`` when ``'auto'`` is present; preserves explicit tuples."""
  if not isinstance(batch_dims, str):
    if isinstance(batch_dims, (bytes, bytearray)) or not isinstance(
        batch_dims, Sequence
    ):
      raise ValueError(  # noqa: TRY004
          f'batch_dims must be a tuple of positive ints or {AUTO!r}, '
          f'got {batch_dims!r}.'
      )
    dims_t = tuple(batch_dims)
    if not any(isinstance(d, str) and is_auto(d) for d in dims_t):
      return tuple(_validate_positive_int('batch_dims entry', d) for d in dims_t)
  rec = recommend_runtime_config(
      hardware=hardware,
      backend=backend,
      batch_dims=batch_dims,
      distributed=distributed,
      max_num_objects=max_num_objects,
      max_num_rg_points=max_num_rg_points,
      include_sdc_paths=include_sdc_paths,
      num_paths=num_paths,
      num_points_per_path=num_points_per_path,
      use_cache=use_cache,
  )
  return rec.batch_dims


__all__ = [
    'AUTO',
    'AUTOTUNE',
    'GIB',
    'MIB',
    'MIN_COMPLIANT_GPU_FREE_VRAM_BYTES',
    'MIN_COMPLIANT_GPU_FREE_VRAM_GIB',
    'GpuDeviceInfo',
    'HardwareProfile',
    'RuntimeRecommendation',
    'clear_hardware_cache',
    'detect_hardware',
    'effective_gpu_free_vram_bytes',
    'estimate_scenario_host_bytes',
    'is_auto',
    'recommend_runtime_config',
    'resolve_batch_dims',
    'resolve_num_workers',
    'resolve_prefetch_size',
    'resolve_runtime_config',
]
