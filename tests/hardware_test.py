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

"""Unit tests for hardware-adaptive conservative ceilings (CPU-only, zero GPU touch)."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np

import waymax
from waymax import config as _config
from waymax import datatypes, dynamics, env, hardware
from waymax.dataloader import dataloader_utils, womd_dataloader
from waymax.utils import test_utils


def _make_hw(
    *,
    logical_cpus: int = 32,
    physical_cores: int = 16,
    cgroup_cpu_limit: float | None = None,
    total_ram_gib: float = 128.0,
    available_ram_gib: float = 96.0,
    cgroup_memory_limit_gib: float | None = None,
    gpus: tuple[hardware.GpuDeviceInfo, ...] = (),
    jax_gpu_available: bool = True,
    c_accelerator_available: bool = True,
    cpu_eval_accelerator_available: bool = False,
    xla_mem_fraction: float | None = None,
    xla_preallocate: bool = True,
) -> hardware.HardwareProfile:
  eff_cores = float(physical_cores)
  if cgroup_cpu_limit is not None:
    eff_cores = min(eff_cores, cgroup_cpu_limit)
  return hardware.HardwareProfile(
      logical_cpus=logical_cpus,
      physical_cores=physical_cores,
      cgroup_cpu_limit=cgroup_cpu_limit,
      effective_cores=eff_cores,
      total_ram_bytes=int(total_ram_gib * hardware.GIB),
      available_ram_bytes=int(available_ram_gib * hardware.GIB),
      cgroup_memory_limit_bytes=(
          None
          if cgroup_memory_limit_gib is None
          else int(cgroup_memory_limit_gib * hardware.GIB)
      ),
      gpus=gpus,
      jax_gpu_available=jax_gpu_available and bool(gpus),
      c_accelerator_available=c_accelerator_available,
      cpu_eval_accelerator_available=cpu_eval_accelerator_available,
      xla_mem_fraction=xla_mem_fraction,
      xla_preallocate=xla_preallocate,
  )


def _gpu(
    index: int,
    total_gib: float,
    free_gib: float,
    name: str = 'Mock GPU',
    uuid: str = '',
) -> hardware.GpuDeviceInfo:
  return hardware.GpuDeviceInfo(
      index=index,
      name=name,
      total_vram_bytes=int(total_gib * hardware.GIB),
      free_vram_bytes=int(free_gib * hardware.GIB),
      uuid=uuid or f'GPU-mock-{index:04d}',
  )


class HardwareAdaptiveTest(test_utils.TestCase):

  def setUp(self):
    super().setUp()
    hardware.clear_hardware_cache()

  def tearDown(self):
    hardware.clear_hardware_cache()
    super().tearDown()

  def test_gpu_vram_tier_monotonic_scaling(self):
    """Calibrated batch_size scales monotonically across 8/12/16/24/48/80 GiB GPUs."""
    # Default JAX preallocate=True (0.75 ceiling) and preallocate=False (full free VRAM).
    tiers = [
        (8.0, 7.5, 'RTX 4060', 224, 256),
        (12.0, 11.5, 'RTX 4070', 320, 448),
        (16.0, 15.5, 'RTX 4080', 448, 512),
        (24.0, 23.0, 'RTX 4090', 512, 512),
        (48.0, 46.0, 'L40S', 512, 512),
        (80.0, 78.0, 'H100 80GB', 512, 512),
    ]
    prev_bs_pre = 0
    prev_bs_nopre = 0
    for total_gib, free_gib, name, exp_pre, exp_nopre in tiers:
      hw_pre = _make_hw(
          physical_cores=16,
          available_ram_gib=256.0,
          gpus=(_gpu(0, total_gib, free_gib, name=name),),
          xla_preallocate=True,
      )
      rec_pre = hardware.recommend_runtime_config(hardware=hw_pre)
      self.assertEqual(rec_pre.backend, 'gpu')
      self.assertEqual(rec_pre.num_devices, 1)
      self.assertEqual(rec_pre.batch_size, exp_pre, msg=f'tier={name} prealloc=True')
      self.assertEqual(rec_pre.batch_dims, (exp_pre,))
      self.assertEqual(rec_pre.batch_size % 8, 0)
      self.assertGreaterEqual(rec_pre.batch_size, prev_bs_pre)
      self.assertEqual(rec_pre.num_workers, 12)
      self.assertEqual(rec_pre.prefetch_size, 4)
      prev_bs_pre = rec_pre.batch_size

      hw_nopre = _make_hw(
          physical_cores=16,
          available_ram_gib=256.0,
          gpus=(_gpu(0, total_gib, free_gib, name=name),),
          xla_preallocate=False,
      )
      rec_nopre = hardware.recommend_runtime_config(hardware=hw_nopre)
      self.assertEqual(rec_nopre.batch_size, exp_nopre, msg=f'tier={name} prealloc=False')
      self.assertEqual(rec_nopre.batch_size % 8, 0)
      self.assertGreaterEqual(rec_nopre.batch_size, prev_bs_nopre)
      prev_bs_nopre = rec_nopre.batch_size

    # GPU worker scaling uses consistent 75% physical cores (capped at 16).
    for cores, expected_nw in (
        (1, 1),
        (2, 1),
        (4, 3),
        (8, 6),
        (12, 9),
        (16, 12),
        (32, 16),
    ):
      hw_c = _make_hw(
          physical_cores=cores,
          available_ram_gib=128.0,
          gpus=(_gpu(0, 24.0, 23.0, 'RTX 4090'),),
      )
      rec_c = hardware.recommend_runtime_config(hardware=hw_c)
      self.assertEqual(rec_c.num_workers, expected_nw, msg=f'cores={cores}')

  def test_xla_mem_fraction_and_low_free_vram_safeguards(self):
    """Respects XLA_PYTHON_CLIENT_MEM_FRACTION, PREALLOCATE, and crowded GPU fallback."""
    hw_frac = _make_hw(
        gpus=(_gpu(0, 24.0, 23.0, 'RTX 4090'),),
        xla_mem_fraction=0.35,  # caps usable VRAM at 8.4 GiB
    )
    rec_frac = hardware.recommend_runtime_config(hardware=hw_frac)
    self.assertEqual(rec_frac.backend, 'gpu')
    self.assertEqual(rec_frac.batch_size, 320)
    self.assertEqual(rec_frac.batch_size % 8, 0)

    # XLA_PYTHON_CLIENT_PREALLOCATE default (0.75) vs false (full free) vs explicit fraction.
    g8 = (_gpu(0, 8.0, 7.5, 'RTX 4060'),)
    self.assertEqual(
        hardware.effective_gpu_free_vram_bytes(g8, None, True),
        int(8.0 * hardware.GIB * 0.75),
    )
    self.assertEqual(
        hardware.effective_gpu_free_vram_bytes(g8, None, False),
        int(7.5 * hardware.GIB),
    )
    # Explicit xla_mem_fraction takes priority over xla_preallocate=False or True.
    self.assertEqual(
        hardware.effective_gpu_free_vram_bytes(g8, 0.50, False),
        int(8.0 * hardware.GIB * 0.50),
    )
    self.assertEqual(
        hardware.effective_gpu_free_vram_bytes(g8, 0.90, True),
        int(8.0 * hardware.GIB * 0.90),
    )
    self.assertEqual(
        hardware.effective_gpu_free_vram_bytes(g8, 0.95, True),
        int(7.5 * hardware.GIB),
    )
    # _parse_xla_preallocate parsing & detect_hardware cache key differentiation.
    self.assertTrue(hardware._parse_xla_preallocate({}))
    self.assertTrue(hardware._parse_xla_preallocate({'XLA_PYTHON_CLIENT_PREALLOCATE': 'true'}))
    self.assertFalse(hardware._parse_xla_preallocate({'XLA_PYTHON_CLIENT_PREALLOCATE': 'false'}))
    self.assertFalse(hardware._parse_xla_preallocate({'XLA_PYTHON_CLIENT_PREALLOCATE': '0'}))
    p_def = hardware.detect_hardware(
        env={'CUDA_VISIBLE_DEVICES': ''}, use_cache=True
    )
    p_nopre = hardware.detect_hardware(
        env={'CUDA_VISIBLE_DEVICES': '', 'XLA_PYTHON_CLIENT_PREALLOCATE': 'false'},
        use_cache=True,
    )
    self.assertTrue(p_def.xla_preallocate)
    self.assertFalse(p_nopre.xla_preallocate)

    # Nearly-full shared GPU (< 1.5 GiB free) must fall back to CPU safely.
    hw_crowded = _make_hw(
        physical_cores=8,
        gpus=(_gpu(0, 24.0, 0.5, 'Occupied RTX 4090'),),
    )
    self.assertFalse(hw_crowded.has_compliant_gpu)
    rec_crowded = hardware.recommend_runtime_config(hardware=hw_crowded)
    self.assertEqual(rec_crowded.backend, 'cpu')
    self.assertEqual(rec_crowded.batch_size, 4)
    self.assertEqual(rec_crowded.num_workers, 4)

    # NVIDIA GPU visible but JAX CUDA plugin absent -> CPU fallback.
    hw_no_plugin = _make_hw(
        physical_cores=8,
        gpus=(_gpu(0, 24.0, 23.0, 'RTX 4090'),),
        jax_gpu_available=False,
    )
    rec_no_plugin = hardware.recommend_runtime_config(hardware=hw_no_plugin)
    self.assertEqual(rec_no_plugin.backend, 'cpu')
    self.assertEqual(rec_no_plugin.batch_size, 4)

  def test_multi_gpu_homogeneous_and_heterogeneous(self):
    """Multi-GPU distributed mode sizes conservatively from the tightest GPU."""
    hw_4x = _make_hw(
        physical_cores=32,
        available_ram_gib=256.0,
        gpus=tuple(_gpu(i, 24.0, 23.0, 'RTX 4090') for i in range(4)),
    )
    rec_dist = hardware.recommend_runtime_config(
        hardware=hw_4x, distributed='auto'
    )
    self.assertEqual(rec_dist.backend, 'gpu')
    self.assertTrue(rec_dist.distributed)
    self.assertEqual(rec_dist.num_devices, 4)
    self.assertEqual(rec_dist.batch_size, 512)
    self.assertEqual(rec_dist.num_workers, 16)

    # Heterogeneous GPUs (24 GiB + 8 GiB): distributed uses tightest (8 GiB -> 224).
    hw_het = _make_hw(
        physical_cores=16,
        available_ram_gib=128.0,
        gpus=(
            _gpu(0, 24.0, 23.0, 'RTX 4090'),
            _gpu(1, 8.0, 7.5, 'RTX 4060'),
        ),
    )
    rec_het_dist = hardware.recommend_runtime_config(
        hardware=hw_het, distributed=True
    )
    self.assertEqual(rec_het_dist.num_devices, 2)
    self.assertEqual(rec_het_dist.batch_size, 224)
    # Single-device uses GPU 0 (24 GiB -> 512).
    rec_het_single = hardware.recommend_runtime_config(
        hardware=hw_het, distributed=False
    )
    self.assertEqual(rec_het_single.num_devices, 1)
    self.assertEqual(rec_het_single.batch_size, 512)

  def test_cpu_only_scaling_and_no_c_accelerator(self):
    """CPU-only hosts choose conservative small batch sizes and bounded workers."""
    for cores, expected_bs, expected_workers in (
        (1, 1, 1),
        (2, 1, 1),
        (4, 2, 2),
        (8, 4, 4),
        (16, 8, 8),
        (64, 16, 8),
    ):
      hw = _make_hw(
          logical_cpus=cores * 2,
          physical_cores=cores,
          gpus=(),
          jax_gpu_available=False,
      )
      rec = hardware.recommend_runtime_config(hardware=hw)
      self.assertEqual(rec.backend, 'cpu')
      self.assertEqual(rec.num_devices, 1)
      self.assertEqual(rec.batch_size, expected_bs)
      self.assertEqual(rec.num_workers, expected_workers)
      self.assertEqual(rec.prefetch_size, 2)

    # Pure Python parser fallback (GIL-bound) uses 1 worker.
    hw_py = _make_hw(
        physical_cores=16,
        gpus=(),
        jax_gpu_available=False,
        c_accelerator_available=False,
    )
    self.assertEqual(
        hardware.recommend_runtime_config(hardware=hw_py).num_workers, 1
    )

  def test_ht_sibling_deduplication_and_taskset_affinity(self):
    """Physical core detection deduplicates HT siblings and respects taskset."""
    with tempfile.TemporaryDirectory() as tmpdir:
      sysfs = Path(tmpdir) / 'cpu'
      # 8 physical cores x 2 HT siblings: (0,8), (1,9), ..., (7,15)
      for phys in range(8):
        sib_str = f'{phys},{phys + 8}'
        for cid in (phys, phys + 8):
          topo = sysfs / f'cpu{cid}' / 'topology'
          topo.mkdir(parents=True)
          (topo / 'physical_package_id').write_text('0\n', encoding='utf-8')
          (topo / 'core_id').write_text(f'{phys}\n', encoding='utf-8')
          (topo / 'thread_siblings_list').write_text(
              f'{sib_str}\n', encoding='utf-8'
          )

      self.assertEqual(
          hardware._detect_physical_cores(
              frozenset(range(16)), sysfs_cpu_root=sysfs
          ),
          8,
      )
      # taskset pinned to two HT siblings of the SAME physical core -> 1 physical core!
      self.assertEqual(
          hardware._detect_physical_cores(
              frozenset({0, 8}), sysfs_cpu_root=sysfs
          ),
          1,
      )
      # taskset pinned to 4 distinct physical cores -> 4 physical cores.
      self.assertEqual(
          hardware._detect_physical_cores(
              frozenset({0, 1, 2, 3}), sysfs_cpu_root=sysfs
          ),
          4,
      )

      # Virtualized guest with core_id=-1 falls back to thread_siblings_list.
      for cid in range(16):
        (sysfs / f'cpu{cid}' / 'topology' / 'core_id').write_text(
            '-1\n', encoding='utf-8'
        )
      self.assertEqual(
          hardware._detect_physical_cores(
              frozenset(range(16)), sysfs_cpu_root=sysfs
          ),
          8,
      )

      # Fallback to /proc/cpuinfo when sysfs is missing.
      cpuinfo = Path(tmpdir) / 'cpuinfo'
      blocks = []
      for phys in range(4):
        for cid in (phys, phys + 4):
          blocks.append(
              f'processor\t: {cid}\nphysical id\t: 0\ncore id\t\t: {phys}\n'
          )
      cpuinfo.write_text('\n'.join(blocks), encoding='utf-8')
      self.assertEqual(
          hardware._detect_physical_cores(
              frozenset({0, 4, 1, 5}),
              sysfs_cpu_root=Path(tmpdir) / 'nonexistent',
              cpuinfo_path=cpuinfo,
          ),
          2,
      )

  def test_cgroup_v2_and_v1_cpu_and_memory_throttling(self):
    """Detects cgroup v2/v1 CPU quotas and memory limits including ancestor walk."""
    with tempfile.TemporaryDirectory() as tmpdir:
      root = Path(tmpdir) / 'cgroup_v2'
      parent = root / 'kubepods.slice'
      leaf = parent / 'pod123.scope'
      leaf.mkdir(parents=True)
      # Parent enforces 2 CPUs and 2 GiB RAM; leaf says "max".
      (parent / 'cpu.max').write_text('200000 100000\n', encoding='utf-8')
      (parent / 'memory.max').write_text(
          f'{2 * hardware.GIB}\n', encoding='utf-8'
      )
      (parent / 'memory.current').write_text(
          f'{1536 * hardware.MIB}\n', encoding='utf-8'
      )
      (parent / 'memory.stat').write_text(
          f'anon 536870912\ninactive_file {1024 * hardware.MIB}\n',
          encoding='utf-8',
      )
      (leaf / 'cpu.max').write_text('max 100000\n', encoding='utf-8')
      (leaf / 'memory.max').write_text('max\n', encoding='utf-8')
      proc_cg = Path(tmpdir) / 'proc_cgroup_v2'
      proc_cg.write_text('0::/kubepods.slice/pod123.scope\n', encoding='utf-8')

      cpu_lim, mem_lim, mem_avail = hardware._detect_cgroup_limits(
          proc_cgroup_path=proc_cg,
          cgroup_root=root,
          host_total_ram_bytes=128 * hardware.GIB,
      )
      self.assertAlmostEqual(cpu_lim, 2.0)
      self.assertEqual(mem_lim, 2 * hardware.GIB)
      # working_set = 1536 MiB - 1024 MiB = 512 MiB -> avail = 1536 MiB
      self.assertEqual(mem_avail, 1536 * hardware.MIB)

      # Even on an 80 GiB GPU, tight 1.5 GiB available host RAM must cap batch_size!
      hw_tight = _make_hw(
          physical_cores=32,
          cgroup_cpu_limit=cpu_lim,
          total_ram_gib=2.0,
          available_ram_gib=1.5,
          cgroup_memory_limit_gib=2.0,
          gpus=(_gpu(0, 80.0, 78.0, 'H100'),),
      )
      rec_tight = hardware.recommend_runtime_config(hardware=hw_tight)
      self.assertEqual(rec_tight.backend, 'gpu')
      self.assertEqual(rec_tight.num_workers, 1)
      self.assertLessEqual(rec_tight.batch_size, 16)
      self.assertLessEqual(rec_tight.prefetch_size, 4)

      # cgroup v1 CPU & memory controllers.
      root_v1 = Path(tmpdir) / 'cgroup_v1'
      cpu_v1 = root_v1 / 'cpu,cpuacct' / 'job42'
      mem_v1 = root_v1 / 'memory' / 'job42'
      cpu_v1.mkdir(parents=True)
      mem_v1.mkdir(parents=True)
      (cpu_v1 / 'cpu.cfs_quota_us').write_text('300000\n', encoding='utf-8')
      (cpu_v1 / 'cpu.cfs_period_us').write_text('100000\n', encoding='utf-8')
      (mem_v1 / 'memory.limit_in_bytes').write_text(
          f'{4 * hardware.GIB}\n', encoding='utf-8'
      )
      (mem_v1 / 'memory.usage_in_bytes').write_text(
          f'{1 * hardware.GIB}\n', encoding='utf-8'
      )
      proc_cg_v1 = Path(tmpdir) / 'proc_cgroup_v1'
      proc_cg_v1.write_text(
          '4:cpu,cpuacct:/job42\n7:memory:/job42\n', encoding='utf-8'
      )
      c1, m1, ma1 = hardware._detect_cgroup_limits(
          proc_cgroup_path=proc_cg_v1,
          cgroup_root=root_v1,
          host_total_ram_bytes=128 * hardware.GIB,
      )
      self.assertAlmostEqual(c1, 3.0)
      self.assertEqual(m1, 4 * hardware.GIB)
      self.assertEqual(ma1, 3 * hardware.GIB)

  def test_cuda_visible_devices_jax_platforms_and_no_gpu_init(self):
    """Respects CUDA_VISIBLE_DEVICES & JAX_PLATFORMS and never calls jax.devices."""
    smi_out = (
        '0, GPU-aaaa-0000, NVIDIA RTX 4090, 24564, 23500\n'
        '1, GPU-bbbb-1111, NVIDIA RTX 4090, 24564, 200\n'
        '2, GPU-cccc-2222, NVIDIA H100, 81920, 80000'
    )
    parsed = hardware._parse_nvidia_smi_output(smi_out)
    self.assertEqual(len(parsed), 3)
    self.assertEqual([g.index for g in hardware._filter_visible_gpus(parsed, None)], [0, 1, 2])
    self.assertEqual([g.index for g in hardware._filter_visible_gpus(parsed, '2,0')], [2, 0])
    self.assertEqual([g.index for g in hardware._filter_visible_gpus(parsed, 'GPU-cccc')], [2])
    self.assertEqual([g.index for g in hardware._filter_visible_gpus(parsed, '0,-1,2')], [0])
    self.assertEqual(hardware._filter_visible_gpus(parsed, ''), ())
    self.assertEqual(hardware._filter_visible_gpus(parsed, '-1'), ())
    self.assertEqual(hardware._filter_visible_gpus(parsed, 'NoDevFiles'), ())

    # JAX_PLATFORMS parsing.
    self.assertFalse(hardware._jax_gpu_allowed_by_env({'JAX_PLATFORMS': 'cpu'}))
    self.assertFalse(hardware._jax_gpu_allowed_by_env({'JAX_PLATFORMS': '-cuda,cpu'}))
    self.assertTrue(hardware._jax_gpu_allowed_by_env({'JAX_PLATFORMS': 'cuda,cpu'}))
    self.assertTrue(hardware._jax_gpu_allowed_by_env({}))

    # When CUDA_VISIBLE_DEVICES="" or JAX_PLATFORMS=cpu, neither nvidia-smi nor jax.devices is called.
    with (
        mock.patch.object(
            hardware,
            '_probe_nvidia_smi_gpus',
            side_effect=AssertionError('nvidia-smi should not be invoked'),
        ),
        mock.patch.object(
            jax,
            'devices',
            side_effect=AssertionError('jax.devices must not be invoked'),
        ),
        mock.patch.object(
            jax,
            'local_devices',
            side_effect=AssertionError('jax.local_devices must not be invoked'),
        ),
    ):
      p1 = hardware.detect_hardware(env={'CUDA_VISIBLE_DEVICES': ''})
      self.assertEqual(p1.gpus, ())
      self.assertFalse(p1.jax_gpu_available)
      p2 = hardware.detect_hardware(env={'JAX_PLATFORMS': 'cpu'})
      self.assertEqual(p2.gpus, ())
      self.assertFalse(p2.jax_gpu_available)

    # With mocked nvidia-smi and CUDA_VISIBLE_DEVICES="2", picks GPU 2 without touching JAX.
    with (
        mock.patch.object(hardware, '_probe_nvidia_smi_gpus', return_value=parsed),
        mock.patch.object(hardware, '_jax_gpu_plugin_installed', return_value=True),
        mock.patch.object(
            jax,
            'devices',
            side_effect=AssertionError('jax.devices must not be invoked'),
        ),
    ):
      p3 = hardware.detect_hardware(env={'CUDA_VISIBLE_DEVICES': '2'})
      self.assertEqual(len(p3.gpus), 1)
      self.assertEqual(p3.gpus[0].index, 2)
      self.assertTrue(p3.has_compliant_gpu)

  def test_manual_override_precedence_and_validation(self):
    """Explicit user overrides ALWAYS win over probed hardware defaults."""
    hw_h100 = _make_hw(
        physical_cores=32,
        available_ram_gib=256.0,
        gpus=tuple(_gpu(i, 80.0, 78.0, 'H100') for i in range(4)),
    )
    rec = waymax.resolve_runtime_config(
        hardware=hw_h100,
        backend='cpu',
        num_devices=2,
        batch_size=13,
        num_workers=3,
        prefetch_size=7,
        distributed=True,
    )
    self.assertEqual(rec.backend, 'cpu')
    self.assertEqual(rec.num_devices, 2)
    self.assertEqual(rec.batch_size, 13)
    self.assertEqual(rec.batch_dims, (13,))
    self.assertEqual(rec.num_workers, 3)
    self.assertEqual(rec.prefetch_size, 7)
    self.assertTrue(rec.distributed)
    self.assertTrue(
        {'backend', 'num_devices', 'batch_size', 'num_workers', 'prefetch_size', 'distributed'}
        <= set(rec.overrides)
    )

    # DatasetConfig.auto respects explicit overrides.
    auto_cfg = _config.DatasetConfig.auto(
        path=test_utils.ROUTE_DATA_PATH,
        hardware=hw_h100,
        batch_dims=(3, 2),
        num_workers=1,
        prefetch_size=5,
        max_num_objects=32,
    )
    self.assertEqual(auto_cfg.batch_dims, (3, 2))
    self.assertEqual(auto_cfg.num_workers, 1)
    self.assertEqual(auto_cfg.prefetch_size, 5)
    self.assertEqual(auto_cfg.max_num_objects, 32)

    # DatasetConfig default preserves batch_dims=() verbatim.
    plain_cfg = _config.DatasetConfig(path=test_utils.ROUTE_DATA_PATH)
    self.assertEqual(plain_cfg.batch_dims, ())
    resolved_plain = _config.resolve_dataset_config(plain_cfg, hardware=hw_h100)
    self.assertEqual(resolved_plain.batch_dims, ())
    self.assertEqual(resolved_plain.num_workers, 16)

    # ('auto', 4) divides the flat ceiling conservatively by fixed dimensions.
    cfg_tuple_auto = _config.DatasetConfig(
        path=test_utils.ROUTE_DATA_PATH,
        batch_dims=('auto', 4),
        include_sdc_paths=True,
    )
    hw_4090 = _make_hw(
        physical_cores=16,
        available_ram_gib=128.0,
        gpus=(_gpu(0, 24.0, 23.0, 'RTX 4090'),),
    )
    resolved_tuple = _config.resolve_dataset_config(
        cfg_tuple_auto, hardware=hw_4090
    )
    self.assertEqual(resolved_tuple.batch_dims, (128, 4))

    # Validation errors on invalid inputs.
    with self.assertRaises(ValueError):
      _config.DatasetConfig(path='x', batch_dims='invalid')
    with self.assertRaises(ValueError):
      _config.DatasetConfig(path='x', batch_dims=('auto', 'auto'))
    with self.assertRaises(ValueError):
      _config.DatasetConfig(path='x', num_workers=-2)
    with self.assertRaises(ValueError):
      _config.DatasetConfig(path='x', num_workers=True)  # type: ignore[arg-type]
    with self.assertRaises(ValueError):
      hardware.recommend_runtime_config(hardware=hw_4090, backend='invalid')
    with self.assertRaises(ValueError):
      hardware.recommend_runtime_config(
          hardware=hw_4090, batch_dims=(8, 4), batch_size=16
      )

  def test_dataloader_and_rollout_zero_numerical_invariance(self):
    """Auto vs manual num_workers/prefetch_size produce 0.0-diff states and rollouts."""
    base_kwargs = {
        'path': test_utils.ROUTE_DATA_PATH,
        'data_format': _config.DataFormat.TFRECORD,
        'max_num_objects': 32,
        'include_sdc_paths': True,
        'num_paths': test_utils.ROUTE_NUM_PATHS,
        'num_points_per_path': test_utils.ROUTE_NUM_POINTS_PER_PATH,
        'batch_dims': (4,),
        'repeat': 1,
    }
    ref_batches = list(
        womd_dataloader.simulator_state_generator(
            _config.DatasetConfig(**base_kwargs, num_workers=1, prefetch_size=1)
        )
    )
    auto_batches = list(
        womd_dataloader.simulator_state_generator(
            _config.DatasetConfig(
                **base_kwargs, num_workers='auto', prefetch_size='auto'
            )
        )
    )
    kw_override_batches = list(
        womd_dataloader.simulator_state_generator(
            _config.DatasetConfig(**base_kwargs),
            num_workers=4,
            prefetch_size=2,
        )
    )
    factory_batches = list(
        womd_dataloader.simulator_state_generator(
            _config.DatasetConfig.auto(**base_kwargs)
        )
    )
    self.assertEqual(len(ref_batches), 5)
    for variant in (auto_batches, kw_override_batches, factory_batches):
      self.assertEqual(len(variant), len(ref_batches))
      for a, b in zip(ref_batches, variant, strict=True):
        identical = jax.tree_util.tree_all(
            jax.tree_util.tree_map(
                lambda x, y: bool(np.array_equal(np.asarray(x), np.asarray(y))),
                a,
                b,
            )
        )
        self.assertTrue(identical)

    # Verify batch_dims='auto' resolves via hardware probe and matches explicit batch_dims.
    hw_cpu_4 = _make_hw(
        physical_cores=8,
        available_ram_gib=64.0,
        gpus=(),
        jax_gpu_available=False,
    )
    with mock.patch.object(hardware, 'detect_hardware', return_value=hw_cpu_4):
      cfg_auto_dims = _config.DatasetConfig(
          path=test_utils.ROUTE_DATA_PATH,
          data_format=_config.DataFormat.TFRECORD,
          max_num_objects=32,
          include_sdc_paths=True,
          num_paths=test_utils.ROUTE_NUM_PATHS,
          num_points_per_path=test_utils.ROUTE_NUM_POINTS_PER_PATH,
          batch_dims='auto',
          repeat=1,
      )
      auto_dim_state = next(
          womd_dataloader.simulator_state_generator(cfg_auto_dims)
      )
    self.assertEqual(auto_dim_state.batch_dims, (4,))
    self.assertTrue(
        jax.tree_util.tree_all(
            jax.tree_util.tree_map(
                lambda x, y: bool(np.array_equal(np.asarray(x), np.asarray(y))),
                ref_batches[0],
                auto_dim_state,
            )
        )
    )

    # Verify tf_examples_dataset passes explicit num_workers/prefetch_size verbatim.
    ds_manual = dataloader_utils.tf_examples_dataset(
        path=test_utils.ROUTE_DATA_PATH,
        data_format=_config.DataFormat.TFRECORD,
        preprocess_fn=lambda b: {'raw': np.array([len(b)], dtype=np.int32)},
        num_workers=1,
        prefetch_size=3,
    )
    self.assertEqual(ds_manual._num_workers, 1)
    self.assertEqual(ds_manual._prefetch_size, 3)

    # Verify 10-step rollout produces 0.0 difference between ref and auto batches.
    sim_env = env.PlanningAgentEnvironment(
        dynamics_model=dynamics.InvertibleBicycleModel(normalize_actions=False),
        config=_config.EnvironmentConfig(max_num_objects=32),
    )
    act = datatypes.Action(
        data=jnp.broadcast_to(jnp.array([0.5, 0.02], jnp.float32), (4, 2)),
        valid=jnp.ones((4, 1), jnp.bool_),
    )
    s_ref = sim_env.reset(ref_batches[0])
    s_auto = sim_env.reset(auto_batches[0])
    for _ in range(10):
      s_ref = sim_env.step(s_ref, act)
      s_auto = sim_env.step(s_auto, act)
    self.assertEqual(
        float(
            jnp.max(
                jnp.abs(s_ref.sim_trajectory.xy - s_auto.sim_trajectory.xy)
            )
        ),
        0.0,
    )
    m_ref = sim_env.metrics(s_ref)
    m_auto = sim_env.metrics(s_auto)
    for k in m_ref:
      self.assertEqual(
          float(jnp.max(jnp.abs(m_ref[k].value - m_auto[k].value))), 0.0
      )

  def test_cgroup_unreadable_ancestor_dir_does_not_crash(self):
    """Unreadable (chmod 000) intermediate cgroup directories never raise."""
    with tempfile.TemporaryDirectory() as tmpdir:
      root = Path(tmpdir) / 'cgroup_v2'
      restricted = root / 'restricted.slice'
      leaf = restricted / 'leaf.scope'
      leaf.mkdir(parents=True)
      (root / 'cpu.max').write_text('400000 100000\n', encoding='utf-8')
      proc_cg = Path(tmpdir) / 'proc_cgroup'
      proc_cg.write_text('0::/restricted.slice/leaf.scope\n', encoding='utf-8')
      restricted.chmod(0o000)
      try:
        dirs = hardware._ancestor_dirs(root, '/restricted.slice/leaf.scope')
        self.assertIn(root, dirs)
        cpu_lim, mem_lim, mem_avail = hardware._detect_cgroup_limits(
            proc_cgroup_path=proc_cg,
            cgroup_root=root,
        )
        self.assertAlmostEqual(cpu_lim, 4.0)
        self.assertIsNone(mem_lim)
        self.assertIsNone(mem_avail)
      finally:
        restricted.chmod(0o700)

    # Also verify explicit PermissionError from Path.is_dir() is caught even if
    # running as root (where chmod 000 remains traversable).
    with mock.patch.object(Path, 'is_dir', side_effect=PermissionError('denied')):
      self.assertEqual(hardware._ancestor_dirs(Path('/sys/fs/cgroup'), '/a/b'), [])

  def test_nvidia_smi_non_finite_vram_ignored(self):
    """Non-finite VRAM values (nan/inf/-inf) are skipped cleanly."""
    sample = (
        '0, GPU-a, RTX 4090, nan, 1000\n'
        '1, GPU-b, RTX 4090, 24576, inf\n'
        '2, GPU-c, RTX 4090, -inf, 100\n'
        '3, GPU-d, RTX 4090, 24576, -nan\n'
        '4, GPU-e, RTX 4090, 24576, 20000\n'
    )
    gpus = hardware._parse_nvidia_smi_output(sample)
    self.assertEqual(len(gpus), 1)
    self.assertEqual(gpus[0].index, 4)
    self.assertEqual(gpus[0].total_vram_bytes, 24576 * hardware.MIB)
    self.assertEqual(gpus[0].free_vram_bytes, 20000 * hardware.MIB)

  def test_batch_dims_validation_consistency(self):
    """Consistent ValueError checks for None, (None,), and batch_dims=() conflicts."""
    hw = _make_hw(gpus=(_gpu(0, 24.0, 23.0, 'RTX 4090'),))

    for bad in (None, (None,), (2, None), b'auto', 123):
      with self.assertRaises(ValueError):
        _config.DatasetConfig(path='x', batch_dims=bad)  # type: ignore[arg-type]
      with self.assertRaises(ValueError):
        hardware.resolve_batch_dims(bad, hardware=hw)  # type: ignore[arg-type]

    for bad_seq in ((None,), (2, None), b'auto', 123):
      with self.assertRaises(ValueError):
        hardware.recommend_runtime_config(
            hardware=hw, batch_dims=bad_seq  # type: ignore[arg-type]
        )

    # Empty batch_dims=() implies unbatched (effective batch_size=1), so
    # explicit batch_size != 1 must raise ValueError.
    with self.assertRaises(ValueError):
      hardware.recommend_runtime_config(
          hardware=hw, batch_dims=(), batch_size=8
      )
    rec_unbatched = hardware.recommend_runtime_config(
        hardware=hw, batch_dims=(), batch_size=1
    )
    self.assertEqual(rec_unbatched.batch_dims, ())
    self.assertEqual(rec_unbatched.batch_size, 1)

  def test_env_respected_on_current_cpu_test_harness(self):
    """detect_hardware() respects CPU-forced env and works under ambient env."""
    with mock.patch.dict(
        os.environ, {'CUDA_VISIBLE_DEVICES': '', 'JAX_PLATFORMS': 'cpu'}
    ):
      hw_cpu = hardware.detect_hardware()
      self.assertGreaterEqual(hw_cpu.physical_cores, 1)
      self.assertGreaterEqual(hw_cpu.logical_cpus, hw_cpu.physical_cores)
      self.assertGreater(hw_cpu.total_ram_bytes, 0)
      self.assertGreater(hw_cpu.available_ram_bytes, 0)
      self.assertEqual(hw_cpu.gpus, ())
      self.assertFalse(hw_cpu.has_compliant_gpu)
      self.assertEqual(hw_cpu.preferred_backend, 'cpu')

    # Ambient environment check (does not require JAX_PLATFORMS=cpu to be set).
    hw_live = hardware.detect_hardware()
    self.assertGreaterEqual(hw_live.physical_cores, 1)
    self.assertGreaterEqual(hw_live.logical_cpus, hw_live.physical_cores)
    self.assertGreater(hw_live.total_ram_bytes, 0)
    self.assertGreater(hw_live.available_ram_bytes, 0)
    self.assertIn(hw_live.preferred_backend, ('cpu', 'gpu'))
    if os.environ.get('JAX_PLATFORMS', '').strip().lower() == 'cpu':
      self.assertEqual(hw_live.gpus, ())
      self.assertEqual(hw_live.preferred_backend, 'cpu')

  def test_gpu_batch_alignment_and_zero_xla_backend_init(self):
    """Every GPU batch_size >= 8 is a multiple of 8 and probing never inits XLA."""
    import subprocess
    import sys

    for prealloc in (False, True):
      prev_bs = 0
      for vram_gib in (2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 24.0, 48.0, 80.0):
        hw = _make_hw(
            physical_cores=16,
            available_ram_gib=256.0,
            gpus=(_gpu(0, vram_gib, max(1.6, vram_gib - 0.5)),),
            xla_preallocate=prealloc,
        )
        rec = hardware.recommend_runtime_config(hardware=hw)
        self.assertEqual(rec.backend, 'gpu')
        if rec.batch_size >= 8:
          self.assertEqual(
              rec.batch_size % 8, 0, msg=f'vram={vram_gib} prealloc={prealloc}'
          )
        self.assertLessEqual(rec.batch_size, hardware._MAX_AUTO_GPU_BATCH_SIZE)
        self.assertGreaterEqual(rec.batch_size, prev_bs)
        prev_bs = rec.batch_size

    # Fresh subprocess check: importing waymax.hardware & probing initializes ZERO XLA backends.
    code = (
        'import waymax.hardware as h; '
        'p = h.detect_hardware(); '
        'h.recommend_runtime_config(hardware=p); '
        'import jax._src.xla_bridge as xb; '
        'assert list(xb._backends) == [], f"XLA initialized: {list(xb._backends)}"'
    )
    proc = subprocess.run(
        [sys.executable, '-c', code],
        capture_output=True,
        text=True,
        check=False,
    )
    self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

  def test_hardware_import_and_probe_zero_jax_import(self):
    """Importing waymax / waymax.hardware and probing must NOT import jax."""
    import subprocess
    import sys

    code = (
        'import sys; '
        'import waymax; '
        'import waymax.hardware; '
        'p = waymax.hardware.detect_hardware(); '
        'rec = waymax.hardware.recommend_runtime_config(hardware=p); '
        'assert "jax" not in sys.modules, f"jax imported: {[m for m in sys.modules if m.startswith(\'jax\')]}"; '
        'assert "waymax.dataloader" not in sys.modules, "waymax.dataloader eagerly imported"; '
        'assert set(waymax.__all__).issubset(dir(waymax)); '
        'assert rec.num_workers >= 1; '
        'print(f"OK c_accel={p.c_accelerator_available}")'
    )
    env_vars = {
        **os.environ,
        'CUDA_VISIBLE_DEVICES': '',
        'JAX_PLATFORMS': 'cpu',
    }
    proc = subprocess.run(
        [sys.executable, '-c', code],
        env=env_vars,
        capture_output=True,
        text=True,
        check=False,
    )
    self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
    self.assertIn('OK c_accel=', proc.stdout)

    # Also verify _has_c_accelerator respects sys.modules and zero-import disk fallback.
    fake_pw = mock.Mock(HAS_C_ACCELERATOR=False)
    with mock.patch.dict(sys.modules, {'waymax.dataloader.proto_wire': fake_pw}):
      self.assertFalse(hardware._has_c_accelerator())
    fake_pw.HAS_C_ACCELERATOR = True
    with mock.patch.dict(sys.modules, {'waymax.dataloader.proto_wire': fake_pw}):
      self.assertTrue(hardware._has_c_accelerator())
    with mock.patch.dict(
        sys.modules,
        {
            'waymax.dataloader.proto_wire': None,
            'waymax.dataloader._proto_wire_c': None,
        },
    ):
      # Explicit None entry for _proto_wire_c signals unavailable C extension.
      sys.modules.pop('waymax.dataloader.proto_wire', None)
      self.assertFalse(hardware._has_c_accelerator())
      # Popping both entries exercises the pure filesystem EXTENSION_SUFFIXES check.
      sys.modules.pop('waymax.dataloader._proto_wire_c', None)
      with mock.patch.object(Path, 'is_file', return_value=False):
        self.assertFalse(hardware._has_c_accelerator())
      with mock.patch.object(Path, 'is_file', return_value=True):
        self.assertTrue(hardware._has_c_accelerator())

  def test_native_cpu_eval_accelerator_scaling_ram_caps_and_disable_env(self):
    """Native C++ CPU engine scales multi-core default batch_size safely up to 64."""
    for cores, expected_bs in (
        (1, 1),
        (2, 2),
        (4, 4),
        (8, 8),
        (16, 16),
        (32, 32),
        (64, 64),
        (72, 64),
    ):
      hw = _make_hw(
          logical_cpus=cores * 2,
          physical_cores=cores,
          available_ram_gib=128.0,
          gpus=(),
          jax_gpu_available=False,
          cpu_eval_accelerator_available=True,
      )
      rec = hardware.recommend_runtime_config(hardware=hw)
      self.assertEqual(rec.backend, 'cpu')
      self.assertEqual(rec.batch_size, expected_bs, msg=f'cores={cores}')
      self.assertEqual(rec.batch_dims, (expected_bs,))

    # Tight cgroup RAM caps native CPU batch_size cleanly to prevent OOM.
    hw_tight = _make_hw(
        physical_cores=64,
        total_ram_gib=2.0,
        available_ram_gib=1.5,
        cgroup_memory_limit_gib=2.0,
        gpus=(),
        jax_gpu_available=False,
        cpu_eval_accelerator_available=True,
    )
    rec_tight = hardware.recommend_runtime_config(hardware=hw_tight)
    self.assertLessEqual(rec_tight.batch_size, 16)

    # Manual batch_size override always wins over native CPU scaling.
    hw_64 = _make_hw(
        physical_cores=64,
        available_ram_gib=128.0,
        gpus=(),
        jax_gpu_available=False,
        cpu_eval_accelerator_available=True,
    )
    rec_man = hardware.recommend_runtime_config(hardware=hw_64, batch_size=7)
    self.assertEqual(rec_man.batch_size, 7)
    self.assertIn('batch_size', rec_man.overrides)

    # WAYMAX_DISABLE_CPU_KERNELS disables cpu_eval_accelerator_available & cache-separates.
    p_dis = hardware.detect_hardware(
        env={'CUDA_VISIBLE_DEVICES': '', 'WAYMAX_DISABLE_CPU_KERNELS': '1'},
        use_cache=True,
    )
    self.assertFalse(p_dis.cpu_eval_accelerator_available)
    self.assertLessEqual(
        hardware.recommend_runtime_config(hardware=p_dis).batch_size, 16
    )

  def test_floor_power_of_2_non_finite_returns_min_val(self):
    """_floor_power_of_2 handles nan, +inf, and -inf cleanly without crashing."""
    for min_val in (1, 4):
      for bad in (float('nan'), float('inf'), float('-inf')):
        self.assertEqual(
            hardware._floor_power_of_2(bad, min_val=min_val), min_val
        )
        self.assertEqual(
            hardware._align_batch_size(bad, min_val=min_val), min_val
        )
    self.assertEqual(hardware._floor_power_of_2(0.5, min_val=4), 4)
    self.assertEqual(hardware._floor_power_of_2(10.0, min_val=1), 8)
    self.assertEqual(hardware._floor_power_of_2(1024.0, max_val=512), 512)


if __name__ == '__main__':
  unittest.main()
