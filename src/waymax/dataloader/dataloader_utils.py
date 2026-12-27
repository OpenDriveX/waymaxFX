# Copyright 2023 The Waymax Authors.
# Modifications Copyright 2026 waymaxFX Contributors.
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

"""Util functions for general dataloading (zero-TensorFlow)."""

from __future__ import annotations

import contextlib
import contextvars
import functools
import math
import os
import queue
import random
import threading
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import jax
import numpy as np

from waymax import config as _config
from waymax import hardware as _hardware
from waymax import mode as _mode
from waymax.dataloader import _pinned_host, tfrecord

AUTOTUNE = -1


@functools.lru_cache(maxsize=32)
def _cached_postprocess_jit(postprocess_fn: Callable):
  return _mode.mode_aware_jit(postprocess_fn)


@functools.lru_cache(maxsize=16)
def _cached_distributed_postprocess(
    postprocess_fn: Callable, devices: tuple[jax.Device, ...]
):
  mesh = jax.make_mesh(
      (len(devices),),
      ('batch',),
      axis_types=(jax.sharding.AxisType.Auto,),
      devices=devices,
  )
  sharding = jax.sharding.NamedSharding(
      mesh, jax.sharding.PartitionSpec('batch')
  )
  fn = _mode.mode_aware_jit(
      jax.vmap(postprocess_fn),
      in_shardings=sharding,
      out_shardings=sharding,
  )
  return fn, sharding


def generate_sharded_filenames(path: str) -> Sequence[str]:
  """Returns the filenames of individual sharded files.

  A sharded file is a set of files of the format filename-XXXXX-of-YYYYY,
  where XXXXX is a placeholder for the index of the shard, and YYYYY is the
  total number of shards. These files are collectively referred to by a
  sharded path filename@YYYYY.
  """
  if '@' not in os.path.basename(path):
    return [path]
  base_name, num_shards = path.rsplit('@', 1)
  num_shards = int(num_shards)
  shard_width = max(5, int(math.log10(num_shards) + 1))
  format_str = base_name + '-%0' + str(shard_width) + 'd-of-%05d'
  return [format_str % (i, num_shards) for i in range(num_shards)]


def tf_examples_dataset(
    path: str | Sequence[str],
    data_format: _config.DataFormat,
    preprocess_fn: Callable[[bytes], dict[str, np.ndarray]],
    shuffle_seed: int | None = None,
    shuffle_buffer_size: int = 100,
    repeat: int | None = None,
    batch_dims: Sequence[int | str] | str = (),
    num_shards: int = 1,
    deterministic: bool = True,
    drop_remainder: bool = True,
    tf_data_service_address: str | None = None,
    batch_by_scenario: bool = True,
    num_workers: int | str | None = None,
    prefetch_size: int | str | None = None,
) -> tfrecord.ExamplesDataset:
  """Returns a lightweight dataset of Open Motion dataset TFExamples."""
  del deterministic, num_shards
  if data_format != _config.DataFormat.TFRECORD:
    raise ValueError(f'Data format {data_format} is not supported.')
  if tf_data_service_address is not None:
    raise ValueError(
        'tf_data_service_address is not supported in zero-TensorFlow waymaxFX.'
    )

  if isinstance(path, (str, os.PathLike)):
    raw_path = os.fspath(path)
    if '@' in os.path.basename(raw_path):
      files_to_load = list(generate_sharded_filenames(raw_path))
    else:
      files_to_load = [raw_path]
  else:
    files_to_load = [os.fspath(p) for p in path]
  if shuffle_seed is not None:
    rng = random.Random(shuffle_seed)
    rng.shuffle(files_to_load)

  # Split files across multiple processes for distributed training/eval.
  proc_count = jax.process_count()
  proc_index = jax.process_index()
  if proc_count > 1:
    files_to_load = files_to_load[proc_index::proc_count]

  local_seed = None
  if shuffle_seed is not None:
    folded_key = jax.random.fold_in(jax.random.key(shuffle_seed), proc_index)
    local_seed = int(jax.random.key_data(folded_key).ravel()[0])

  resolved_batch_dims = _hardware.resolve_batch_dims(
      batch_dims, use_cache=True
  )
  resolved_workers = _hardware.resolve_num_workers(
      num_workers, use_cache=True
  )
  resolved_prefetch = _hardware.resolve_prefetch_size(
      prefetch_size,
      batch_dims=resolved_batch_dims,
      use_cache=True,
  )
  return tfrecord.ExamplesDataset(
      files=files_to_load,
      preprocess_fn=preprocess_fn,
      shuffle_seed=local_seed,
      shuffle_buffer_size=shuffle_buffer_size,
      repeat=repeat,
      batch_dims=resolved_batch_dims,
      drop_remainder=drop_remainder,
      batch_by_scenario=batch_by_scenario,
      num_workers=resolved_workers,
      prefetch_size=resolved_prefetch,
  )


def get_data_generator[T](
    config: _config.DatasetConfig,
    preprocess_fn: Callable[[bytes], dict[str, np.ndarray]] | None,
    postprocess_fn: Callable[[dict[str, jax.Array]], T] | None = None,
    *,
    num_workers: int | str | None = None,
    prefetch_size: int | str | None = None,
) -> Iterator[T]:
  """Iterator that yields the desired object returned by postprocess_fn."""
  batch_dims = _hardware.resolve_batch_dims(
      config.batch_dims,
      distributed=config.distributed,
      max_num_objects=config.max_num_objects,
      max_num_rg_points=config.max_num_rg_points,
      include_sdc_paths=config.include_sdc_paths,
      num_paths=config.num_paths,
      num_points_per_path=config.num_points_per_path,
      use_cache=True,
  )
  if config.distributed:
    batch_dims = (jax.local_device_count(),) + batch_dims

  if preprocess_fn is None:
    raise ValueError('preprocess_fn must be provided.')

  eff_num_workers = (
      config.num_workers if num_workers is None else num_workers
  )
  eff_prefetch_size = (
      config.prefetch_size if prefetch_size is None else prefetch_size
  )
  scenario_host_bytes = _hardware.estimate_scenario_host_bytes(
      max_num_objects=config.max_num_objects,
      max_num_rg_points=config.max_num_rg_points,
      include_sdc_paths=config.include_sdc_paths,
      num_paths=config.num_paths,
      num_points_per_path=config.num_points_per_path,
  )
  resolved_prefetch = _hardware.resolve_prefetch_size(
      eff_prefetch_size,
      batch_dims=batch_dims,
      scenario_host_bytes=scenario_host_bytes,
      use_cache=True,
  )
  # When streaming large pinned host slabs to a discrete CUDA GPU, bound the
  # host-side decoded queue so total in-flight slab triples stay within the
  # pinned memory budget (avoiding repeated cudaHostRegister cold-pin storms
  # and unpinned >40 MiB fallbacks at large batch sizes like B=256/512 while
  # keeping full double/triple-buffered CPU-decode / PCIe-DMA overlap).
  effective_dataset_prefetch = resolved_prefetch
  if (
      postprocess_fn is not None
      and getattr(postprocess_fn, '_direct_assembler', False)
      and not config.distributed
      and batch_dims
      and _pinned_host.is_cuda_gpu_active(jax.devices())
  ):
    est_batch_bytes = math.prod(batch_dims) * scenario_host_bytes
    pin_budget = _pinned_host._compute_budget_bytes()
    if pin_budget > 0 and est_batch_bytes > 64 * 1024 * 1024:
      max_triples = max(2, int(pin_budget // est_batch_bytes))
      # 1 triple in H2D + 1 decoding in producer -> queue holds at most max_triples - 2
      effective_dataset_prefetch = max(
          1, min(resolved_prefetch, max_triples - 2, 2)
      )

  dataset = tf_examples_dataset(
      path=config.path,
      data_format=config.data_format,
      preprocess_fn=preprocess_fn,
      shuffle_seed=config.shuffle_seed,
      shuffle_buffer_size=config.shuffle_buffer_size,
      repeat=config.repeat,
      batch_dims=batch_dims,
      num_shards=config.num_shards,
      deterministic=config.deterministic,
      drop_remainder=config.drop_remainder,
      tf_data_service_address=config.tf_data_service_address,
      batch_by_scenario=config.batch_by_scenario,
      num_workers=eff_num_workers,
      prefetch_size=effective_dataset_prefetch,
  )

  if postprocess_fn is None:
    yield from dataset.as_numpy_iterator()  # type: ignore[misc]
  else:
    is_direct_assembler = bool(
        getattr(postprocess_fn, '_direct_assembler', False)
    )
    if is_direct_assembler:
      devices_opt = tuple(jax.local_devices()) if config.distributed else None

      def _run_postprocess(ex):
        return postprocess_fn(ex, distributed_devices=devices_opt)  # type: ignore[call-arg]

    elif config.distributed:
      devices = tuple(jax.local_devices())
      try:
        postprocess_jit, sharding = _cached_distributed_postprocess(
            postprocess_fn, devices
        )
      except TypeError:
        mesh = jax.make_mesh(
            (len(devices),),
            ('batch',),
            axis_types=(jax.sharding.AxisType.Auto,),
            devices=devices,
        )
        sharding = jax.sharding.NamedSharding(
            mesh, jax.sharding.PartitionSpec('batch')
        )
        postprocess_jit = _mode.mode_aware_jit(
            jax.vmap(postprocess_fn),
            in_shardings=sharding,
            out_shardings=sharding,
        )

      def _run_postprocess(ex):
        sharded = jax.device_put(ex, sharding)
        return postprocess_jit(sharded), sharded

    else:
      try:
        postprocess_jit = _cached_postprocess_jit(postprocess_fn)
      except TypeError:
        postprocess_jit = _mode.mode_aware_jit(postprocess_fn)

      def _run_postprocess(ex):
        return postprocess_jit(ex), None

    use_async_postprocess = bool(getattr(postprocess_fn, '_mode_invariant', False))
    active_devices = jax.devices()
    is_discrete_accelerator = (
        bool(active_devices) and active_devices[0].platform in ('gpu', 'tpu')
    )
    if not use_async_postprocess or not is_discrete_accelerator:
      # On CPU and unified-memory non-GPU/TPU backends (e.g. Metal):
      # (1) zero-copy arrays directly alias their host buffers, so host buffer
      # recycling must be skipped to preserve batch immutability; (2) there is
      # no separate discrete H2D DMA transfer to overlap with compute, so
      # synchronous assembly avoids extra thread contention with C99 decoding.
      src_iter_plain = dataset.as_numpy_iterator()
      try:
        for ex in src_iter_plain:
          out, _ = _run_postprocess(ex)
          yield out
      finally:
        if hasattr(src_iter_plain, 'close'):
          src_iter_plain.close()
      return

    # On accelerators (GPU/TPU), reuse pre-faulted host NumPy batch buffers
    # safely once H2D transfer completes, and lazily overlap H2D + postprocess
    # with downstream accelerator compute after the first batch.
    recycle_pool: queue.SimpleQueue[Any] = queue.SimpleQueue()
    dataset._recycle_pool = recycle_pool
    max_pooled = max(4, dataset._prefetch_size + 4)

    def _release_raw_to_global_pool(raw_dsts: Any) -> None:
      if isinstance(raw_dsts, tuple) and len(raw_dsts) == 2:
        _pinned_host.release_pinned_slabs(raw_dsts[1])

    def _recycle(raw_dsts: Any) -> None:
      if raw_dsts is None:
        return
      if recycle_pool.qsize() < max_pooled:
        recycle_pool.put(raw_dsts)
      else:
        _release_raw_to_global_pool(raw_dsts)

    def _sync_and_recycle(
        prev_out: Any, prev_sync: Any, prev_raw: Any
    ) -> None:
      if prev_raw is None:
        return
      if prev_sync is not None:
        # prev_sync covers all host-to-device transfer handles; waiting only on
        # H2D decouples buffer recycling from downstream compute kernels.
        jax.block_until_ready(prev_sync)
      else:
        jax.block_until_ready(prev_out)
      _recycle(prev_raw)

    src_iter = dataset._iter_with_recycle()
    worker: threading.Thread | None = None
    first_raw_pending = False
    out0: Any = None
    sync0: Any = None
    raw0: Any = None
    try:
      try:
        ex0, raw0 = next(src_iter)
      except StopIteration:
        return
      out0, sync0 = _run_postprocess(ex0)
      first_raw_pending = raw0 is not None
      yield out0

      # Only start background H2D/postprocess prefetch once consumer requests
      # a second batch, avoiding extra work on single-batch next(gen) calls.
      out_q: queue.Queue[Any] = queue.Queue(maxsize=2)
      stop_event = threading.Event()
      sentinel = object()
      ctx = contextvars.copy_context()

      def _put_or_stop(obj: Any) -> bool:
        while not stop_event.is_set():
          try:
            out_q.put(obj, timeout=0.05)
            return True
          except queue.Full:
            continue
        return False

      def _device_prefetch_worker() -> None:
        prev_out: Any = out0
        prev_sync: Any = sync0
        prev_raw: Any = raw0
        try:
          for ex, raw_dsts in src_iter:
            if stop_event.is_set():
              _recycle(raw_dsts)
              break
            try:
              res, sync_h = _run_postprocess(ex)
            except BaseException:
              _recycle(raw_dsts)
              raise
            old_out, old_sync, old_raw = prev_out, prev_sync, prev_raw
            prev_out, prev_sync, prev_raw = res, sync_h, raw_dsts
            _sync_and_recycle(old_out, old_sync, old_raw)
            if not _put_or_stop(res):
              break
        except BaseException as exc:  # noqa: BLE001 - propagate worker errors to consumer
          _put_or_stop(exc)
        finally:
          try:
            # Always await the last in-flight H2D before releasing pinned slabs.
            with contextlib.suppress(Exception):
              _sync_and_recycle(prev_out, prev_sync, prev_raw)
          finally:
            if hasattr(src_iter, 'close'):
              src_iter.close()
            _put_or_stop(sentinel)

      worker = threading.Thread(
          target=ctx.run, args=(_device_prefetch_worker,), daemon=True
      )
      first_raw_pending = False
      worker.start()
      try:
        while True:
          item = out_q.get()
          if item is sentinel:
            break
          if isinstance(item, BaseException):
            raise item
          yield item
      finally:
        stop_event.set()
        while worker.is_alive():
          while not out_q.empty():
            try:
              out_q.get_nowait()
            except queue.Empty:
              break
          worker.join(timeout=0.05)
        while not out_q.empty():
          try:
            out_q.get_nowait()
          except queue.Empty:
            break
    finally:
      if first_raw_pending and raw0 is not None:
        # Single-batch generator closed before starting worker: await H2D of
        # batch 0 before returning pinned slabs to the global pool.
        _sync_and_recycle(out0, sync0, raw0)
      if (worker is None or not worker.is_alive()) and hasattr(src_iter, 'close'):
        src_iter.close()
      while not recycle_pool.empty():
        try:
          _release_raw_to_global_pool(recycle_pool.get_nowait())
        except queue.Empty:
          break
