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
from waymax import mode as _mode
from waymax.dataloader import proto_wire, tfrecord

AUTOTUNE = -1


@functools.lru_cache(maxsize=32)
def _cached_postprocess_jit(postprocess_fn: Callable):
  return _mode.mode_aware_jit(postprocess_fn)


@functools.lru_cache(maxsize=16)
def _cached_distributed_postprocess(
    postprocess_fn: Callable, devices: tuple[jax.Device, ...]
):
  mesh = jax.sharding.Mesh(np.array(devices), ('batch',))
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
  base_name, num_shards = path.split('@')
  num_shards = int(num_shards)
  shard_width = max(5, int(math.log10(num_shards) + 1))
  format_str = base_name + '-%0' + str(shard_width) + 'd-of-%05d'
  return [format_str % (i, num_shards) for i in range(num_shards)]


def tf_examples_dataset(
    path: str,
    data_format: _config.DataFormat,
    preprocess_fn: Callable[[bytes], dict[str, np.ndarray]],
    shuffle_seed: int | None = None,
    shuffle_buffer_size: int = 100,
    repeat: int | None = None,
    batch_dims: Sequence[int] = (),
    num_shards: int = 1,
    deterministic: bool = True,
    drop_remainder: bool = True,
    tf_data_service_address: str | None = None,
    batch_by_scenario: bool = True,
) -> tfrecord.ExamplesDataset:
  """Returns a lightweight dataset of Open Motion dataset TFExamples."""
  del deterministic
  if data_format != _config.DataFormat.TFRECORD:
    raise ValueError(f'Data format {data_format} is not supported.')
  if tf_data_service_address is not None:
    raise ValueError(
        'tf_data_service_address is not supported in zero-TensorFlow waymaxFX.'
    )

  files_to_load = [path]
  if '@' in os.path.basename(path):
    files_to_load = list(generate_sharded_filenames(path))
  if shuffle_seed:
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

  cpu_cnt = os.cpu_count() or 4
  default_workers = (
      min(16, max(4, cpu_cnt // 2)) if proto_wire.HAS_C_ACCELERATOR else 1
  )
  return tfrecord.ExamplesDataset(
      files=files_to_load,
      preprocess_fn=preprocess_fn,
      shuffle_seed=local_seed,
      shuffle_buffer_size=shuffle_buffer_size,
      repeat=repeat,
      batch_dims=batch_dims,
      drop_remainder=drop_remainder,
      batch_by_scenario=batch_by_scenario,
      num_workers=max(default_workers, min(num_shards, 16)),
  )


def get_data_generator[T](
    config: _config.DatasetConfig,
    preprocess_fn: Callable[[bytes], dict[str, np.ndarray]] | None,
    postprocess_fn: Callable[[dict[str, jax.Array]], T] | None = None,
) -> Iterator[T]:
  """Iterator that yields the desired object returned by postprocess_fn."""
  batch_dims = config.batch_dims
  if config.distributed:
    batch_dims = (jax.local_device_count(),) + batch_dims

  if preprocess_fn is None:
    raise ValueError('preprocess_fn must be provided.')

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
  )

  if postprocess_fn is None:
    yield from dataset.as_numpy_iterator()  # type: ignore[misc]
  else:
    if config.distributed:
      devices = tuple(jax.local_devices())
      try:
        postprocess_jit, sharding = _cached_distributed_postprocess(
            postprocess_fn, devices
        )
      except TypeError:
        mesh = jax.sharding.Mesh(np.array(devices), ('batch',))
        sharding = jax.sharding.NamedSharding(
            mesh, jax.sharding.PartitionSpec('batch')
        )
        postprocess_jit = _mode.mode_aware_jit(
            jax.vmap(postprocess_fn),
            in_shardings=sharding,
            out_shardings=sharding,
        )

      def _run_postprocess(ex):
        return postprocess_jit(jax.device_put(ex, sharding))

    else:
      try:
        postprocess_jit = _cached_postprocess_jit(postprocess_fn)
      except TypeError:
        postprocess_jit = _mode.mode_aware_jit(postprocess_fn)

      def _run_postprocess(ex):
        return postprocess_jit(ex)

    # Reuse pre-faulted host NumPy batch buffers safely once JAX has completed
    # transferring/converting them, and lazily overlap H2D + postprocess_jit
    # with downstream accelerator compute after the first batch.
    recycle_pool: queue.SimpleQueue[list[np.ndarray]] = queue.SimpleQueue()
    dataset._recycle_pool = recycle_pool
    max_pooled = 6

    def _recycle(raw_dsts: list[np.ndarray] | None) -> None:
      if raw_dsts is not None and recycle_pool.qsize() < max_pooled:
        recycle_pool.put(raw_dsts)

    src_iter = dataset._iter_with_recycle()
    use_async_postprocess = bool(getattr(postprocess_fn, '_mode_invariant', False))
    worker: threading.Thread | None = None
    try:
      if not use_async_postprocess:
        prev_out: Any = None
        prev_raw: list[np.ndarray] | None = None
        for ex, raw_dsts in src_iter:
          out = _run_postprocess(ex)
          if prev_raw is not None:
            jax.block_until_ready(prev_out)
            _recycle(prev_raw)
          prev_out = out
          prev_raw = raw_dsts
          yield out
        if prev_raw is not None:
          jax.block_until_ready(prev_out)
          _recycle(prev_raw)
        return

      try:
        ex0, raw0 = next(src_iter)
      except StopIteration:
        return
      out0 = _run_postprocess(ex0)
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
        prev_raw: list[np.ndarray] | None = raw0
        try:
          for ex, raw_dsts in src_iter:
            if stop_event.is_set():
              break
            res = _run_postprocess(ex)
            if not _put_or_stop(res):
              break
            if prev_raw is not None:
              jax.block_until_ready(prev_out)
              _recycle(prev_raw)
            prev_out = res
            prev_raw = raw_dsts
          if prev_raw is not None and not stop_event.is_set():
            jax.block_until_ready(prev_out)
            _recycle(prev_raw)
        except BaseException as exc:  # noqa: BLE001 - propagate worker errors to consumer
          _put_or_stop(exc)
        finally:
          _put_or_stop(sentinel)

      worker = threading.Thread(
          target=ctx.run, args=(_device_prefetch_worker,), daemon=True
      )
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
        while not out_q.empty():
          try:
            out_q.get_nowait()
          except queue.Empty:
            break
        worker.join(timeout=2.0)
    finally:
      if (worker is None or not worker.is_alive()) and hasattr(src_iter, 'close'):
        src_iter.close()
      while not recycle_pool.empty():
        try:
          recycle_pool.get_nowait()
        except queue.Empty:
          break
