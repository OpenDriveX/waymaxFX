# Copyright 2026 waymaxFX Contributors.
#
# Licensed under the Waymax License Agreement for Non-commercial Use.

"""Lightweight, zero-TensorFlow TFRecord reader, writer, and batched dataset."""

from __future__ import annotations

import mmap
import os
import queue
import random
import struct
import threading
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from waymax.dataloader.proto_wire import (
  ArraySpec,
  FixedLenFeature,
  _masked_crc32c,
  compile_feature_lookup,
  encode_example,
  parse_example,
)

__all__ = [
  'ArraySpec',
  'ExamplesDataset',
  'FixedLenFeature',
  'compile_feature_lookup',
  'encode_example',
  'iter_tfrecord_bytes',
  'parse_example',
  'write_tfrecord',
]


def write_tfrecord(path: str, records: Sequence[bytes]) -> None:
  """Writes serialized bytes records to a TFRecord file with CRC32C framing."""
  with open(path, 'wb') as f:
    for rec in records:
      len_bytes = struct.pack('<Q', len(rec))
      f.write(len_bytes)
      f.write(struct.pack('<I', _masked_crc32c(len_bytes)))
      f.write(rec)
      f.write(struct.pack('<I', _masked_crc32c(rec)))


def iter_tfrecord_bytes(
    paths: Sequence[str],
    verify_crc: bool = False,
) -> Iterator[bytes]:
  """Streams raw record payloads from one or more TFRecord files."""
  for path in paths:
    with open(path, 'rb') as f:
      while True:
        header = f.read(12)
        if not header:
          break
        if len(header) < 12:
          raise EOFError(f'Truncated TFRecord header in {path!r}')
        length, len_crc = struct.unpack('<QI', header)
        if verify_crc and _masked_crc32c(header[:8]) != len_crc:
          raise ValueError(f'TFRecord length CRC mismatch in {path!r}')
        payload = f.read(length)
        if len(payload) < length:
          raise EOFError(f'Truncated TFRecord payload in {path!r}')
        footer = f.read(4)
        if len(footer) < 4:
          raise EOFError(f'Truncated TFRecord footer in {path!r}')
        if verify_crc:
          data_crc = struct.unpack('<I', footer)[0]
          if _masked_crc32c(payload) != data_crc:
            raise ValueError(f'TFRecord data CRC mismatch in {path!r}')
        yield payload


def _stack_batch(items: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
  keys = items[0].keys()
  return {k: np.stack([it[k] for it in items], axis=0) for k in keys}


def _unbatch_item(
    item: dict[str, np.ndarray],
) -> Iterator[dict[str, np.ndarray]]:
  n = next(iter(item.values())).shape[0]
  for i in range(n):
    yield {k: v[i] for k, v in item.items()}


class ExamplesDataset:
  """Lightweight TF-free dataset supporting the ``tf.data.Dataset`` subset used by Waymax."""

  def __init__(
      self,
      files: Sequence[str],
      preprocess_fn: Callable[[bytes], dict[str, np.ndarray]],
      shuffle_seed: int | None = None,
      shuffle_buffer_size: int = 100,
      repeat: int | None = None,
      batch_dims: Sequence[int] = (),
      drop_remainder: bool = True,
      batch_by_scenario: bool = True,
      num_workers: int = 4,
      prefetch_size: int = 4,
      take_count: int | None = None,
  ) -> None:
    self._files = list(files)
    self._preprocess_fn = preprocess_fn
    self._shuffle_seed = shuffle_seed
    self._shuffle_buffer_size = shuffle_buffer_size
    self._repeat = repeat
    self._batch_dims = tuple(batch_dims)
    self._drop_remainder = drop_remainder
    self._batch_by_scenario = batch_by_scenario
    self._num_workers = max(1, int(num_workers))
    self._prefetch_size = max(1, int(prefetch_size))
    self._take_count = take_count
    self._cached_element_spec: dict[str, ArraySpec] | None = None

  @property
  def element_spec(self) -> dict[str, ArraySpec]:
    """Returns mapping of feature names to ``ArraySpec(shape, dtype)``."""
    if self._cached_element_spec is None:
      raw_iter = iter_tfrecord_bytes(self._files)
      first_raw = next(raw_iter)
      sample = self._preprocess_fn(first_raw)
      if not self._batch_by_scenario:
        sample = {k: v[0] for k, v in sample.items()}
      prefix = self._batch_dims
      self._cached_element_spec = {
          k: ArraySpec(shape=prefix + tuple(v.shape), dtype=np.dtype(v.dtype))
          for k, v in sample.items()
      }
    return self._cached_element_spec

  def take(self, count: int) -> ExamplesDataset:
    """Returns a new dataset yielding at most ``count`` elements."""
    return ExamplesDataset(
        files=self._files,
        preprocess_fn=self._preprocess_fn,
        shuffle_seed=self._shuffle_seed,
        shuffle_buffer_size=self._shuffle_buffer_size,
        repeat=self._repeat,
        batch_dims=self._batch_dims,
        drop_remainder=self._drop_remainder,
        batch_by_scenario=self._batch_by_scenario,
        num_workers=self._num_workers,
        prefetch_size=self._prefetch_size,
        take_count=count,
    )

  def get_single_element(self) -> dict[str, np.ndarray]:
    """Returns the single element from a 1-element dataset."""
    it = iter(self)
    elem = next(it)
    return elem

  def _raw_record_stream(self) -> Iterator[bytes]:
    epoch = 0
    while self._repeat is None or epoch < self._repeat:
      yield from iter_tfrecord_bytes(self._files)
      epoch += 1

  def _shuffled_raw_stream(self) -> Iterator[bytes]:
    stream = self._raw_record_stream()
    if self._shuffle_seed is None or self._shuffle_buffer_size <= 1:
      yield from stream
      return
    rng = random.Random(self._shuffle_seed)
    buf: list[bytes] = []
    buf_size = self._shuffle_buffer_size
    for rec in stream:
      if len(buf) < buf_size:
        buf.append(rec)
      else:
        idx = rng.randrange(buf_size)
        yield buf[idx]
        buf[idx] = rec
    rng.shuffle(buf)
    yield from buf

  def _parsed_stream(self) -> Iterator[dict[str, np.ndarray]]:
    raw_stream = self._shuffled_raw_stream()
    # When take_count is small or num_workers == 1, avoid threadpool startup.
    if self._num_workers <= 1 or (
        self._take_count is not None and self._take_count <= 2
    ):
      for raw in raw_stream:
        parsed = self._preprocess_fn(raw)
        if self._batch_by_scenario:
          yield parsed
        else:
          yield from _unbatch_item(parsed)
      return

    # Bounded parallel decode with ThreadPoolExecutor preserving order.
    max_in_flight = self._num_workers * 2
    with ThreadPoolExecutor(max_workers=self._num_workers) as pool:
      futures: list[Any] = []
      try:
        for raw in raw_stream:
          futures.append(pool.submit(self._preprocess_fn, raw))
          if len(futures) >= max_in_flight:
            parsed = futures.pop(0).result()
            if self._batch_by_scenario:
              yield parsed
            else:
              yield from _unbatch_item(parsed)
        while futures:
          parsed = futures.pop(0).result()
          if self._batch_by_scenario:
            yield parsed
          else:
            yield from _unbatch_item(parsed)
      finally:
        for fut in futures:
          fut.cancel()

  def _mmap_direct_batched_stream(
      self,
      bs: int,
      batch_filler: Callable[..., dict[str, np.ndarray]],
  ) -> Iterator[dict[str, np.ndarray]]:
    """Zero-copy mmap reader parsing directly into owned batch arrays via C99."""
    rec_buf: list[memoryview | bytes] = []
    rec_mvs: list[memoryview] = []
    finished_mmaps: list[tuple[mmap.mmap, memoryview]] = []
    cur_res: tuple[mmap.mmap, memoryview] | None = None
    use_pool = self._num_workers > 1 and bs >= 2
    pool: ThreadPoolExecutor | None = (
        ThreadPoolExecutor(max_workers=self._num_workers) if use_pool else None
    )

    def _close_res(res: tuple[mmap.mmap, memoryview]) -> None:
      mm_obj, mv_obj = res
      try:
        mv_obj.release()
      finally:
        mm_obj.close()

    def _release_recs() -> None:
      rec_buf.clear()
      while rec_mvs:
        rec_mvs.pop().release()

    def _flush_finished() -> None:
      while finished_mmaps:
        _close_res(finished_mmaps.pop())

    def _emit_batch() -> dict[str, np.ndarray]:
      batch = batch_filler(rec_buf, pool=pool, num_workers=self._num_workers)
      _release_recs()
      _flush_finished()
      return batch

    try:
      epoch = 0
      while self._repeat is None or epoch < self._repeat:
        for path in self._files:
          mm: mmap.mmap | None = None
          fsize = 0
          with open(path, 'rb') as f:
            try:
              fsize = os.fstat(f.fileno()).st_size
              if fsize > 0:
                mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            except (OSError, ValueError):
              mm = None
          if (
              fsize == 0
              and mm is None
              and os.path.isfile(path)
              and os.path.getsize(path) == 0
          ):
            continue
          if mm is None:
            for raw in iter_tfrecord_bytes([path]):
              rec_buf.append(raw)
              if len(rec_buf) == bs:
                yield _emit_batch()
            continue
          mv_file = memoryview(mm)
          cur_res = (mm, mv_file)
          pos = 0
          while pos < fsize:
            if pos + 12 > fsize:
              raise EOFError(f'Truncated TFRecord header in {path!r}')
            length = struct.unpack_from('<Q', mm, pos)[0]
            end_pos = pos + 16 + length
            if end_pos > fsize:
              raise EOFError(f'Truncated TFRecord payload in {path!r}')
            rec_mv = mv_file[pos + 12 : pos + 12 + length]
            rec_mvs.append(rec_mv)
            rec_buf.append(rec_mv)
            pos = end_pos
            if len(rec_buf) == bs:
              yield _emit_batch()
          done_res = cur_res
          cur_res = None
          if not rec_mvs:
            _close_res(done_res)
          else:
            finished_mmaps.append(done_res)
        epoch += 1

      if rec_buf and not self._drop_remainder:
        yield _emit_batch()
    finally:
      if pool is not None:
        pool.shutdown(wait=True)
      try:
        _release_recs()
      finally:
        try:
          _flush_finished()
        finally:
          if cur_res is not None:
            _close_res(cur_res)

  def _shuffled_direct_batched_stream(
      self,
      bs: int,
      batch_filler: Callable[..., dict[str, np.ndarray]],
  ) -> Iterator[dict[str, np.ndarray]]:
    """Shuffled raw bytes reader parsing directly into owned batch arrays."""
    raw_buf: list[bytes] = []
    use_pool = self._num_workers > 1 and bs >= 2
    pool: ThreadPoolExecutor | None = (
        ThreadPoolExecutor(max_workers=self._num_workers) if use_pool else None
    )
    try:
      for raw in self._shuffled_raw_stream():
        raw_buf.append(raw)
        if len(raw_buf) == bs:
          batch = batch_filler(
              raw_buf, pool=pool, num_workers=self._num_workers
          )
          raw_buf.clear()
          yield batch
      if raw_buf and not self._drop_remainder:
        yield batch_filler(raw_buf, pool=pool, num_workers=self._num_workers)
    finally:
      if pool is not None:
        pool.shutdown(wait=True)

  def _mmap_inner_batched_stream(self, bs: int) -> Iterator[dict[str, np.ndarray]]:
    """Zero-copy mmap TFRecord reader feeding innermost batch dimension ``bs``.

    ``_stack_batch`` copies all zero-copy ``np.frombuffer`` views into owned
    batch arrays before finished ``mmap`` objects are closed, avoiding both
    the page-cache -> Python ``bytes`` copy and dangling buffer exports.
    """
    batch_filler = getattr(self._preprocess_fn, '_batch_filler', None)
    if batch_filler is not None:
      yield from self._mmap_direct_batched_stream(bs, batch_filler)
      return

    buf: list[dict[str, np.ndarray]] = []
    finished_mmaps: list[tuple[mmap.mmap, memoryview]] = []
    cur_res: tuple[mmap.mmap, memoryview] | None = None

    def _close_res(res: tuple[mmap.mmap, memoryview]) -> None:
      mm_obj, mv_obj = res
      try:
        mv_obj.release()
      finally:
        mm_obj.close()

    def _flush_finished() -> None:
      while finished_mmaps:
        _close_res(finished_mmaps.pop())

    try:
      epoch = 0
      while self._repeat is None or epoch < self._repeat:
        for path in self._files:
          mm: mmap.mmap | None = None
          fsize = 0
          with open(path, 'rb') as f:
            try:
              fsize = os.fstat(f.fileno()).st_size
              if fsize > 0:
                mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            except (OSError, ValueError):
              mm = None
          if (
              fsize == 0
              and mm is None
              and os.path.isfile(path)
              and os.path.getsize(path) == 0
          ):
            continue
          if mm is None:
            for raw in iter_tfrecord_bytes([path]):
              buf.append(self._preprocess_fn(raw))
              if len(buf) == bs:
                stacked = _stack_batch(buf)
                buf.clear()
                _flush_finished()
                yield stacked
            continue
          mv_file = memoryview(mm)
          cur_res = (mm, mv_file)
          pos = 0
          while pos < fsize:
            if pos + 12 > fsize:
              raise EOFError(f'Truncated TFRecord header in {path!r}')
            length = struct.unpack_from('<Q', mm, pos)[0]
            end_pos = pos + 16 + length
            if end_pos > fsize:
              raise EOFError(f'Truncated TFRecord payload in {path!r}')
            rec_mv = mv_file[pos + 12 : pos + 12 + length]
            try:
              buf.append(self._preprocess_fn(rec_mv))
            finally:
              rec_mv.release()
            pos = end_pos
            if len(buf) == bs:
              stacked = _stack_batch(buf)
              buf.clear()
              _flush_finished()
              yield stacked
          # File finished: close immediately if no pending views remain in buf.
          done_res = cur_res
          cur_res = None
          if not buf:
            _close_res(done_res)
          else:
            finished_mmaps.append(done_res)
        epoch += 1

      if buf and not self._drop_remainder:
        stacked = _stack_batch(buf)
        buf.clear()
        _flush_finished()
        yield stacked
    finally:
      buf.clear()
      _flush_finished()
      if cur_res is not None:
        _close_res(cur_res)

  def _batched_stream(self) -> Iterator[dict[str, np.ndarray]]:
    batch_filler = getattr(self._preprocess_fn, '_batch_filler', None)
    use_mmap = (
        self._shuffle_seed is None
        and self._batch_by_scenario
        and len(self._batch_dims) > 0
        and getattr(self._preprocess_fn, '_accepts_memoryview', False)
    )
    if use_mmap:
      stream: Iterator[dict[str, np.ndarray]] = self._mmap_inner_batched_stream(
          self._batch_dims[-1]
      )
      outer_dims = reversed(self._batch_dims[:-1])
    elif (
        batch_filler is not None
        and self._batch_by_scenario
        and len(self._batch_dims) > 0
    ):
      stream = self._shuffled_direct_batched_stream(
          self._batch_dims[-1], batch_filler
      )
      outer_dims = reversed(self._batch_dims[:-1])
    else:
      stream = self._parsed_stream()
      outer_dims = reversed(self._batch_dims)

    for batch_size in outer_dims:

      def _batch_gen(
          src: Iterator[dict[str, np.ndarray]], bs: int
      ) -> Iterator[dict[str, np.ndarray]]:
        buf: list[dict[str, np.ndarray]] = []
        for item in src:
          buf.append(item)
          if len(buf) == bs:
            yield _stack_batch(buf)
            buf = []
        if buf and not self._drop_remainder:
          yield _stack_batch(buf)

      stream = _batch_gen(stream, batch_size)
    yield from stream

  def __iter__(self) -> Iterator[dict[str, np.ndarray]]:
    # For small takes or prefetch <= 1, iterate directly without background thread.
    if self._take_count is not None and self._take_count <= 2:
      for i, item in enumerate(self._batched_stream()):
        if i >= self._take_count:
          break
        yield item
      return

    q: queue.Queue[Any] = queue.Queue(maxsize=self._prefetch_size)
    stop_event = threading.Event()
    sentinel = object()

    def _producer() -> None:
      try:
        for i, item in enumerate(self._batched_stream()):
          if stop_event.is_set():
            break
          if self._take_count is not None and i >= self._take_count:
            break
          while not stop_event.is_set():
            try:
              q.put(item, timeout=0.1)
              break
            except queue.Full:
              continue
      except BaseException as exc:  # noqa: BLE001 - propagate worker errors to consumer thread
        q.put(exc)
      finally:
        q.put(sentinel)

    t = threading.Thread(target=_producer, daemon=True)
    t.start()
    try:
      while True:
        item = q.get()
        if item is sentinel:
          break
        if isinstance(item, BaseException):
          raise item
        yield item
    finally:
      stop_event.set()

  def as_numpy_iterator(self) -> Iterator[dict[str, np.ndarray]]:
    """Yields batches as dicts of NumPy arrays."""
    return iter(self)
