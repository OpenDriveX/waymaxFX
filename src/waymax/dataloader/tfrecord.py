# Copyright 2026 waymaxFX Contributors.
#
# Licensed under the Waymax License Agreement for Non-commercial Use.

"""Lightweight, zero-TensorFlow TFRecord reader, writer, and batched dataset."""

from __future__ import annotations

import math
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
    self._recycle_pool: queue.SimpleQueue[list[np.ndarray]] | None = None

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
      batch_filler: Callable[..., Any],
      target_batch_dims: tuple[int, ...] = (),
      yield_raw_dsts: bool = False,
      stop_event: threading.Event | None = None,
  ) -> Iterator[Any]:
    """Zero-copy mmap reader parsing directly into owned batch arrays via C99."""
    rec_buf: list[memoryview | bytes] = []
    rec_mvs: list[memoryview] = []
    finished_mmaps: list[tuple[mmap.mmap, memoryview]] = []
    cur_res: tuple[mmap.mmap, memoryview] | None = None
    use_pool = self._num_workers > 1 and bs >= 2
    pool: ThreadPoolExecutor | None = (
        ThreadPoolExecutor(max_workers=self._num_workers) if use_pool else None
    )
    buf_pool = self._recycle_pool if yield_raw_dsts else None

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

    def _emit_batch(is_full: bool) -> Any:
      batch = batch_filler(
          rec_buf,
          pool=pool,
          num_workers=self._num_workers,
          buffer_pool=buf_pool if is_full else None,
          target_batch_dims=target_batch_dims if is_full else (),
          return_raw_dsts=yield_raw_dsts,
      )
      _release_recs()
      _flush_finished()
      return batch

    try:
      single_file_reuse = len(self._files) == 1 and self._repeat != 1
      cached_single: tuple[mmap.mmap, memoryview, int] | None = None
      epoch = 0
      while self._repeat is None or epoch < self._repeat:
        for path in self._files:
          if stop_event is not None and stop_event.is_set():
            return
          mm: mmap.mmap | None = None
          mv_file: memoryview | None = None
          fsize = 0
          if single_file_reuse and cached_single is not None:
            mm, mv_file, fsize = cached_single
          else:
            with open(path, 'rb') as f:
              try:
                fsize = os.fstat(f.fileno()).st_size
                if fsize > 0:
                  mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
                  if hasattr(mm, 'madvise') and hasattr(mmap, 'MADV_SEQUENTIAL'):
                    try:
                      mm.madvise(mmap.MADV_SEQUENTIAL)
                    except (OSError, ValueError):
                      pass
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
                  yield _emit_batch(is_full=True)
              continue
            mv_file = memoryview(mm)
            cur_res = (mm, mv_file)
            if single_file_reuse:
              cached_single = (mm, mv_file, fsize)
          assert mv_file is not None
          pos = 0
          while pos < fsize:
            if stop_event is not None and stop_event.is_set():
              return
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
              yield _emit_batch(is_full=True)
          if not single_file_reuse:
            done_res = cur_res
            cur_res = None
            if done_res is not None:
              if not rec_mvs:
                _close_res(done_res)
              else:
                finished_mmaps.append(done_res)
        epoch += 1

      if rec_buf and not self._drop_remainder:
        yield _emit_batch(is_full=False)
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
      batch_filler: Callable[..., Any],
      target_batch_dims: tuple[int, ...] = (),
      yield_raw_dsts: bool = False,
      stop_event: threading.Event | None = None,
  ) -> Iterator[Any]:
    """Shuffled reader parsing directly into owned batch arrays.

    When ``preprocess_fn`` accepts ``memoryview``, slices records zero-copy from
    refcounted ``mmap`` handles (bounded to at most 32 simultaneously open
    mmaps), avoiding per-record 2 MB Python ``bytes`` allocations and copies
    while preserving the exact reservoir-shuffle order of
    ``_shuffled_raw_stream``.
    """
    use_mmap = getattr(self._preprocess_fn, '_accepts_memoryview', False)
    use_pool = self._num_workers > 1 and bs >= 2
    pool: ThreadPoolExecutor | None = (
        ThreadPoolExecutor(max_workers=self._num_workers) if use_pool else None
    )
    buf_pool = self._recycle_pool if yield_raw_dsts else None

    if not use_mmap:
      raw_buf: list[bytes] = []
      try:
        for raw in self._shuffled_raw_stream():
          if stop_event is not None and stop_event.is_set():
            return
          raw_buf.append(raw)
          if len(raw_buf) == bs:
            batch = batch_filler(
                raw_buf,
                pool=pool,
                num_workers=self._num_workers,
                buffer_pool=buf_pool,
                target_batch_dims=target_batch_dims,
                return_raw_dsts=yield_raw_dsts,
            )
            raw_buf.clear()
            yield batch
        if raw_buf and not self._drop_remainder:
          yield batch_filler(
              raw_buf,
              pool=pool,
              num_workers=self._num_workers,
              buffer_pool=None,
              target_batch_dims=(),
              return_raw_dsts=yield_raw_dsts,
          )
      finally:
        if pool is not None:
          pool.shutdown(wait=True)
      return

    # Each active mmap handle is [mm, mv_file, refcount].
    active_handles: dict[int, list[Any]] = {}
    max_open_mmaps = 32
    shuf_buf: list[tuple[memoryview | bytes, list[Any] | None]] = []
    batch_items: list[tuple[memoryview | bytes, list[Any] | None]] = []

    def _close_handle(handle: list[Any]) -> None:
      active_handles.pop(id(handle), None)
      mm_obj, mv_obj = handle[0], handle[1]
      handle[0] = None
      handle[1] = None
      try:
        if mv_obj is not None:
          mv_obj.release()
      finally:
        if mm_obj is not None:
          mm_obj.close()

    def _decref(handle: list[Any]) -> None:
      handle[2] -= 1
      if handle[2] <= 0:
        _close_handle(handle)

    def _release_items(
        items: list[tuple[memoryview | bytes, list[Any] | None]],
    ) -> None:
      while items:
        rec, handle = items.pop()
        if isinstance(rec, memoryview):
          rec.release()
        if handle is not None:
          _decref(handle)

    def _emit_batch(is_full: bool) -> Any:
      recs = [it[0] for it in batch_items]
      try:
        return batch_filler(
            recs,
            pool=pool,
            num_workers=self._num_workers,
            buffer_pool=buf_pool if is_full else None,
            target_batch_dims=target_batch_dims if is_full else (),
            return_raw_dsts=yield_raw_dsts,
        )
      finally:
        recs.clear()
        _release_items(batch_items)

    def _iter_mmap_records() -> (
        Iterator[tuple[memoryview | bytes, list[Any] | None]]
    ):
      epoch = 0
      while self._repeat is None or epoch < self._repeat:
        for path in self._files:
          if stop_event is not None and stop_event.is_set():
            return
          mm: mmap.mmap | None = None
          fsize = 0
          if len(active_handles) < max_open_mmaps:
            with open(path, 'rb') as f:
              try:
                fsize = os.fstat(f.fileno()).st_size
                if fsize > 0:
                  mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
                  if hasattr(mm, 'madvise') and hasattr(
                      mmap, 'MADV_SEQUENTIAL'
                  ):
                    try:
                      mm.madvise(mmap.MADV_SEQUENTIAL)
                    except (OSError, ValueError):
                      pass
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
              yield (raw, None)
            continue
          mv_file = memoryview(mm)
          handle: list[Any] = [mm, mv_file, 1]
          active_handles[id(handle)] = handle
          try:
            pos = 0
            while pos < fsize:
              if pos + 12 > fsize:
                raise EOFError(f'Truncated TFRecord header in {path!r}')
              length = struct.unpack_from('<Q', mm, pos)[0]
              end_pos = pos + 16 + length
              if end_pos > fsize:
                raise EOFError(f'Truncated TFRecord payload in {path!r}')
              rec_mv = mv_file[pos + 12 : pos + 12 + length]
              handle[2] += 1
              pos = end_pos
              yield (rec_mv, handle)
          finally:
            _decref(handle)
        epoch += 1

    do_shuffle = self._shuffle_seed is not None and self._shuffle_buffer_size > 1
    rng = random.Random(self._shuffle_seed) if do_shuffle else None
    buf_size = self._shuffle_buffer_size
    rec_iter = _iter_mmap_records()
    try:
      for item in rec_iter:
        if stop_event is not None and stop_event.is_set():
          if isinstance(item[0], memoryview):
            item[0].release()
          if item[1] is not None:
            _decref(item[1])
          return
        if not do_shuffle:
          batch_items.append(item)
        elif len(shuf_buf) < buf_size:
          shuf_buf.append(item)
          continue
        else:
          assert rng is not None
          idx = rng.randrange(buf_size)
          batch_items.append(shuf_buf[idx])
          shuf_buf[idx] = item
        if len(batch_items) == bs:
          yield _emit_batch(is_full=True)

      if shuf_buf:
        assert rng is not None
        rng.shuffle(shuf_buf)
        shuf_buf.reverse()
        while shuf_buf:
          if stop_event is not None and stop_event.is_set():
            return
          batch_items.append(shuf_buf.pop())
          if len(batch_items) == bs:
            yield _emit_batch(is_full=True)

      if batch_items and not self._drop_remainder:
        yield _emit_batch(is_full=False)
    finally:
      if pool is not None:
        pool.shutdown(wait=True)
      try:
        rec_iter.close()
      finally:
        try:
          _release_items(batch_items)
        finally:
          try:
            _release_items(shuf_buf)
          finally:
            for h in list(active_handles.values()):
              _close_handle(h)

  def _mmap_inner_batched_stream(
      self,
      bs: int,
      stop_event: threading.Event | None = None,
  ) -> Iterator[dict[str, np.ndarray]]:
    """Zero-copy mmap TFRecord reader feeding innermost batch dimension ``bs``.

    ``_stack_batch`` copies all zero-copy ``np.frombuffer`` views into owned
    batch arrays before finished ``mmap`` objects are closed, avoiding both
    the page-cache -> Python ``bytes`` copy and dangling buffer exports.
    """
    batch_filler = getattr(self._preprocess_fn, '_batch_filler', None)
    if batch_filler is not None:
      yield from self._mmap_direct_batched_stream(
          bs, batch_filler, stop_event=stop_event
      )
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
          if stop_event is not None and stop_event.is_set():
            return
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
            if stop_event is not None and stop_event.is_set():
              return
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

  def _batched_stream(
      self,
      *,
      yield_raw_dsts: bool = False,
      stop_event: threading.Event | None = None,
  ) -> Iterator[Any]:
    batch_filler = getattr(self._preprocess_fn, '_batch_filler', None)
    can_flatten = (
        batch_filler is not None
        and self._batch_by_scenario
        and len(self._batch_dims) > 0
        and (len(self._batch_dims) == 1 or self._drop_remainder)
    )
    if can_flatten:
      flat_bs = math.prod(self._batch_dims)
      target_dims = self._batch_dims if len(self._batch_dims) > 1 else ()
      if (
          self._shuffle_seed is None
          and getattr(self._preprocess_fn, '_accepts_memoryview', False)
      ):
        yield from self._mmap_direct_batched_stream(
            flat_bs,
            batch_filler,
            target_batch_dims=target_dims,
            yield_raw_dsts=yield_raw_dsts,
            stop_event=stop_event,
        )
      else:
        yield from self._shuffled_direct_batched_stream(
            flat_bs,
            batch_filler,
            target_batch_dims=target_dims,
            yield_raw_dsts=yield_raw_dsts,
            stop_event=stop_event,
        )
      return

    use_mmap = (
        self._shuffle_seed is None
        and self._batch_by_scenario
        and len(self._batch_dims) > 0
        and getattr(self._preprocess_fn, '_accepts_memoryview', False)
    )
    if use_mmap:
      stream: Iterator[dict[str, np.ndarray]] = self._mmap_inner_batched_stream(
          self._batch_dims[-1], stop_event=stop_event
      )
      outer_dims = reversed(self._batch_dims[:-1])
    elif (
        batch_filler is not None
        and self._batch_by_scenario
        and len(self._batch_dims) > 0
    ):
      stream = self._shuffled_direct_batched_stream(
          self._batch_dims[-1], batch_filler, stop_event=stop_event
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
    if yield_raw_dsts:
      for item in stream:
        yield item, None
    else:
      yield from stream

  def _iter_impl(self, *, yield_raw_dsts: bool) -> Iterator[Any]:
    # For small takes, iterate directly without background thread.
    if self._take_count is not None and self._take_count <= 2:
      if self._take_count <= 0:
        return
      for i, item in enumerate(
          self._batched_stream(yield_raw_dsts=yield_raw_dsts)
      ):
        yield item
        if i + 1 >= self._take_count:
          break
      return

    q: queue.Queue[Any] = queue.Queue(maxsize=self._prefetch_size)
    stop_event = threading.Event()
    sentinel = object()

    def _put_or_stop(obj: Any) -> bool:
      while not stop_event.is_set():
        try:
          q.put(obj, timeout=0.05)
          return True
        except queue.Full:
          continue
      return False

    def _return_unused_raw(obj: Any) -> None:
      if (
          yield_raw_dsts
          and self._recycle_pool is not None
          and isinstance(obj, tuple)
          and len(obj) == 2
          and obj[1] is not None
      ):
        self._recycle_pool.put(obj[1])

    def _producer() -> None:
      stream_iter = self._batched_stream(
          yield_raw_dsts=yield_raw_dsts, stop_event=stop_event
      )
      try:
        for i, item in enumerate(stream_iter):
          if stop_event.is_set():
            _return_unused_raw(item)
            break
          if self._take_count is not None and i >= self._take_count:
            _return_unused_raw(item)
            break
          if not _put_or_stop(item):
            _return_unused_raw(item)
            break
      except BaseException as exc:  # noqa: BLE001 - propagate worker errors to consumer thread
        _put_or_stop(exc)
      finally:
        if hasattr(stream_iter, 'close'):
          stream_iter.close()
        _put_or_stop(sentinel)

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
      # Wake producer if blocked on q.put and wait until all mmaps and pools
      # are deterministically closed before close() returns.
      while t.is_alive():
        while not q.empty():
          try:
            _return_unused_raw(q.get_nowait())
          except queue.Empty:
            break
        t.join(timeout=0.05)
      while not q.empty():
        try:
          _return_unused_raw(q.get_nowait())
        except queue.Empty:
          break

  def __iter__(self) -> Iterator[dict[str, np.ndarray]]:
    return self._iter_impl(yield_raw_dsts=False)

  def _iter_with_recycle(
      self,
  ) -> Iterator[tuple[dict[str, np.ndarray], list[np.ndarray] | None]]:
    return self._iter_impl(yield_raw_dsts=True)

  def as_numpy_iterator(self) -> Iterator[dict[str, np.ndarray]]:
    """Yields batches as dicts of NumPy arrays."""
    return iter(self)
