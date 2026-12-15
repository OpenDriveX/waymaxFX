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

"""Lightweight shape, rank, and dtype checks replacing chex assertions."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np


def _get_shape(x: Any) -> tuple[int, ...]:
  if hasattr(x, 'shape'):
    return tuple(x.shape)
  return np.shape(x)


def _get_ndim(x: Any) -> int:
  if hasattr(x, 'ndim'):
    return int(x.ndim)
  return len(_get_shape(x))


def _get_dtype(x: Any) -> np.dtype:
  if hasattr(x, 'dtype'):
    return np.dtype(x.dtype)
  return np.asarray(x).dtype


def _normalize_dtype(t: Any) -> Any:
  if t in (int, float, bool):
    return t
  try:
    return np.dtype(t)
  except TypeError:
    return t


def assert_equal(first: Any, second: Any, custom_message: str = '') -> None:
  """Asserts that ``first == second``."""
  if first != second:
    msg = f'Values are not equal: {first!r} != {second!r}.'
    if custom_message:
      msg = f'{custom_message} {msg}'
    raise AssertionError(msg)


def assert_scalar_non_negative(x: float) -> None:
  """Asserts that scalar ``x`` is non-negative."""
  if x < 0:
    raise AssertionError(f'Expected non-negative scalar, got {x}.')


def assert_equal_shape(inputs: Sequence[Any]) -> None:
  """Asserts that all inputs have identical ``.shape``."""
  if not inputs:
    return
  shapes = [_get_shape(item) for item in inputs]
  ref_shape = shapes[0]
  if any(shape != ref_shape for shape in shapes[1:]):
    raise AssertionError(f'Arrays have different shapes: {shapes}.')


def assert_equal_shape_prefix(inputs: Sequence[Any], prefix_len: int) -> None:
  """Asserts that all inputs share the same leading ``prefix_len`` dims."""
  if not inputs or prefix_len <= 0:
    return
  shapes = [_get_shape(x) for x in inputs]
  for idx, shape in enumerate(shapes):
    if len(shape) < prefix_len:
      raise AssertionError(
          f'Input at index {idx} has shape {shape} with rank < {prefix_len}.'
      )
  ref_prefix = shapes[0][:prefix_len]
  for idx, shape in enumerate(shapes[1:], start=1):
    if shape[:prefix_len] != ref_prefix:
      raise AssertionError(
          f'Input shape prefixes of length {prefix_len} do not match: '
          f'{ref_prefix} vs {shape[:prefix_len]} (all shapes: {shapes}).'
      )


def assert_rank(inputs: Any, expected_ranks: int | Sequence[int]) -> None:
  """Asserts that input (or sequence of inputs) matches ``expected_ranks``."""
  if isinstance(expected_ranks, int):
    expected_set = {expected_ranks}
  else:
    expected_set = set(expected_ranks)
  ndim = _get_ndim(inputs)
  if ndim not in expected_set:
    raise AssertionError(
        f'Expected rank in {sorted(expected_set)}, got rank {ndim} '
        f'(shape={_get_shape(inputs)}).'
    )


def _match_shape(actual: tuple[int, ...], expected: tuple[Any, ...]) -> bool:
  if Ellipsis in expected:
    idx = expected.index(Ellipsis)
    prefix = expected[:idx]
    suffix = expected[idx + 1 :]
    if len(actual) < len(prefix) + len(suffix):
      return False
    for a, e in zip(actual[: len(prefix)], prefix):
      if e is not None and a != e:
        return False
    if suffix:
      for a, e in zip(actual[-len(suffix) :], suffix):
        if e is not None and a != e:
          return False
    return True
  if len(actual) != len(expected):
    return False
  return all(e is None or a == e for a, e in zip(actual, expected))


def assert_shape(inputs: Any, expected_shapes: tuple[Any, ...]) -> None:
  """Asserts that input matches ``expected_shapes`` (supports ``...`` and ``None``)."""
  actual = _get_shape(inputs)
  if not _match_shape(actual, expected_shapes):
    raise AssertionError(
        f'Expected shape {expected_shapes}, got shape {actual}.'
    )


def _dtype_matches(actual: np.dtype, expected: Any) -> bool:
  norm = _normalize_dtype(expected)
  if norm is int:
    return np.issubdtype(actual, np.integer)
  if norm is float:
    return np.issubdtype(actual, np.floating)
  if norm is bool:
    return actual == np.dtype(np.bool_)
  return actual == norm


def assert_type(inputs: Any, expected_types: Any) -> None:
  """Asserts that input array(s) have expected dtype(s)."""
  if isinstance(inputs, (list, tuple)) and isinstance(
      expected_types, (list, tuple)
  ):
    if len(inputs) != len(expected_types):
      raise AssertionError(
          f'Length mismatch in assert_type: {len(inputs)} vs {len(expected_types)}.'
      )
    for idx, (arr, exp) in enumerate(zip(inputs, expected_types)):
      actual = _get_dtype(arr)
      if not _dtype_matches(actual, exp):
        raise AssertionError(
            f'input {idx} has type {actual} but expected {exp}.'
        )
  else:
    actual = _get_dtype(inputs)
    if not _dtype_matches(actual, expected_types):
      raise AssertionError(
          f'input 0 has type {actual} but expected {expected_types}.'
      )


def assert_trees_all_close(
    *trees: Any, rtol: float = 1e-5, atol: float = 1e-8
) -> None:
  """Asserts all leaves across PyTrees are numerically close."""
  if len(trees) < 2:
    return
  ref_leaves, ref_def = jax.tree_util.tree_flatten(trees[0])
  for other in trees[1:]:
    other_leaves, other_def = jax.tree_util.tree_flatten(other)
    if ref_def != other_def:
      raise AssertionError(f'Tree structure mismatch: {ref_def} vs {other_def}')
    for a, b in zip(ref_leaves, other_leaves):
      np.testing.assert_allclose(
          np.asarray(a), np.asarray(b), rtol=rtol, atol=atol
      )


__all__ = [
  'assert_equal',
  'assert_equal_shape',
  'assert_equal_shape_prefix',
  'assert_rank',
  'assert_scalar_non_negative',
  'assert_shape',
  'assert_trees_all_close',
  'assert_type',
  'jnp',
]
