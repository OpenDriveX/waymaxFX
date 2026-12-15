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

"""JAX PyTree-registered dataclass decorator replacing chex.dataclass.

Built directly on ``dataclasses.dataclass`` and
``jax.tree_util.register_dataclass`` while preserving the Mapping-like
interface (``obj[field]``, ``**obj``, ``keys()``, ``items()``, ``replace()``)
expected across Waymax and downstream libraries.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any, Self, overload

import jax


class _PyTreeDataclassMixin(Mapping[str, Any]):
  """Mapping-like helpers and ``.replace()`` for PyTree dataclasses."""

  def replace(self, **changes: Any) -> Self:
    return dataclasses.replace(self, **changes)  # type: ignore[arg-type]

  def __getitem__(self, key: str) -> Any:
    if key in self.__dataclass_fields__:  # type: ignore[attr-defined]
      return getattr(self, key)
    raise KeyError(key)

  def __iter__(self) -> Iterator[str]:
    return iter(self.__dataclass_fields__)  # type: ignore[attr-defined]

  def __len__(self) -> int:
    return len(self.__dataclass_fields__)  # type: ignore[attr-defined]

  def to_tuple(self) -> tuple[Any, ...]:
    return tuple(
        getattr(self, f.name) for f in dataclasses.fields(self)  # type: ignore[arg-type]
    )

  @classmethod
  def from_tuple(cls, args: Sequence[Any]) -> Self:
    return cls(*args)  # type: ignore[call-arg]

  def __getstate__(self) -> dict[str, Any]:
    return {
        f.name: getattr(self, f.name) for f in dataclasses.fields(self)  # type: ignore[arg-type]
    }

  def __setstate__(self, state: dict[str, Any]) -> None:
    for k, v in state.items():
      object.__setattr__(self, k, v)


@overload
def pytree_dataclass[T](
    cls: type[T],
    *,
    frozen: bool = False,
    meta_fields: Sequence[str] = (),
) -> type[T]:
  ...


@overload
def pytree_dataclass[T](
    cls: None = None,
    *,
    frozen: bool = False,
    meta_fields: Sequence[str] = (),
) -> Callable[[type[T]], type[T]]:
  ...


def pytree_dataclass[T](
    cls: type[T] | None = None,
    *,
    frozen: bool = False,
    meta_fields: Sequence[str] = (),
) -> Any:
  """Registers a dataclass as a JAX PyTree via ``jax.tree_util.register_dataclass``.

  Args:
    cls: Class to decorate.
    frozen: If True, creates an immutable dataclass.
    meta_fields: Names of fields to treat as static PyTree metadata (aux data)
      rather than dynamic PyTree children.

  Returns:
    The decorated dataclass registered with JAX's PyTree registry.
  """

  def _wrap(target_cls: type[T]) -> type[T]:
    # Attach Mapping-like helpers without breaking user-defined __eq__ or MRO.
    for attr in (
        'replace',
        '__getitem__',
        '__iter__',
        '__len__',
        'keys',
        'values',
        'items',
        'get',
        'to_tuple',
        'from_tuple',
        '__getstate__',
        '__setstate__',
    ):
      if attr not in target_cls.__dict__ and not hasattr(target_cls, attr):
        setattr(target_cls, attr, getattr(_PyTreeDataclassMixin, attr))

    # Preserve custom __eq__ defined directly on target_cls or its bases.
    has_custom_eq = (
        '__eq__' in target_cls.__dict__
        or any(
            '__eq__' in base.__dict__
            for base in target_cls.__mro__[1:]
            if base is not object
        )
    )
    dc_cls = dataclasses.dataclass(
        target_cls,
        frozen=frozen,
        eq=not has_custom_eq,
    )
    meta_set = set(meta_fields)
    all_field_names = [f.name for f in dataclasses.fields(dc_cls)]
    data_fields = [n for n in all_field_names if n not in meta_set]
    static_fields = [n for n in all_field_names if n in meta_set]
    jax.tree_util.register_dataclass(
        dc_cls,
        data_fields=data_fields,
        meta_fields=static_fields,
    )
    return dc_cls

  if cls is not None:
    return _wrap(cls)
  return _wrap
