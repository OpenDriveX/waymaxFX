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

"""Unified dual-mode precision control (``algo_exact`` vs ``math_exact``).

Provides:
  - Environment variable configuration (``WAYMAX_PRECISION_MODE`` plus any
    downstream fallback env vars registered via ``register_fallback_env_var``).
  - Process-level setter (``set_precision_mode``).
  - Thread/async-safe context manager (``precision_mode``).
  - Config passthrough (``get_precision_mode(explicit=...)``).
  - Strictly mode-isolated ``jit`` and ``pmap`` wrappers (supporting both
    free functions and bound class methods) ensuring dynamic mode switching
    never reuses cached XLA executables or traced Jaxprs across modes.
"""

from __future__ import annotations

import contextlib
import contextvars
import enum
import functools
import inspect
import os
import weakref
from collections.abc import Callable, Iterator
from typing import Any


class PrecisionMode(str, enum.Enum):
  """Simulation and geometry numerical precision mode."""

  ALGO_EXACT = 'algo_exact'
  MATH_EXACT = 'math_exact'


_MODE_CTX: contextvars.ContextVar[PrecisionMode | None] = (
    contextvars.ContextVar('waymax_precision_mode', default=None)
)
_EXPLICIT_DEFAULT_MODE: PrecisionMode | None = None
_FALLBACK_ENV_VARS: list[str] = []


def register_fallback_env_var(env_var_name: str) -> None:
  """Registers an additional fallback environment variable name for downstream libs."""
  if env_var_name not in _FALLBACK_ENV_VARS and env_var_name != 'WAYMAX_PRECISION_MODE':
    _FALLBACK_ENV_VARS.append(env_var_name)


def normalize_precision_mode(
    mode: PrecisionMode | str | None,
) -> PrecisionMode | None:
  """Validates and normalizes a precision mode value."""
  if mode is None:
    return None
  if isinstance(mode, PrecisionMode):
    return mode
  normalized = str(mode).strip().lower()
  if normalized == PrecisionMode.ALGO_EXACT.value:
    return PrecisionMode.ALGO_EXACT
  if normalized == PrecisionMode.MATH_EXACT.value:
    return PrecisionMode.MATH_EXACT
  raise ValueError(
      f'Unsupported precision mode {mode!r}. '
      f'Expected {PrecisionMode.ALGO_EXACT.value!r} or '
      f'{PrecisionMode.MATH_EXACT.value!r}.'
  )


def get_precision_mode(
    explicit: PrecisionMode | str | None = None,
) -> PrecisionMode:
  """Resolves the active precision mode.

  Precedence (highest to lowest):
    1. ``explicit`` argument (config / function passthrough)
    2. Active ``with precision_mode(...):`` context manager
    3. ``set_precision_mode(...)`` runtime setting
    4. Environment variable ``WAYMAX_PRECISION_MODE`` (then registered fallbacks)
    5. Default: ``PrecisionMode.ALGO_EXACT``
  """
  if explicit is not None:
    resolved = normalize_precision_mode(explicit)
    assert resolved is not None
    return resolved

  ctx_mode = _MODE_CTX.get()
  if ctx_mode is not None:
    return ctx_mode

  if _EXPLICIT_DEFAULT_MODE is not None:
    return _EXPLICIT_DEFAULT_MODE

  env_val = os.environ.get('WAYMAX_PRECISION_MODE')
  if not env_val:
    for var_name in _FALLBACK_ENV_VARS:
      env_val = os.environ.get(var_name)
      if env_val:
        break
  if env_val:
    resolved = normalize_precision_mode(env_val)
    assert resolved is not None
    return resolved

  return PrecisionMode.ALGO_EXACT


def is_math_exact(explicit: PrecisionMode | str | None = None) -> bool:
  """Returns True when ``math_exact`` mode is active."""
  return get_precision_mode(explicit) == PrecisionMode.MATH_EXACT


def set_precision_mode(mode: PrecisionMode | str | None) -> None:
  """Sets (or clears with ``None``) the process-wide default precision mode."""
  global _EXPLICIT_DEFAULT_MODE
  _EXPLICIT_DEFAULT_MODE = normalize_precision_mode(mode)


@contextlib.contextmanager
def precision_mode(mode: PrecisionMode | str) -> Iterator[PrecisionMode]:
  """Context manager temporarily switching the active precision mode."""
  resolved = normalize_precision_mode(mode)
  assert resolved is not None
  token = _MODE_CTX.set(resolved)
  try:
    yield resolved
  finally:
    _MODE_CTX.reset(token)


def _bound_signature(fun: Callable[..., Any]) -> inspect.Signature | None:
  """Returns ``fun``'s signature with the leading bound ``self`` removed."""
  try:
    sig = inspect.signature(fun)
  except (TypeError, ValueError):
    return None
  params = list(sig.parameters.values())
  return sig.replace(parameters=params[1:]) if params else sig


def _shift_bound_compiler_kwargs(
    compiler_kwargs: dict[str, Any],
) -> dict[str, Any]:
  """Adjusts static/donate arg indices and names when binding ``self``."""
  kwargs = dict(compiler_kwargs)
  for key in ('static_argnums', 'donate_argnums'):
    if key in kwargs and kwargs[key] is not None:
      val = kwargs[key]
      if isinstance(val, int):
        if val == 0:
          kwargs.pop(key)
        elif val > 0:
          kwargs[key] = val - 1
      else:
        shifted = tuple(i - 1 if i > 0 else i for i in val if i != 0)
        if shifted:
          kwargs[key] = shifted
        else:
          kwargs.pop(key)
  if 'static_argnames' in kwargs and kwargs['static_argnames'] is not None:
    names = kwargs['static_argnames']
    if isinstance(names, str):
      if names == 'self':
        kwargs.pop('static_argnames')
    else:
      filtered = tuple(n for n in names if n != 'self')
      if filtered:
        kwargs['static_argnames'] = filtered
      else:
        kwargs.pop('static_argnames')
  return kwargs


class _BoundModeDispatch:
  """Bound method proxy keeping ``instance`` alive without leaking it in cache."""

  __slots__ = ('_compiled', '_instance')

  def __init__(self, instance: Any, compiled: _ModeIsolatedCompiled) -> None:
    self._instance = instance
    self._compiled = compiled

  def __call__(self, *args: Any, **kwargs: Any) -> Any:
    return self._compiled(*args, **kwargs)

  def lower(self, *args: Any, **kwargs: Any) -> Any:
    return self._compiled.lower(*args, **kwargs)

  def clear_cache(self) -> None:
    self._compiled.clear_cache()

  @property
  def cached_modes(self) -> tuple[PrecisionMode, ...]:
    return self._compiled.cached_modes

  def __eq__(self, other: object) -> bool:
    if isinstance(other, _BoundModeDispatch):
      return (
          self._instance is other._instance
          and self._compiled is other._compiled
      )
    return NotImplemented

  def __getattr__(self, name: str) -> Any:
    return getattr(self._compiled, name)


class _ModeIsolatedCompiled:
  """Dispatcher maintaining strictly isolated JAX compiled caches per mode."""

  def __init__(
      self,
      fun: Callable[..., Any],
      compiler: Callable[..., Any],
      compiler_kwargs: dict[str, Any],
  ) -> None:
    self._fun = fun
    self._compiler = compiler
    self._compiler_kwargs = dict(compiler_kwargs)
    self._compiled_by_mode: dict[PrecisionMode, Any] = {}
    self._bound_cache: weakref.WeakKeyDictionary[Any, _ModeIsolatedCompiled] = (
        weakref.WeakKeyDictionary()
    )
    functools.update_wrapper(self, fun)

  def __get__(self, instance: Any, owner: Any = None) -> Any:
    """Descriptor protocol so ``@waymax.jit`` works on class methods."""
    if instance is None:
      return self
    try:
      bound = self._bound_cache.get(instance)
    except TypeError:
      bound_kwargs = _shift_bound_compiler_kwargs(self._compiler_kwargs)
      bound_fn = self._fun.__get__(instance, owner)
      return _ModeIsolatedCompiled(bound_fn, self._compiler, bound_kwargs)
    if bound is None:
      bound_kwargs = _shift_bound_compiler_kwargs(self._compiler_kwargs)
      inst_ref = weakref.ref(instance)
      fun = self._fun

      def _weak_bound_fn(*args: Any, **kwargs: Any) -> Any:
        inst = inst_ref()
        if inst is None:
          raise ReferenceError(
              f'Bound instance for {getattr(fun, "__name__", "method")!r} '
              'has been garbage-collected.'
          )
        return fun(inst, *args, **kwargs)

      functools.update_wrapper(_weak_bound_fn, fun)
      bound_sig = _bound_signature(fun)
      if bound_sig is not None:
        _weak_bound_fn.__signature__ = bound_sig  # type: ignore[attr-defined]
      bound = _ModeIsolatedCompiled(_weak_bound_fn, self._compiler, bound_kwargs)
      self._bound_cache[instance] = bound
    return _BoundModeDispatch(instance, bound)

  def _get_compiled(self, mode: PrecisionMode | None = None) -> Any:
    active_mode = get_precision_mode(mode)
    compiled = self._compiled_by_mode.get(active_mode)
    if compiled is None:
      def _pinned_fn(*args: Any, **kwargs: Any) -> Any:
        with precision_mode(active_mode):
          return self._fun(*args, **kwargs)

      functools.update_wrapper(_pinned_fn, self._fun)
      # Tag the function name with the mode so XLA HLO & persistent cache keys
      # are visibly distinct across precision modes.
      _pinned_fn.__name__ = f'{getattr(self._fun, "__name__", "fn")}__{active_mode.value}'
      compiled = self._compiler(_pinned_fn, **self._compiler_kwargs)
      self._compiled_by_mode[active_mode] = compiled
    return compiled

  def __call__(self, *args: Any, **kwargs: Any) -> Any:
    return self._get_compiled()(*args, **kwargs)

  def lower(self, *args: Any, **kwargs: Any) -> Any:
    return self._get_compiled().lower(*args, **kwargs)

  def clear_cache(self) -> None:
    for fn in self._compiled_by_mode.values():
      if hasattr(fn, 'clear_cache'):
        fn.clear_cache()
    self._compiled_by_mode.clear()

  @property
  def cached_modes(self) -> tuple[PrecisionMode, ...]:
    return tuple(self._compiled_by_mode.keys())


def _lazy_jax_jit(fun: Callable[..., Any], **jit_kwargs: Any) -> Any:
  import jax

  return jax.jit(fun, **jit_kwargs)


def _lazy_jax_pmap(fun: Callable[..., Any], **pmap_kwargs: Any) -> Any:
  import jax

  return jax.pmap(fun, **pmap_kwargs)


def mode_aware_jit[F: Callable[..., Any]](
    fun: F | None = None, **jit_kwargs: Any
) -> Any:
  """Drop-in ``jax.jit`` replacement with strict per-mode executable isolation."""
  if fun is None:
    return lambda f: _ModeIsolatedCompiled(f, _lazy_jax_jit, jit_kwargs)
  return _ModeIsolatedCompiled(fun, _lazy_jax_jit, jit_kwargs)


def mode_aware_pmap[F: Callable[..., Any]](
    fun: F | None = None, **pmap_kwargs: Any
) -> Any:
  """Drop-in ``jax.pmap`` replacement with strict per-mode executable isolation."""
  if fun is None:
    return lambda f: _ModeIsolatedCompiled(f, _lazy_jax_pmap, pmap_kwargs)
  return _ModeIsolatedCompiled(fun, _lazy_jax_pmap, pmap_kwargs)


__all__ = [
    'PrecisionMode',
    'get_precision_mode',
    'is_math_exact',
    'mode_aware_jit',
    'mode_aware_pmap',
    'normalize_precision_mode',
    'precision_mode',
    'register_fallback_env_var',
    'set_precision_mode',
]
