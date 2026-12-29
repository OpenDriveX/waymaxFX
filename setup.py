# Copyright 2026 waymaxFX Contributors.
#
# Licensed under the Waymax License Agreement for Non-commercial Use
# (the "License"); you may not use this file except in compliance
# with the License. You may obtain a copy of the License at
#
#     https://github.com/waymo-research/waymax/blob/main/LICENSE

"""Build configuration for optional C99 protobuf & CUDA FFI accelerators."""

from __future__ import annotations

import glob
import os
import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))

extra_compile_args: list[str] = []
extra_link_args: list[str] = []
scenario_compile_args: list[str] = []
scenario_link_args: list[str] = []
libraries: list[str] = []

cpu_eval_compile_args: list[str] = []
cpu_eval_link_args: list[str] = []
cpu_eval_include_dirs: list[str] = []
cpu_eval_define_macros: list[tuple[str, str | None]] = []

if sys.platform != 'win32':
  extra_compile_args = [
      '-O3',
      '-DNDEBUG',
      '-fno-ident',
      '-fvisibility=hidden',
      f'-ffile-prefix-map={_REPO_ROOT}=.',
  ]
  scenario_compile_args = [*extra_compile_args, '-pthread']
  cpu_eval_compile_args = [
      *extra_compile_args,
      '-std=c++17',
      '-ffp-contract=off',
      '-pthread',
  ]
  libraries = ['m']
  if sys.platform.startswith('linux'):
    extra_link_args = ['-Wl,-s']
    scenario_link_args = ['-Wl,-s', '-pthread']
    cpu_eval_link_args = ['-Wl,-s', '-pthread']
  else:
    scenario_link_args = ['-pthread']
    cpu_eval_link_args = ['-pthread']
else:
  cpu_eval_compile_args = ['/std:c++17', '/O2', '/fp:precise']


def _find_nvcc() -> str | None:
  env_nvcc = os.environ.get('NVCC', '').strip()
  if env_nvcc and os.path.isfile(env_nvcc):
    return env_nvcc
  which = shutil.which('nvcc')
  if which:
    return which
  for cand in (
      '/usr/local/cuda/bin/nvcc',
      '/usr/local/cuda-13/bin/nvcc',
      '/usr/local/cuda-12/bin/nvcc',
  ):
    if os.path.isfile(cand):
      return cand
  return None


def _find_jax_ffi_include_dir() -> str | None:
  env_inc = os.environ.get('WAYMAX_JAX_FFI_INCLUDE_DIR', '').strip()
  if env_inc and os.path.isfile(os.path.join(env_inc, 'xla', 'ffi', 'api', 'ffi.h')):
    return env_inc
  try:
    import jax.ffi  # type: ignore[import-not-found]

    inc = jax.ffi.include_dir()
    if inc and os.path.isfile(os.path.join(inc, 'xla', 'ffi', 'api', 'ffi.h')):
      return inc
  except Exception:  # noqa: BLE001, S110
    pass
  search_roots: list[str] = [sys.prefix]
  for env_key in ('VIRTUAL_ENV', 'CONDA_PREFIX'):
    val = os.environ.get(env_key, '').strip()
    if val:
      search_roots.append(val)
  search_roots.append(os.path.join(_REPO_ROOT, '.venv'))
  for p_dir in os.environ.get('PATH', '').split(os.pathsep):
    if p_dir and os.path.basename(p_dir.rstrip(os.sep)) in ('bin', 'Scripts'):
      parent = os.path.dirname(p_dir.rstrip(os.sep))
      if parent:
        search_roots.append(parent)
  seen_roots: set[str] = set()
  for root in search_roots:
    if root in seen_roots:
      continue
    seen_roots.add(root)
    for match in sorted(
        glob.glob(os.path.join(root, 'lib', 'python*', 'site-packages', 'jaxlib', 'include'))
    ):
      if os.path.isfile(os.path.join(match, 'xla', 'ffi', 'api', 'ffi.h')):
        return match
  return None


class _WaymaxBuildExt(build_ext):
  """Builds optional C99 extensions and optional CUDA XLA FFI library."""

  def run(self) -> None:
    super().run()
    self._build_cuda_ffi()

  def _build_cuda_ffi(self) -> None:
    skip = os.environ.get('WAYMAX_SKIP_CUDA_BUILD', '').strip().lower()
    if skip in ('1', 'true', 'yes', 'on') or not sys.platform.startswith('linux'):
      return
    cu_src = Path(_REPO_ROOT) / 'src' / 'waymax' / '_cuda_kernels.cu'
    if not cu_src.is_file():
      return
    nvcc = _find_nvcc()
    ffi_inc = _find_jax_ffi_include_dir()
    if not nvcc or not ffi_inc:
      return

    out_lib = Path(self.build_lib) / 'waymax' / 'libwaymax_cuda.so'
    out_lib.parent.mkdir(parents=True, exist_ok=True)
    inplace_lib = Path(_REPO_ROOT) / 'src' / 'waymax' / 'libwaymax_cuda.so'

    # Reuse up-to-date inplace artifact when rebuilding editable installs unless forced.
    force_rebuild = os.environ.get('WAYMAX_FORCE_CUDA_BUILD', '').strip().lower() in (
        '1', 'true', 'yes', 'on',
    )
    if (
        not force_rebuild
        and not self.force
        and inplace_lib.is_file()
        and inplace_lib.stat().st_mtime >= cu_src.stat().st_mtime
    ):
      if out_lib.resolve() != inplace_lib.resolve():
        shutil.copy2(inplace_lib, out_lib)
      return

    archs_raw = os.environ.get('WAYMAX_CUDA_ARCHS', '80,86,89,90+PTX')
    gencode_flags: list[str] = []
    for tok in (t.strip() for t in archs_raw.split(',') if t.strip()):
      if tok.endswith('+PTX'):
        cc = tok[:-4]
        gencode_flags.extend([
            '-gencode',
            f'arch=compute_{cc},code=sm_{cc}',
            '-gencode',
            f'arch=compute_{cc},code=compute_{cc}',
        ])
      else:
        gencode_flags.extend(['-gencode', f'arch=compute_{tok},code=sm_{tok}'])

    cmd = [
        nvcc,
        '-O3',
        '-std=c++17',
        '--shared',
        '-Xcompiler',
        '-fPIC',
        f'-I{ffi_inc}',
        *gencode_flags,
        str(cu_src),
        '-o',
        str(out_lib),
    ]
    try:
      subprocess.run(cmd, check=True)
      if self.inplace and out_lib.resolve() != inplace_lib.resolve():
        shutil.copy2(out_lib, inplace_lib)
    except (OSError, subprocess.SubprocessError) as exc:
      print(
          f'[waymaxFX] Optional CUDA FFI build skipped ({exc}); '
          'pure-JAX fallback remains active.',
          file=sys.stderr,
      )


_FFI_INC = _find_jax_ffi_include_dir()
if _FFI_INC:
  cpu_eval_include_dirs.append(_FFI_INC)
  cpu_eval_define_macros.append(('WAYMAX_HAVE_XLA_FFI', None))

setup(
    cmdclass={'build_ext': _WaymaxBuildExt},
    ext_modules=[
        Extension(
            'waymax.dataloader._proto_wire_c',
            sources=['src/waymax/dataloader/_proto_wire_c.c'],
            optional=True,
            libraries=libraries,
            extra_compile_args=extra_compile_args,
            extra_link_args=extra_link_args,
        ),
        Extension(
            'waymax.dataloader._womd_scenario_c',
            sources=['src/waymax/dataloader/_womd_scenario_c.c'],
            optional=True,
            libraries=libraries,
            extra_compile_args=scenario_compile_args,
            extra_link_args=scenario_link_args,
        ),
        Extension(
            'waymax._cpu_eval_c',
            sources=['src/waymax/_cpu_eval_c.cpp'],
            language='c++',
            optional=True,
            include_dirs=cpu_eval_include_dirs,
            define_macros=cpu_eval_define_macros,
            libraries=libraries,
            extra_compile_args=cpu_eval_compile_args,
            extra_link_args=cpu_eval_link_args,
        ),
    ],
)
