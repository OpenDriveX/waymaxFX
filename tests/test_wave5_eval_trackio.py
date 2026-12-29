# Copyright 2026 waymaxFX Contributors.
#
# Licensed under the Waymax License Agreement for Non-commercial Use.

"""Wave 5 tests for opt-in local-only Trackio evaluation summary telemetry in waymaxFX."""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import sqlite3
import subprocess
import sys
import tomllib
import types
from pathlib import Path
from unittest.mock import patch

import pytest

from waymax.tracking import (
    _TRACKIO_DIR_MODULES,
    flatten_numeric_metrics,
    log_eval_summary_trackio,
    sync_trackio_dir,
    validate_local_only_trackio,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_SCRIPT = REPO_ROOT / 'benchmarks' / 'bench_waymax.py'


def _load_bench_module():
  spec = importlib.util.spec_from_file_location('bench_waymax_w5_mod', BENCH_SCRIPT)
  assert spec is not None and spec.loader is not None
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod


def _install_fake_trackio(monkeypatch: pytest.MonkeyPatch, stale_dir: Path):
  calls: dict[str, list] = {'init': [], 'log': [], 'finish': [], 'env_on_init': []}

  root_mod = types.ModuleType('trackio')
  root_mod.TRACKIO_DIR = stale_dir  # type: ignore[attr-defined]
  submods: dict[str, types.ModuleType] = {'trackio': root_mod}
  for name in _TRACKIO_DIR_MODULES[1:]:
    m = types.ModuleType(name)
    m.TRACKIO_DIR = stale_dir  # type: ignore[attr-defined]
    m.MEDIA_DIR = stale_dir / 'media'  # type: ignore[attr-defined]
    m.ARTIFACTS_DIR = stale_dir / 'artifacts'  # type: ignore[attr-defined]
    if name == 'trackio.utils':
      m._get_trackio_dir = lambda: Path(os.environ.get('TRACKIO_DIR', str(stale_dir)))  # type: ignore[attr-defined]
    submods[name] = m

  def _init(**kwargs):
    calls['init'].append(dict(kwargs))
    calls['env_on_init'].append({
        'TRACKIO_DIR': os.environ.get('TRACKIO_DIR'),
        'TRACKIO_LOGBOOK_AUTONOTE': os.environ.get('TRACKIO_LOGBOOK_AUTONOTE'),
        'mod_dirs': {k: getattr(v, 'TRACKIO_DIR', None) for k, v in submods.items()},
    })
    return types.SimpleNamespace(name=kwargs.get('name') or 'fake_run')

  def _log(payload, step=None):
    calls['log'].append((dict(payload), step))

  def _finish():
    calls['finish'].append(True)

  root_mod.init = _init  # type: ignore[attr-defined]
  root_mod.log = _log  # type: ignore[attr-defined]
  root_mod.finish = _finish  # type: ignore[attr-defined]

  for name, mod in submods.items():
    monkeypatch.setitem(sys.modules, name, mod)
  return submods, calls


def test_default_off_zero_trackio_jax_torch_import_and_cli_defaults(tmp_path: Path) -> None:
  """Default OFF performs zero trackio/torch imports, zero I/O, and preserves bench_waymax CLI."""
  # 1. Static AST check: no top-level trackio/torch imports
  for py_path in (REPO_ROOT / 'src' / 'waymax' / 'tracking.py', BENCH_SCRIPT):
    tree = ast.parse(py_path.read_text(encoding='utf-8'))
    for node in tree.body:
      if isinstance(node, ast.Import):
        for alias in node.names:
          assert alias.name.split('.')[0] not in ('trackio', 'torch'), py_path
      elif isinstance(node, ast.ImportFrom) and node.module:
        assert node.module.split('.')[0] not in ('trackio', 'torch'), py_path

  # 2. Clean subprocess: waymax.tracking is stdlib-only (zero jax, zero torch, zero trackio)
  script = """
import sys
from waymax.tracking import log_eval_summary_trackio
assert log_eval_summary_trackio({"algo_exact": {"rollout_80_ms": 12.5}}, enabled=False) is None
for banned in ("trackio", "jax", "torch"):
    assert banned not in sys.modules, f"Unexpected import: {banned}"
print("ZERO_IMPORT_OK")
"""
  env = {
      **os.environ,
      'CUDA_VISIBLE_DEVICES': '',
      'JAX_PLATFORMS': 'cpu',
      'HF_HUB_OFFLINE': '1',
      'PYTHONDONTWRITEBYTECODE': '1',
  }
  proc = subprocess.run([sys.executable, '-c', script], check=True, capture_output=True, text=True, env=env)
  assert 'ZERO_IMPORT_OK' in proc.stdout

  # 3. bench_waymax CLI parser defaults to --trackio OFF and preserves stdout-only behavior
  bench_mod = _load_bench_module()
  parser = bench_mod.build_arg_parser()
  ns = parser.parse_args([])
  assert ns.trackio is False
  assert ns.trackio_dir is None
  assert ns.trackio_project == 'waymaxfx-eval'
  assert ns.trackio_run_name is None

  ns_on = parser.parse_args([
      '--trackio',
      '--trackio-dir',
      str(tmp_path / 'tr'),
      '--trackio-project',
      'wm-proj',
      '--trackio-run-name',
      'wm-run',
  ])
  assert ns_on.trackio is True
  assert ns_on.trackio_dir == str(tmp_path / 'tr')
  assert ns_on.trackio_project == 'wm-proj'
  assert ns_on.trackio_run_name == 'wm-run'


def test_hardening_sync_restore_batching_and_remote_ban(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """Verify 5+ submodule TRACKIO_DIR sync & restore, single batched log(step=0), and remote ban."""
  stale_dir = (tmp_path / 'stale_dir').resolve()
  target_dir = (tmp_path / 'target_dir').resolve()
  monkeypatch.setenv('TRACKIO_DIR', str(stale_dir))
  monkeypatch.delenv('TRACKIO_LOGBOOK_AUTONOTE', raising=False)
  for var in (
      'TRACKIO_SPACE_ID',
      'TRACKIO_BUCKET_ID',
      'TRACKIO_DATASET_ID',
      'TRACKIO_SERVER_URL',
      'TRACKIO_WEBHOOK_URL',
  ):
    monkeypatch.delenv(var, raising=False)

  submods, calls = _install_fake_trackio(monkeypatch, stale_dir)

  # Remote args & env vars raise ValueError
  for bad_kw in (
      {'space_id': 'user/space'},
      {'bucket_id': 'user/bucket'},
      {'dataset_id': 'user/ds'},
      {'server_url': 'https://example.invalid'},
      {'webhook_url': 'https://hooks.invalid/x'},
  ):
    with pytest.raises(ValueError, match='Remote Trackio'):
      log_eval_summary_trackio({'step_ms': 1.0}, enabled=True, trackio_dir=target_dir, **bad_kw)

  monkeypatch.setenv('TRACKIO_BUCKET_ID', 'env/bucket')
  with pytest.raises(ValueError, match='Remote Trackio'):
    validate_local_only_trackio()
  monkeypatch.delenv('TRACKIO_BUCKET_ID')
  assert calls['init'] == []

  # Bench main() end-to-end with stubbed run_benchmark: OFF vs ON
  bench_mod = _load_bench_module()
  fake_metrics = {
      'algo_exact': {'mode': 'algo_exact', 'batch_size': 16, 'rollout_80_ms': 25.0, 'rollout_80_env_steps_per_s': 51200.0},
      'math_exact': {'mode': 'math_exact', 'batch_size': 16, 'rollout_80_ms': 28.0, 'rollout_80_env_steps_per_s': 45714.3},
  }
  with patch.object(bench_mod, 'run_benchmark', side_effect=lambda _d, _b, m, *_a: fake_metrics[m]):
    bench_mod.main([])
    assert calls['init'] == []

    bench_mod.main([
        '--trackio',
        '--trackio-dir',
        str(target_dir),
        '--trackio-project',
        'waymax-w5',
        '--trackio-run-name',
        'run-0',
    ])

  assert len(calls['init']) == 1
  kw = calls['init'][0]
  assert kw['project'] == 'waymax-w5'
  assert kw['name'] == 'run-0'
  assert kw['auto_log_gpu'] is False
  assert kw['auto_log_cpu'] is False
  assert kw['embed'] is False
  assert kw['space_id'] is None
  assert kw['bucket_id'] is None
  assert kw['server_url'] is None
  assert kw['webhook_url'] is None

  snap = calls['env_on_init'][0]
  assert snap['TRACKIO_DIR'] == str(target_dir)
  assert snap['TRACKIO_LOGBOOK_AUTONOTE'] == '0'
  for mod_name, seen_path in snap['mod_dirs'].items():
    assert seen_path == target_dir, f'{mod_name} was not synced'

  assert len(calls['log']) == 1
  logged_payload, logged_step = calls['log'][0]
  assert logged_step == 0
  assert logged_payload['algo_exact/rollout_80_ms'] == pytest.approx(25.0)
  assert logged_payload['math_exact/rollout_80_env_steps_per_s'] == pytest.approx(45714.3)
  assert 'algo_exact/mode' not in logged_payload
  assert calls['finish'] == [True]

  # Restored cleanly
  assert os.environ.get('TRACKIO_DIR') == str(stale_dir)
  assert 'TRACKIO_LOGBOOK_AUTONOTE' not in os.environ
  for mod_name, mod in submods.items():
    assert mod.TRACKIO_DIR == stale_dir, f'{mod_name} not restored'


def test_degraded_missing_trackio_import(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  """Missing trackio keeps default OFF working and raises actionable ImportError when enabled."""
  prev_dir = str((tmp_path / 'prev').resolve())
  monkeypatch.setenv('TRACKIO_DIR', prev_dir)
  for mod_name in list(sys.modules):
    if mod_name == 'trackio' or mod_name.startswith('trackio.'):
      monkeypatch.setitem(sys.modules, mod_name, None)
  monkeypatch.setitem(sys.modules, 'trackio', None)

  assert log_eval_summary_trackio({'step_ms': 2.0}, enabled=False) is None

  with pytest.raises(ImportError, match=r'waymaxFX\[trackio\]'):
    log_eval_summary_trackio({'step_ms': 2.0}, enabled=True, trackio_dir=tmp_path / 'tr')
  assert os.environ.get('TRACKIO_DIR') == prev_dir


def test_real_trackio_sqlite_end_to_end_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """With real trackio>=0.47.1 installed, writes hardened local SQLite DB and restores TRACKIO_DIR."""
  trackio = pytest.importorskip('trackio')
  import importlib

  stale_dir = (tmp_path / 'stale_a').resolve()
  target_dir = (tmp_path / 'isolated_b').resolve()
  monkeypatch.setenv('HF_HUB_OFFLINE', '1')
  monkeypatch.setenv('TRACKIO_DIR', str(stale_dir))
  sync_trackio_dir(stale_dir)

  cached_mods = [
      importlib.import_module(m)
      for m in (
          'trackio',
          'trackio.utils',
          'trackio.sqlite_storage',
          'trackio.bucket_storage',
          'trackio.registry_bucket',
      )
  ]
  for m in cached_mods:
    assert m.TRACKIO_DIR == stale_dir

  orig_log = trackio.log
  orig_finish = trackio.finish
  log_calls: list[tuple[dict, int | None]] = []
  finish_count = 0

  def _spy_log(payload, step=None):
    log_calls.append((dict(payload), step))
    return orig_log(payload, step=step)

  def _spy_finish():
    nonlocal finish_count
    finish_count += 1
    return orig_finish()

  with (
      patch.object(trackio, 'log', side_effect=_spy_log),
      patch.object(trackio, 'finish', side_effect=_spy_finish),
  ):
    payload = log_eval_summary_trackio(
        {'algo_exact': {'rollout_80_ms': 11.25}, 'math_exact': {'rollout_80_ms': 12.75}},
        enabled=True,
        project='waymax-real-w5',
        run_name='eval-0',
        trackio_dir=target_dir,
    )

  assert payload == {'algo_exact/rollout_80_ms': 11.25, 'math_exact/rollout_80_ms': 12.75}
  assert len(log_calls) == 1 and log_calls[0][1] == 0
  assert finish_count == 1
  assert os.environ.get('TRACKIO_DIR') == str(stale_dir)
  for m in cached_mods:
    assert m.TRACKIO_DIR == stale_dir

  assert list(stale_dir.glob('*.db')) == []
  dbs = list(target_dir.glob('*.db'))
  assert len(dbs) == 1
  conn = sqlite3.connect(str(dbs[0]))
  try:
    rows = conn.execute('SELECT metrics FROM metrics').fetchall()
  finally:
    conn.close()
  assert len(rows) >= 1
  stored = json.loads(rows[-1][0])
  assert stored['algo_exact/rollout_80_ms'] == pytest.approx(11.25)
  assert stored['math_exact/rollout_80_ms'] == pytest.approx(12.75)


def test_opt_in_trackio_extra_and_zero_pytorch_hf_redline() -> None:
  """Verify trackio is strictly an opt-in extra and ZERO PyTorch/HF libraries exist in waymaxFX."""
  pyproject = tomllib.loads((REPO_ROOT / 'pyproject.toml').read_text(encoding='utf-8'))
  core_deps = [d.lower() for d in pyproject['project']['dependencies']]
  extras = pyproject['project']['optional-dependencies']

  assert not any(d.startswith('trackio') for d in core_deps)
  assert extras['trackio'] == ['trackio>=0.47.1']

  forbidden = {'torch', 'transformers', 'trl', 'peft', 'accelerate', 'timm', 'kernels'}
  for dep_list in [core_deps, *(extras.values())]:
    for dep in dep_list:
      pkg = dep.lower().split('>')[0].split('<')[0].split('=')[0].split('[')[0].strip()
      assert pkg not in forbidden, f'Forbidden PyTorch/HF dep in waymaxFX pyproject.toml: {dep}'

  lock_data = tomllib.loads((REPO_ROOT / 'uv.lock').read_text(encoding='utf-8'))
  locked_names = {p['name'] for p in lock_data['package']}
  assert locked_names.isdisjoint(forbidden), f'Forbidden PyTorch/HF libs in waymaxFX/uv.lock: {locked_names & forbidden}'
  assert 'trackio' in locked_names

  for pkg in lock_data['package']:
    src = pkg.get('source', {})
    if 'registry' in src:
      assert src['registry'] == 'https://pypi.org/simple'

  assert flatten_numeric_metrics({'a': {'b': 2.5, 'c': False, 'd': float('inf')}}) == {'a/b': 2.5, 'a/c': 0}
