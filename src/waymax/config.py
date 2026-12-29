# Copyright 2023 The Waymax Authors.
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

"""Configs for Waymax Environments."""

import dataclasses
import enum
from collections.abc import Sequence
from typing import Any

from waymax.hardware import (
    AUTO,
    GpuDeviceInfo,  # noqa: F401
    HardwareProfile,
    RuntimeRecommendation,  # noqa: F401
    detect_hardware,
    is_auto,
    recommend_runtime_config,
    resolve_batch_dims,
    resolve_num_workers,
    resolve_prefetch_size,
    resolve_runtime_config,  # noqa: F401
)


class CoordinateFrame(enum.Enum):
  """Coordinate system used for data."""

  # All objects are centered at SDC's xy and use SDC's yaw as x-axis.
  SDC = 'SDC'
  # Centered at each object's xy and use their yaws as x-axis.
  OBJECT = 'OBJECT'
  # Uses global coordinates defined in Waymo Open Motion Dataset (WOMD).
  GLOBAL = 'GLOBAL'


class DataFormat(enum.Enum):
  """Data format for serialized records."""

  TFRECORD = 'TFRECORD'
  SCENARIO_PROTO = 'SCENARIO_PROTO'
  AUTO = 'AUTO'


@dataclasses.dataclass(frozen=True)
class DatasetConfig:
  """Configs for dataset/dataloader.

  Attributes:
    path: Path/pattern for data, supporting sharded files with @.
    data_format: The format of data in `path`, string from
      womd_dataloader.DataFormat.
    repeat: Number of times to repeat the dataset. Set None to repeat
      infinitely.
    batch_dims: Batch dimensions in tuple format. Can be empty as ().
    shuffle_seed: Random seed. Set None to disable shuffle.
    shuffle_buffer_size: Buffer size for shuffling.
    num_shards: Number of shards for parallel loading, no effect on data
      returned.
    deterministic: Whether to use deterministic parallel processing.
    include_sdc_paths: Whether to include all valid future paths for SDC
      according to roadgraph connectivity from its starting position.
    aggregate_timesteps: Whether to aggregate keys from tf examples, need to set
      to True for parsing SimulatorState afterwards.
    max_num_rg_points: Max number of roadgraph points in data.
    max_num_objects: Max number of total objects in the scene. Set None to
      include all objects from the data.
    num_paths: Number of roadgraph traversal paths. Must be specified if
      include_sdc_paths is True.
    num_points_per_path: Number of points per roadgraph traversal path. Must be
      specified if include_sdc_paths is True.
    drop_remainder: Argument for tf.data.Dataset.batch. Set True to drop
      remainder if the last batch does not contain enough examples. Note
      training should not be affected since it is looping over all data for
      multiple epochs. For evaluation, it should be set to False to include all
      examples.
    tf_data_service_address: A string or a tuple indicating how to connect to
      the tf.data service. Used as the `service` argument for
      tf.data.experimental.service.distribute in dataloader.
    distributed: If True, the generated data batch will have an extra leading
      axis corresponding to the number of available devices. This is needed when
      the returned data is consumed by a pmap function.
    batch_by_scenario: If True, one example in a returned batch is the entire
      scenario containing all objects; if False, the dataset will treat
      individual object trajectories as a training example rather than an entire
      scenario.
    num_workers: Number of worker threads for parallel TFRecord decoding.
      ``None``, ``'auto'``, ``0``, or ``-1`` (``AUTOTUNE``) selects a
      conservative hardware-adaptive worker count; any explicit positive integer
      always takes precedence.
    prefetch_size: Background batch prefetch queue depth. ``None``, ``'auto'``,
      ``0``, or ``-1`` (``AUTOTUNE``) selects a conservative RAM-bounded depth;
      any explicit positive integer always takes precedence.
  """

  path: str
  data_format: DataFormat = DataFormat.TFRECORD
  repeat: int | None = None
  batch_dims: tuple[int | str, ...] | str = ()
  shuffle_seed: int | None = None
  shuffle_buffer_size: int = 1_000
  num_shards: int = 4
  deterministic: bool = True
  include_sdc_paths: bool = False
  aggregate_timesteps: bool = True
  max_num_rg_points: int = 30000
  max_num_objects: int | None = None
  num_paths: int | None = None
  num_points_per_path: int | None = None
  drop_remainder: bool = True
  tf_data_service_address: str | None = None
  distributed: bool = False
  batch_by_scenario: bool = True
  num_workers: int | str | None = None
  prefetch_size: int | str | None = None

  def __post_init__(self):
    if isinstance(self.batch_dims, str):
      if not is_auto(self.batch_dims):
        raise ValueError(
            f"Unsupported batch_dims {self.batch_dims!r}; expected a tuple of "
            "positive ints or 'auto'."
        )
    elif isinstance(self.batch_dims, Sequence) and not isinstance(
        self.batch_dims, (bytes, bytearray)
    ):
      auto_count = 0
      for dim in self.batch_dims:
        if isinstance(dim, str) and is_auto(dim):
          auto_count += 1
        elif isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
          raise ValueError(
              f'batch_dims entries must be positive ints or {AUTO!r}, '
              f'got {self.batch_dims!r}.'
          )
      if auto_count > 1:
        raise ValueError(
            f"batch_dims may contain at most one 'auto' entry, "
            f'got {self.batch_dims!r}.'
        )
    else:
      raise ValueError(  # noqa: TRY004
          f'batch_dims must be a tuple of positive ints or {AUTO!r}, '
          f'got {self.batch_dims!r}.'
      )
    for field_name, val in (
        ('num_workers', self.num_workers),
        ('prefetch_size', self.prefetch_size),
    ):
      if val is None or is_auto(val):
        continue
      if isinstance(val, bool) or not isinstance(val, int) or val < -1:
        raise ValueError(
            f"{field_name} must be a positive int, 0, -1 (AUTOTUNE), or "
            f"'auto', got {val!r}."
        )

  @classmethod
  def auto(
      cls,
      path: str,
      *,
      hardware: HardwareProfile | None = None,
      backend: str | None = AUTO,
      batch_size: int | str | None = AUTO,
      distributed: bool | str = False,
      **overrides: Any,
  ) -> 'DatasetConfig':
    """Constructs a ``DatasetConfig`` with conservative hardware-adaptive defaults.

    Any explicitly supplied keyword override (e.g. ``batch_dims``,
    ``batch_size``, ``num_workers``, ``prefetch_size``, ``distributed``) always
    takes precedence over the probed recommendation.
    """
    explicit_batch_dims = overrides.pop('batch_dims', None)
    explicit_num_workers = overrides.pop('num_workers', AUTO)
    explicit_prefetch_size = overrides.pop('prefetch_size', AUTO)
    rec = recommend_runtime_config(
        hardware=hardware,
        backend=backend,
        batch_size=batch_size,
        batch_dims=explicit_batch_dims,
        num_workers=explicit_num_workers,
        prefetch_size=explicit_prefetch_size,
        distributed=distributed,
        max_num_objects=overrides.get('max_num_objects', None),
        max_num_rg_points=overrides.get('max_num_rg_points', 30000),
        include_sdc_paths=overrides.get('include_sdc_paths', False),
        num_paths=overrides.get('num_paths', None),
        num_points_per_path=overrides.get('num_points_per_path', None),
    )
    return cls(
        path=path,
        batch_dims=rec.batch_dims,
        distributed=rec.distributed,
        num_workers=rec.num_workers,
        prefetch_size=rec.prefetch_size,
        **overrides,
    )


def resolve_dataset_config(
    config: DatasetConfig,
    *,
    hardware: HardwareProfile | None = None,
    backend: str | None = AUTO,
) -> DatasetConfig:
  """Resolves any ``'auto'`` / unset runtime fields on ``config`` to concrete ints.

  Explicit manual settings (including ``batch_dims=()``, explicit ``batch_dims``,
  ``num_workers``, and ``prefetch_size``) are preserved verbatim.
  """
  hw = detect_hardware(use_cache=True) if hardware is None else hardware
  resolved_dims = resolve_batch_dims(
      config.batch_dims,
      hardware=hw,
      backend=backend,
      distributed=config.distributed,
      max_num_objects=config.max_num_objects,
      max_num_rg_points=config.max_num_rg_points,
      include_sdc_paths=config.include_sdc_paths,
      num_paths=config.num_paths,
      num_points_per_path=config.num_points_per_path,
  )
  resolved_workers = resolve_num_workers(
      config.num_workers,
      hardware=hw,
      backend=backend,
  )
  resolved_prefetch = resolve_prefetch_size(
      config.prefetch_size,
      hardware=hw,
      backend=backend,
      batch_dims=resolved_dims,
  )
  return dataclasses.replace(
      config,
      batch_dims=resolved_dims,
      num_workers=resolved_workers,
      prefetch_size=resolved_prefetch,
  )


@dataclasses.dataclass(frozen=True)
class ObservationConfig:
  """Config for the built-in Waymax Observation function.

  Attributes:
    num_steps: Number of trajectory history steps for observation.
    roadgraph_top_k: Number of closest roadgraph elements to get for
      observation.
    coordinate_frame: What coordinate frame the observation is using.
  """

  num_steps: int = 1
  roadgraph_top_k: int = 2000
  coordinate_frame: CoordinateFrame = CoordinateFrame.GLOBAL


@dataclasses.dataclass(frozen=True)
class MetricsConfig:
  """Config for the built-in Waymax Metrics functions.

  Attributes:
    metrics_to_run: A list of metric names to run. Available metrics are:
      log_divergence, overlap, offroad, sdc_wrongway, sdc_off_route,
      sdc_progression, kinematic_infeasibility. Additional custom metrics can be
      registered with `metric_factory.register_metric`.
  """

  metrics_to_run: tuple[str, ...] = ('log_divergence', 'overlap', 'offroad')


@dataclasses.dataclass(frozen=True)
class LinearCombinationRewardConfig:
  """Config listing all metrics and their corresponding weights.

  Attributes:
    rewards: Dictionary of metric names to floats indicating the weight of each
      metric to create a reward of a linear combination.
  """

  rewards: dict[str, float]


class ObjectType(enum.Enum):
  """Types of objects that can be controlled by Waymax."""

  SDC = 'SDC'  # The ego-vehicle.
  MODELED = 'MODELED'  # tracks_to_predict objects defined in WOMD.
  VALID = 'VALID'  # All valid objects in the scene.
  NON_SDC = 'NON_SDC'  # Any objects expect the SDC (ego-vehicle).


class SimAgentType(enum.Enum):
  """Types of sim agents that can be used by Waymax."""

  IDM = 'IDM'  # Intelligent driver model.


@dataclasses.dataclass(frozen=True)
class SimAgentConfig:
  """Config for sim agents.

  Attributes:
    agent_type: What sim agent algorithm to use.
    controlled_objects: Which objects the sim agent should control.
  """

  agent_type: SimAgentType
  controlled_objects: ObjectType


@dataclasses.dataclass(frozen=True)
class EnvironmentConfig:
  """Configs for Waymax Environments.

  Attributes:
    max_num_objects: Max number of objects in the scene, should be consistent
      with DatasetConfig.max_num_objects.
    init_steps: Initial/warmup steps taken for the environment. For WOMD, this
      includes 10 warmup steps and 1 for the current step
    controlled_object: What type of objects are controlled.
    compute_reward: Whether to compute the reward. Computing the reward is
      expensive and unnecessary for cases like rollout data generation.
    allow_new_objects_after_warmup: Whether to allow new objects to appear after
      environment warmup. If this is set to `False`, all non-controlled objects
      that are invalid in the log at timestep `t=warmup` will be forever invalid
      in the simulation. This means that objects that appear out of occlusion
      after `t=warmup` will still be invalid as if they never appeared. If this
      is set to `True`, agents will be able to appear in the future simulated
      state if they appeared in the future logged state. Note when set to True,
      the environment could expect users to control objects even before their
      first appearance, users can either ignore or simply provide any invalid
      action for those objects.
    observation: Optional config for the provided observation function found at
      waymax/data/observation.py.
    metrics: Specifies which built-in Waymax metrics to run when calling
      `env.metrics(...)`.
    rewards: Specifies the metrics and weights to create a reward as a linear
      combination of metrics.
    sim_agents: Configurations for sim agents used to control non
      user-controlled objects. Sim agents are applied in the order of that they
      are specified (if multiple sim agents control the same object, only the
      last sim agent will be applied for that object).
  """

  max_num_objects: int = 128
  init_steps: int = 11
  controlled_object: ObjectType = ObjectType.SDC
  compute_reward: bool = True
  allow_new_objects_after_warmup: bool = True
  observation: ObservationConfig | None = None
  metrics: MetricsConfig = MetricsConfig()
  rewards: LinearCombinationRewardConfig = dataclasses.field(
      default_factory=lambda: LinearCombinationRewardConfig(
          rewards={'overlap': -1.0, 'offroad': -1.0}
      )
  )
  sim_agents: Sequence[SimAgentConfig] | None = None
  precision_mode: str | None = None

  def __post_init__(self):
    if self.precision_mode is not None:
      from waymax import mode as _mode

      _mode.normalize_precision_mode(self.precision_mode)
    if self.observation is not None and self.observation.num_steps > self.init_steps:
      raise ValueError(
          'Initial steps must be greater than the number of '
          'history steps. Please set init_steps >= obs_num_steps.'
      )


@dataclasses.dataclass(frozen=True)
class WaymaxConfig:
  """Top level config for Waymax.

  Attributes:
    data_config: Data related configurations, including how to parse and load
      the data.
    env_config: Configurations about the environment itself, observation, and
      metrics.
  """

  data_config: DatasetConfig
  env_config: EnvironmentConfig

  def __post_init__(self):
    if not self.data_config.include_sdc_paths and (
        ('sdc_wrongway' in self.env_config.metrics.metrics_to_run)
        | ('sdc_progression' in self.env_config.metrics.metrics_to_run)
        | ('sdc_off_route' in self.env_config.metrics.metrics_to_run)
    ):
      raise ValueError(
          'Need to set data_config.include_sdc_paths True in  '
          'order to compute route based metrics for SDC.'
      )


WOD_1_0_0_TRAINING = DatasetConfig(
    path='gs:///waymo_open_dataset_motion_v_1_0_0/uncompressed/tf_example/training/training_tfexample.tfrecord@1000',
    max_num_rg_points=20000,
    data_format=DataFormat.TFRECORD,
)
WOD_1_0_0_VALIDATION = DatasetConfig(
    path='gs:///waymo_open_dataset_motion_v_1_0_0/uncompressed/tf_example/validation/validation_tfexample.tfrecord@150',
    max_num_rg_points=20000,
    data_format=DataFormat.TFRECORD,
)
WOD_1_0_0_TESTING = DatasetConfig(
    path='gs:///waymo_open_dataset_motion_v_1_0_0/uncompressed/tf_example/testing/testing_tfexample.tfrecord@150',
    max_num_rg_points=20000,
    data_format=DataFormat.TFRECORD,
)

WOD_1_1_0_TRAINING = DatasetConfig(
    path='gs:///waymo_open_dataset_motion_v_1_1_0/uncompressed/tf_example/training/training_tfexample.tfrecord@1000',
    max_num_rg_points=20000,
    data_format=DataFormat.TFRECORD,
)
WOD_1_1_0_VALIDATION = DatasetConfig(
    path='gs:///waymo_open_dataset_motion_v_1_1_0/uncompressed/tf_example/validation/validation_tfexample.tfrecord@150',
    max_num_rg_points=20000,
    data_format=DataFormat.TFRECORD,
)
WOD_1_1_0_TESTING = DatasetConfig(
    path='gs:///waymo_open_dataset_motion_v_1_1_0/uncompressed/tf_example/testing/testing_tfexample.tfrecord@150',
    max_num_rg_points=20000,
    data_format=DataFormat.TFRECORD,
)

WOD_1_2_0_TRAINING = DatasetConfig(
    path='gs:///waymo_open_dataset_motion_v_1_2_0/uncompressed/tf_example/training/training_tfexample.tfrecord@1000',
    max_num_rg_points=30000,
    data_format=DataFormat.TFRECORD,
)
WOD_1_2_0_VALIDATION = DatasetConfig(
    path='gs:///waymo_open_dataset_motion_v_1_2_0/uncompressed/tf_example/validation/validation_tfexample.tfrecord@150',
    max_num_rg_points=30000,
    data_format=DataFormat.TFRECORD,
)
WOD_1_2_0_TESTING = DatasetConfig(
    path='gs:///waymo_open_dataset_motion_v_1_2_0/uncompressed/tf_example/testing/testing_tfexample.tfrecord@150',
    max_num_rg_points=30000,
    data_format=DataFormat.TFRECORD,
)

WOD_1_3_0_TRAINING = DatasetConfig(
    path='gs:///waymo_open_dataset_motion_v_1_3_0/uncompressed/tf_example/training/training_tfexample.tfrecord@1000',
    max_num_rg_points=30000,
    data_format=DataFormat.TFRECORD,
)
WOD_1_3_0_VALIDATION = DatasetConfig(
    path='gs:///waymo_open_dataset_motion_v_1_3_0/uncompressed/tf_example/validation/validation_tfexample.tfrecord@150',
    max_num_rg_points=30000,
    data_format=DataFormat.TFRECORD,
)
WOD_1_3_0_TESTING = DatasetConfig(
    path='gs:///waymo_open_dataset_motion_v_1_3_0/uncompressed/tf_example/testing/testing_tfexample.tfrecord@150',
    max_num_rg_points=30000,
    data_format=DataFormat.TFRECORD,
)

WOD_1_3_1_TRAINING = DatasetConfig(
    path='gs:///waymo_open_dataset_motion_v_1_3_1/uncompressed/tf_example/training/training_tfexample.tfrecord@1000',
    max_num_rg_points=30000,
    include_sdc_paths=True,
    num_paths=45,
    num_points_per_path=800,
    data_format=DataFormat.TFRECORD,
)
WOD_1_3_1_VALIDATION = DatasetConfig(
    path='gs:///waymo_open_dataset_motion_v_1_3_1/uncompressed/tf_example/validation/validation_tfexample.tfrecord@150',
    max_num_rg_points=30000,
    include_sdc_paths=True,
    num_paths=45,
    num_points_per_path=800,
    data_format=DataFormat.TFRECORD,
)
WOD_1_3_1_TESTING = DatasetConfig(
    path='gs:///waymo_open_dataset_motion_v_1_3_1/uncompressed/tf_example/testing/testing_tfexample.tfrecord@150',
    max_num_rg_points=30000,
    include_sdc_paths=True,
    num_paths=45,
    num_points_per_path=800,
    data_format=DataFormat.TFRECORD,
)
