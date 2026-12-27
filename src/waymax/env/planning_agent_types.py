# Copyright 2023 The Waymax Authors.
# Modifications Copyright 2026 waymaxFX Contributors.
#
# Licensed under the Waymax License Agreement for Non-commercial Use.

"""Datatypes, dynamics wrapper, and overlap helpers for PlanningAgentEnvironment."""

from collections.abc import Sequence

import jax
import jax.numpy as jnp
from dm_env import specs

from waymax import _cuda_kernels as _ck
from waymax import datatypes
from waymax import dynamics as _dynamics
from waymax import mode as _mode
from waymax.agents import actor_core
from waymax.datatypes import dataclass as _wm_dc
from waymax.utils import geometry


class PlanningAgentDynamics(_dynamics.DynamicsModel):
  """A dynamics wrapper for converting multi-agent dynamics to single-agent."""

  def __init__(self, multi_agent_dynamics: _dynamics.DynamicsModel):
    """Initializes with batch prefix dimensions."""
    super().__init__()
    self.wrapped_dynamics = multi_agent_dynamics

  def action_spec(self) -> specs.BoundedArray:
    """Action spec of the action containing the bounds."""
    return self.wrapped_dynamics.action_spec()

  @jax.named_scope('PlanningAgentDynamics.compute_update')
  def compute_update(
      self,
      action: datatypes.Action,
      trajectory: datatypes.Trajectory,
  ) -> datatypes.TrajectoryUpdate:
    """Computes the pose and velocity updates at timestep."""

    # (..., action_dim) --> (..., num_objects, action_dim)
    def tile_for_obj_dimension(x):
      return jnp.repeat(x[..., jnp.newaxis, :], trajectory.num_objects, axis=-2)
    tiled_action = jax.tree.map(tile_for_obj_dimension, action)
    tiled_action.validate()
    return self.wrapped_dynamics.compute_update(tiled_action, trajectory)

  @jax.named_scope('PlanningAgentDynamics.forward')
  def forward(
      self,
      action: datatypes.Action,
      trajectory: datatypes.Trajectory,
      log_trajectory: datatypes.Trajectory,
      is_controlled: jax.Array,
      timestep: int,
      allow_new_objects: bool = True,
  ) -> datatypes.Trajectory:
    """Updates a simulated trajectory to the next timestep given an update.

    Runs the forward model for the planning agent by taking in a single object's
    action and tiling it for all others and then running the wrapped action.

    Args:
      action: Actions to be applied to the trajectory to produce updates at the
        next timestep of shape (..., dim).
      trajectory: Simulated trajectory up to the current timestep. This
        trajectory will be updated by this function updated with the trajectory
        update. It is expected that this trajectory will have been updated up to
        `timestep`. This is of shape: (..., num_objects, num_timesteps).
      log_trajectory: Logged trajectory for all objects over the entire run
        segment. Certain fields such as valid are optionally taken from this
        trajectory. This is of shape: (..., num_objects, num_timesteps).
      is_controlled: Boolean array specifying which objects are to be controlled
        by the trajectory update of shape (..., num_objects).
      timestep: Timestep of the current simulation.
      allow_new_objects: Whether to allow new objects to enter the secene. If
        this is set to False, all objects that are not valid at the current
        timestep will not be valid at the next timestep and visa versa.

    Returns:
      Updated trajectory given update from a dynamics model at `timestep` + 1
        of shape (..., num_objects, num_timesteps).
    """
    # (..., action_dim) --> (..., num_objects, action_dim).
    tiled_action_data = jnp.repeat(
        action.data[..., jnp.newaxis, :], trajectory.num_objects, axis=-2
    )
    tiled_valid = jnp.repeat(
        action.valid[..., jnp.newaxis, :], trajectory.num_objects, axis=-2
    )
    tiled_action = datatypes.Action(data=tiled_action_data, valid=tiled_valid)
    tiled_action.validate()
    return self.wrapped_dynamics.forward(
        tiled_action,
        trajectory,
        log_trajectory,
        is_controlled,
        timestep,
        allow_object_injection=allow_new_objects,
    )

  def inverse(
      self,
      trajectory: datatypes.Trajectory,
      metadata: datatypes.ObjectMetadata,
      timestep: int,
  ) -> datatypes.Action:
    """Computes actions converting traj[timestep] to traj[timestep+1].

    Runs the wrapped dynamics inverse and slices out the sdc's action
    specifically.

    Args:
      trajectory: Full trajectory to compute the inverse actions from of shape
        (..., num_objects, num_timesteps). This trajectory is for the entire
        simulation so that dynamics models can use sophisticated otpimization
        techniques to find the best fitting actions.
      metadata: Metadata on all objects in the scene which contains information
        about what types of objects are in the scene of shape (...,
        num_objects).
      timestep: Current timestpe of the simulation.

    Returns:
      Action which will take a set of objects from trajectory[timestep] to
        trajectory[timestep + 1] of shape (..., num_objects, dim).
    """
    multi_agent_action = self.wrapped_dynamics.inverse(
        trajectory, metadata, timestep
    )
    return datatypes.select_by_onehot(
        multi_agent_action, metadata.is_sdc, keepdims=False
    )


@_wm_dc.pytree_dataclass
class PlanningAgentSimulatorState(datatypes.SimulatorState):
  """Simulator state for the planning agent environment.

  Attributes:
    sim_agent_actor_states: State of the sim agents that are being run inside of
      the environment `step` function. If sim agents state is provided, this
      will be updated. The list of sim agent states should be as long as and in
      the same order as the number of sim agents run in the environment.
  """

  sim_agent_actor_states: Sequence[actor_core.ActorState] = ()



def _initialized_overlap(log_trajectory: datatypes.Trajectory) -> jax.Array:
  """Return a mask for objects initialized in a overlap state.

  This function returns a boolean mask indicating if an object is in a
  overlap state at timestep 0 in the logged trajectory. This function
  can be used to prune out certain objects that are initialized in an
  overlap, such as articulated buses and pedestrians in a PUDO situation.

  Args:
    log_trajectory: A trajectory of shape (..., num_objects, num_timesteps).

  Returns:
    A [..., objects] boolean tensor of overlap masks.
  """
  x = log_trajectory.x[..., 0]
  y = log_trajectory.y[..., 0]
  if (
      not _mode.is_math_exact()
      and log_trajectory.num_objects <= 256
      and all(
          a.dtype == jnp.float32
          for a in (
              x,
              y,
              log_trajectory.length,
              log_trajectory.width,
              log_trajectory.yaw,
          )
      )
      and _ck.can_use_cuda_ffi(
          x,
          y,
          log_trajectory.length,
          log_trajectory.width,
          log_trajectory.yaw,
      )
  ):
    return _ck.overlap_any_all_cuda(
        x,
        y,
        log_trajectory.length[..., 0],
        log_trajectory.width[..., 0],
        log_trajectory.yaw[..., 0],
        jnp.ones(x.shape, dtype=jnp.bool_),
    )
  if not _mode.is_math_exact():
    bboxes = jnp.stack(
        (
            x,
            y,
            log_trajectory.length[..., 0],
            log_trajectory.width[..., 0],
            log_trajectory.yaw[..., 0],
        ),
        axis=-1,
    )
    overlaps = geometry._upstream_4corner_overlap(
        bboxes[..., :, jnp.newaxis, :], bboxes[..., jnp.newaxis, :, :]
    )
  else:
    hl = 0.5 * jnp.abs(log_trajectory.length[..., 0])
    hw = 0.5 * jnp.abs(log_trajectory.width[..., 0])
    yaw = log_trajectory.yaw[..., 0]
    c = jnp.cos(yaw)
    s = jnp.sin(yaw)
    overlaps = geometry._sat_overlap_from_precomputed(
        x[..., :, jnp.newaxis],
        y[..., :, jnp.newaxis],
        hl[..., :, jnp.newaxis],
        hw[..., :, jnp.newaxis],
        c[..., :, jnp.newaxis],
        s[..., :, jnp.newaxis],
        x[..., jnp.newaxis, :],
        y[..., jnp.newaxis, :],
        hl[..., jnp.newaxis, :],
        hw[..., jnp.newaxis, :],
        c[..., jnp.newaxis, :],
        s[..., jnp.newaxis, :],
    )
  self_mask = jnp.eye(log_trajectory.num_objects, dtype=jnp.bool_)
  pairwise_overlaps = jnp.where(self_mask, False, overlaps)
  # Shape: (..., num_objects).
  return jnp.any(pairwise_overlaps, axis=-1)
