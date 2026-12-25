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

"""Reinforcement learning environment interfaces."""
from waymax.env.abstract_environment import AbstractEnvironment
from waymax.env.base_environment import BaseEnvironment
from waymax.env.errors import EpisodeAlreadyFinishedError, SimulationNotInitializedError
from waymax.env.planning_agent_environment import (
    PlanningAgentDynamics,
    PlanningAgentEnvironment,
    PlanningAgentSimulatorState,
)
from waymax.env.rollout import (
    ExpertEvalOutput,
    RolloutEvalOutput,
    RolloutOutput,
    evaluate_expert_rollout,
    evaluate_policy_rollout,
    evaluate_rollout_metrics,
    rollout,
    rollout_log_by_expert_sdc,
)
from waymax.env.session import ClosedLoopSession
from waymax.env.typedefs import Metrics, Observation, ObservationFn, PyTree, RewardFn
from waymax.env.wrappers.brax_wrapper import BraxWrapper
from waymax.env.wrappers.dm_env_wrapper import DMEnvWrapper

__all__ = [
    'AbstractEnvironment',
    'BaseEnvironment',
    'BraxWrapper',
    'ClosedLoopSession',
    'DMEnvWrapper',
    'EpisodeAlreadyFinishedError',
    'ExpertEvalOutput',
    'Metrics',
    'Observation',
    'ObservationFn',
    'PlanningAgentDynamics',
    'PlanningAgentEnvironment',
    'PlanningAgentSimulatorState',
    'PyTree',
    'RewardFn',
    'RolloutEvalOutput',
    'RolloutOutput',
    'SimulationNotInitializedError',
    'evaluate_expert_rollout',
    'evaluate_policy_rollout',
    'evaluate_rollout_metrics',
    'rollout',
    'rollout_log_by_expert_sdc',
]
