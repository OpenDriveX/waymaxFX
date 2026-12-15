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

"""Data structures and helper operations for Waymax."""

from waymax.datatypes.action import Action, TrajectoryUpdate
from waymax.datatypes.array import MaskedArray, PyTree
from waymax.datatypes.constant import TIME_INTERVAL, TIMESTEP_MICROS_INTERVAL
from waymax.datatypes.dataclass import pytree_dataclass
from waymax.datatypes.object_state import (
    ObjectMetadata,
    ObjectTypeIds,
    Trajectory,
    fill_invalid_trajectory,
)
from waymax.datatypes.observation import (
    ObjectPose2D,
    Observation,
    observation_from_state,
    sdc_observation_from_state,
    transform_observation,
    transform_roadgraph_points,
    transform_traffic_lights,
    transform_trajectory,
)
from waymax.datatypes.operations import (
    compare_all_leaf_nodes,
    dynamic_index,
    dynamic_slice,
    dynamic_update_slice_in_dim,
    make_invalid_data,
    masked_mean,
    select_by_onehot,
    update_by_mask,
    update_by_slice_in_dim,
)
from waymax.datatypes.roadgraph import (
    MapElementIds,
    RoadgraphPoints,
    filter_topk_roadgraph_points,
    is_road_edge,
)
from waymax.datatypes.route import Paths
from waymax.datatypes.simulator_state import SimulatorState, get_control_mask, update_state_by_log
from waymax.datatypes.traffic_lights import TrafficLights, TrafficLightStates

__all__ = [
    'TIMESTEP_MICROS_INTERVAL',
    'TIME_INTERVAL',
    'Action',
    'MapElementIds',
    'MaskedArray',
    'ObjectMetadata',
    'ObjectPose2D',
    'ObjectTypeIds',
    'Observation',
    'Paths',
    'PyTree',
    'RoadgraphPoints',
    'SimulatorState',
    'TrafficLightStates',
    'TrafficLights',
    'Trajectory',
    'TrajectoryUpdate',
    'compare_all_leaf_nodes',
    'dynamic_index',
    'dynamic_slice',
    'dynamic_update_slice_in_dim',
    'fill_invalid_trajectory',
    'filter_topk_roadgraph_points',
    'get_control_mask',
    'is_road_edge',
    'make_invalid_data',
    'masked_mean',
    'observation_from_state',
    'pytree_dataclass',
    'sdc_observation_from_state',
    'select_by_onehot',
    'transform_observation',
    'transform_roadgraph_points',
    'transform_traffic_lights',
    'transform_trajectory',
    'update_by_mask',
    'update_by_slice_in_dim',
    'update_state_by_log',
]
