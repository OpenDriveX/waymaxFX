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

"""Waymax (waymaxFX) autonomous driving simulator."""

from waymax.hardware import (
    GpuDeviceInfo,
    HardwareProfile,
    RuntimeRecommendation,
    detect_hardware,
    recommend_runtime_config,
    resolve_runtime_config,
)
from waymax.mode import (
    PrecisionMode,
    get_precision_mode,
    is_math_exact,
    precision_mode,
    set_precision_mode,
)
from waymax.mode import mode_aware_jit as jit
from waymax.mode import mode_aware_pmap as pmap

__all__ = [
    'GpuDeviceInfo',
    'HardwareProfile',
    'PrecisionMode',
    'RuntimeRecommendation',
    'detect_hardware',
    'get_precision_mode',
    'is_math_exact',
    'jit',
    'pmap',
    'precision_mode',
    'recommend_runtime_config',
    'resolve_runtime_config',
    'set_precision_mode',
]
