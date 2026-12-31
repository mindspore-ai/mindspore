# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Checkpoint data types for megatron.core.rerun_state_machine in legacy LoRA workers.

Megatron Core 0.11–0.14 serialize enum values and optional validation call
records. Core 0.8 must deserialize them even though it never runs the newer
validation loop. Keep the original module path, type names and wire values.
"""
from enum import Enum
from typing import NamedTuple


class RerunMode(str, Enum):
    """Validation mode saved in the training arguments or rerun state."""

    DISABLED = "disabled"
    VALIDATE_RESULTS = "validate_results"
    REPORT_DETERMINISM_STATS = "report_determinism_stats"


class RerunState(Enum):
    """Saved position in the validation loop."""

    NOT_RUNNING_YET = 0
    INITIAL_RUN = 1
    RERUNNING_IN_PLACE = 2
    WILL_RERUN_FROM_CHECKPOINT = 3
    RERUNNING_FROM_CHECKPOINT = 4
    RERUNNING_AGAIN_FROM_CHECKPOINT = 5


class RerunDiagnostic(str, Enum):
    """Diagnostic stored by the error injector."""

    CORRECT_RESULT = "correct_result"
    TRANSIENT_ERROR = "transient_error"
    PERSISTENT_ERROR = "persistent_error"


class RerunValidationStatus(str, Enum):
    """Result of a validation attempt."""

    RERUN_DISABLED = "rerun_disabled"
    INITIAL_RUN = "initial_run"
    FIRST_RERUN_NOT_REPRODUCIBLE = "first_rerun_not_reproducible"
    FIRST_RERUN_REPRODUCIBLE = "first_rerun_reproducible"
    SECOND_RERUN_NOT_REPRODUCIBLE = "second_rerun_not_reproducible"
    SECOND_RERUN_REPRODUCIBLE = "second_rerun_reproducible"


class Caller(tuple):
    """Preserve (filename, line, rank) or the Core 0.14 (message, rank) record."""

    def __new__(cls, *fields):
        if len(fields) not in (2, 3):
            raise ValueError(f"Unexpected rerun caller field count: {len(fields)}")
        return super().__new__(cls, fields)

    def __getnewargs__(self):
        return tuple(self)


class Call(NamedTuple):
    """Validation site and call sequence stored in failed_validation_call."""

    caller: Caller
    sequence: int
