"""Register Omni operators with the MSAdapter custom namespace on import."""

from mindspore.msa_thirdparty.omni_training_custom_ops import (
    mhc_pre,
    mhc_pre_grad,
)

__all__ = []
