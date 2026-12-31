"""Register Omni operators with the MSAdapter custom namespace on import."""

from mindspore.msa_thirdparty.omni_training_custom_ops import (
    aggregate_hidden,
    aggregate_hidden_grad,
)

__all__ = []
